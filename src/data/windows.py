"""CSV data and sliding windows."""
from __future__ import annotations

import csv

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from torch.utils.data import Dataset

from .protocol import split_bounds, window_borders
from ..runtime.storage import digest_file, write_json


class WindowField:
    is_lazy_window = True

    def __init__(self, values, origins, length, history):
        self.values = values
        self.origins = np.asarray(origins, dtype=np.int64)
        self.length, self.history = int(length), bool(history)
        c = values.shape[1]
        self.shape = (len(self.origins), c, self.length) if history else (len(self.origins), c * self.length)
        self.ndim, self.dtype = len(self.shape), np.dtype("float32")

    def __len__(self):
        return len(self.origins)

    def __getitem__(self, item):
        ids = self.origins[item]
        scalar = np.ndim(ids) == 0
        ids = np.atleast_1d(ids)
        offsets = np.arange(-self.length, 0) if self.history else np.arange(self.length)
        out = self.values[ids[:, None] + offsets].transpose(0, 2, 1).copy()
        if not self.history:
            out = out.reshape(len(ids), self.values.shape[1] * self.length)
        return out[0] if scalar else out

    def __array__(self, *args, **kwargs):
        raise RuntimeError("Do not materialize all lazy windows; index a mini-batch.")

    def batch(self, start, end):
        return self[np.arange(start, end)]


class MarkedWindows(Dataset):
    def __init__(self, values, marks, first, stop, lookback, horizon):
        self.values, self.marks = values, marks
        self.first, self.stop, self.lookback, self.horizon = first, stop, lookback, horizon

    def __len__(self):
        return self.stop - self.first

    def __getitem__(self, i):
        origin = self.first + i
        return (self.values[origin - self.lookback:origin],
                self.marks[origin - self.lookback:origin],
                self.values[origin:origin + self.horizon])


def load_series(path, cfg, horizon):
    with open(path, encoding="utf-8-sig", newline="") as handle:
        header = next(csv.reader(handle), [])
    if not header or len(header) != len(set(header)) or "date" not in header:
        raise ValueError("CSV must have one date column and unique feature names.")
    frame = pd.read_csv(path)
    columns = [c for c in frame if c != "date"]
    required = cfg.get("expected_columns")
    if (required is not None and columns != required) or len(columns) != cfg["channel_count"]:
        raise ValueError(f"{cfg['name']}: unexpected feature count or ordering ({len(columns)} columns).")
    if cfg.get("expected_rows") is not None and len(frame) != cfg["expected_rows"]:
        raise ValueError(f"{cfg['name']}: expected {cfg['expected_rows']} rows, got {len(frame)}.")
    if cfg.get("target_last") is not None:
        name = cfg["target_last"]
        if name not in columns:
            raise ValueError(f"Expected target column {name!r}.")
        columns = [c for c in columns if c != name] + [name]
    dates = pd.to_datetime(frame["date"], errors="raise")
    if dates.isna().any() or not dates.is_monotonic_increasing:
        raise ValueError("Dates must be present and chronological; no sorting is performed.")
    train, val, test = split_bounds(cfg["split"], len(frame))
    duplicates = np.flatnonzero(dates.duplicated(keep=False).to_numpy())
    audit = dict(policy="strict_unique_dates", original_rows=len(frame), rows_removed=0)
    if len(duplicates):
        allow = cfg.get("preserve_exact_training_duplicate")
        accepted = (allow is not None and len(frame) == allow["rows"]
                    and duplicates.tolist() == allow["zero_based_indices"]
                    and len(duplicates) == 2 and duplicates[1] < train
                    and str(dates.iloc[duplicates[0]]) == allow["timestamp"]
                    and frame.iloc[duplicates[0]].equals(frame.iloc[duplicates[1]]))
        if not accepted:
            raise ValueError("Unexpected duplicate timestamps; no rows were removed or reordered.")
        audit.update(policy="exact_training_duplicate_preserved", duplicate_rows_zero_based=duplicates.tolist())
        print("[TIMESTAMP AUDIT]", audit, flush=True)
    if cfg.get("calendar") == "hourly_four":
        raw = frame[columns].to_numpy(dtype=np.float64)
    else:
        raw = frame[columns].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    if not np.isfinite(raw).all():
        raise ValueError("Nonfinite source values; no imputation is performed.")
    scaler = StandardScaler().fit(raw[:train])
    values = scaler.transform(raw).astype(np.float32)
    borders = window_borders(cfg["split"], len(frame), cfg["seq_len"], horizon)
    receipt = dict(dataset=cfg["name"], data_sha256=digest_file(path), columns=columns,
                   n_channels=len(columns), rows=len(frame), seq_len=cfg["seq_len"], pred_len=horizon,
                   train_end=train, validation_end=val, test_end=test,
                   windows={k: stop - start for k, (start, stop) in borders.items()},
                   origins_half_open={k: list(bounds) for k, bounds in borders.items()},
                   scaler_fit="train_only", scoring_scale="train_standardized", timestamp_audit=audit,
                   training_mean=scaler.mean_.tolist(), training_scale=scaler.scale_.tolist())
    return values, dates, borders, receipt


def load_training_arrays(path, cfg, horizon, manifest_path=None):
    values, _, borders, receipt = load_series(path, cfg, horizon)
    if manifest_path is not None:
        write_json(manifest_path, receipt)
    length = cfg["seq_len"]
    result = []
    for begin, stop in borders.values():
        origins = np.arange(begin, stop, dtype=np.int64)
        if cfg["storage"] == "lazy":
            x = WindowField(values, origins, length, True)
            y = WindowField(values, origins, horizon, False)
        elif cfg["storage"] == "eager_time_major":
            x = np.asarray([values[o - length:o] for o in origins], dtype=np.float32)
            x = x.transpose(0, 2, 1).astype(np.float32)
            y = np.asarray([values[o:o + horizon] for o in origins], dtype=np.float32)
            y = y.transpose(0, 2, 1).reshape(len(origins), -1).astype(np.float32)
        else:
            raise ValueError("Unknown window storage policy.")
        result.extend((x, y))
    print("[DATA]", cfg["name"], "C=", receipt["n_channels"], "windows=", receipt["windows"], flush=True)
    return tuple(result)


def load_marked_windows(path, cfg, horizon):
    if cfg.get("calendar") != "hourly_four":
        raise ValueError("Forecast bridge needs the four-marker hourly protocol.")
    values, times, borders, receipt = load_series(path, cfg, horizon)
    times = pd.DatetimeIndex(times)
    marks = np.stack([
        times.hour.to_numpy() / 23 - .5, times.dayofweek.to_numpy() / 6 - .5,
        (times.day.to_numpy() - 1) / 30 - .5, (times.dayofyear.to_numpy() - 1) / 365 - .5,
    ], axis=1).astype(np.float32)
    values = np.ascontiguousarray(values)
    windows = {name: MarkedWindows(values, marks, start, stop, cfg["seq_len"], horizon)
               for name, (start, stop) in borders.items()}
    receipt["calendar"] = "hour,weekday,monthday,yearday"
    return windows, receipt
