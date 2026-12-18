import csv
import math
import os
from pathlib import Path


def atomic(path, writer):
    path = Path(path)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    try:
        writer(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_csv(path, rows, fields=None):
    if not rows:
        return
    def writer(tmp):
        columns = fields or list(dict.fromkeys(k for row in rows for k in row))
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=columns)
            w.writeheader()
            w.writerows(rows)
    atomic(path, writer)


class WindowMetrics:
    def __init__(self, total, comparison_batch):
        self.expected = total
        self.trimmed = (total // comparison_batch) * comparison_batch
        self.n = 0
        self.sse = self.sae = self.tail_sse = self.tail_sae = 0.0

    def add(self, window_mse, window_mae):
        if len(window_mse) != len(window_mae) or self.n + len(window_mse) > self.expected:
            raise ValueError("Bad metric length: changed or duplicated windows.")
        self.sse += float(sum(window_mse))
        self.sae += float(sum(window_mae))
        remaining = max(0, self.trimmed - self.n)
        self.tail_sse += float(sum(window_mse[:remaining]))
        self.tail_sae += float(sum(window_mae[:remaining]))
        self.n += len(window_mse)

    def finish(self):
        if self.n != self.expected:
            raise ValueError(f"Only evaluated {self.n} of {self.expected} windows.")
        if not all(math.isfinite(x) for x in (self.sse, self.sae, self.tail_sse, self.tail_sae)):
            raise FloatingPointError("Non-finite metric; no result reported.")
        rows = [{"scope": "full", "n": self.n, "mse": self.sse / self.n, "mae": self.sae / self.n}]
        if self.trimmed:
            rows.append({
                "scope": "drop_last_batch_diagnostic", "n": self.trimmed,
                "mse": self.tail_sse / self.trimmed, "mae": self.tail_sae / self.trimmed,
            })
        return rows
