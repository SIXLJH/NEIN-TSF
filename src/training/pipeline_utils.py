from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
from torch import nn

from ..model import NEINTSF
from ..layers.bridge_config import normalize_bridge, architecture_extension


BASE_ARTIFACT_TYPE = "nein_tsf-submission-base-v1"


def load_config(path: Path) -> Dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        config = json.load(handle)
    if config.get("protocol_version") not in ("nein-tsf-etth1-v1", "nein-tsf-multidataset-v1"):
        raise ValueError("Unsupported or missing protocol_version in configuration.")
    return config


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe_torch_load(path: Path) -> Dict[str, Any]:
    value = torch.load(str(path), map_location="cpu", weights_only=True)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a dictionary checkpoint: {path}")
    return value


def load_generated_base_model(
    path: Path,
    device: torch.device,
    *,
    data_sha256: str,
    pred_len: int,
    seed: int,
    expected_config: Dict[str, Any] = None,
) -> Tuple[NEINTSF, Dict[str, Any]]:
    """Load the trained backbone."""
    payload = safe_torch_load(path)
    checks = {
        "method": payload.get("method") == "NEIN-TSF",
        "artifact_type": payload.get("artifact_type") == BASE_ARTIFACT_TYPE,
        "from_random_initialization": payload.get("from_random_initialization") is True,
        "selection_uses_test": payload.get("selection_uses_test") is False,
        "data_sha256": payload.get("data_sha256") == data_sha256,
        "pred_len": int(payload.get("pred_len", -1)) == int(pred_len),
        "seed": int(payload.get("seed", -1)) == int(seed),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(
            "Base artifact provenance check failed for: " + ", ".join(failed)
        )

    model_config = payload.get("model_config")
    state = payload.get("model_state_dict")
    if not isinstance(model_config, dict) or not isinstance(state, dict):
        raise ValueError("Base artifact is missing model_config/model_state_dict.")
    actual_bridge = normalize_bridge(
        model_config.get('bridge_config') or model_config.get('bridge_extension'),model_config['seq_len'])
    extension = payload.get('architecture_extension')
    if actual_bridge is not None:
        if not isinstance(extension,dict) or normalize_bridge(extension,model_config['seq_len']) != actual_bridge:
            raise RuntimeError('Bridge checkpoint architecture provenance is missing or inconsistent.')
        if extension.get('name')!='nein_bridge_hybrid_v1' or extension.get('enabled') is not True:
            raise RuntimeError('Unsupported Bridge checkpoint metadata.')
        if extension.get('vendor_sha256') != architecture_extension(actual_bridge)['vendor_sha256']:
            raise RuntimeError('Checkpoint donor Bridge source hash differs.')
    elif extension:
        raise RuntimeError('Bridge-off weights have unexpected Bridge metadata.')
    if expected_config is not None:
        wanted = normalize_bridge(expected_config.get('bridge'),expected_config['dataset']['seq_len'])
        expected_shape = dict(num_channels=expected_config['dataset']['channel_count'],
            seq_len=expected_config['dataset']['seq_len'],hid_dim=expected_config['model']['hid_dim'],
            pred_horizon=int(pred_len),use_revin=expected_config['model']['use_revin'])
        if payload.get('dataset') != expected_config['dataset']['name']:
            raise RuntimeError('Base checkpoint belongs to a different dataset.')
        if actual_bridge != wanted or any(model_config.get(k)!=v for k,v in expected_shape.items()):
            raise RuntimeError('Base checkpoint does not match the requested Bridge/lookback/model settings.')
    model = NEINTSF(**model_config)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload


@torch.no_grad()
def evaluate_base(
    model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> Tuple[float, float]:
    total_se = 0.0
    total_ae = 0.0
    count = 0
    model.eval()
    for start in range(0, len(x), int(batch_size)):
        end = min(start + int(batch_size), len(x))
        xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
        yb = torch.as_tensor(y[start:end], dtype=torch.float32, device=device)
        prediction, _ = model(xb)
        difference = prediction - yb
        total_se += float(difference.pow(2).sum().item())
        total_ae += float(difference.abs().sum().item())
        count += int(difference.numel())
    return total_se / count, total_ae / count


@torch.no_grad()
def collect_base_correction_target(
    head: nn.Module,
    cache: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    if cache['features'].dtype==np.float32:
        from .bounded_metrics import collect
        return collect(head,cache,device,batch_size)
    bases = []
    corrections = []
    targets = []
    head.to(device).eval()
    for start in range(0, len(cache["base"]), int(batch_size)):
        end = min(start + int(batch_size), len(cache["base"]))
        features = torch.as_tensor(
            cache["features"][start:end], dtype=torch.float32, device=device
        )
        scale = torch.as_tensor(
            cache["scale"][start:end], dtype=torch.float32, device=device
        )
        support = torch.as_tensor(
            cache["support"][start:end], dtype=torch.float32, device=device
        )
        correction = head(features, scale, support)
        bases.append(cache["base"][start:end].astype(np.float64, copy=False))
        corrections.append(
            correction.detach().cpu().numpy().astype(np.float64, copy=False)
        )
        targets.append(cache["target"][start:end].astype(np.float64, copy=False))
    return (
        np.concatenate(bases, axis=0),
        np.concatenate(corrections, axis=0),
        np.concatenate(targets, axis=0),
    )


def scalar_metrics(
    base: np.ndarray,
    correction: np.ndarray,
    target: np.ndarray,
    alpha: float,
) -> Tuple[float, float]:
    if isinstance(base,np.memmap) or isinstance(correction,np.memmap):
        from .bounded_metrics import metrics
        return metrics(base,correction,target,float(alpha))
    difference = base + float(alpha) * correction - target
    return float(np.mean(difference**2)), float(np.mean(np.abs(difference)))


def analytic_alpha(
    base: np.ndarray,
    correction: np.ndarray,
    target: np.ndarray,
    low: float,
    high: float,
) -> float:
    if isinstance(base,np.memmap) or isinstance(correction,np.memmap):
        from .bounded_metrics import coefficients
        return coefficients(base,correction,target,low,high)[0]
    numerator = float(
        np.sum(correction * (target - base), dtype=np.float64)
    )
    denominator = float(np.sum(correction * correction, dtype=np.float64))
    if denominator <= 1e-18:
        return 0.0
    return float(np.clip(numerator / denominator, low, high))


def horizon_alpha(
    base: np.ndarray,
    correction: np.ndarray,
    target: np.ndarray,
    low: float,
    high: float,
) -> np.ndarray:
    if isinstance(base,np.memmap) or isinstance(correction,np.memmap):
        from .bounded_metrics import coefficients
        return coefficients(base,correction,target,low,high)[1]
    if base.ndim != 3 or base.shape != correction.shape or base.shape != target.shape:
        raise ValueError("base/correction/target must share shape [N,C,H].")
    numerator = np.sum(
        correction * (target - base), axis=(0, 1), dtype=np.float64
    )
    denominator = np.sum(
        correction * correction, axis=(0, 1), dtype=np.float64
    )
    raw = np.divide(
        numerator,
        denominator,
        out=np.ones_like(numerator, dtype=np.float64),
        where=denominator > 1e-18,
    )
    return np.clip(raw, low, high).astype(np.float64)


def horizon_metrics(
    base: np.ndarray,
    correction: np.ndarray,
    target: np.ndarray,
    alpha: np.ndarray,
) -> Tuple[float, float]:
    if isinstance(base,np.memmap) or isinstance(correction,np.memmap):
        from .bounded_metrics import metrics
        return metrics(base,correction,target,alpha)
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim != 1 or alpha.shape[0] != base.shape[-1]:
        raise ValueError(f"Expected {base.shape[-1]} horizon coefficients.")
    difference = base + correction * alpha.reshape(1, 1, -1) - target
    return float(np.mean(difference**2)), float(np.mean(np.abs(difference)))
