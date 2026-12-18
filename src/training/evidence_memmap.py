from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Dict

import numpy as np
import torch
from .numeric_roundtrip import POLICY, safe_roundtrip


CACHE_VERSION = 1


def _metadata_matches(meta, n, channels, horizon):
    return (
        int(meta.get("cache_version", -1)) == CACHE_VERSION
        and int(meta.get("n", -1)) == int(n)
        and int(meta.get("channels", -1)) == int(channels)
        and int(meta.get("horizon", -1)) == int(horizon)
    )


def load_memmap_cache(cache_dir: Path) -> Dict[str, np.ndarray]:
    meta = json.loads((cache_dir / "metadata.json").read_text(encoding="utf-8"))
    output = {}
    for key in meta["arrays"]:
        output[key] = np.load(cache_dir / f"{key}.npy", mmap_mode="r")
    return output


@torch.no_grad()
def build_or_load_memmap_cache(
    cache_dir: Path,
    base_model,
    x: np.ndarray,
    y: np.ndarray,
    builder,
    device: torch.device,
    batch_size: int,
    *,
    is_train: bool,
    rebuild: bool = False,
    numeric_policy: str = 'legacy_fp16_strict',
) -> Dict[str, np.ndarray]:
    """Build or load disk-backed evidence arrays."""
    cache_dir = Path(cache_dir)
    n = len(x)
    channels = int(x.shape[1])
    horizon = int(builder.config.pred_len)
    meta_path = cache_dir / "metadata.json"
    if numeric_policy not in ('legacy_fp16_strict',POLICY):
        raise ValueError('Unknown evidence numeric policy.')
    safe=numeric_policy==POLICY
    fallback=dict(features=0,candidates=0)

    if meta_path.exists() and not rebuild:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if _metadata_matches(meta, n, channels, horizon) and meta.get('numeric_policy','legacy_fp16_strict')==numeric_policy:
            print(f"[Evidence memmap cache loaded] {cache_dir}")
            return load_memmap_cache(cache_dir)

    if cache_dir.exists():
        if not meta_path.is_file():
            if any(cache_dir.iterdir()):
                raise RuntimeError(
                    f"Refusing to replace non-cache directory: {cache_dir}"
                )
        else:
            shutil.rmtree(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    base_model.eval()

    arrays = None
    meta_arrays = []

    for start in range(0, n, int(batch_size)):
        end = min(start + int(batch_size), n)
        xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
        base_flat, _ = base_model(xb)
        evidence = builder.build(xb, base_flat)

        if safe:
            feat_np,count=safe_roundtrip(evidence['features'].cpu().numpy())
            fallback['features']+=count
        else:
            feat_np = evidence["features"].cpu().numpy().astype(np.float16)
        scale_np = evidence["scale"].cpu().numpy().astype(np.float32)
        support_np = evidence["support"].cpu().numpy().astype(np.float32)
        base_np = evidence["base"].cpu().numpy().astype(np.float32)
        target_np = np.asarray(y[start:end],dtype=np.float32).reshape(end-start,channels,horizon)
        for field,value in (("features_after_fp16",feat_np),("scale",scale_np),
                            ("support",support_np),("base",base_np),("target",target_np)):
            if not np.isfinite(value).all():
                bad=int((~np.isfinite(value)).sum())
                raise FloatingPointError(
                    f"Nonfinite evidence cache {field}: split={cache_dir.name}, "
                    f"windows={start}:{end}, count={bad}. No invalid values were repaired or omitted.")

        if arrays is None:
            specs = {
                "features": ((n,) + feat_np.shape[1:], feat_np.dtype),
                "scale": ((n,) + scale_np.shape[1:], np.float32),
                "support": ((n,) + support_np.shape[1:], np.float32),
                "base": ((n,) + base_np.shape[1:], np.float32),
                "target": ((n,) + target_np.shape[1:], np.float32),
            }
            if is_train:
                specs["benefit"] = ((n, channels, horizon), np.uint8)

            arrays = {}
            for key, (shape, dtype) in specs.items():
                arrays[key] = np.lib.format.open_memmap(
                    cache_dir / f"{key}.npy",
                    mode="w+",
                    dtype=dtype,
                    shape=shape,
                )
                meta_arrays.append(key)

        arrays["features"][start:end] = feat_np
        arrays["scale"][start:end] = scale_np
        arrays["support"][start:end] = support_np
        arrays["base"][start:end] = base_np
        arrays["target"][start:end] = target_np

        if is_train:
            if safe:
                cq,count=safe_roundtrip(evidence['candidates'].cpu().numpy())
                fallback['candidates']+=count
                candidate_q=torch.as_tensor(cq,device=device)
            else:
                candidate_q = evidence['candidates'].to(torch.float16).to(torch.float32)
            if not bool(torch.isfinite(candidate_q).all()):
                raise FloatingPointError(
                    f"FP16 candidate overflow/nonfinite values in {cache_dir.name} windows {start}:{end}; "
                    "legacy precision is preserved, and training is stopped without clipping or dropped samples.")
            target_t = torch.as_tensor(
                target_np, dtype=torch.float32, device=device
            )
            base_t = evidence["base"].float()
            best_candidate_se = (
                candidate_q - target_t.unsqueeze(2)
            ).pow(2).min(dim=2).values
            base_se = (base_t - target_t).pow(2)
            benefit = (best_candidate_se < base_se).to(torch.uint8)
            arrays["benefit"][start:end] = benefit.cpu().numpy()

        if start == 0 or end == n or (start // int(batch_size)) % 20 == 0:
            print(
                f"[Evidence cache] {cache_dir.name}: "
                f"{end}/{n} origins ({100.0 * end / n:.1f}%)"
            )

    for arr in arrays.values():
        arr.flush()

    metadata = {
        "cache_version": CACHE_VERSION,
        "n": n,
        "channels": channels,
        "horizon": horizon,
        "is_train": bool(is_train),
        "numeric_policy":numeric_policy,
        "fp32_overflow_fallback_elements":fallback,
        "arrays": meta_arrays,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    if safe:
        print('[NUMERIC AUDIT]',cache_dir.name,numeric_policy,fallback,flush=True)
    print(f"[Evidence memmap cache saved] {cache_dir}")
    return load_memmap_cache(cache_dir)
