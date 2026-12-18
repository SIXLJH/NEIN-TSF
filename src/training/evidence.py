from __future__ import annotations

import argparse
import copy
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


from ..runtime.storage import ROOT, absolute_path
from ..runtime.metadata import runtime_info
from ..data.windows import load_training_arrays

from .randomness import choose_device, set_seed
from .evidence_memmap import build_or_load_memmap_cache
from .pipeline_utils import (
    analytic_alpha,
    collect_base_correction_target,
    file_sha256,
    horizon_alpha,
    horizon_metrics,
    load_config,
    load_generated_base_model,
    scalar_metrics,
)
from .supported_evidence import (
    EvidenceConfig,
    EvidenceResidualHead,
    SupportedEvidenceBuilder,
)


FINAL_ARTIFACT_TYPE = "nein_tsf-submission-final-v1"
CACHE_SENTINEL = ".nein_tsf_submission_cache"


class BenefitCacheDataset(Dataset):
    def __init__(self, cache: Dict[str, np.ndarray]) -> None:
        self.cache = cache

    def __len__(self) -> int:
        return int(len(self.cache["base"]))

    def __getitem__(self, index: int):
        return (
            torch.from_numpy(
                np.asarray(self.cache["features"][index], dtype=np.float32)
            ),
            torch.from_numpy(np.asarray(self.cache["scale"][index], dtype=np.float32)),
            torch.from_numpy(
                np.asarray(self.cache["support"][index], dtype=np.float32)
            ),
            torch.from_numpy(np.asarray(self.cache["base"][index], dtype=np.float32)),
            torch.from_numpy(
                np.asarray(self.cache["benefit"][index], dtype=np.float32)
            ),
            torch.from_numpy(
                np.asarray(self.cache["target"][index], dtype=np.float32)
            ),
        )


def require_fresh_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def prepare_cache_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"Cache directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    (path / CACHE_SENTINEL).write_text(
        "Created by the NEIN-TSF reproduction pipeline.\n",
        encoding="utf-8",
    )


def cleanup_cache_directory(path: Path) -> None:
    sentinel = path / CACHE_SENTINEL
    if not sentinel.is_file():
        raise RuntimeError(f"Refusing to remove unmarked cache directory: {path}")
    if path.resolve() in {ROOT.resolve(), ROOT.parent.resolve(), Path.cwd().resolve()}:
        raise RuntimeError(f"Refusing to remove broad cache path: {path}")
    shutil.rmtree(path)


def score_forward_utility(
    base: np.ndarray,
    correction: np.ndarray,
    target: np.ndarray,
    *,
    calibration_size: int,
    selection_size: int,
    alpha_min: float,
    alpha_max: float,
) -> Dict[str, Any]:
    required = int(calibration_size) + int(selection_size)
    if len(base) < required:
        raise ValueError(f"Need at least {required} validation origins, got {len(base)}.")

    calibration_start = len(base) - required
    selection_start = len(base) - int(selection_size)
    cb = base[calibration_start:selection_start]
    cc = correction[calibration_start:selection_start]
    ct = target[calibration_start:selection_start]
    sb = base[selection_start:]
    sc = correction[selection_start:]
    st = target[selection_start:]

    scalar = analytic_alpha(cb, cc, ct, alpha_min, alpha_max)
    horizon = horizon_alpha(cb, cc, ct, alpha_min, alpha_max)
    calibration_scores = {
        "spe": scalar_metrics(cb, cc, ct, 1.0),
        "scalar": scalar_metrics(cb, cc, ct, scalar),
        "horizon": horizon_metrics(cb, cc, ct, horizon),
    }
    family = min(calibration_scores, key=lambda name: calibration_scores[name][0])
    if family == "spe":
        forward = scalar_metrics(sb, sc, st, 1.0)
    elif family == "scalar":
        forward = scalar_metrics(sb, sc, st, scalar)
    else:
        forward = horizon_metrics(sb, sc, st, horizon)

    return {
        "family": family,
        "forward_mse": float(forward[0]),
        "forward_mae": float(forward[1]),
        "calibration_spe_mse": float(calibration_scores["spe"][0]),
        "calibration_scalar_mse": float(calibration_scores["scalar"][0]),
        "calibration_horizon_mse": float(calibration_scores["horizon"][0]),
    }


def train_validation_selected_head(
    head: EvidenceResidualHead,
    train_cache: Dict[str, np.ndarray],
    validation_cache: Dict[str, np.ndarray],
    device: torch.device,
    *,
    config: Dict[str, Any],
    seed: int,
    history_path: Path,
    checkpoint_path: Path,
    provenance: Dict[str, Any],
) -> Dict[str, Any]:
    evidence_cfg = config["evidence"]
    selection_cfg = config["validation_selection"]
    epochs = int(evidence_cfg["epochs"])
    batch_size = int(evidence_cfg["batch_size"])
    eval_batch = int(evidence_cfg.get('evaluation_batch_size',batch_size*2))
    learning_rate = float(evidence_cfg["lr"])
    patience = int(evidence_cfg["patience"])

    set_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        BenefitCacheDataset(train_cache),
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        generator=generator,
    )
    head.to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(),
        lr=learning_rate,
        weight_decay=float(evidence_cfg["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, epochs),
        eta_min=learning_rate * 0.05,
    )

    validation_arrays = collect_base_correction_target(
        head, validation_cache, device, eval_batch
    )
    score = score_forward_utility(
        *validation_arrays,
        calibration_size=int(selection_cfg["calibration_origins"]),
        selection_size=int(selection_cfg["forward_selection_origins"]),
        alpha_min=float(selection_cfg["alpha_min"]),
        alpha_max=float(selection_cfg["alpha_max"]),
    )
    best_score = float(score["forward_mse"])
    best_epoch = -1
    best_family = str(score["family"])
    best_state = copy.deepcopy(
        {key: value.detach().cpu() for key, value in head.state_dict().items()}
    )
    history: List[Dict[str, Any]] = [
        {
            "epoch": -1,
            "train_loss": np.nan,
            "forward_family": score["family"],
            "forward_validation_mse": score["forward_mse"],
            "validation_best_updated": False,
            "lr": learning_rate,
        }
    ]
    stale = 0

    for epoch in range(epochs):
        head.train()
        losses = []
        for features, scale, support, base, benefit, target in loader:
            features = features.to(device, non_blocking=True)
            scale = scale.to(device, non_blocking=True)
            support = support.to(device, non_blocking=True)
            base = base.to(device, non_blocking=True)
            benefit = benefit.to(device, non_blocking=True)
            target = target.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            correction = head(features, scale, support)
            prediction = base + correction
            squared_error = (prediction - target).pow(2)
            absolute_error = (prediction - target).abs()
            benefit_weight = 1.0 + float(
                evidence_cfg["benefit_extra_weight"]
            ) * benefit
            supervised = (
                float(evidence_cfg["supervised_mse_weight"]) * squared_error
                + float(evidence_cfg["supervised_mae_weight"]) * absolute_error
            ) * benefit_weight

            normalized = correction / scale.clamp_min(1e-4)
            no_harm = ((1.0 - benefit) * normalized.pow(2)).mean()
            low_support = (1.0 - support).expand_as(normalized)
            conservative = (low_support * normalized.pow(2)).mean()
            loss = (
                supervised.mean()
                + float(evidence_cfg["no_harm_weight"]) * no_harm
                + float(evidence_cfg["conservative_weight"]) * conservative
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite evidence loss at epoch {epoch}.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                head.parameters(), float(evidence_cfg["gradient_clip_norm"])
            )
            optimizer.step()
            losses.append(float(loss.item()))

        scheduler.step()
        validation_arrays = collect_base_correction_target(
            head, validation_cache, device, eval_batch
        )
        score = score_forward_utility(
            *validation_arrays,
            calibration_size=int(selection_cfg["calibration_origins"]),
            selection_size=int(selection_cfg["forward_selection_origins"]),
            alpha_min=float(selection_cfg["alpha_min"]),
            alpha_max=float(selection_cfg["alpha_max"]),
        )
        updated = float(score["forward_mse"]) < best_score - 1e-8
        if updated:
            best_score = float(score["forward_mse"])
            best_epoch = epoch
            best_family = str(score["family"])
            best_state = copy.deepcopy(
                {key: value.detach().cpu() for key, value in head.state_dict().items()}
            )
            stale = 0
        else:
            stale += 1

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "forward_family": score["family"],
            "forward_validation_mse": score["forward_mse"],
            "calibration_spe_mse": score["calibration_spe_mse"],
            "calibration_scalar_mse": score["calibration_scalar_mse"],
            "calibration_horizon_mse": score["calibration_horizon_mse"],
            "validation_best_updated": updated,
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        pd.DataFrame(history).to_csv(history_path, index=False)
        print(
            "[Evidence %03d] train=%.6f | family=%s | forward-val=%.6f | best=%s"
            % (
                epoch,
                row["train_loss"],
                row["forward_family"],
                row["forward_validation_mse"],
                updated,
            )
        )
        if epoch >= 25 and stale >= patience:
            print(f"[Early stop] No forward-validation improvement for {patience} epochs.")
            break

    head.load_state_dict(best_state)
    head.to(device)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "artifact_type": "nein_tsf-submission-evidence-head-v1",
            **provenance,
            "head_state_dict": best_state,
            "best_epoch_by_forward_validation": best_epoch,
            "best_forward_validation_mse": best_score,
            "selected_family_by_forward_validation": best_family,
            "selection_uses_test": False,
        },
        checkpoint_path,
    )
    return {
        "best_epoch": best_epoch,
        "best_forward_validation_mse": best_score,
        "selected_family": best_family,
        "epochs_ran": len(history) - 1,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 2: validation-selected evidence learning and final test evaluation."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--keep-cache", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_cfg = config["dataset"]
    evidence_cfg = config["evidence"]
    selection_cfg = config["validation_selection"]
    if args.pred_len not in dataset_cfg["allowed_pred_len"]:
        raise ValueError(f"Unsupported prediction length: {args.pred_len}")
    if selection_cfg.get("selection_uses_test") is not False:
        raise ValueError("The frozen protocol must set selection_uses_test=false.")
    if selection_cfg.get("families") != ["spe", "scalar", "horizon"]:
        raise ValueError("The frozen evidence-family list has been modified.")

    data_file = absolute_path(args.data_file)
    output_dir = absolute_path(args.output_dir)
    cache_dir = output_dir.parent / ("cache_" + output_dir.name)
    base_checkpoint = output_dir.parent / "01_base/checkpoints/base_validation_selected.pt"
    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    if not base_checkpoint.is_file():
        raise FileNotFoundError(base_checkpoint)
    require_fresh_directory(output_dir)
    prepare_cache_directory(cache_dir)
    results_dir = output_dir / "results"
    checkpoints_dir = output_dir / "checkpoints"
    results_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    set_seed(args.seed)
    device = torch.device(choose_device(args.device))
    data_digest = file_sha256(data_file)
    arrays = load_training_arrays(data_file, dataset_cfg, args.pred_len,
                                 results_dir/'data_manifest.json')
    x_train, y_train, x_val, y_val, x_test, y_test = arrays
    base_model, _ = load_generated_base_model(
        base_checkpoint,
        device,
        data_sha256=data_digest,
        pred_len=args.pred_len,
        seed=args.seed,
        expected_config=config,
    )

    evidence_config = EvidenceConfig(
        pred_len=args.pred_len,
        retrieval_context=int(evidence_cfg["retrieval_context"]),
        retrieval_stride=int(evidence_cfg["retrieval_stride"]),
        retrieval_topk=int(evidence_cfg["retrieval_topk"]),
        retrieval_temperature=float(evidence_cfg["retrieval_temperature"]),
        retrieval_distance_scale=float(evidence_cfg["retrieval_distance_scale"]),
        retrieval_dispersion_scale=float(
            evidence_cfg["retrieval_dispersion_scale"]
        ),
        periodic_lags=tuple(int(v) for v in evidence_cfg["periodic_lags"]),
        trend_window=int(evidence_cfg["trend_window"]),
        max_residual_scale=float(evidence_cfg["max_residual_scale"]),
        channel_embedding_dim=int(evidence_cfg["channel_embedding_dim"]),
        hidden_dim=int(evidence_cfg["hidden_dim"]),
    )
    builder = SupportedEvidenceBuilder(evidence_config)
    feature_batch_size = int(evidence_cfg["feature_batch_size"])
    numeric_policy=evidence_cfg.get('numeric_policy','legacy_fp16_strict')
    train_cache = build_or_load_memmap_cache(
        cache_dir / "train",
        base_model,
        x_train,
        y_train,
        builder,
        device,
        feature_batch_size,
        is_train=True,
        numeric_policy=numeric_policy,
    )
    validation_cache = build_or_load_memmap_cache(
        cache_dir / "validation",
        base_model,
        x_val,
        y_val,
        builder,
        device,
        feature_batch_size,
        is_train=False,
        numeric_policy=numeric_policy,
    )
    required_validation = int(selection_cfg["calibration_origins"]) + int(
        selection_cfg["forward_selection_origins"]
    )
    if len(validation_cache["base"]) < required_validation:
        raise RuntimeError(
            f"Need {required_validation} validation origins; "
            f"found {len(validation_cache['base'])}."
        )

    head = EvidenceResidualHead(
        num_channels=int(train_cache["features"].shape[1]),
        feature_dim=int(train_cache["features"].shape[2]),
        hidden_dim=int(evidence_cfg["hidden_dim"]),
        channel_embedding_dim=int(evidence_cfg["channel_embedding_dim"]),
        max_residual_scale=float(evidence_cfg["max_residual_scale"]),
    )
    provenance = {
        "method": config["method_name"],
        "protocol_version": config["protocol_version"],
        "from_random_initialization": True,
        "data_sha256": data_digest,
        "dataset": dataset_cfg['name'],
        "pred_len": int(args.pred_len),
        "seed": int(args.seed),
        "architecture_extension": base_model.architecture_extension(),
    }
    train_result = train_validation_selected_head(
        head,
        train_cache,
        validation_cache,
        device,
        config=config,
        seed=args.seed,
        history_path=results_dir / "evidence_validation_history.csv",
        checkpoint_path=checkpoints_dir / "evidence_head_validation_selected.pt",
        provenance=provenance,
    )

    validation_base, validation_correction, validation_target = (
        collect_base_correction_target(
            head, validation_cache, device, feature_batch_size
        )
    )
    recent_size = required_validation
    recent_base = validation_base[-recent_size:]
    recent_correction = validation_correction[-recent_size:]
    recent_target = validation_target[-recent_size:]
    family = train_result["selected_family"]
    alpha_scalar = analytic_alpha(
        recent_base,
        recent_correction,
        recent_target,
        float(selection_cfg["alpha_min"]),
        float(selection_cfg["alpha_max"]),
    )
    alpha_horizon = horizon_alpha(
        recent_base,
        recent_correction,
        recent_target,
        float(selection_cfg["alpha_min"]),
        float(selection_cfg["alpha_max"]),
    )
    if family == "spe":
        final_alpha_scalar = 1.0
        final_alpha_horizon = np.ones(args.pred_len, dtype=np.float64)
        validation_metrics = scalar_metrics(
            validation_base, validation_correction, validation_target, 1.0
        )
    elif family == "scalar":
        final_alpha_scalar = alpha_scalar
        final_alpha_horizon = np.full(
            args.pred_len, alpha_scalar, dtype=np.float64
        )
        validation_metrics = scalar_metrics(
            validation_base,
            validation_correction,
            validation_target,
            alpha_scalar,
        )
    else:
        final_alpha_scalar = alpha_scalar
        final_alpha_horizon = alpha_horizon
        validation_metrics = horizon_metrics(
            validation_base,
            validation_correction,
            validation_target,
            alpha_horizon,
        )

    selection_completed = datetime.now(timezone.utc).isoformat()
    final_path = checkpoints_dir / "final_validation_selected_model.pt"
    torch.save(
        {
            "artifact_type": FINAL_ARTIFACT_TYPE,
            **provenance,
            "selection_uses_test": False,
            "selection_completed_before_test_evaluation": True,
            "selected_family": family,
            "alpha_scalar": float(final_alpha_scalar),
            "horizon_alpha": torch.tensor(
                final_alpha_horizon, dtype=torch.float32
            ),
            "best_epoch_by_forward_validation": int(train_result["best_epoch"]),
            "base_model_state_dict": {
                key: value.detach().cpu()
                for key, value in base_model.state_dict().items()
            },
            "base_model_config": base_model.model_config(),
            "evidence_head_state_dict": {
                key: value.detach().cpu() for key, value in head.state_dict().items()
            },
        },
        final_path,
    )
    selection_summary = {
        **provenance,
        "selection_completed_utc": selection_completed,
        "selection_uses_test": False,
        "best_epoch_by_forward_validation": int(train_result["best_epoch"]),
        "selected_family": family,
        "full_validation_mse": float(validation_metrics[0]),
        "full_validation_mae": float(validation_metrics[1]),
        "alpha_scalar": float(final_alpha_scalar),
        "horizon_alpha": final_alpha_horizon.tolist(),
        "test_evaluated": False,
    }
    (results_dir / "selection_before_test.json").write_text(
        json.dumps(selection_summary, indent=2), encoding="utf-8"
    )

    test_cache = build_or_load_memmap_cache(
        cache_dir / "test",
        base_model,
        x_test,
        y_test,
        builder,
        device,
        feature_batch_size,
        is_train=False,
        numeric_policy=numeric_policy,
    )
    test_base, test_correction, test_target = collect_base_correction_target(
        head, test_cache, device, feature_batch_size
    )
    base_test = scalar_metrics(
        test_base, test_correction, test_target, 0.0
    )
    if family == "spe":
        final_test = scalar_metrics(test_base, test_correction, test_target, 1.0)
    elif family == "scalar":
        final_test = scalar_metrics(
            test_base, test_correction, test_target, final_alpha_scalar
        )
    else:
        final_test = horizon_metrics(
            test_base, test_correction, test_target, final_alpha_horizon
        )

    summary = {
        **provenance,
        "from_random_initialization": True,
        "selection_uses_test": False,
        "test_evaluated_only_after_selection_was_saved": True,
        "best_epoch_by_forward_validation": int(train_result["best_epoch"]),
        "selected_family": family,
        "validation_mse": float(validation_metrics[0]),
        "validation_mae": float(validation_metrics[1]),
        "base_test_mse": float(base_test[0]),
        "base_test_mae": float(base_test[1]),
        "best_forward_validation_mse": float(train_result['best_forward_validation_mse']),
        "evidence_epochs_ran": int(train_result['epochs_ran']),
        "runtime": runtime_info(device),
        "test_mse": float(final_test[0]),
        "test_mae": float(final_test[1]),
        "final_artifact": str(final_path),
        "evidence_numeric_policy":numeric_policy,
        "numeric_audit":{split:json.loads((cache_dir/split/'metadata.json').read_text(encoding='utf-8')).get('fp32_overflow_fallback_elements',{})
                         for split in ('train','validation','test')},
    }
    (results_dir / "final_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    pd.DataFrame([summary]).to_csv(results_dir / "final_summary.csv", index=False)
    print(json.dumps(summary, indent=2))

    if not args.keep_cache:
        from .bounded_metrics import close_memmaps
        close_memmaps(train_cache,validation_cache,test_cache,
                      validation_base,validation_correction,validation_target,
                      recent_base,recent_correction,recent_target,
                      test_base,test_correction,test_target)
        del train_cache, validation_cache, test_cache
        import gc

        gc.collect()
        cleanup_cache_directory(cache_dir)
        print(f"[Cache removed] {cache_dir}")


if __name__ == "__main__":
    main()
