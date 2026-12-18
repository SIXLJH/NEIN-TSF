from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


from .randomness import choose_device
from .chrono_horizon_trainer import ChronoHorizonBasinEntryTrainer
from .pipeline_utils import BASE_ARTIFACT_TYPE, file_sha256, load_config
from .pretraining_pipeline import (
    PretrainingConfig,
    build_rank_pretraining_from_scratch,
    restore_rng_state,
)
from ..runtime.storage import absolute_path
from ..runtime.metadata import runtime_info
from ..data.windows import load_training_arrays


def require_fresh_directory(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise RuntimeError(f"Output directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 1: from-scratch pretraining and validation-selected base training."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--pred-len", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    dataset_cfg = config["dataset"]
    pretrain_cfg = config["pretraining"]
    base_cfg = config["base_training"]
    model_cfg = config["model"]

    if args.pred_len not in dataset_cfg["allowed_pred_len"]:
        raise ValueError(f"Unsupported prediction length: {args.pred_len}")
    if pretrain_cfg.get("variant") != "rank":
        raise ValueError("This frozen protocol requires pretraining variant='rank'.")
    if base_cfg.get("selection_metric") != "validation_mse":
        raise ValueError("The base checkpoint must be selected by validation MSE.")
    if int(model_cfg["hid_dim"]) < 1:
        raise ValueError("Positive channel-attention width required.")

    data_file = absolute_path(args.data_file)
    if not data_file.is_file():
        raise FileNotFoundError(data_file)
    output_dir = absolute_path(args.output_dir)
    require_fresh_directory(output_dir)
    checkpoints_dir = output_dir / "checkpoints"
    results_dir = output_dir / "results"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    data_digest = file_sha256(data_file)
    arrays = load_training_arrays(data_file, dataset_cfg, args.pred_len,
                                 results_dir/'data_manifest.json')
    x_train, y_train, x_val, y_val, _, _ = arrays

    pretraining_path = checkpoints_dir / "pretraining_from_random_init.pt"
    experiment = PretrainingConfig(
        data_file=data_file,
        device=device,
        seed=args.seed,
        hid_dim=int(model_cfg["hid_dim"]),
        use_revin=bool(model_cfg["use_revin"]),
        seq_len=int(dataset_cfg["seq_len"]),
        label_len=int(dataset_cfg["label_len"]),
        pred_len=args.pred_len,
        batch_size=int(pretrain_cfg["batch_size"]),
        epochs=int(pretrain_cfg["epochs"]),
        anchor_epochs=int(pretrain_cfg["anchor_epochs"]),
        anchor_lr=float(pretrain_cfg["anchor_lr"]),
        main_lr=float(pretrain_cfg["main_lr"]),
        tagger_lr=float(pretrain_cfg["tagger_lr"]),
        weight_decay=float(pretrain_cfg["weight_decay"]),
        rho=float(pretrain_cfg["rho"]),
        patch_len=int(pretrain_cfg["patch_len"]),
        tagger_hidden_dim=int(pretrain_cfg["tagger_hidden_dim"]),
        horizon_bins=int(pretrain_cfg["horizon_bins"]),
        tagger_warmup_epochs=int(pretrain_cfg["tagger_warmup_epochs"]),
        clean_forecast_weight=float(pretrain_cfg["clean_forecast_weight"]),
        localization_weight=float(pretrain_cfg["localization_weight"]),
        clean_negative_weight=float(pretrain_cfg["clean_negative_weight"]),
        ranking_weight=float(pretrain_cfg["ranking_weight"]),
        oracle_context_repair_weight=float(
            pretrain_cfg["oracle_context_repair_weight"]
        ),
        damage_guided_weight=float(pretrain_cfg["damage_guided_weight"]),
        diagnostic_samples=int(pretrain_cfg["diagnostic_samples"]),
        corruption_clean_probability=float(
            pretrain_cfg["corruption_clean_probability"]
        ),
        corruption_channel_probability=float(
            pretrain_cfg["corruption_channel_probability"]
        ),
        corruption_mild_range=tuple(pretrain_cfg["corruption_mild_range"]),
        corruption_severe_range=tuple(pretrain_cfg["corruption_severe_range"]),
        bridge_config=config.get('bridge'),
    )

    print("[Stage 1/2] Building pretraining state from random initialization.")
    model, pretraining_payload, _ = build_rank_pretraining_from_scratch(
        experiment,
        arrays,
        pretraining_path,
    )
    restore_rng_state(pretraining_payload["post_pretrain_rng_state"], args.seed)

    trainer = ChronoHorizonBasinEntryTrainer(
        pretrained_model=model,
        device=device,
        num_epochs=int(base_cfg["epochs"]),
        batch_size=int(base_cfg["batch_size"]),
        learning_rate=float(base_cfg["lr"]),
        weight_decay=float(base_cfg["weight_decay"]),
        rho=0.0,
        use_revin=bool(model_cfg["use_revin"]),
        use_positive_aux=True,
        positive_loss_weight=float(base_cfg["positive_loss_weight"]),
        positive_window_size=int(base_cfg["positive_window_size"]),
        positive_mix_alpha=float(base_cfg["positive_mix_alpha"]),
        use_input_adv=True,
        adv_epsilon=float(base_cfg["adversarial_epsilon"]),
        adv_clip=float(base_cfg["adversarial_clip"]),
        use_clean_adv_mix=True,
        clean_second_weight=float(base_cfg["clean_second_weight"]),
        adv_second_weight=float(base_cfg["adversarial_second_weight"]),
        use_mse_calibration=True,
        mse_calibration_start_epoch=int(base_cfg["mse_start_epoch"]),
        mse_calibration_l1_weight=0.0,
        mse_calibration_mse_weight=1.0,
        use_rho_decay=False,
        grad_clip_norm=float(base_cfg["grad_clip_norm"]),
        num_workers=0,
        experiment_variant="submission_chbe",
        first_gradient_scope="full",
        match_adversarial_parameter_gradient=False,
        input_gradient_source="joint",
        use_positive_second=True,
        joint_reliable_weight=0.0,
        force_clean_only=False,
        force_reliable_l1=False,
        probe_blocks=int(base_cfg["probe_blocks"]),
        probe_size=int(base_cfg["probe_size"]),
        probe_every=int(base_cfg["probe_every"]),
        rho_candidates=tuple(float(v) for v in base_cfg["rho_candidates"]),
        taylor_tolerance=float(base_cfg["taylor_tolerance"]),
        rho_ema=float(base_cfg["rho_ema"]),
        exploration_hold_epoch=int(base_cfg["exploration_hold_epoch"]),
        exploration_end_epoch=int(base_cfg["exploration_end_epoch"]),
    )

    history_path = results_dir / "base_validation_history.csv"
    trainer.fine_tune(
        x_train,
        y_train,
        x_val=x_val,
        y_val=y_val,
        restore_best=True,
        eval_every=1,
        early_stopping_patience=base_cfg["early_stopping_patience"],
        checkpoint_path=None,
        history_csv_path=history_path,
    )
    val_mse, val_mae = trainer.evaluate(x_val, y_val)

    network = trainer.network
    base_path = checkpoints_dir / "base_validation_selected.pt"
    payload = {
        "method": config["method_name"],
        "artifact_type": BASE_ARTIFACT_TYPE,
        "protocol_version": config["protocol_version"],
        "from_random_initialization": True,
        "selection_uses_test": False,
        "data_sha256": data_digest,
        "dataset": dataset_cfg['name'],
        "pred_len": int(args.pred_len),
        "seed": int(args.seed),
        "best_epoch_by_validation": int(trainer.best_epoch),
        "best_val_mse": float(val_mse),
        "best_val_mae": float(val_mae),
        "model_state_dict": {
            key: value.detach().cpu() for key, value in network.state_dict().items()
        },
        "model_config": network.model_config(),
        "architecture_extension": network.architecture_extension(),
        "pretraining_artifact": pretraining_path.name,
    }
    torch.save(payload, base_path)

    summary = {
        "method": config["method_name"],
        "stage": "base",
        "dataset": dataset_cfg['name'],
        "pred_len": int(args.pred_len),
        "seed": int(args.seed),
        "data_sha256": data_digest,
        "from_random_initialization": True,
        "best_epoch_by_validation": int(trainer.best_epoch),
        "validation_mse": float(val_mse),
        "validation_mae": float(val_mae),
        "selection_uses_test": False,
        "test_evaluated_in_this_stage": False,
        "base_artifact": str(base_path),
        "architecture_extension": network.architecture_extension(),
        "runtime": runtime_info(device),
    }
    (results_dir / "base_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    print("[Stage 1/2 complete] Test labels were not evaluated.")


if __name__ == "__main__":
    main()
