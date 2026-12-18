from __future__ import annotations

import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Tuple, Optional

import numpy as np
import torch

from ..model import NEINTSF
from .supervised import _state_dict_to_cpu
from .randomness import set_seed
from .damage_rank_pretraining import ForecastDamagePretrainer, PairedLocalCorruptor


@dataclass
class PretrainingConfig:
    data_file: Path
    device: str
    seed: int
    hid_dim: int
    use_revin: bool
    seq_len: int
    label_len: int
    pred_len: int
    batch_size: int
    epochs: int
    anchor_epochs: int
    anchor_lr: float
    main_lr: float
    tagger_lr: float
    weight_decay: float
    rho: float
    patch_len: int
    tagger_hidden_dim: int
    horizon_bins: int
    tagger_warmup_epochs: int
    clean_forecast_weight: float
    localization_weight: float
    clean_negative_weight: float
    ranking_weight: float
    oracle_context_repair_weight: float
    damage_guided_weight: float
    diagnostic_samples: int
    corruption_clean_probability: float
    corruption_channel_probability: float
    corruption_mild_range: Tuple[float, float]
    corruption_severe_range: Tuple[float, float]
    bridge_config: Optional[Dict[str, Any]] = None


def _capture_rng_state() -> Dict[str, Any]:
    state: Dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Dict[str, Any], seed: int) -> None:
    if not state:
        raise ValueError("The newly generated pretraining state has no RNG snapshot.")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])
    elif torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _serializable(config: PretrainingConfig) -> Dict[str, Any]:
    value = asdict(config)
    value["data_file"] = str(config.data_file)
    return value


def build_rank_pretraining_from_scratch(
    config: PretrainingConfig,
    arrays,
    checkpoint_path: Path,
) -> Tuple[NEINTSF, Dict[str, Any], Path]:
    """Pretrain the damage-ranking model."""
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.exists():
        raise RuntimeError(
            f"Refusing to overwrite an existing pretraining artifact: {checkpoint_path}"
        )

    x_train, y_train, x_val, y_val, _, _ = arrays
    set_seed(config.seed)
    pretrainer = ForecastDamagePretrainer(
        variant="rank",
        device=config.device,
        num_epochs=config.epochs,
        anchor_epochs=config.anchor_epochs,
        batch_size=config.batch_size,
        learning_rate=config.anchor_lr,
        main_learning_rate=config.main_lr,
        tagger_learning_rate=config.tagger_lr,
        weight_decay=config.weight_decay,
        rho=config.rho,
        use_revin=config.use_revin,
        hid_dim=config.hid_dim,
        num_workers=0,
        bridge_config=config.bridge_config,
        patch_len=config.patch_len,
        tagger_hidden_dim=config.tagger_hidden_dim,
        horizon_bins=config.horizon_bins,
        tagger_warmup_epochs=config.tagger_warmup_epochs,
        clean_forecast_weight=config.clean_forecast_weight,
        localization_weight=config.localization_weight,
        clean_negative_weight=config.clean_negative_weight,
        ranking_weight=config.ranking_weight,
        oracle_context_repair_weight=config.oracle_context_repair_weight,
        damage_guided_weight=config.damage_guided_weight,
        repair_forecast_weight=0.50,
        repair_improvement_weight=0.10,
        repair_strength=0.80,
        corruptor=PairedLocalCorruptor(
            patch_len=config.patch_len,
            clean_probability=config.corruption_clean_probability,
            channel_probability=config.corruption_channel_probability,
            mild_range=config.corruption_mild_range,
            severe_range=config.corruption_severe_range,
        ),
    )
    model = pretrainer.pretrain(
        x_train,
        y_train,
        x_diagnostic=x_val,
        y_diagnostic=y_val,
        diagnostic_samples=config.diagnostic_samples,
    )
    if pretrainer.tagger is None:
        raise RuntimeError("Damage-aware rank pretraining did not produce a tagger.")

    payload: Dict[str, Any] = {
        "method": "NEIN-TSF",
        "artifact_type": "nein_tsf-submission-pretraining-v1",
        "from_random_initialization": True,
        "variant": "rank",
        "seed": config.seed,
        "architecture": model.model_config(),
        "architecture_extension": model.architecture_extension(),
        "forecasting_state": _state_dict_to_cpu(model),
        "tagger_state": _state_dict_to_cpu(pretrainer.tagger),
        "pretrain_last_epoch_metrics": pretrainer.last_epoch_metrics,
        "pretrain_diagnostic_metrics": pretrainer.diagnostic_metrics,
        "post_pretrain_rng_state": _capture_rng_state(),
        "config": _serializable(config),
    }
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)
    return model, payload, checkpoint_path
