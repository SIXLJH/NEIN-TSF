from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .supervised import (
    NEINTSF,
    Pretrainer,
    TimeSeriesAugmentations,
    _resolve_device,
    _state_dict_to_cpu,
)
from ..data.batches import LabeledDataset


PRETRAIN_VARIANTS: Dict[str, Dict[str, bool]] = {
    "legacy": {"paired": False, "local": False, "rank": False, "repair": False},
    "paired": {"paired": True, "local": False, "rank": False, "repair": False},
    "local": {"paired": True, "local": True, "rank": False, "repair": False},
    "rank": {"paired": True, "local": True, "rank": True, "repair": False},
    "full": {"paired": True, "local": True, "rank": True, "repair": True},
}


@dataclass
class PairedCorruptionBatch:
    clean: torch.Tensor
    mild: torch.Tensor
    severe: torch.Tensor
    oracle_repaired: torch.Tensor
    point_mask: torch.Tensor
    patch_mask: torch.Tensor
    corruption_type: torch.Tensor
    mild_strength: torch.Tensor
    severe_strength: torch.Tensor


class PairedLocalCorruptor:
    """Generate matched mild and severe corruptions with patch labels."""

    CORRUPTION_NAMES: Tuple[str, ...] = ("jump", "noise", "erase", "drift")

    def __init__(
        self,
        patch_len: int = 16,
        clean_probability: float = 0.15,
        channel_probability: float = 0.45,
        mild_range: Tuple[float, float] = (0.10, 0.30),
        severe_range: Tuple[float, float] = (0.45, 0.90),
    ) -> None:
        if patch_len <= 0:
            raise ValueError("patch_len must be positive")
        if not 0 <= clean_probability < 1:
            raise ValueError("clean_probability must be in [0, 1)")
        if not 0 < channel_probability <= 1:
            raise ValueError("channel_probability must be in (0, 1]")
        self.patch_len = int(patch_len)
        self.clean_probability = float(clean_probability)
        self.channel_probability = float(channel_probability)
        self.mild_range = tuple(float(v) for v in mild_range)
        self.severe_range = tuple(float(v) for v in severe_range)

    @staticmethod
    def _uniform(
        low: float,
        high: float,
        shape: Sequence[int],
        *,
        device: torch.device,
        dtype: torch.dtype,
        generator: Optional[torch.Generator],
    ) -> torch.Tensor:
        value = torch.rand(tuple(shape), device=device, dtype=dtype, generator=generator)
        return low + (high - low) * value

    def __call__(
        self,
        x: torch.Tensor,
        *,
        generator: Optional[torch.Generator] = None,
    ) -> PairedCorruptionBatch:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, C, L], got {tuple(x.shape)}")
        batch_size, num_channels, seq_len = x.shape
        num_patches = math.ceil(seq_len / self.patch_len)

        mild = x.clone()
        severe = x.clone()
        oracle_repaired = x.clone()
        point_mask = torch.zeros_like(x)
        patch_mask = torch.zeros(
            batch_size,
            num_channels,
            num_patches,
            device=x.device,
            dtype=x.dtype,
        )
        corruption_type = torch.zeros(batch_size, device=x.device, dtype=torch.long)
        mild_strength = torch.zeros(batch_size, device=x.device, dtype=x.dtype)
        severe_strength = torch.zeros(batch_size, device=x.device, dtype=x.dtype)

        channel_scale = x.std(dim=-1, keepdim=True, unbiased=False).clamp_min(0.10)
        clean_draw = torch.rand(batch_size, device=x.device, generator=generator)

        for b in range(batch_size):
            if float(clean_draw[b].item()) < self.clean_probability:
                continue

            patch_index = int(
                torch.randint(
                    0,
                    num_patches,
                    (1,),
                    device=x.device,
                    generator=generator,
                ).item()
            )
            patch_start = patch_index * self.patch_len
            patch_end = min(seq_len, patch_start + self.patch_len)
            patch_width = patch_end - patch_start

            min_span = max(4, patch_width // 2)
            span = int(
                torch.randint(
                    min_span,
                    patch_width + 1,
                    (1,),
                    device=x.device,
                    generator=generator,
                ).item()
            )
            offset = int(
                torch.randint(
                    0,
                    patch_width - span + 1,
                    (1,),
                    device=x.device,
                    generator=generator,
                ).item()
            )
            start = patch_start + offset
            end = start + span

            selected_channels = (
                torch.rand(num_channels, device=x.device, generator=generator)
                < self.channel_probability
            )
            if not bool(selected_channels.any()):
                selected_channels[
                    int(
                        torch.randint(
                            0,
                            num_channels,
                            (1,),
                            device=x.device,
                            generator=generator,
                        ).item()
                    )
                ] = True
            channel_index = torch.nonzero(selected_channels, as_tuple=False).flatten()

            type_id = int(
                torch.randint(
                    1,
                    len(self.CORRUPTION_NAMES) + 1,
                    (1,),
                    device=x.device,
                    generator=generator,
                ).item()
            )
            corruption_type[b] = type_id
            mild_level = self._uniform(
                *self.mild_range,
                (1,),
                device=x.device,
                dtype=x.dtype,
                generator=generator,
            ).squeeze(0)
            severe_level = self._uniform(
                *self.severe_range,
                (1,),
                device=x.device,
                dtype=x.dtype,
                generator=generator,
            ).squeeze(0)
            mild_strength[b] = mild_level
            severe_strength[b] = severe_level

            original = x[b, channel_index, start:end]
            scale = channel_scale[b, channel_index]

            def apply_corruption(level: torch.Tensor) -> torch.Tensor:
                if type_id == 1:
                    sign = torch.where(
                        torch.rand(
                            channel_index.numel(),
                            1,
                            device=x.device,
                            generator=generator,
                        ) < 0.5,
                        -torch.ones((), device=x.device, dtype=x.dtype),
                        torch.ones((), device=x.device, dtype=x.dtype),
                    )
                    return original + sign * level * scale

                if type_id == 2:
                    noise = torch.randn(
                        original.shape,
                        device=x.device,
                        dtype=x.dtype,
                        generator=generator,
                    )
                    return original + noise * level * scale

                if type_id == 3:
                    return (1.0 - level.clamp(0.0, 1.0)) * original

                ramp = torch.linspace(
                    0.0,
                    1.0,
                    end - start,
                    device=x.device,
                    dtype=x.dtype,
                ).view(1, -1)
                sign = torch.where(
                    torch.rand(
                        channel_index.numel(),
                        1,
                        device=x.device,
                        generator=generator,
                    ) < 0.5,
                    -torch.ones((), device=x.device, dtype=x.dtype),
                    torch.ones((), device=x.device, dtype=x.dtype),
                )
                return original + sign * level * scale * ramp

            mild[b, channel_index, start:end] = apply_corruption(mild_level)
            severe[b, channel_index, start:end] = apply_corruption(severe_level)
            oracle_repaired[b, channel_index, start:end] = original
            point_mask[b, channel_index, start:end] = 1.0
            patch_mask[b, channel_index, patch_index] = 1.0

        return PairedCorruptionBatch(
            clean=x,
            mild=mild,
            severe=severe,
            oracle_repaired=oracle_repaired,
            point_mask=point_mask,
            patch_mask=patch_mask,
            corruption_type=corruption_type,
            mild_strength=mild_strength,
            severe_strength=severe_strength,
        )


def context_reconstruct(x: torch.Tensor, patch_len: int) -> torch.Tensor:
    """Reconstruct patches from neighboring patch means."""

    if x.ndim != 3:
        raise ValueError(f"Expected [B, C, L], got {tuple(x.shape)}")
    batch_size, num_channels, seq_len = x.shape
    num_patches = math.ceil(seq_len / patch_len)
    padded_len = num_patches * patch_len
    pad_right = padded_len - seq_len
    if pad_right > 0:
        x_padded = F.pad(x, (0, pad_right), mode="replicate")
    else:
        x_padded = x

    patches = x_padded.reshape(batch_size, num_channels, num_patches, patch_len)
    patch_mean = patches.mean(dim=-1)
    left = torch.cat([patch_mean[:, :, :1], patch_mean[:, :, :-1]], dim=-1)
    right = torch.cat([patch_mean[:, :, 1:], patch_mean[:, :, -1:]], dim=-1)
    alpha = torch.linspace(
        0.0,
        1.0,
        patch_len,
        device=x.device,
        dtype=x.dtype,
    ).view(1, 1, 1, patch_len)
    reconstructed = (1.0 - alpha) * left.unsqueeze(-1) + alpha * right.unsqueeze(-1)
    return reconstructed.reshape(batch_size, num_channels, padded_len)[..., :seq_len]


class ContextResidualTagger(nn.Module):
    """Tag patches using local context residuals."""

    def __init__(
        self,
        patch_len: int = 16,
        hidden_dim: int = 48,
        horizon_bins: int = 4,
    ) -> None:
        super().__init__()
        self.patch_len = int(patch_len)
        self.horizon_bins = int(horizon_bins)
        self.encoder = nn.Sequential(
            nn.Conv1d(5, hidden_dim, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(
                hidden_dim,
                hidden_dim,
                kernel_size=self.patch_len,
                stride=self.patch_len,
            ),
            nn.GELU(),
        )
        self.mask_head = nn.Conv1d(hidden_dim, 1, kernel_size=1)
        self.damage_head = nn.Conv1d(hidden_dim, self.horizon_bins, kernel_size=1)

    def build_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        context = context_reconstruct(x, self.patch_len)
        scale = x.std(dim=-1, keepdim=True, unbiased=False).detach().clamp_min(0.10)
        residual = (x - context) / scale
        x_norm = x / scale
        context_norm = context / scale

        delta_x = F.pad(x[..., 1:] - x[..., :-1], (1, 0)) / scale
        delta_context = F.pad(context[..., 1:] - context[..., :-1], (1, 0)) / scale
        delta_residual = (delta_x - delta_context).abs()

        features = torch.stack(
            [x_norm, context_norm, residual, residual.abs(), delta_residual],
            dim=2,
        )
        return features, context

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError(f"Expected [B, C, L], got {tuple(x.shape)}")
        batch_size, num_channels, seq_len = x.shape
        pad_right = (-seq_len) % self.patch_len
        if pad_right > 0:
            x_input = F.pad(x, (0, pad_right), mode="replicate")
        else:
            x_input = x
        features, context = self.build_features(x_input)
        encoded = self.encoder(features.reshape(batch_size * num_channels, 5, -1))
        num_patches = encoded.size(-1)
        mask_logits = self.mask_head(encoded).squeeze(1)
        damage = F.softplus(self.damage_head(encoded)).transpose(1, 2)
        return {
            "mask_logits": mask_logits.reshape(batch_size, num_channels, num_patches),
            "damage": damage.reshape(
                batch_size, num_channels, num_patches, self.horizon_bins
            ),
            "context": context[..., :seq_len],
        }


def reshape_forecast(
    prediction: torch.Tensor,
    *,
    num_channels: int,
    pred_horizon: int,
) -> torch.Tensor:
    return prediction.reshape(prediction.size(0), num_channels, pred_horizon)


def horizon_bin_mse(
    prediction: torch.Tensor,
    target: torch.Tensor,
    *,
    num_channels: int,
    pred_horizon: int,
    horizon_bins: int,
) -> torch.Tensor:
    prediction = reshape_forecast(
        prediction, num_channels=num_channels, pred_horizon=pred_horizon
    )
    target = reshape_forecast(target, num_channels=num_channels, pred_horizon=pred_horizon)
    errors = (prediction - target).pow(2)
    boundaries = torch.linspace(
        0,
        pred_horizon,
        horizon_bins + 1,
        device=prediction.device,
    ).round().long()
    bins = []
    for index in range(horizon_bins):
        start = int(boundaries[index].item())
        end = int(boundaries[index + 1].item())
        end = max(start + 1, end)
        bins.append(errors[:, :, start:end].mean(dim=(1, 2)))
    return torch.stack(bins, dim=-1)


@torch.no_grad()
def teacher_damage_targets(
    teacher: NEINTSF,
    batch: PairedCorruptionBatch,
    target: torch.Tensor,
    *,
    horizon_bins: int,
) -> Dict[str, torch.Tensor]:
    was_training = teacher.training
    teacher.eval()
    clean_prediction, _ = teacher(batch.clean)
    mild_prediction, _ = teacher(batch.mild)
    severe_prediction, _ = teacher(batch.severe)
    repaired_prediction, _ = teacher(batch.oracle_repaired)

    kwargs = dict(
        num_channels=teacher.num_channels,
        pred_horizon=teacher.pred_horizon,
        horizon_bins=horizon_bins,
    )
    clean_error = horizon_bin_mse(clean_prediction, target, **kwargs)
    mild_error = horizon_bin_mse(mild_prediction, target, **kwargs)
    severe_error = horizon_bin_mse(severe_prediction, target, **kwargs)
    repaired_error = horizon_bin_mse(repaired_prediction, target, **kwargs)

    mild_damage = (mild_error - clean_error).clamp_min(0.0)
    severe_damage = (severe_error - repaired_error).clamp_min(0.0)
    pair_delta = severe_damage - mild_damage
    confidence = pair_delta.abs() / (
        severe_damage.abs() + mild_damage.abs() + 1e-6
    )
    teacher.train(was_training)
    return {
        "mild_damage": mild_damage,
        "severe_damage": severe_damage,
        "pair_delta": pair_delta,
        "confidence": confidence,
        "clean_error": clean_error,
        "mild_error": mild_error,
        "severe_error": severe_error,
        "repaired_error": repaired_error,
        "clean_prediction": clean_prediction,
    }


def masked_patch_average(values: torch.Tensor, patch_mask: torch.Tensor) -> torch.Tensor:
    """Average [B,C,P,...] values over affected patches."""
    weights = patch_mask
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    numerator = (values * weights).sum(dim=(1, 2))
    denominator = weights.sum(dim=(1, 2)).clamp_min(1.0)
    return numerator / denominator


def expand_horizon_bin_weights(
    bin_weights: torch.Tensor,
    *,
    pred_horizon: int,
) -> torch.Tensor:
    """Expand [B,K] horizon-bin weights to [B,H]."""
    batch_size, horizon_bins = bin_weights.shape
    boundaries = torch.linspace(
        0, pred_horizon, horizon_bins + 1, device=bin_weights.device
    ).round().long()
    expanded = torch.zeros(
        batch_size, pred_horizon, device=bin_weights.device, dtype=bin_weights.dtype
    )
    for index in range(horizon_bins):
        start = int(boundaries[index].item())
        end = max(start + 1, int(boundaries[index + 1].item()))
        expanded[:, start:end] = bin_weights[:, index : index + 1]
    return expanded


def damage_guided_consistency_loss(
    student_prediction: torch.Tensor,
    teacher_prediction: torch.Tensor,
    damage_bins: torch.Tensor,
    *,
    num_channels: int,
    pred_horizon: int,
) -> torch.Tensor:
    student = reshape_forecast(
        student_prediction, num_channels=num_channels, pred_horizon=pred_horizon
    )
    teacher = reshape_forecast(
        teacher_prediction, num_channels=num_channels, pred_horizon=pred_horizon
    )
    normalized = damage_bins / damage_bins.mean(dim=-1, keepdim=True).clamp_min(1e-6)
    weights = expand_horizon_bin_weights(normalized, pred_horizon=pred_horizon)
    weights = weights.unsqueeze(1)
    return ((student - teacher.detach()).pow(2) * weights).mean()


def localization_loss(mask_logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    positive = target.sum()
    negative = target.numel() - positive
    pos_weight = (negative / positive.clamp_min(1.0)).clamp(1.0, 20.0)
    bce = F.binary_cross_entropy_with_logits(
        mask_logits,
        target,
        pos_weight=pos_weight,
    )
    probability = torch.sigmoid(mask_logits)
    intersection = (probability * target).sum(dim=(1, 2))
    denominator = probability.sum(dim=(1, 2)) + target.sum(dim=(1, 2))
    dice = 1.0 - ((2.0 * intersection + 1.0) / (denominator + 1.0)).mean()
    return bce + dice


def pairwise_damage_ranking_loss(
    severe_score: torch.Tensor,
    mild_score: torch.Tensor,
    pair_delta: torch.Tensor,
    confidence: torch.Tensor,
    active_sample: torch.Tensor,
    min_delta: float = 1e-5,
    temperature: float = 0.25,
) -> torch.Tensor:
    sign = torch.sign(pair_delta)
    active = (
        active_sample.unsqueeze(-1)
        & (pair_delta.abs() > min_delta)
        & (sign != 0)
    )
    if not bool(active.any()):
        active = active_sample.unsqueeze(-1).expand_as(pair_delta)
        sign = torch.ones_like(pair_delta)
        confidence = torch.ones_like(confidence)
    difference = (severe_score - mild_score) / max(temperature, 1e-6)
    loss = F.softplus(-sign * difference)
    weight = confidence.clamp_min(0.05)
    return (loss[active] * weight[active]).sum() / weight[active].sum().clamp_min(1e-6)


def _binary_average_precision(scores: np.ndarray, labels: np.ndarray) -> float:
    labels = labels.astype(np.int64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores)
    sorted_labels = labels[order]
    true_positive = np.cumsum(sorted_labels)
    precision = true_positive / (np.arange(len(sorted_labels)) + 1)
    return float((precision * sorted_labels).sum() / positives)


def _best_f1(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    labels = labels.astype(np.int64)
    if labels.sum() == 0:
        return float("nan"), 0.5
    thresholds = np.unique(np.quantile(scores, np.linspace(0.02, 0.98, 97)))
    best_value = -1.0
    best_threshold = 0.5
    for threshold in thresholds:
        prediction = scores >= threshold
        tp = np.logical_and(prediction, labels == 1).sum()
        fp = np.logical_and(prediction, labels == 0).sum()
        fn = np.logical_and(~prediction, labels == 1).sum()
        precision = tp / max(1, tp + fp)
        recall = tp / max(1, tp + fn)
        f1 = 2 * precision * recall / max(1e-12, precision + recall)
        if f1 > best_value:
            best_value = float(f1)
            best_threshold = float(threshold)
    return best_value, best_threshold


def _rankdata(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    return ranks


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return float("nan")
    return float(np.corrcoef(_rankdata(x), _rankdata(y))[0, 1])


class ForecastDamagePretrainer:
    """Context-residual forecast-damage pretraining."""

    def __init__(
        self,
        variant: str = "full",
        device: str = "cuda:0",
        num_epochs: int = 30,
        anchor_epochs: int = 8,
        batch_size: int = 32,
        learning_rate: float = 1e-3,
        main_learning_rate: float = 3e-4,
        tagger_learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        rho: float = 1.1,
        use_revin: bool = True,
        hid_dim: int = 16,
        num_workers: int = 0,
        patch_len: int = 16,
        tagger_hidden_dim: int = 48,
        horizon_bins: int = 4,
        tagger_warmup_epochs: int = 3,
        clean_forecast_weight: float = 0.50,
        localization_weight: float = 0.20,
        clean_negative_weight: float = 0.25,
        ranking_weight: float = 0.10,
        oracle_context_repair_weight: float = 0.25,
        damage_guided_weight: float = 0.10,
        repair_forecast_weight: float = 0.50,
        repair_improvement_weight: float = 0.10,
        repair_strength: float = 0.80,
        corruptor: Optional[PairedLocalCorruptor] = None,
        bridge_config: Optional[Dict[str, Any]] = None,
    ) -> None:
        if variant not in PRETRAIN_VARIANTS:
            raise ValueError(
                f"Unknown variant '{variant}'. Available: {list(PRETRAIN_VARIANTS)}"
            )
        self.variant = variant
        self.flags = dict(PRETRAIN_VARIANTS[variant])
        self.device = _resolve_device(device)
        self.num_epochs = int(num_epochs)
        self.anchor_epochs = min(max(0, int(anchor_epochs)), self.num_epochs)
        self.batch_size = int(batch_size)
        self.learning_rate = float(learning_rate)
        self.main_learning_rate = float(main_learning_rate)
        self.tagger_learning_rate = float(tagger_learning_rate)
        self.weight_decay = float(weight_decay)
        self.rho = float(rho)
        self.use_revin = bool(use_revin)
        self.hid_dim = int(hid_dim)
        self.num_workers = int(num_workers)
        self.patch_len = int(patch_len)
        self.tagger_hidden_dim = int(tagger_hidden_dim)
        self.horizon_bins = int(horizon_bins)
        self.tagger_warmup_epochs = max(0, int(tagger_warmup_epochs))
        self.clean_forecast_weight = float(clean_forecast_weight)
        self.localization_weight = float(localization_weight)
        self.clean_negative_weight = float(clean_negative_weight)
        self.ranking_weight = float(ranking_weight)
        self.oracle_context_repair_weight = float(oracle_context_repair_weight)
        self.damage_guided_weight = float(damage_guided_weight)
        self.repair_forecast_weight = float(repair_forecast_weight)
        self.repair_improvement_weight = float(repair_improvement_weight)
        self.repair_strength = float(repair_strength)
        self.corruptor = corruptor or PairedLocalCorruptor(patch_len=self.patch_len)
        self.bridge_config = copy.deepcopy(bridge_config)

        self.network: Optional[NEINTSF] = None
        self.tagger: Optional[ContextResidualTagger] = None
        self.teacher: Optional[NEINTSF] = None
        self.last_epoch_metrics: Dict[str, float] = {}
        self.diagnostic_metrics: Dict[str, float] = {}

    def _legacy_augmentations(self) -> TimeSeriesAugmentations:
        return TimeSeriesAugmentations(
            noise_std=0.01,
            erase_prob=0.3,
            noise_scales=[0.1, 0.05, 0.02, 0.01],
            use_stable_jump=True,
            jump_prob=0.08,
            jump_scale=0.003,
            jump_alpha=1.5,
            jump_clip=0.05,
            jump_width=1,
        )

    def _run_anchor(self, x: Any, y: Any, epochs: int) -> NEINTSF:
        pretrainer = Pretrainer(
            device=str(self.device),
            num_epochs=epochs,
            batch_size=self.batch_size,
            learning_rate=self.learning_rate,
            weight_decay=self.weight_decay,
            rho=self.rho,
            augmentations=self._legacy_augmentations(),
            use_revin=self.use_revin,
            hid_dim=self.hid_dim,
            num_workers=self.num_workers,
            bridge_config=self.bridge_config,
        )
        return pretrainer.pretrain(x, y)

    def _selective_repair(
        self,
        severe: torch.Tensor,
        tagger_outputs: Dict[str, torch.Tensor],
    ) -> torch.Tensor:
        probability = torch.sigmoid(tagger_outputs["mask_logits"])
        point_probability = probability.repeat_interleave(self.patch_len, dim=-1)
        point_probability = point_probability[..., : severe.size(-1)]
        context = tagger_outputs["context"][..., : severe.size(-1)]
        return severe + self.repair_strength * point_probability * (context - severe)

    def _main_objective(
        self,
        batch: PairedCorruptionBatch,
        target: torch.Tensor,
        *,
        train_backbone: bool,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        if self.network is None:
            raise RuntimeError("Network is not initialized")

        severe_prediction, _ = self.network(batch.severe)
        corrupt_loss = F.l1_loss(severe_prediction, target)
        total = corrupt_loss
        components: Dict[str, torch.Tensor] = {"forecast_corrupt": corrupt_loss}

        if self.flags["paired"]:
            clean_prediction, _ = self.network(batch.clean)
            clean_loss = F.l1_loss(clean_prediction, target)
            total = total + self.clean_forecast_weight * clean_loss
            components["forecast_clean"] = clean_loss

        outputs_severe: Optional[Dict[str, torch.Tensor]] = None
        if self.flags["local"]:
            if self.tagger is None:
                raise RuntimeError("Tagger is required for this variant")
            outputs_severe = self.tagger(batch.severe)
            loc_loss = localization_loss(
                outputs_severe["mask_logits"], batch.patch_mask
            )
            clean_outputs = self.tagger(batch.clean)
            clean_target = torch.zeros_like(clean_outputs["mask_logits"])
            clean_negative_loss = F.binary_cross_entropy_with_logits(
                clean_outputs["mask_logits"], clean_target
            )
            total = (
                total
                + self.localization_weight * loc_loss
                + self.clean_negative_weight * clean_negative_loss
            )
            components["localization"] = loc_loss
            components["clean_negative"] = clean_negative_loss

            point_mask = batch.patch_mask.repeat_interleave(self.patch_len, dim=-1)
            point_mask = point_mask[..., : batch.severe.size(-1)]
            guided_context = outputs_severe["context"][..., : batch.severe.size(-1)]
            guided_input = batch.severe + self.repair_strength * point_mask * (
                guided_context - batch.severe
            )
            guided_prediction, _ = self.network(guided_input)
            guided_loss = F.l1_loss(guided_prediction, target)
            total = total + self.oracle_context_repair_weight * guided_loss
            components["guided_repair"] = guided_loss

        if self.flags["rank"]:
            if self.tagger is None or self.teacher is None:
                raise RuntimeError("Tagger and frozen teacher are required")
            if outputs_severe is None:
                outputs_severe = self.tagger(batch.severe)
            outputs_mild = self.tagger(batch.mild)
            with torch.no_grad():
                target_info = teacher_damage_targets(
                    self.teacher,
                    batch,
                    target,
                    horizon_bins=self.horizon_bins,
                )
            severe_score = masked_patch_average(
                outputs_severe["damage"], batch.patch_mask
            )
            mild_score = masked_patch_average(outputs_mild["damage"], batch.patch_mask)
            active_sample = batch.patch_mask.sum(dim=(1, 2)) > 0
            rank_loss = pairwise_damage_ranking_loss(
                severe_score,
                mild_score,
                target_info["pair_delta"],
                target_info["confidence"],
                active_sample,
            )
            consistency = damage_guided_consistency_loss(
                severe_prediction,
                target_info["clean_prediction"],
                target_info["severe_damage"],
                num_channels=self.network.num_channels,
                pred_horizon=self.network.pred_horizon,
            )
            total = (
                total
                + self.ranking_weight * rank_loss
                + self.damage_guided_weight * consistency
            )
            components["ranking"] = rank_loss
            components["damage_consistency"] = consistency
            components["teacher_pair_delta"] = target_info["pair_delta"].mean()

        if self.flags["repair"]:
            if self.tagger is None:
                raise RuntimeError("Tagger is required for repair")
            if outputs_severe is None:
                outputs_severe = self.tagger(batch.severe)
            repaired_input = self._selective_repair(batch.severe, outputs_severe)
            repaired_prediction, _ = self.network(repaired_input)
            repair_loss = F.l1_loss(repaired_prediction, target)
            severe_mse_per_sample = (
                (severe_prediction - target).pow(2).mean(dim=-1).detach()
            )
            repair_mse_per_sample = (
                (repaired_prediction - target).pow(2).mean(dim=-1)
            )
            improvement_penalty = F.relu(
                repair_mse_per_sample - severe_mse_per_sample
            ).mean()
            total = (
                total
                + self.repair_forecast_weight * repair_loss
                + self.repair_improvement_weight * improvement_penalty
            )
            components["forecast_repair"] = repair_loss
            components["repair_penalty"] = improvement_penalty
            components["repair_gain"] = (
                severe_mse_per_sample - repair_mse_per_sample.detach()
            ).mean()

        components["total"] = total
        return total, components

    def pretrain(
        self,
        x: Any,
        y: Any,
        *,
        x_diagnostic: Optional[Any] = None,
        y_diagnostic: Optional[Any] = None,
        diagnostic_samples: int = 1024,
    ) -> NEINTSF:
        if self.variant == "legacy":
            self.network = self._run_anchor(x, y, self.num_epochs)
            self.last_epoch_metrics = {}
            return self.network

        anchor_epochs = min(self.anchor_epochs, self.num_epochs)
        main_epochs = self.num_epochs - anchor_epochs
        print(
            f"[Rank Pretraining Anchor] epochs={anchor_epochs} | main_epochs={main_epochs}"
        )
        self.network = self._run_anchor(x, y, anchor_epochs)
        self.teacher = copy.deepcopy(self.network).to(self.device).eval()
        for parameter in self.teacher.parameters():
            parameter.requires_grad_(False)

        if self.flags["local"]:
            self.tagger = ContextResidualTagger(
                patch_len=self.patch_len,
                hidden_dim=self.tagger_hidden_dim,
                horizon_bins=self.horizon_bins,
            ).to(self.device)

        loader = DataLoader(
            LabeledDataset(x, y),
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        parameter_groups = [
            {
                "params": list(self.network.parameters()),
                "lr": self.main_learning_rate,
            }
        ]
        if self.tagger is not None:
            parameter_groups.append(
                {
                    "params": list(self.tagger.parameters()),
                    "lr": self.tagger_learning_rate,
                }
            )
        optimizer = torch.optim.AdamW(
            parameter_groups,
            weight_decay=self.weight_decay,
        )

        generator = torch.Generator(device=self.device)
        generator.manual_seed(90210)
        for epoch in tqdm(range(main_epochs), desc=f"[Rank Pretraining:{self.variant}]"):
            train_backbone = not (
                self.flags["local"] and epoch < self.tagger_warmup_epochs
            )
            for parameter in self.network.parameters():
                parameter.requires_grad_(train_backbone)

            self.network.train(train_backbone)
            if self.tagger is not None:
                self.tagger.train()
            metric_sums: Dict[str, float] = {}
            sample_count = 0

            for clean_x, target in loader:
                clean_x = clean_x.to(self.device, non_blocking=True)
                target = target.to(self.device, non_blocking=True)
                batch = self.corruptor(clean_x, generator=generator)

                optimizer.zero_grad(set_to_none=True)
                total, components = self._main_objective(
                    batch,
                    target,
                    train_backbone=train_backbone,
                )
                total.backward()
                torch.nn.utils.clip_grad_norm_(
                    [
                        parameter
                        for group in optimizer.param_groups
                        for parameter in group["params"]
                        if parameter.grad is not None
                    ],
                    max_norm=1.0,
                )
                optimizer.step()

                current_batch = clean_x.size(0)
                sample_count += current_batch
                for name, value in components.items():
                    metric_sums[name] = metric_sums.get(name, 0.0) + (
                        float(value.detach().item()) * current_batch
                    )

            self.last_epoch_metrics = {
                key: value / max(1, sample_count)
                for key, value in metric_sums.items()
            }
            summary = " | ".join(
                f"{key}={value:.5f}"
                for key, value in self.last_epoch_metrics.items()
            )
            print(
                f"[Rank Epoch {epoch}] train_backbone={train_backbone} | {summary}"
            )

        for parameter in self.network.parameters():
            parameter.requires_grad_(True)
        self.network.train()

        if (
            x_diagnostic is not None
            and y_diagnostic is not None
            and self.tagger is not None
        ):
            self.diagnostic_metrics = self.evaluate_diagnostics(
                x_diagnostic,
                y_diagnostic,
                max_samples=diagnostic_samples,
            )
            print(
                "[Rank Diagnostics] "
                + " | ".join(
                    f"{key}={value:.6f}"
                    for key, value in self.diagnostic_metrics.items()
                )
            )
        return self.network

    @torch.no_grad()
    def evaluate_diagnostics(
        self,
        x: Any,
        y: Any,
        *,
        max_samples: int = 1024,
        seed: int = 3407,
    ) -> Dict[str, float]:
        if self.network is None or self.tagger is None:
            return {}
        teacher = self.teacher or self.network
        network_was_training = self.network.training
        tagger_was_training = self.tagger.training
        self.network.eval()
        self.tagger.eval()

        mask_scores = []
        mask_targets = []
        severe_scores = []
        mild_scores = []
        teacher_severe_damage = []
        teacher_mild_damage = []
        ranking_correct = []
        ranking_active = []
        severe_mse_values = []
        mild_mse_values = []
        repaired_mse_values = []
        oracle_mse_values = []

        generator = torch.Generator(device=self.device)
        generator.manual_seed(seed)
        n = min(len(x), int(max_samples))
        for start in range(0, n, self.batch_size):
            end = min(start + self.batch_size, n)
            clean_x = torch.as_tensor(
                x[start:end], dtype=torch.float32, device=self.device
            )
            target = torch.as_tensor(
                y[start:end], dtype=torch.float32, device=self.device
            )
            batch = self.corruptor(clean_x, generator=generator)
            outputs_severe = self.tagger(batch.severe)
            outputs_mild = self.tagger(batch.mild)
            info = teacher_damage_targets(
                teacher,
                batch,
                target,
                horizon_bins=self.horizon_bins,
            )

            mask_scores.append(torch.sigmoid(outputs_severe["mask_logits"]).cpu())
            mask_targets.append(batch.patch_mask.cpu())
            score_severe = masked_patch_average(
                outputs_severe["damage"], batch.patch_mask
            )
            score_mild = masked_patch_average(
                outputs_mild["damage"], batch.patch_mask
            )
            severe_scores.append(score_severe.cpu())
            mild_scores.append(score_mild.cpu())
            teacher_severe_damage.append(info["severe_damage"].cpu())
            teacher_mild_damage.append(info["mild_damage"].cpu())

            active = (
                (batch.patch_mask.sum(dim=(1, 2)) > 0).unsqueeze(-1)
                & (info["pair_delta"].abs() > 1e-5)
            )
            correct = (
                torch.sign(score_severe - score_mild)
                == torch.sign(info["pair_delta"])
            )
            ranking_correct.append(correct.cpu())
            ranking_active.append(active.cpu())

            severe_prediction, _ = self.network(batch.severe)
            mild_prediction, _ = self.network(batch.mild)
            repaired_input = self._selective_repair(batch.severe, outputs_severe)
            repaired_prediction, _ = self.network(repaired_input)
            oracle_prediction, _ = self.network(batch.oracle_repaired)
            severe_mse_values.append(
                (severe_prediction - target).pow(2).mean(dim=-1).cpu()
            )
            mild_mse_values.append(
                (mild_prediction - target).pow(2).mean(dim=-1).cpu()
            )
            repaired_mse_values.append(
                (repaired_prediction - target).pow(2).mean(dim=-1).cpu()
            )
            oracle_mse_values.append(
                (oracle_prediction - target).pow(2).mean(dim=-1).cpu()
            )

        scores_np = torch.cat(mask_scores).numpy().reshape(-1)
        targets_np = torch.cat(mask_targets).numpy().reshape(-1)
        best_f1, best_threshold = _best_f1(scores_np, targets_np)
        metrics: Dict[str, float] = {
            "mask_auprc": _binary_average_precision(scores_np, targets_np),
            "mask_best_f1": best_f1,
            "mask_best_threshold": best_threshold,
        }

        severe_score_tensor = torch.cat(severe_scores)
        mild_score_tensor = torch.cat(mild_scores)
        severe_damage_tensor = torch.cat(teacher_severe_damage)
        mild_damage_tensor = torch.cat(teacher_mild_damage)
        correct = torch.cat(ranking_correct)
        active = torch.cat(ranking_active)
        active_np = active.numpy().reshape(-1)
        severe_score_np = severe_score_tensor.numpy().reshape(-1)[active_np]
        mild_score_np = mild_score_tensor.numpy().reshape(-1)[active_np]
        severe_damage_np = severe_damage_tensor.numpy().reshape(-1)[active_np]
        mild_damage_np = mild_damage_tensor.numpy().reshape(-1)[active_np]
        metrics["damage_spearman"] = _safe_spearman(
            severe_score_np, severe_damage_np
        )

        if bool(active.any()):
            metrics["ranking_accuracy"] = float(correct[active].float().mean().item())
        else:
            metrics["ranking_accuracy"] = float("nan")

        severe_mse = torch.cat(severe_mse_values)
        mild_mse = torch.cat(mild_mse_values)
        repaired_mse = torch.cat(repaired_mse_values)
        oracle_mse = torch.cat(oracle_mse_values)
        metrics["heavy_minus_mild_mse"] = float((severe_mse - mild_mse).mean().item())
        metrics["selective_repair_gain_mse"] = float(
            (severe_mse - repaired_mse).mean().item()
        )
        metrics["oracle_repair_gain_mse"] = float(
            (severe_mse - oracle_mse).mean().item()
        )
        metrics["teacher_severe_damage_mean"] = float(
            np.mean(severe_damage_np)
        )
        metrics["teacher_mild_damage_mean"] = float(np.mean(mild_damage_np))

        self.network.train(network_was_training)
        self.tagger.train(tagger_was_training)
        return metrics

    def checkpoint_payload(self) -> Dict[str, Any]:
        if self.network is None:
            raise RuntimeError("Pretraining has not been run")
        return {
            "version": "CR-FDP",
            "variant": self.variant,
            "flags": self.flags,
            "network_state_dict": _state_dict_to_cpu(self.network),
            "architecture": self.network.model_config(),
            "architecture_extension": self.network.architecture_extension(),
            "tagger_state_dict": (
                _state_dict_to_cpu(self.tagger) if self.tagger is not None else None
            ),
            "teacher_state_dict": (
                _state_dict_to_cpu(self.teacher) if self.teacher is not None else None
            ),
            "last_epoch_metrics": self.last_epoch_metrics,
            "diagnostic_metrics": self.diagnostic_metrics,
            "config": {
                "patch_len": self.patch_len,
                "tagger_hidden_dim": self.tagger_hidden_dim,
                "horizon_bins": self.horizon_bins,
                "anchor_epochs": self.anchor_epochs,
                "num_epochs": self.num_epochs,
                "repair_strength": self.repair_strength,
                "oracle_context_repair_weight": self.oracle_context_repair_weight,
                "damage_guided_weight": self.damage_guided_weight,
            },
        }
