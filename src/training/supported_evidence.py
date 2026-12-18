from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import nn


@dataclass
class EvidenceConfig:
    pred_len: int = 96
    retrieval_context: int = 32
    retrieval_stride: int = 8
    retrieval_topk: int = 4
    retrieval_temperature: float = 0.30
    retrieval_distance_scale: float = 0.75
    retrieval_dispersion_scale: float = 1.50
    periodic_lags: Tuple[int, ...] = (24, 48, 96, 168)
    trend_window: int = 24
    max_residual_scale: float = 0.30
    channel_embedding_dim: int = 4
    hidden_dim: int = 32


class SupportedEvidenceBuilder(object):
    """Build retrieval, periodic, trend and persistence candidates."""

    def __init__(self, config: EvidenceConfig) -> None:
        self.config = config

    @staticmethod
    def _zscore(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        mean = x.mean(dim=dim, keepdim=True)
        std = x.std(dim=dim, keepdim=True, unbiased=False).clamp_min(1e-5)
        return (x - mean) / std

    def _retrieval(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, channels, seq_len = x.shape
        horizon = int(self.config.pred_len)
        context = min(int(self.config.retrieval_context), max(4, seq_len // 4))
        max_start = seq_len - horizon
        if max_start <= context:
            persistence = x[:, :, -1:].expand(-1, -1, horizon)
            return persistence, torch.zeros(bsz, channels, 1, device=x.device, dtype=x.dtype)

        starts = list(range(context, max_start + 1, max(1, int(self.config.retrieval_stride))))
        if starts[-1] != max_start:
            starts.append(max_start)

        recent = x[:, :, -context:]
        recent_mean = recent.mean(dim=-1, keepdim=True)
        recent_std = recent.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        recent_z = (recent - recent_mean) / recent_std
        current_last = x[:, :, -1:]

        distances: List[torch.Tensor] = []
        futures: List[torch.Tensor] = []
        for start in starts:
            hist_context = x[:, :, start - context : start]
            hist_mean = hist_context.mean(dim=-1, keepdim=True)
            hist_std = hist_context.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
            hist_z = (hist_context - hist_mean) / hist_std
            dist = (recent_z - hist_z).pow(2).mean(dim=-1)
            raw_future = x[:, :, start : start + horizon]
            ratio = (recent_std / hist_std).clamp(0.5, 2.0)
            adapted_future = current_last + (raw_future - hist_context[:, :, -1:]) * ratio
            distances.append(dist)
            futures.append(adapted_future)

        distance_bank = torch.stack(distances, dim=-1)
        future_bank = torch.stack(futures, dim=2)
        topk = min(max(1, int(self.config.retrieval_topk)), distance_bank.size(-1))
        top_dist, top_idx = torch.topk(distance_bank, k=topk, dim=-1, largest=False)
        gather_idx = top_idx.unsqueeze(-1).expand(-1, -1, -1, horizon)
        selected = future_bank.gather(2, gather_idx)
        weights = torch.softmax(-top_dist / max(1e-4, float(self.config.retrieval_temperature)), dim=-1)
        retrieval = (selected * weights.unsqueeze(-1)).sum(dim=2)

        selected_norm = (selected - current_last.unsqueeze(2)) / recent_std.unsqueeze(2)
        dispersion = selected_norm.std(dim=2, unbiased=False).abs().mean(dim=-1, keepdim=True)
        nearest = top_dist[:, :, :1]
        confidence = torch.exp(-nearest / max(1e-4, float(self.config.retrieval_distance_scale)))
        confidence = confidence * torch.exp(-dispersion / max(1e-4, float(self.config.retrieval_dispersion_scale)))
        return retrieval, confidence.clamp(0.0, 1.0)

    def _periodic(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, channels, seq_len = x.shape
        horizon = int(self.config.pred_len)
        candidates: List[torch.Tensor] = []
        supports: List[torch.Tensor] = []
        for lag in self.config.periodic_lags:
            lag = int(lag)
            if lag < 2 or lag > seq_len:
                continue
            pattern = x[:, :, seq_len - lag : seq_len]
            repeats = int(math.ceil(float(horizon) / float(lag)))
            candidate = pattern.repeat(1, 1, repeats)[:, :, :horizon]
            if 2 * lag <= seq_len:
                a = x[:, :, seq_len - 2 * lag : seq_len - lag]
                b = x[:, :, seq_len - lag : seq_len]
                a_z = self._zscore(a)
                b_z = self._zscore(b)
                corr = (a_z * b_z).mean(dim=-1, keepdim=True).clamp(-1.0, 1.0)
                support = torch.relu(corr)
            else:
                support = torch.zeros(bsz, channels, 1, device=x.device, dtype=x.dtype)
            candidates.append(candidate)
            supports.append(support)

        if not candidates:
            persistence = x[:, :, -1:].expand(-1, -1, horizon)
            return persistence, torch.zeros(bsz, channels, 1, device=x.device, dtype=x.dtype)

        support_stack = torch.stack(supports, dim=2)
        candidate_stack = torch.stack(candidates, dim=2)
        logits = support_stack.squeeze(-1) / 0.15
        weights = torch.softmax(logits, dim=2)
        periodic = (candidate_stack * weights.unsqueeze(-1)).sum(dim=2)
        confidence = support_stack.max(dim=2).values
        return periodic, confidence.clamp(0.0, 1.0)

    def _trend(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        bsz, channels, seq_len = x.shape
        horizon = int(self.config.pred_len)
        window = min(max(4, int(self.config.trend_window)), seq_len)
        recent = x[:, :, -window:]
        t = torch.arange(window, device=x.device, dtype=x.dtype)
        t_center = t - t.mean()
        denominator = t_center.pow(2).sum().clamp_min(1e-6)
        centered = recent - recent.mean(dim=-1, keepdim=True)
        slope = (centered * t_center.view(1, 1, -1)).sum(dim=-1, keepdim=True) / denominator
        steps = torch.arange(1, horizon + 1, device=x.device, dtype=x.dtype).view(1, 1, -1)
        damping = torch.exp(-steps / max(1.0, 0.75 * float(horizon)))
        recent_std = recent.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-5)
        raw_delta = slope * steps * damping
        raw_delta = raw_delta.clamp(-2.0 * recent_std, 2.0 * recent_std)
        trend = x[:, :, -1:] + raw_delta

        fitted = recent.mean(dim=-1, keepdim=True) + slope * t_center.view(1, 1, -1)
        residual_var = (recent - fitted).pow(2).mean(dim=-1, keepdim=True)
        total_var = centered.pow(2).mean(dim=-1, keepdim=True).clamp_min(1e-6)
        confidence = (1.0 - residual_var / total_var).clamp(0.0, 1.0)
        return trend, confidence

    @torch.no_grad()
    def build(self, x: torch.Tensor, base_prediction: torch.Tensor) -> Dict[str, torch.Tensor]:
        if x.ndim != 3:
            raise ValueError("x must be [B,C,L].")
        bsz, channels, _ = x.shape
        horizon = int(self.config.pred_len)
        if base_prediction.ndim == 2:
            base = base_prediction.reshape(bsz, channels, horizon)
        else:
            base = base_prediction
        recent = x[:, :, -min(48, x.size(-1)) :]
        scale = recent.std(dim=-1, keepdim=True, unbiased=False).clamp_min(1e-4)
        last = x[:, :, -1:].expand(-1, -1, horizon)

        retrieval, retrieval_conf = self._retrieval(x)
        periodic, periodic_conf = self._periodic(x)
        trend, trend_conf = self._trend(x)

        candidates = torch.stack([retrieval, periodic, trend, last], dim=2)
        delta = (candidates - base.unsqueeze(2)) / scale.unsqueeze(2)
        horizon_pos = torch.linspace(0.0, 1.0, horizon, device=x.device, dtype=x.dtype)
        horizon_pos = horizon_pos.view(1, 1, 1, horizon).expand(bsz, channels, 1, horizon)
        base_motion = (base - last) / scale
        base_motion = base_motion.unsqueeze(2)
        retrieval_conf_h = retrieval_conf.unsqueeze(-1).expand(-1, -1, -1, horizon)
        periodic_conf_h = periodic_conf.unsqueeze(-1).expand(-1, -1, -1, horizon)
        trend_conf_h = trend_conf.unsqueeze(-1).expand(-1, -1, -1, horizon)
        features = torch.cat(
            [delta, retrieval_conf_h, periodic_conf_h, trend_conf_h, base_motion, horizon_pos],
            dim=2,
        )
        support = torch.maximum(torch.maximum(retrieval_conf, periodic_conf), trend_conf)
        return {
            "features": features,
            "scale": scale,
            "support": support,
            "candidates": candidates,
            "base": base,
            "retrieval_conf": retrieval_conf,
            "periodic_conf": periodic_conf,
            "trend_conf": trend_conf,
        }


class EvidenceResidualHead(nn.Module):
    """Zero-initialized evidence residual head."""

    def __init__(
        self,
        num_channels: int,
        feature_dim: int,
        hidden_dim: int = 32,
        channel_embedding_dim: int = 4,
        max_residual_scale: float = 0.30,
    ) -> None:
        super().__init__()
        self.num_channels = int(num_channels)
        self.feature_dim = int(feature_dim)
        self.channel_embedding_dim = int(channel_embedding_dim)
        self.max_residual_scale = float(max_residual_scale)
        self.channel_embedding = nn.Embedding(self.num_channels, self.channel_embedding_dim)
        self.net = nn.Sequential(
            nn.Conv1d(self.feature_dim + self.channel_embedding_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, 1, kernel_size=1),
        )
        nn.init.normal_(self.channel_embedding.weight, mean=0.0, std=0.02)
        final = self.net[-1]
        nn.init.zeros_(final.weight)
        nn.init.zeros_(final.bias)

    def forward(
        self,
        features: torch.Tensor,
        scale: torch.Tensor,
        support: torch.Tensor,
    ) -> torch.Tensor:
        if features.ndim != 4:
            raise ValueError("features must be [B,C,F,H].")
        bsz, channels, _, horizon = features.shape
        channel_ids = torch.arange(channels, device=features.device)
        embedding = self.channel_embedding(channel_ids).view(1, channels, self.channel_embedding_dim, 1)
        embedding = embedding.expand(bsz, -1, -1, horizon)
        inp = torch.cat([features, embedding], dim=2).reshape(
            bsz * channels,
            self.feature_dim + self.channel_embedding_dim,
            horizon,
        )
        raw = self.net(inp).reshape(bsz, channels, horizon)
        bounded = torch.tanh(raw)
        return self.max_residual_scale * scale * support * bounded


class SupportedEvidenceForecastModel(nn.Module):
    def __init__(
        self,
        base_model: nn.Module,
        evidence_config: EvidenceConfig,
        feature_dim: int = 9,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.evidence_config = evidence_config
        self.builder = SupportedEvidenceBuilder(evidence_config)
        num_channels = int(getattr(base_model, "num_channels"))
        self.head = EvidenceResidualHead(
            num_channels=num_channels,
            feature_dim=feature_dim,
            hidden_dim=evidence_config.hidden_dim,
            channel_embedding_dim=evidence_config.channel_embedding_dim,
            max_residual_scale=evidence_config.max_residual_scale,
        )
        for parameter in self.base_model.parameters():
            parameter.requires_grad_(False)
        self.base_model.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        self.base_model.eval()
        return self

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        with torch.no_grad():
            base_flat, _ = self.base_model(x)
            evidence = self.builder.build(x, base_flat)
        correction = self.head(evidence["features"], evidence["scale"], evidence["support"])
        final = evidence["base"] + correction
        diagnostics = dict(evidence)
        diagnostics["correction"] = correction
        return final.reshape(final.size(0), -1), diagnostics


def build_feature_cache(
    base_model: nn.Module,
    x: np.ndarray,
    y: np.ndarray,
    builder: SupportedEvidenceBuilder,
    device: torch.device,
    batch_size: int = 128,
) -> Dict[str, np.ndarray]:
    base_model.eval()
    features: List[np.ndarray] = []
    scales: List[np.ndarray] = []
    supports: List[np.ndarray] = []
    bases: List[np.ndarray] = []
    candidates: List[np.ndarray] = []
    retrieval_conf: List[np.ndarray] = []
    periodic_conf: List[np.ndarray] = []
    trend_conf: List[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, len(x), int(batch_size)):
            end = min(start + int(batch_size), len(x))
            xb = torch.as_tensor(x[start:end], dtype=torch.float32, device=device)
            base_flat, _ = base_model(xb)
            evidence = builder.build(xb, base_flat)
            features.append(evidence["features"].cpu().numpy().astype(np.float16))
            scales.append(evidence["scale"].cpu().numpy().astype(np.float32))
            supports.append(evidence["support"].cpu().numpy().astype(np.float32))
            bases.append(evidence["base"].cpu().numpy().astype(np.float32))
            candidates.append(evidence["candidates"].cpu().numpy().astype(np.float16))
            retrieval_conf.append(evidence["retrieval_conf"].cpu().numpy().astype(np.float32))
            periodic_conf.append(evidence["periodic_conf"].cpu().numpy().astype(np.float32))
            trend_conf.append(evidence["trend_conf"].cpu().numpy().astype(np.float32))
    return {
        "features": np.concatenate(features, axis=0),
        "scale": np.concatenate(scales, axis=0),
        "support": np.concatenate(supports, axis=0),
        "base": np.concatenate(bases, axis=0),
        "candidates": np.concatenate(candidates, axis=0),
        "target": y.reshape(len(y), bases[0].shape[1], bases[0].shape[2]).astype(np.float32),
        "retrieval_conf": np.concatenate(retrieval_conf, axis=0),
        "periodic_conf": np.concatenate(periodic_conf, axis=0),
        "trend_conf": np.concatenate(trend_conf, axis=0),
    }


def cache_metrics(cache: Dict[str, np.ndarray]) -> Dict[str, float]:
    target = cache["target"]
    base = cache["base"]
    candidates = cache["candidates"].astype(np.float32)
    base_se = (base - target) ** 2
    candidate_se = (candidates - target[:, :, None, :]) ** 2
    best_candidate_se = candidate_se.min(axis=2)
    oracle_gain = base_se - best_candidate_se
    return {
        "base_mse": float(base_se.mean()),
        "base_mae": float(np.abs(base - target).mean()),
        "candidate_oracle_gain_mse": float(np.maximum(oracle_gain, 0.0).mean()),
        "candidate_win_rate": float((oracle_gain > 0).mean()),
        "mean_support": float(cache["support"].mean()),
        "retrieval_conf_mean": float(cache["retrieval_conf"].mean()),
        "periodic_conf_mean": float(cache["periodic_conf"].mean()),
        "trend_conf_mean": float(cache["trend_conf"].mean()),
    }
