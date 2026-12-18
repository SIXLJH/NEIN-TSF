from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class RevIN(nn.Module):
    """Reversible instance normalization for [B, L, C] tensors."""

    def __init__(
        self,
        num_features: int,
        condition_dim: Optional[int] = None,
        eps: float = 1e-5,
        affine: bool = True,
    ) -> None:
        super().__init__()
        self.num_features = int(num_features)
        self.condition_dim = None if condition_dim is None else int(condition_dim)
        self.eps = float(eps)
        self.affine = bool(affine)

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(self.num_features))
            self.affine_bias = nn.Parameter(torch.zeros(self.num_features))

        if self.condition_dim is not None:
            self.condition_to_mean = nn.Linear(self.condition_dim, self.num_features)
            self.condition_to_log_scale = nn.Linear(self.condition_dim, self.num_features)
        else:
            self.condition_to_mean = None
            self.condition_to_log_scale = None

        self._cached_mean: Optional[torch.Tensor] = None
        self._cached_stdev: Optional[torch.Tensor] = None

    def forward(
        self,
        x: torch.Tensor,
        mode: str,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if x.ndim != 3:
            raise ValueError(f"RevIN expects [B, L, C], got shape {tuple(x.shape)}.")
        if x.size(-1) != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features, got {x.size(-1)}."
            )

        if mode == "norm":
            mean, stdev = self._get_statistics(x, condition)
            self._cached_mean = mean
            self._cached_stdev = stdev
            return self._normalize(x, mean, stdev)
        if mode == "denorm":
            if self._cached_mean is None or self._cached_stdev is None:
                raise RuntimeError("RevIN denorm was called before norm.")
            return self._denormalize(x, self._cached_mean, self._cached_stdev)
        raise ValueError("mode must be either 'norm' or 'denorm'.")

    def _get_statistics(
        self,
        x: torch.Tensor,
        condition: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mean = x.mean(dim=1, keepdim=True).detach()
        stdev = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps).detach()

        if condition is not None:
            if self.condition_dim is None:
                raise ValueError("A condition was supplied, but condition_dim is None.")
            if condition.ndim != 2 or condition.size(0) != x.size(0):
                raise ValueError(
                    "condition must have shape [B, condition_dim] with the same B as x."
                )
            if condition.size(-1) != self.condition_dim:
                raise ValueError(
                    f"Expected condition_dim={self.condition_dim}, got {condition.size(-1)}."
                )

            mean_delta = self.condition_to_mean(condition).unsqueeze(1)
            log_scale = self.condition_to_log_scale(condition).unsqueeze(1)
            log_scale = torch.clamp(log_scale, min=-5.0, max=5.0)
            mean = mean + mean_delta
            stdev = stdev * torch.exp(log_scale)

        return mean, stdev.clamp_min(self.eps)

    def _normalize(
        self,
        x: torch.Tensor,
        mean: torch.Tensor,
        stdev: torch.Tensor,
    ) -> torch.Tensor:
        x = (x - mean) / stdev
        if self.affine:
            x = x * self.affine_weight.view(1, 1, -1)
            x = x + self.affine_bias.view(1, 1, -1)
        return x

    def _denormalize(
        self,
        x: torch.Tensor,
        mean: torch.Tensor,
        stdev: torch.Tensor,
    ) -> torch.Tensor:
        if self.affine:
            weight = self.affine_weight.view(1, 1, -1)
            safe_weight = torch.where(
                weight.abs() < self.eps,
                torch.where(weight >= 0, torch.full_like(weight, self.eps), -torch.full_like(weight, self.eps)),
                weight,
            )
            x = (x - self.affine_bias.view(1, 1, -1)) / safe_weight
        return x * stdev + mean
