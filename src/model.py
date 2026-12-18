"""NEIN-TSF forecasting model."""
from __future__ import annotations

from copy import deepcopy

import torch
from torch import nn

from .layers.bridge import TemporalBridge
from .layers.bridge_config import architecture_extension, normalize_bridge
from .layers.channel import ChannelAttention
from .layers.revin import RevIN


class NEINTSF(nn.Module):
    """Forecast from [batch, channels, lookback] with configurable fusion."""

    def __init__(self, num_channels, seq_len, hid_dim, pred_horizon, use_revin=True,
                 *, bridge_config=None):
        super().__init__()
        self.num_channels = int(num_channels)
        self.seq_len = int(seq_len)
        self.hid_dim = int(hid_dim)
        self.pred_horizon = int(pred_horizon)
        self.use_revin = bool(use_revin)
        self.bridge_config = normalize_bridge(bridge_config, self.seq_len)
        self.bridge = None
        self.revin = RevIN(self.num_channels)
        self.channel = ChannelAttention(self.seq_len, self.hid_dim)
        self.linear_forecaster = nn.Linear(self.seq_len, self.pred_horizon)
        if self.bridge_config is not None:
            self.bridge = TemporalBridge(self.num_channels, self.bridge_config)

    def model_config(self):
        config = dict(num_channels=self.num_channels, seq_len=self.seq_len, hid_dim=self.hid_dim,
                      pred_horizon=self.pred_horizon, use_revin=self.use_revin)
        if self.bridge_config is not None:
            config["bridge_config"] = deepcopy(self.bridge_config)
        return config

    def architecture_extension(self):
        return architecture_extension(self.bridge_config)

    def forward(self, x, flatten_output=True, return_attention=False):
        if x.ndim != 3 or tuple(x.shape[1:]) != (self.num_channels, self.seq_len):
            raise ValueError(f"Expected [B, {self.num_channels}, {self.seq_len}], got {tuple(x.shape)}.")
        z = self.revin(x.transpose(1, 2), mode="norm").transpose(1, 2) if self.use_revin else x
        mixed, weights = self.channel(z, return_attention=return_attention)
        if self.bridge is not None:
            mixed = mixed + self.bridge(z)
        out = self.linear_forecaster(z + mixed)
        if self.use_revin:
            out = self.revin(out.transpose(1, 2), mode="denorm").transpose(1, 2)
        return (out.reshape(out.shape[0], -1) if flatten_output else out), weights
