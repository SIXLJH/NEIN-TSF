"""The same Q/K/V channel mixer is used in the backbone and residual."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from .attention import scaled_dot_product_attention


class ChannelAttention(nn.Module):
    def __init__(self, lookback, width, *, explicit_head=False):
        super().__init__()
        self.explicit_head = explicit_head
        if explicit_head:
            self.query = nn.Linear(lookback, width)
            self.key = nn.Linear(lookback, width)
        else:
            self.key = nn.Linear(lookback, width)
            self.query = nn.Linear(lookback, width)
        self.value = nn.Linear(lookback, lookback)

    def forward(self, z, *, return_attention=False):
        q, k, v = self.query(z), self.key(z), self.value(z)
        if self.explicit_head:
            mixed = F.scaled_dot_product_attention(
                q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), dropout_p=0.0,
            ).squeeze(1)
        elif hasattr(F, "scaled_dot_product_attention"):
            mixed = F.scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
            )
        else:
            return scaled_dot_product_attention(
                q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False,
                training=self.training, return_attention=return_attention,
            )
        weights = (torch.softmax(
            torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(q.size(-1))), dim=-1,
        ) if return_attention else None)
        return mixed, weights
