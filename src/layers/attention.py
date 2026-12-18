from __future__ import annotations

import math
from typing import Optional, Tuple

import torch


def scaled_dot_product_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
    training: bool = False,
    return_attention: bool = False,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Scaled dot-product attention with optional weights."""

    if query.ndim < 3 or key.ndim < 3 or value.ndim < 3:
        raise ValueError("query, key and value must have at least 3 dimensions.")

    length_q = query.size(-2)
    length_k = key.size(-2)
    scale_factor = float(scale) if scale is not None else 1.0 / math.sqrt(query.size(-1))

    scores = torch.matmul(query, key.transpose(-2, -1)) * scale_factor

    if is_causal:
        causal_mask = torch.ones(
            length_q,
            length_k,
            dtype=torch.bool,
            device=query.device,
        ).tril(diagonal=0)
        scores = scores.masked_fill(~causal_mask, torch.finfo(scores.dtype).min)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, torch.finfo(scores.dtype).min)
        else:
            scores = scores + attn_mask.to(dtype=scores.dtype, device=scores.device)

    weights = torch.softmax(scores, dim=-1)
    weights_for_output = torch.dropout(
        weights,
        p=float(dropout_p),
        train=bool(training and dropout_p > 0),
    )
    output = torch.matmul(weights_for_output, value)

    return output, weights if return_attention else None
