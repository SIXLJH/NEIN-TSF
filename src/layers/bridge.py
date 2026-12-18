"""Light temporal bridge: patch, stabilize, attend, sample, mix and read out."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class AxialExchange(nn.Module):
    """Row and column attention on a masked channel grid."""

    def __init__(self, channels, dim, dropout, *, safe_padding):
        super().__init__()
        self.channels = channels
        self.width = math.ceil(math.sqrt(channels))
        self.padding = self.width ** 2 - channels
        self.safe_padding = safe_padding
        self.row_qkv = nn.Linear(dim, 3 * dim)
        self.col_qkv = nn.Linear(dim, 3 * dim)
        self.row_projection = nn.Linear(dim, dim)
        self.col_projection = nn.Linear(dim, dim)
        self.row_norm = nn.LayerNorm(dim)
        self.col_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        self.register_buffer("valid_grid", torch.arange(self.width ** 2).reshape(
            self.width, self.width) < channels, persistent=False)

    def _attend(self, tokens, projection, keys):
        if not self.safe_padding:
            q, k, v = projection(tokens).chunk(3, dim=-1)
            return F.scaled_dot_product_attention(q, k, v, attn_mask=keys.unsqueeze(1), dropout_p=0.0)
        has_key = keys.any(dim=-1)
        safe = keys.clone()
        if not bool(has_key.all()):
            safe[~has_key, 0] = True
        q, k, v = projection(tokens).chunk(3, dim=-1)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=safe.unsqueeze(1), dropout_p=0.0)
        return torch.where(has_key[:, None, None], y, torch.zeros_like(y))

    def forward(self, patches):
        b, c, p, d = patches.shape
        if c != self.channels:
            raise ValueError("Axial exchange channel mismatch.")
        r = self.width
        x = patches.permute(0, 2, 1, 3).contiguous()
        if self.padding:
            x = F.pad(x, (0, 0, 0, self.padding))
        x = x.reshape(b * p, r, r, d)
        rows = x.reshape(b * p * r, r, d)
        rv = self.valid_grid.unsqueeze(0).expand(b * p, -1, -1).reshape(b * p * r, r)
        rows = self.row_norm(rows + self.dropout(self.row_projection(self._attend(rows, self.row_qkv, rv))))
        if self.safe_padding:
            rows = rows * rv.unsqueeze(-1).to(rows.dtype)
        x = rows.reshape(b * p, r, r, d)

        cols = x.transpose(1, 2).contiguous().reshape(b * p * r, r, d)
        cv = self.valid_grid.t().unsqueeze(0).expand(b * p, -1, -1).reshape(b * p * r, r)
        cols = self.col_norm(cols + self.dropout(self.col_projection(self._attend(cols, self.col_qkv, cv))))
        if self.safe_padding:
            cols = cols * cv.unsqueeze(-1).to(cols.dtype)
        x = cols.reshape(b * p, r, r, d).transpose(1, 2).contiguous()
        return x.reshape(b, p, r * r, d)[:, :, :c, :].permute(0, 2, 1, 3).contiguous()


class TemporalIA(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.q, self.k = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.v, self.o = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens, stabilize, attend):
        b, c, n, d = tokens.shape
        stable = stabilize(tokens)
        q = self.q(stable).reshape(b * c, n, d)
        k = self.k(stable).reshape(b * c, n, d)
        v = self.v(tokens).reshape(b * c, n, d)
        return self.norm(tokens + self.o(attend(q, k, v).reshape(b, c, n, d)))


class TemporalBridge(nn.Module):
    """Temporal patch attention with configurable sampling and axial mixing."""

    def __init__(self, channels, options):
        super().__init__()
        self.legacy = options["variant"] == "ecl_legacy"
        self.seq_len = options["seq_len"]
        self.patch_len = options["patch_len"]
        self.num_patches = math.ceil(self.seq_len / self.patch_len)
        self.output_patches = samples = options["output_patches"]
        self.hidden_dim = dim = options["hidden_dim"]
        self.period_window = options["period_window"]
        self.stable_qk_detach = options["stable_qk_detach"]
        self.global_context_sampling = options["global_context_sampling"]
        self.heads = options.get("heads", 1)
        self.attn_dropout = options.get("attn_dropout", 0.0)
        dropout = options["dropout"]
        if self.legacy and self.global_context_sampling:
            self.global_mix_logit = nn.Parameter(torch.tensor(-2.0))
        self.patch_embedding = nn.Linear(self.patch_len, dim)
        self.patch_positions = nn.Parameter(torch.zeros(1, 1, self.num_patches, dim))
        nn.init.normal_(self.patch_positions, std=0.01)
        self.temporal_q = nn.Linear(dim, dim)
        self.temporal_k = nn.Linear(dim, dim)
        self.temporal_v = nn.Linear(dim, dim)
        self.temporal_o = nn.Linear(dim, dim)
        self.temporal_norm = nn.LayerNorm(dim)
        if not self.legacy:
            self.extra_ia = nn.ModuleList(TemporalIA(dim) for _ in range(options["ia_layers"] - 1))
        self.sample_queries = nn.Parameter(torch.randn(samples, dim) * 0.02)
        self.sample_keys = nn.Linear(dim, dim)
        self.sample_values = nn.Linear(dim, dim)
        if self.legacy:
            self.axial = AxialExchange(channels, dim, dropout, safe_padding=False)
        else:
            self.axial = nn.ModuleList(AxialExchange(channels, dim, dropout, safe_padding=True)
                                       for _ in range(options["ca_layers"]))
        self.readout_bottleneck = nn.Linear(dim, 16) if not self.legacy and samples * dim > 1024 else None
        self.readout = nn.Linear(samples * (16 if self.readout_bottleneck is not None else dim), self.seq_len)
        self.context_gate = nn.Linear(dim + 3, 1)
        nn.init.zeros_(self.context_gate.weight)
        nn.init.zeros_(self.context_gate.bias)
        self.residual_gain_logit = nn.Parameter(torch.tensor(-2.5))

    def _stable(self, tokens):
        b, c, n, d = tokens.shape
        k = min(self.period_window, n)
        if not self.legacy and k <= 1:
            return tokens
        flat = tokens.reshape(b * c, n, d).transpose(1, 2)
        padded = F.pad(flat, (k - 1, 0), mode="replicate")
        rolling = F.avg_pool1d(padded, kernel_size=k, stride=1)
        z = tokens - rolling.transpose(1, 2).reshape(b, c, n, d)
        return z.detach() if self.stable_qk_detach else z

    def _attend(self, q, k, v):
        if self.legacy:
            return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        bc, n, d = q.shape
        shape = (bc, n, self.heads, d // self.heads)
        q, k, v = (t.reshape(shape).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_dropout if self.training else 0.0)
        return y.transpose(1, 2).contiguous().reshape(bc, n, d)

    def forward(self, x):
        b, c, length = x.shape
        if length != self.seq_len:
            raise ValueError(f"Expected history length {self.seq_len}.")
        p, n, d = self.patch_len, self.num_patches, self.hidden_dim
        pad = n * p - length
        history = F.pad(x, (pad, 0), mode="replicate") if pad else x
        token = self.patch_embedding(history.reshape(b, c, n, p)) + self.patch_positions

        stable = self._stable(token)
        q = self.temporal_q(stable).reshape(b * c, n, d)
        k = self.temporal_k(stable).reshape(b * c, n, d)
        v = self.temporal_v(token).reshape(b * c, n, d)
        update = self._attend(q, k, v).reshape(b, c, n, d)
        t = self.temporal_norm(token + self.temporal_o(update))
        if not self.legacy:
            for layer in self.extra_ia:
                t = layer(t, self._stable, self._attend)

        keys = self.sample_keys(self._stable(t))
        if self.legacy:
            values = self.sample_values(t)
        scores = torch.einsum("pd,bcnd->bcpn", self.sample_queries, keys)
        probs = torch.softmax(scores * d ** -0.5, dim=-1)
        if not self.legacy:
            values = self.sample_values(t)
        sampled = torch.einsum("bcpn,bcnd->bcpd", probs, values)
        if self.legacy:
            if self.global_context_sampling:
                sampled = sampled + torch.sigmoid(self.global_mix_logit) * values.mean(dim=2, keepdim=True)
            sampled = self.axial(sampled)
        else:
            if self.output_patches == n:
                sampled = sampled + t
            if self.global_context_sampling:
                sampled = sampled + t.mean(dim=2, keepdim=True)
            for layer in self.axial:
                sampled = layer(sampled)

        change = x.diff(dim=-1).abs().mean(-1, keepdim=True)
        amplitude = x.abs().amax(-1, keepdim=True)
        recent = (x[:, :, -1:] - x[:, :, -p:].mean(-1, keepdim=True)).abs()
        features = torch.cat((sampled.mean(dim=2), change, amplitude, recent), dim=-1)
        gate = torch.sigmoid(self.context_gate(features))
        gain = torch.sigmoid(self.residual_gain_logit)
        if self.readout_bottleneck is not None:
            sampled = self.readout_bottleneck(sampled)
        correction = self.readout(sampled.reshape(b, c, -1))
        return gain * gate * correction
