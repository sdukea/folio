"""Grouped-query attention for Qwen2 (one sequence at a time for now)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from folio.model.config import ModelConfig
from folio.model.rope import apply_rotary


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[T, Hkv, d] -> [T, Hkv * n_rep, d], grouped: KV head i serves n_rep query heads in a row."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


class Qwen2Attention(nn.Module):
    """Q, K and V projections, RoPE, grouped heads and the causal mask."""

    def __init__(self, cfg: ModelConfig, impl: str = "sdpa") -> None:
        super().__init__()
        if impl not in ("einsum", "sdpa"):
            raise ValueError(f"impl must be 'einsum' or 'sdpa', got {impl!r}")
        self.impl = impl
        self.hq, self.hkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.hq * self.d, bias=True)
        self.k_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.v_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.o_proj = nn.Linear(self.hq * self.d, h, bias=False)

    def core(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden] -> every head's output side by side, [T, Hq * d], before o_proj."""
        seq_len = x.shape[0]
        q = self.q_proj(x).view(seq_len, self.hq, self.d)
        k = self.k_proj(x).view(seq_len, self.hkv, self.d)
        v = self.v_proj(x).view(seq_len, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)
        k = repeat_kv(k, self.hq // self.hkv)  # now one K and V per query head
        v = repeat_kv(v, self.hq // self.hkv)
        if self.impl == "sdpa":
            out = self._sdpa(q, k, v)
        else:
            out = self._einsum(q, k, v)
        return out.reshape(seq_len, self.hq * self.d)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden] -> [T, hidden]: attention, then the output projection."""
        return self.o_proj(self.core(x, cos, sin))

    def _einsum(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """The readable version: every step written out. [T, Hq, d] in and out."""
        seq_len = q.shape[0]
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, T]
        future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), 1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # softmax in float32, like HF
        return torch.einsum("hts,shd->thd", weights, v)

    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """PyTorch's fused attention: same maths, much faster. Wants [heads, T, d]."""
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.transpose(0, 1)
