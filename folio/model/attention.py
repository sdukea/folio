"""Grouped-query attention for Qwen2 (one sequence at a time for now)."""

from __future__ import annotations

import torch
from torch import nn

from folio.model.config import ModelConfig
from folio.model.rope import apply_rotary


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[T, Hkv, d] -> [T, Hkv * n_rep, d], grouped: KV head i serves n_rep query heads in a row."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


class Qwen2Attention(nn.Module):
    """Q, K and V projections, RoPE, grouped heads and the causal mask."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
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
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, T]
        future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), 1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.einsum("hts,shd->thd", weights, v)  # [T, Hq, d]
        return out.reshape(seq_len, self.hq * self.d)
