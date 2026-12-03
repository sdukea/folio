"""Building blocks of the Qwen2 forward pass."""

from __future__ import annotations

import torch
from torch import nn


def embed(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up one row of the embedding table per token: int64 [T] -> [T, hidden]."""
    return weight[input_ids]


class RMSNorm(nn.Module):
    """Root-mean-square normalization, in the exact order Hugging Face's Qwen2RMSNorm uses."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., hidden]. Normalize in float32, cast back, then scale by the weight."""
        in_dtype = x.dtype
        x32 = x.to(torch.float32)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(in_dtype)
