"""Small, readable reference implementations used to check the real ones."""

from __future__ import annotations

import math

import torch


def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Naive single-head causal attention. q, k, v: [T, d] -> [T, d].

    Readable, not fast: it builds the full T x T score matrix.
    """
    seq_len, head_dim = q.shape
    scores = q @ k.T / math.sqrt(head_dim)  # [T, T]: how well each query matches each key
    future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))  # a token may not look ahead
    weights = torch.softmax(scores, dim=-1)  # each row sums to 1
    return weights @ v  # [T, d]: a weighted mix of the values
