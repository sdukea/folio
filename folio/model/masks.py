"""Attention masks for packed batches. Convention here: True means "may attend"."""

from __future__ import annotations

import torch


def seq_ids(query_lens: torch.Tensor) -> torch.Tensor:
    """Which sequence each token of the packed row belongs to: [3, 2] -> [0, 0, 0, 1, 1]."""
    return torch.repeat_interleave(
        torch.arange(len(query_lens), device=query_lens.device), query_lens.long()
    )


def packed_causal_mask(query_lens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """[T, T]: token i may attend to token j if both are in the same sequence and j isn't later."""
    sid = seq_ids(query_lens)
    same_seq = sid[:, None] == sid[None, :]
    not_later = positions[None, :] <= positions[:, None]
    return same_seq & not_later
