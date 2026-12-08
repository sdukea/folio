"""Packed (ragged) batches: every sequence's new tokens side by side in one row."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from folio.engine.inputs import make_inputs
from folio.interfaces import AttnMetadata, SchedulerOutput


@dataclass
class PackedBatch:
    input_ids: torch.Tensor  # int64 [T]: all new tokens of all sequences, back to back
    positions: torch.Tensor  # int64 [T]: each token's position in its own sequence
    meta: AttnMetadata
    last_token_index: torch.Tensor  # int64 [num_seqs]: where each sequence's last token sits


def build_packed_batch(sched: SchedulerOutput, device: str | torch.device = "cpu") -> PackedBatch:
    """Track B's make_inputs layout, as tensors plus the offsets attention needs."""
    step = make_inputs(sched)
    query_lens = torch.tensor(step.query_lens, dtype=torch.int32)
    cu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(query_lens, 0)  # [0, 3, 5] for query lengths [3, 2]
    meta = AttnMetadata(
        is_prefill=sched.is_prefill,
        seq_lens=torch.tensor(step.seq_lens, dtype=torch.int32, device=device),
        query_lens=query_lens.to(device),
        cu_query_lens=cu.to(device),
    )
    return PackedBatch(
        input_ids=torch.tensor(step.input_ids, dtype=torch.int64, device=device),
        positions=torch.tensor(step.positions, dtype=torch.int64, device=device),
        meta=meta,
        last_token_index=(cu[1:] - 1).to(dtype=torch.int64, device=device),
    )
