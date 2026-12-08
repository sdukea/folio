"""The paged pool behind SeqCacheStore's write/read interface, so the model is unchanged."""

from __future__ import annotations

import torch

from folio.cache.paged import PagedKVPool, slots_for
from folio.interfaces import AttnMetadata


class PagedCacheStore:
    def __init__(self, pool: PagedKVPool) -> None:
        self.pool = pool
        self.block_tables: dict[str, torch.Tensor] = {}  # set by the runner before each step

    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttnMetadata,
        request_ids: list[str],
    ) -> None:
        """Every new token of the packed row goes straight to its slot: one scatter per layer."""
        self.pool.write(layer, k, v, meta.slot_mapping)

    def read(self, layer: int, request_id: str, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.gather(layer, self.block_tables[request_id], end)


def slot_mapping(
    tables: list[list[int]], positions: list[int], query_lens: list[int], block_size: int
) -> list[int]:
    """Slots for a packed row: sequence i's positions are looked up in sequence i's table."""
    out, start = [], 0
    for table, n in zip(tables, query_lens, strict=True):
        out += slots_for(table, positions[start : start + n], block_size)
        start += n
    return out
