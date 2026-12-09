"""The paged pool behind SeqCacheStore's write/read interface, so the model is unchanged."""

from __future__ import annotations

import torch

from folio.cache.paged import PagedKVPool, slots_for
from folio.interfaces import AttnMetadata


class PagedCacheStore:
    def __init__(self, pool: PagedKVPool) -> None:
        self.pool = pool
        self.block_tables: dict[str, torch.Tensor] = {}  # set by the runner before each step
        self.batch_tables: torch.Tensor | None = None  # [N, max blocks], padded with block 0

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

    def read_batch(self, layer: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Every scheduled sequence's keys and values at once: [N, max_len, Hkv, d] each.

        One indexing operation per layer instead of one per sequence. Shorter sequences are
        padded with whatever block 0 holds; the attention mask must hide those positions.
        """
        _, _, _, heads, head_dim = self.pool.k.shape
        n = self.batch_tables.shape[0]
        k = self.pool.k[layer][self.batch_tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        v = self.pool.v[layer][self.batch_tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        return k, v


def padded_tables(tables: list[list[int]]) -> list[list[int]]:
    """Make every block table as long as the longest by adding block 0 (masked out later)."""
    width = max(len(t) for t in tables)
    return [t + [0] * (width - len(t)) for t in tables]


def slot_mapping(
    tables: list[list[int]], positions: list[int], query_lens: list[int], block_size: int
) -> list[int]:
    """Slots for a packed row: sequence i's positions are looked up in sequence i's table."""
    out, start = [], 0
    for table, n in zip(tables, query_lens, strict=True):
        out += slots_for(table, positions[start : start + n], block_size)
        start += n
    return out
