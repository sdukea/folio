"""Every running request's KV cache behind one interface (the paged pool replaces it in Week 6)."""

from __future__ import annotations

import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.interfaces import AttnMetadata
from folio.model.config import ModelConfig


class SeqCacheStore:
    """One ContiguousKVCache per request id. Packed batches write into all of them at once."""

    def __init__(
        self,
        cfg: ModelConfig,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg, self.dtype, self.device = cfg, dtype, device
        self.caches: dict[str, ContiguousKVCache] = {}

    def add(self, request_id: str, max_len: int) -> None:
        c = self.cfg
        self.caches[request_id] = ContiguousKVCache(
            c.num_hidden_layers, max_len, c.num_key_value_heads, c.head_dim, self.dtype, self.device
        )

    def free(self, request_id: str) -> None:
        self.caches.pop(request_id, None)

    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttnMetadata,
        request_ids: list[str],
    ) -> None:
        """Split a packed row's keys and values ([T, Hkv, d]) into each request's own cache."""
        cu = meta.cu_query_lens.tolist()
        for i, rid in enumerate(request_ids):
            start = int(meta.seq_lens[i] - meta.query_lens[i])  # where this step's tokens begin
            self.caches[rid].write(layer, k[cu[i] : cu[i + 1]], v[cu[i] : cu[i + 1]], start)

    def read(self, layer: int, request_id: str, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.caches[request_id].read(layer, end)
