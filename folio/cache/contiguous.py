"""One pre-allocated KV buffer per sequence: the simple baseline. Paged memory comes in Week 6."""

from __future__ import annotations

import torch


class ContiguousKVCache:
    """Keys and values for one sequence, for every layer, in two big pre-allocated tensors."""

    def __init__(
        self,
        num_layers: int,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (num_layers, max_len, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0  # tokens stored so far

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, start: int) -> None:
        """Store k, v ([T, Hkv, d]) for positions start .. start + T - 1 of one layer."""
        end = start + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"cache holds {self.max_len} tokens; writing up to {end}")
        self.k[layer, start:end] = k
        self.v[layer, start:end] = v
        self.length = max(self.length, end)

    def read(self, layer: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values for positions 0 .. end - 1 of one layer: views, not copies."""
        if end > self.length:
            raise ValueError(f"only {self.length} tokens stored; asked for {end}")
        return self.k[layer, :end], self.v[layer, :end]

    @property
    def bytes(self) -> int:
        """Memory reserved, used or not."""
        return 2 * self.k.numel() * self.k.element_size()
