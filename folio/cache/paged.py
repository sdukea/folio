"""Paged KV memory: one pool of fixed-size blocks that every sequence shares (vLLM's design)."""

from __future__ import annotations

import torch

from folio.engine.blocks import slot
from folio.model.config import ModelConfig
from folio.utils.memory import blocks_for_budget


class PagedKVPool:
    """Keys and values for every layer, stored as num_blocks blocks of block_size tokens each.

    A token's place in the pool is its slot: block id * block_size + offset in the block.
    Which blocks a sequence owns is its block table, kept outside the pool (Track B).
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size

    @property
    def bytes_per_block(self) -> int:
        """One block in every layer, keys and values: 196,608 bytes for Qwen in FP16."""
        layers, _, block_size, heads, head_dim = self.k.shape
        return 2 * layers * block_size * heads * head_dim * self.k.element_size()

    @property
    def bytes(self) -> int:
        return self.bytes_per_block * self.num_blocks

    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        check: bool = False,
    ) -> None:
        """Scatter keys and values ([T, Hkv, d]) of one layer into their slots (int64 [T])."""
        _, num_blocks, block_size, heads, head_dim = self.k.shape
        if check:  # off by default: these checks cost time on every layer of every step
            if slot_mapping.dtype != torch.int64:
                raise TypeError("slot_mapping must be int64")
            if slot_mapping.unique().numel() != slot_mapping.numel():
                raise ValueError("two tokens were given the same slot")
            if int(slot_mapping.min()) < 0 or int(slot_mapping.max()) >= num_blocks * block_size:
                raise ValueError("slot out of range")
        # View this layer's blocks as one long row of slots, then assign by index (no copy).
        self.k[layer].view(-1, heads, head_dim)[slot_mapping] = k.to(self.k.dtype)
        self.v[layer].view(-1, heads, head_dim)[slot_mapping] = v.to(self.v.dtype)

    def gather(
        self, layer: int, block_table: torch.Tensor, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One sequence's keys and values ([seq_len, Hkv, d]) in token order.

        block_table: int64 [n_blocks]. Indexing with it copies those blocks out in table order;
        the last block is only partly used, so the result is trimmed to seq_len tokens.
        """
        _, _, _, heads, head_dim = self.k.shape
        k = self.k[layer][block_table].reshape(-1, heads, head_dim)[:seq_len]
        v = self.v[layer][block_table].reshape(-1, heads, head_dim)[:seq_len]
        return k, v


def slots_for(block_table: list[int], positions: list[int], block_size: int = 16) -> list[int]:
    """Where each position of a sequence lives in the pool, given the sequence's block table."""
    return [slot(block_table, p, block_size) for p in positions]


def pool_for_budget(
    cfg: ModelConfig,
    kv_budget_bytes: int,
    block_size: int = 16,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cpu",
) -> PagedKVPool:
    """The biggest pool that fits in kv_budget_bytes."""
    elem = torch.empty(0, dtype=dtype).element_size()
    per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * elem
    num_blocks = blocks_for_budget(kv_budget_bytes, per_token, block_size)
    return PagedKVPool(
        cfg.num_hidden_layers,
        num_blocks,
        block_size,
        cfg.num_key_value_heads,
        cfg.head_dim,
        dtype,
        device,
    )
