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

    def gather_batch(
        self, layer: int, tables: torch.Tensor, max_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Several sequences at once: tables int64 [N, max blocks] -> [N, max_len, Hkv, d]."""
        _, _, _, heads, head_dim = self.k.shape
        n = tables.shape[0]
        k = self.k[layer][tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        v = self.v[layer][tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        return k, v


class Int8PagedKVPool(PagedKVPool):
    """The same pool with keys and values stored as int8, plus one FP16 scale per token & head.

    Write: scale = max |x| over the head's 64 values / 127; store round(x / scale).
    Read: x ~ stored * scale, in the model's dtype. The error per value is at most scale / 2.
    Qwen: 6,144 int8 values + 96 FP16 scales = 6,336 B per token instead of 12,288 (1.94x).

    key_scales (A-W8-D2): one number per layer, KV head and channel. Keys are divided by it
    before quantizing and multiplied back after, so a few huge channels (Qwen's keys have
    some ~30x the rest) no longer set the scale for the whole head. All ones: no effect.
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
        self._allocate(shape, device)
        self.key_scales = torch.ones(num_layers, num_kv_heads, head_dim, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size
        self.dtype = dtype  # what reads return: the model computes in this

    def _allocate(self, shape: tuple[int, ...], device) -> None:
        self.k = torch.zeros(shape, dtype=torch.int8, device=device)
        self.v = torch.zeros(shape, dtype=torch.int8, device=device)
        self.k_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)
        self.v_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return quantize_int8(x)

    def _dequantize(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return dequantize_int8(q, scale, torch.float32)

    def set_key_scales(self, key_scales: torch.Tensor) -> None:
        """From folio/quality/calibrate.py: [layers, kv_heads, head_dim], all positive."""
        if key_scales.shape != self.key_scales.shape or not bool((key_scales > 0).all()):
            raise ValueError(
                f"key_scales must be positive with shape {tuple(self.key_scales.shape)}"
            )
        self.key_scales = key_scales.to(self.key_scales.device, torch.float32)

    @property
    def bytes_per_block(self) -> int:
        """Codes plus FP16 scales, keys and values, every layer: 101,376 B for Qwen in INT8."""
        codes = self.k[:, 0].numel() * self.k.element_size()  # one block in every layer
        scales = self.k_scale[:, 0].numel() * self.k_scale.element_size()
        return 2 * (codes + scales)  # K and V

    def write(self, layer, k, v, slot_mapping, check: bool = False) -> None:
        k = k.float() / self.key_scales[layer]  # channels evened out before quantizing
        for x, store, scales in ((k, self.k, self.k_scale), (v, self.v, self.v_scale)):
            q, scale = self._quantize(x)
            store[layer].flatten(0, 1)[slot_mapping] = q  # [blocks * block_size, heads, ...]
            scales[layer].flatten(0, 1)[slot_mapping] = scale

    def gather(self, layer, block_table, seq_len):
        out = []
        for store, scales in ((self.k, self.k_scale), (self.v, self.v_scale)):
            q = store[layer][block_table].flatten(0, 1)[:seq_len]
            s = scales[layer][block_table].flatten(0, 1)[:seq_len]
            out.append(self._dequantize(q, s))
        return (out[0] * self.key_scales[layer]).to(self.dtype), out[1].to(self.dtype)

    def gather_batch(self, layer, tables, max_len):
        out = []
        for store, scales in ((self.k, self.k_scale), (self.v, self.v_scale)):
            q = store[layer][tables].flatten(1, 2)[:, :max_len]
            s = scales[layer][tables].flatten(1, 2)[:, :max_len]
            out.append(self._dequantize(q, s))
        return (out[0] * self.key_scales[layer]).to(self.dtype), out[1].to(self.dtype)


class Int4PagedKVPool(Int8PagedKVPool):
    """4-bit codes, two per byte, with one FP16 scale per group of 32 values.

    Codes are -7..7 (scale = max |x| / 7), stored as code + 8 (1..15) in one 4-bit nibble:
    byte = low | high << 4. Groups of 32 instead of 64 halve how far one outlier reaches.
    Qwen: 3,072 bytes of codes + 192 scales x 2 B = 3,456 B per token (3.56x fewer than FP16).
    """

    GROUP = 32

    def _allocate(self, shape: tuple[int, ...], device) -> None:
        *lead, head_dim = shape
        self.group = min(self.GROUP, head_dim)  # tiny test models have head_dim 16
        if head_dim % self.group or head_dim % 2:
            raise ValueError(f"head_dim {head_dim} must be even and a multiple of {self.group}")
        codes, groups = (*lead, head_dim // 2), (*lead, head_dim // self.group)
        self.k = torch.zeros(codes, dtype=torch.uint8, device=device)
        self.v = torch.zeros(codes, dtype=torch.uint8, device=device)
        self.k_scale = torch.zeros(groups, dtype=torch.float16, device=device)
        self.v_scale = torch.zeros(groups, dtype=torch.float16, device=device)

    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = x.float().unflatten(-1, (-1, self.group))  # [..., d] -> [..., d / 32, 32]
        q, scale = quantize_symmetric(groups, levels=7)
        return pack_int4(q.flatten(-2)), scale

    def _dequantize(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        groups = unpack_int4(q).unflatten(-1, (-1, self.group)).float()
        return (groups * scale.float().unsqueeze(-1)).flatten(-2)


def quantize_symmetric(x: torch.Tensor, levels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax over the last dim onto -levels..levels: int8 codes and FP16 scales."""
    scale = (x.abs().amax(dim=-1).float() / levels).clamp(min=1e-5)  # all-zero group: no 0/0
    scale = scale.to(torch.float16).float()  # quantize with the scale exactly as it is stored
    q = torch.round(x.float() / scale.unsqueeze(-1)).clamp(-levels, levels).to(torch.int8)
    return q, scale.to(torch.float16)


def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 codes -7..7 [..., d] -> uint8 [..., d / 2]: two codes per byte, +8 so both fit 0..15."""
    u = (q + 8).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """The inverse of pack_int4: uint8 [..., d / 2] -> int8 codes [..., d]."""
    low, high = (packed & 0x0F).to(torch.int8) - 8, (packed >> 4).to(torch.int8) - 8
    return torch.stack((low, high), dim=-1).flatten(-2)  # interleave back: low, high, low, ...


def quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric absmax quantization over the last dim: [..., d] -> int8 [..., d], scale [...]."""
    return quantize_symmetric(x, levels=127)


def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scale.float().unsqueeze(-1)).to(dtype)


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
