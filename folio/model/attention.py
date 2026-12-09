"""Grouped-query attention for Qwen2 (one sequence at a time for now)."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.profiler import record_function

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.store import SeqCacheStore
from folio.interfaces import AttnMetadata
from folio.model.config import ModelConfig
from folio.model.masks import packed_causal_mask
from folio.model.rope import apply_rotary


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[T, Hkv, d] -> [T, Hkv * n_rep, d], grouped: KV head i serves n_rep query heads in a row."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)


def causal_mask_from_positions(positions: torch.Tensor, total: int) -> torch.Tensor:
    """[T_new, total] bool: True where key s comes after query t's position (blocked).

    A prefill (positions 0..T-1) gives the usual upper triangle; a single decode token at the
    last position may see every key, so its row is all False.
    """
    keys = torch.arange(total, device=positions.device)
    return keys[None, :] > positions[:, None]


class Qwen2Attention(nn.Module):
    """Q, K and V projections, RoPE, grouped heads and the causal mask."""

    def __init__(self, cfg: ModelConfig, impl: str = "sdpa") -> None:
        super().__init__()
        if impl not in ("einsum", "sdpa"):
            raise ValueError(f"impl must be 'einsum' or 'sdpa', got {impl!r}")
        self.impl = impl
        self.hq, self.hkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.hq * self.d, bias=True)
        self.k_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.v_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.o_proj = nn.Linear(self.hq * self.d, h, bias=False)

    def core(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] -> every head's output side by side, [T, Hq * d], before o_proj.

        With a cache, the new keys and values are stored at their positions, and attention
        reads every key from position 0 to the newest one.
        """
        seq_len = x.shape[0]
        q = self.q_proj(x).view(seq_len, self.hq, self.d)
        k = self.k_proj(x).view(seq_len, self.hkv, self.d)
        v = self.v_proj(x).view(seq_len, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)
        mask = None  # None means the plain causal triangle
        if cache is not None:
            cache.write(layer_idx, k, v, start=int(positions[0]))
            total = int(positions[-1]) + 1
            k, v = cache.read(layer_idx, total)  # every key and value so far
            mask = causal_mask_from_positions(positions, total)
        k = repeat_kv(k, self.hq // self.hkv)  # now one K and V per query head
        v = repeat_kv(v, self.hq // self.hkv)
        if self.impl == "sdpa":
            out = self._sdpa(q, k, v, mask)
        else:
            out = self._einsum(q, k, v, mask)
        return out.reshape(seq_len, self.hq * self.d)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] -> [T, hidden]: attention, then the output projection."""
        return self.o_proj(self.core(x, cos, sin, cache, layer_idx, positions))

    def forward_packed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore | None = None,
        request_ids: list[str] | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
        """Attention for a packed batch, x: [T, hidden] -> [T, hidden].

        Prefill: several prompts in one row; the mask keeps each sequence to itself.
        Decode: one new token per sequence, each attending to its own cached history.
        With a store, every sequence's new keys and values are saved in its own cache.
        """
        total = x.shape[0]
        q = self.q_proj(x).view(total, self.hq, self.d)
        k = self.k_proj(x).view(total, self.hkv, self.d)
        v = self.v_proj(x).view(total, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)  # cos/sin follow each token's own position
        if store is not None:
            with record_function("folio.kv_write"):
                store.write(layer_idx, k, v, meta, request_ids)
        if meta.is_prefill:
            k = repeat_kv(k, self.hq // self.hkv)
            v = repeat_kv(v, self.hq // self.hkv)
            allowed = packed_causal_mask(meta.query_lens, self._positions(meta, x.device))
            out = self._sdpa(q, k, v, ~allowed)  # our masks mark blocked positions with True
        else:
            out = self._decode_packed(q, meta, store, request_ids, layer_idx)
        return self.o_proj(out.reshape(total, self.hq * self.d))

    def _decode_packed(
        self,
        q: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """Each sequence's one query attends to that sequence's whole cache. q: [N, Hq, d]."""
        if hasattr(store, "read_batch"):  # the paged store: all sequences in one call
            return self._decode_batched(q, meta, store, layer_idx)
        outs = []
        for i, rid in enumerate(request_ids):
            length = int(meta.seq_lens[i])
            with record_function("folio.kv_read"):
                k, v = store.read(layer_idx, rid, length)  # every key so far, with the new one
            with record_function("folio.repeat_kv"):
                k = repeat_kv(k, self.hq // self.hkv)
                v = repeat_kv(v, self.hq // self.hkv)
            see_all = torch.zeros(1, length, dtype=torch.bool, device=q.device)  # nothing blocked
            with record_function("folio.decode_sdpa"):
                outs.append(self._sdpa(q[i : i + 1], k, v, see_all))
        return torch.cat(outs)

    def _decode_batched(
        self, q: torch.Tensor, meta: AttnMetadata, store, layer_idx: int
    ) -> torch.Tensor:
        """Decode attention for the whole batch: one gather and one SDPA call per layer.

        Sequences have different lengths, so keys are padded to the longest and a mask hides
        the padding. enable_gqa lets SDPA share each KV head with its 7 query heads, so the
        repeat_kv copy is gone. A-W7-D3's profile found these two costs (~35% of a step).
        """
        seq_lens = meta.seq_lens.to(q.device)
        max_len = int(seq_lens.max())
        with record_function("folio.kv_read"):
            k, v = store.read_batch(layer_idx, max_len)  # [N, S, Hkv, d]
        positions = torch.arange(max_len, device=q.device)
        allowed = positions[None, :] < seq_lens[:, None]  # [N, S]: True for real keys
        with record_function("folio.decode_sdpa"):
            out = F.scaled_dot_product_attention(
                q.unsqueeze(2),  # [N, Hq, 1, d]: one query per sequence
                k.transpose(1, 2),  # [N, Hkv, S, d]
                v.transpose(1, 2),
                attn_mask=allowed[:, None, None, :],  # broadcast over heads and the query
                enable_gqa=True,
            )
        return out.squeeze(2)  # [N, Hq, d]

    @staticmethod
    def _positions(meta: AttnMetadata, device: torch.device) -> torch.Tensor:
        """Each token's position in its own sequence, rebuilt from the query lengths."""
        lens = meta.query_lens.long().tolist()
        return torch.cat([torch.arange(n, device=device) for n in lens])

    def _einsum(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """The readable version: every step written out. q: [T, Hq, d], k and v: [S, Hq, d]."""
        if mask is None:
            mask = causal_mask_from_positions(torch.arange(q.shape[0], device=q.device), k.shape[0])
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, S]
        scores = scores.masked_fill(mask, float("-inf"))  # mask [T, S] applies to every head
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # softmax in float32, like HF
        return torch.einsum("hts,shd->thd", weights, v)

    def _sdpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """PyTorch's fused attention: same maths, much faster. Wants [heads, T, d]."""
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        if mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # SDPA's boolean mask means "may attend", the opposite of ours
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
        return out.transpose(0, 1)
