"""KV-cache memory arithmetic shared by every track.

Every memory number in Folio comes from these three functions: how many bytes
one token's keys and values take, and how many 16-token blocks fit in a budget.
"""

from __future__ import annotations

from typing import Any

# Bytes needed to store one number at each precision Folio supports.
FP16 = 2.0
INT8 = 1.0
INT4 = 0.5


def head_dim(cfg: dict[str, Any]) -> int:
    """Width of one attention head: hidden_size / num_attention_heads (896 / 14 = 64)."""
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    if hidden % heads != 0:
        raise ValueError(f"hidden_size {hidden} is not divisible by {heads} heads")
    return hidden // heads


def kv_bytes_per_token(
    cfg: dict[str, Any], bytes_per_elem: float = FP16, scale_bytes: int = 0
) -> int:
    """Bytes of KV cache one token needs across the whole model.

    scale_bytes: bytes of quantization scale stored per (layer, K or V, KV head),
    e.g. 2 for one FP16 scale. Zero for the unquantized FP16 cache.
    """
    layers = cfg["num_hidden_layers"]
    kv_heads = cfg["num_key_value_heads"]
    values = 2 * layers * kv_heads * head_dim(cfg)  # K and V, in every layer, for every KV head
    scales = 2 * layers * kv_heads * scale_bytes  # one scale per K/V head per layer
    total = values * bytes_per_elem + scales
    if total != int(total):
        raise ValueError(f"{total} bytes per token is not a whole number")
    return int(total)


def blocks_for_budget(kv_budget_bytes: int, bytes_per_token: int, block_size: int = 16) -> int:
    """How many whole KV blocks of block_size tokens fit in kv_budget_bytes."""
    if kv_budget_bytes < 0:
        raise ValueError("the KV budget can't be negative")
    block_bytes = block_size * bytes_per_token
    return kv_budget_bytes // block_bytes


def bytes_per_decode_step(weight_bytes: int, context_tokens: int, kv_bytes_per_tok: int) -> int:
    """Bytes one decode step must read: every weight once, plus the whole KV cache so far."""
    return weight_bytes + context_tokens * kv_bytes_per_tok
