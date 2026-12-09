"""Build a paged engine whose KV pool and block manager agree on one block count."""

from __future__ import annotations

import torch

from folio.engine.block_manager import BlockManager
from folio.engine.blocks import BLOCK_SIZE
from folio.engine.engine import LLMEngine
from folio.engine.policy import FCFS, SJF
from folio.engine.scheduler import ContinuousScheduler
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
from folio.utils.memory import blocks_for_budget


def kv_bytes_per_token(model: Qwen2ForCausalLM, kv_dtype: str = "auto") -> int:
    """K and V, every layer, every KV head: 12,288 B for Qwen in FP16.

    kv_dtype="int8": 1 byte per value plus one 2-byte scale per head: 6,336 B for Qwen.
    kv_dtype="int4": half a byte per value plus a 2-byte scale per 32 values: 3,456 B for Qwen.
    """
    c = model.cfg
    heads = 2 * c.num_hidden_layers * c.num_key_value_heads  # K and V, every layer
    if kv_dtype == "int8":
        return heads * (c.head_dim * 1 + 2)
    if kv_dtype == "int4":
        group = min(32, c.head_dim)  # as Int4PagedKVPool chooses it
        return heads * (c.head_dim // 2 + 2 * (c.head_dim // group))
    return heads * c.head_dim * model.model.embed_tokens.weight.element_size()


def build_paged_engine(
    model: Qwen2ForCausalLM,
    tokenizer=None,
    *,
    kv_budget_bytes: int,
    block_size: int = BLOCK_SIZE,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 4096,
    watermark: float = 0.01,
    max_model_len: int | None = None,
    max_waiting: int | None = None,
    kv_mode: str = "paged",
    kv_dtype: str = "auto",
    queue_policy: FCFS | SJF | None = None,
    key_scales: torch.Tensor | None = None,
) -> LLMEngine:
    """The paged runner, Track B's block manager and the continuous scheduler, wired together.

    The block count is computed once here, so the pool can never be smaller than what the
    block manager hands out (a block id past the pool's end would write out of bounds).
    """
    per_token = kv_bytes_per_token(model, kv_dtype)
    num_blocks = blocks_for_budget(kv_budget_bytes, per_token, block_size)
    if num_blocks < 1:
        raise ValueError(f"a KV budget of {kv_budget_bytes:,} bytes holds no KV block")
    runner = PagedRunner(
        model, num_blocks, block_size, allocate=False, kv_dtype=kv_dtype, key_scales=key_scales
    )
    block_manager = BlockManager(
        num_blocks, block_size, watermark=watermark, mode=kv_mode, max_model_len=max_model_len
    )
    assert runner.pool.num_blocks == block_manager.allocator.num_blocks
    assert runner.pool.bytes_per_block == block_size * per_token  # the pool costs what we planned
    scheduler = ContinuousScheduler(
        max_num_seqs, max_num_batched_tokens, block_manager=block_manager, queue_policy=queue_policy
    )
    return LLMEngine(
        runner,
        scheduler=scheduler,
        tokenizer=tokenizer,
        max_model_len=max_model_len,
        max_waiting=max_waiting,
    )
