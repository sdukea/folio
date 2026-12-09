"""Build a paged engine whose KV pool and block manager agree on one block count."""

from __future__ import annotations

from folio.engine.block_manager import BlockManager
from folio.engine.blocks import BLOCK_SIZE
from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
from folio.utils.memory import blocks_for_budget


def kv_bytes_per_token(model: Qwen2ForCausalLM) -> int:
    """K and V, every layer, every KV head, in the model's own dtype: 12,288 B for Qwen FP16."""
    c = model.cfg
    elem = model.model.embed_tokens.weight.element_size()
    return 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * elem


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
) -> LLMEngine:
    """The paged runner, Track B's block manager and the continuous scheduler, wired together.

    The block count is computed once here, so the pool can never be smaller than what the
    block manager hands out (a block id past the pool's end would write out of bounds).
    """
    num_blocks = blocks_for_budget(kv_budget_bytes, kv_bytes_per_token(model), block_size)
    if num_blocks < 1:
        raise ValueError(f"a KV budget of {kv_budget_bytes:,} bytes holds no KV block")
    runner = PagedRunner(model, num_blocks, block_size, allocate=False)
    block_manager = BlockManager(
        num_blocks, block_size, watermark=watermark, mode=kv_mode, max_model_len=max_model_len
    )
    assert runner.pool.num_blocks == block_manager.allocator.num_blocks
    scheduler = ContinuousScheduler(
        max_num_seqs, max_num_batched_tokens, block_manager=block_manager
    )
    return LLMEngine(
        runner,
        scheduler=scheduler,
        tokenizer=tokenizer,
        max_model_len=max_model_len,
        max_waiting=max_waiting,
    )
