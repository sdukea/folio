import pytest

from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_block_counts_agree():
    model = tiny_model()
    block_bytes = 16 * kv_bytes_per_token(model)  # 16 tokens x 512 B (float32 tiny model)
    engine = build_paged_engine(model, kv_budget_bytes=10 * block_bytes + 100)
    bm = engine.scheduler.block_manager
    assert engine.runner.pool.num_blocks == bm.allocator.num_blocks == 10


def test_budget_too_small():
    with pytest.raises(ValueError, match="no KV block"):
        build_paged_engine(tiny_model(), kv_budget_bytes=100)


def test_paged_engine_drains():
    model = tiny_model()
    engine = build_paged_engine(model, kv_budget_bytes=64 * 16 * kv_bytes_per_token(model))
    lengths = [5, 12, 3, 20, 8]
    for i, n in enumerate(lengths[:3]):
        engine.add_request(f"r{i}", list(range(1, 4 + 6 * i)), SamplingParams(0, max_tokens=n))
    step = 0
    while engine.has_unfinished() or step < 3:
        if step == 2:  # two requests arrive while the others are decoding
            for i in (3, 4):
                engine.add_request(
                    f"r{i}", [7] * (10 + i), SamplingParams(0, max_tokens=lengths[i])
                )
        engine.step()
        step += 1
    assert [engine.seqs[f"r{i}"].num_output_tokens for i in range(5)] == lengths
    assert engine.scheduler.block_manager.num_free_blocks == 64


def test_runner_never_allocates():
    runner = PagedRunner(tiny_model(), num_blocks=8, allocate=False)
    assert runner.allocator is None
    seq = Sequence("r0", prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams(0))
    with pytest.raises(RuntimeError, match="block manager must allocate"):
        runner.execute(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=3))
