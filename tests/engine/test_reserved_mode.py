import pytest

from folio.bench.memcap import predict_max_users
from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, RequestTooLarge
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def fake_engine(mode: str, num_blocks: int = 16, max_model_len: int = 64) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0, mode=mode, max_model_len=max_model_len)
    scheduler = ContinuousScheduler(max_num_seqs=32, block_manager=bm)
    return LLMEngine(FakeModelRunner(vocab_size=256, check_tables=True), scheduler=scheduler)


def peak_running(engine: LLMEngine) -> int:
    peak = 0
    while engine.has_unfinished():
        engine.step()
        peak = max(peak, len(engine.scheduler.running))
    return peak


def test_reserved_allocates_once():
    engine = fake_engine("reserved", max_model_len=64)
    engine.add_request("r", list(range(10)), SamplingParams(max_tokens=40))
    engine.step()  # prefill: 4 blocks for 64 tokens, though the prompt needs only 1
    bm = engine.scheduler.block_manager
    assert bm.allocator.num_allocated == 4
    while engine.has_unfinished():
        engine.step()
        if engine.has_unfinished():
            assert bm.allocator.num_allocated == 4  # never grows during 40 decode steps
    assert bm.allocator.num_allocated == 0


def test_reserved_concurrency():
    # 16 blocks; each request ends at 32 tokens (16 prompt + 16 output) = 2 blocks.
    # 8 requests: paged runs all of them together; reserved only 4 at a time.
    # (More than 8 in paged mode would run out of blocks mid-decode: B-W7-D3's preemption.)
    for mode, expected in [("reserved", 4), ("paged", 8)]:
        engine = fake_engine(mode)
        for i in range(8):
            engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))
        assert peak_running(engine) == expected
        assert expected == predict_max_users(16, 32, mode, max_model_len=64)


def test_reserved_rejects_overflow():
    engine = build_paged_engine(
        tiny_model(), kv_budget_bytes=10**6, kv_mode="reserved", max_model_len=64
    )
    with pytest.raises(RequestTooLarge, match="max_model_len"):
        engine.add_request("r", list(range(40)), SamplingParams(max_tokens=30))  # 70 > 64


def test_reserved_needs_max_model_len():
    with pytest.raises(ValueError, match="max_model_len"):
        BlockManager(16, mode="reserved")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_modes_same_outputs():
    model = tiny_model()
    budget = 48 * 16 * kv_bytes_per_token(model)
    outputs = {}
    for mode in ("paged", "reserved"):
        engine = build_paged_engine(model, kv_budget_bytes=budget, kv_mode=mode, max_model_len=64)
        for i, (n, m) in enumerate([(3, 20), (17, 15), (30, 30)]):
            engine.add_request(f"r{i}", list(range(1, n + 1)), SamplingParams(0, max_tokens=m))
        while engine.has_unfinished():
            engine.step()
        outputs[mode] = {rid: s.output_token_ids for rid, s in engine.seqs.items()}
    assert outputs["paged"] == outputs["reserved"]
