import pytest

from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stats import preemption_metrics
from folio.interfaces import SamplingParams, Sequence


def test_recomputed_tokens_exact():
    sched = ContinuousScheduler(block_manager=BlockManager(100, 16, watermark=0.0))
    seq = Sequence("r", prompt_token_ids=list(range(20)), sampling_params=SamplingParams())
    sched.add(seq)
    sched.schedule()  # admitted
    for _ in range(10):
        seq.append_token(1)
    sched._preempt(seq)  # 20 prompt + 10 output tokens must be prefilled again
    assert seq.recomputed_tokens == 30
    sched.schedule()  # resumed
    for _ in range(15):
        seq.append_token(1)
    sched._preempt(seq)  # now 20 + 25
    assert seq.recomputed_tokens == 30 + 45
    assert seq.num_preemptions == 2


def serve(num_blocks: int, workload) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    engine = LLMEngine(
        FakeModelRunner(vocab_size=256), scheduler=ContinuousScheduler(block_manager=bm)
    )
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    while engine.has_unfinished():
        engine.step()
    return engine


def test_metrics_fraction(workload_8):
    engine = serve(13, workload_8)
    m = preemption_metrics(engine)
    seqs = engine.seqs.values()
    prompt = sum(s.num_prompt_tokens for s in seqs)
    generated = sum(s.num_output_tokens for s in seqs)
    assert m["total_preemptions"] == engine.stats()["preemptions"] > 0
    assert m["recomputed_tokens"] == engine.stats()["recomputed_tokens"] > 0
    expected = m["recomputed_tokens"] / (prompt + generated + m["recomputed_tokens"])
    assert m["recompute_fraction"] == pytest.approx(expected)
    assert m["preemptions_per_1k_tokens"] == pytest.approx(
        1000 * m["total_preemptions"] / generated
    )


def test_no_preemption_zero(workload_8):
    m = preemption_metrics(serve(1_000, workload_8))
    assert m == {
        "total_preemptions": 0,
        "recomputed_tokens": 0,
        "preemptions_per_1k_tokens": 0.0,
        "recompute_fraction": 0.0,
    }
