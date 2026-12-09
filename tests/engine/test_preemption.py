from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams, SequenceStatus
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def fake_engine(num_blocks: int, max_num_seqs: int = 8) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    scheduler = ContinuousScheduler(max_num_seqs=max_num_seqs, block_manager=bm)
    return LLMEngine(FakeModelRunner(vocab_size=256, check_tables=True), scheduler=scheduler)


def serve(engine: LLMEngine, workload) -> tuple[dict, dict]:
    """Run a workload to the end; return each request's tokens and its streamed text."""
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    text = {rid: "" for rid, _, _ in workload}
    while engine.has_unfinished():
        for out in engine.step():
            text[out.request_id] += out.delta_text
        engine.scheduler.block_manager.allocator.check()  # no block lost or doubled, ever
    return {r: s.output_token_ids for r, s in engine.seqs.items()}, text


def test_preemption_invisible_fake(workload_8):
    small = fake_engine(13)  # exactly what the longest request (204 tokens) needs alone
    tokens, text = serve(small, workload_8)
    big_tokens, big_text = serve(fake_engine(1_000), workload_8)
    assert small.stats()["preemptions"] > 0
    assert tokens == big_tokens
    assert text == big_text  # nothing streamed twice after a resume


def test_preemption_invisible_tiny_model():
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    model.eval()
    block = 16 * kv_bytes_per_token(model)
    workload = [
        (f"r{i}", [i + 1] * (10 + 7 * i), SamplingParams(temperature=0, max_tokens=40))
        for i in range(4)
    ]
    small = build_paged_engine(model, kv_budget_bytes=6 * block, watermark=0.0)
    big = build_paged_engine(model, kv_budget_bytes=64 * block)
    tokens, _ = serve(small, workload)
    assert small.stats()["preemptions"] > 0
    assert tokens == serve(big, workload)[0]


def test_victim_is_newest():
    engine = fake_engine(3)
    for rid in ("r1", "r2", "r3"):
        engine.add_request(rid, list(range(16)), SamplingParams(max_tokens=10))
    engine.step()  # prefill: one full block each, so all three need a block for token 17
    sched = engine.scheduler.schedule()
    assert [s.request_id for s in sched.preempted] == ["r3", "r2"]
    assert [s.request_id for s in sched.seqs] == ["r1"]
    assert [s.request_id for s in engine.scheduler.waiting] == ["r2", "r3"]  # admission order
    assert engine.seqs["r3"].status == SequenceStatus.PREEMPTED
    assert engine.seqs["r3"].num_preemptions == 1


def test_resume_before_newcomers():
    engine = fake_engine(2)
    engine.add_request("r1", list(range(16)), SamplingParams(max_tokens=10))
    engine.add_request("r2", list(range(16)), SamplingParams(max_tokens=10))
    engine.step()  # both prefilled, both blocks used
    engine.add_request("r3", [1, 2], SamplingParams(max_tokens=2))  # a newcomer
    engine.step()  # r2 is preempted so r1 can grow
    assert [s.request_id for s in engine.scheduler.waiting] == ["r2", "r3"]
    admitted = []
    while engine.has_unfinished():
        engine.step()
        admitted += [r for r in engine.timeline[-1].request_ids if r not in admitted]
    assert admitted.index("r2") < admitted.index("r3")


def test_preemptions_in_timeline():
    engine = fake_engine(2)
    for rid in ("r1", "r2"):
        engine.add_request(rid, list(range(16)), SamplingParams(max_tokens=4))
    while engine.has_unfinished():
        engine.step()
    assert ("r2",) in [r.preempted for r in engine.timeline]
