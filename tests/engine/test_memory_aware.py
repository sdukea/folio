import pytest

from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, RequestTooLarge
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams


def make_engine(num_blocks: int, max_num_seqs: int = 8):
    bm = BlockManager(num_blocks, block_size=16, watermark=0.0)
    sched = ContinuousScheduler(max_num_seqs=max_num_seqs, block_manager=bm)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    return LLMEngine(runner, scheduler=sched), bm, sched


def run(engine, sched) -> int:
    """Run to the end; return the most requests that were ever running at once."""
    most = 0
    while engine.has_unfinished():
        engine.step()
        most = max(most, len(sched.running))
    return most


def test_big_pool_all_complete_and_blocks_return(workload_8):
    engine, bm, sched = make_engine(num_blocks=200)
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    run(engine, sched)  # check_tables=True: every step's tables covered every token
    for rid, _, params in workload_8:
        assert engine.seqs[rid].num_output_tokens == params.max_tokens
    assert bm.num_free_blocks == 200
    bm.allocator.check()


def test_memory_limits_concurrency():
    engine, bm, sched = make_engine(num_blocks=10)  # 64-token prompts take 4 blocks each
    for i in range(4):
        engine.add_request(f"r{i}", list(range(64)), SamplingParams(max_tokens=8))
    assert run(engine, sched) == 2  # a third prompt never fits next to two others
    assert all(s.num_output_tokens == 8 for s in engine.seqs.values())
    assert bm.num_free_blocks == 10


def test_out_of_blocks_preempts():
    engine, bm, sched = make_engine(num_blocks=2)
    for i in range(2):
        engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))
    run(engine, sched)  # both need a second block at token 17, and none is free
    assert [engine.seqs[f"r{i}"].num_preemptions for i in range(2)] == [0, 1]  # r1 is newer
    assert all(s.num_output_tokens == 16 for s in engine.seqs.values())
    bm.allocator.check()
    assert bm.num_free_blocks == 2


def test_too_big_to_ever_fit():
    engine, _, sched = make_engine(num_blocks=2)
    with pytest.raises(RequestTooLarge):  # since Week 7, rejected before it is ever queued
        engine.add_request("huge", list(range(100)), SamplingParams(max_tokens=1))
