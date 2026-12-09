"""Random workloads on tiny pools: the block manager's promises must hold after every step."""

import logging
import random

import pytest

from folio.engine import scheduler
from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, RequestTooLarge
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams


def check_all_invariants(engine: LLMEngine) -> None:
    bm = engine.scheduler.block_manager
    bm.allocator.check()  # conservation: free + allocated == all blocks, none twice
    owned = [b for table in bm.tables.values() for b in table.blocks]
    assert len(owned) == len(set(owned)) == bm.allocator.num_allocated  # one owner per block
    for seq in engine.scheduler.running:  # coverage: the last step's tokens all had a slot
        assert len(seq.block_table) * bm.block_size >= seq.num_tokens - 1
    for seq in engine.scheduler.waiting:
        assert seq.request_id not in bm.tables  # waiting (or preempted) sequences hold nothing


def random_workload(seed: int) -> tuple[list[tuple[list[int], int, int]], int]:
    """(prompt, max_tokens, arrival step) for 3-10 requests, and a pool of 6-20 blocks."""
    rng = random.Random(seed)
    requests = [
        ([rng.randrange(256) for _ in range(rng.randint(1, 40))], rng.randint(1, 60),
         rng.randint(0, 30))
        for _ in range(rng.randint(3, 10))
    ]  # fmt: skip
    return requests, rng.randint(6, 20)


def serve(requests, num_blocks: int, check: bool) -> dict[str, list[int]]:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(block_manager=bm))
    total = sum(len(p) + m for p, m, _ in requests)
    step = 0
    while engine.has_unfinished() or step <= max(a for _, _, a in requests):
        for i, (prompt, max_tokens, arrival) in enumerate(requests):
            if arrival == step:
                try:
                    engine.add_request(f"r{i}", prompt, SamplingParams(max_tokens=max_tokens))
                except RequestTooLarge:
                    pass  # can never fit this pool; the big-pool run skips it too
        engine.step()
        if check:
            check_all_invariants(engine)
        step += 1
        assert step <= 50 * total, "no progress: the engine is stuck (livelock?)"
    return {rid: s.output_token_ids for rid, s in engine.seqs.items()}


@pytest.mark.parametrize("seed", range(100))
def test_random_workloads_hold_invariants(seed):
    requests, num_blocks = random_workload(seed)
    small = serve(requests, num_blocks, check=True)
    big = serve(requests, 10_000, check=False)
    assert small == {rid: big[rid] for rid in small}  # same tokens, however often preempted


def test_preemption_warning(caplog, monkeypatch):
    monkeypatch.setattr(scheduler, "PREEMPTION_WARN", 3)  # a lower bar keeps the test short
    requests = [(list(range(10)), 80, 0) for _ in range(8)]  # 8 growing requests, 6 blocks
    with caplog.at_level(logging.WARNING, logger="folio.scheduler"):
        serve(requests, 6, check=True)
    assert "preemptions in the last" in caplog.text


def test_no_warning_when_memory_is_enough(caplog):
    requests = [(list(range(10)), 80, 0) for _ in range(8)]
    with caplog.at_level(logging.WARNING, logger="folio.scheduler"):
        serve(requests, 100, check=True)
    assert caplog.text == ""
