import random

import pytest
from conftest import MAX_TOKENS_8

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler, FIFOScheduler, StaticBatchScheduler
from folio.engine.sim import simulate
from folio.interfaces import SamplingParams


def run(scheduler, max_tokens: list[int]) -> dict:
    """Run one request per entry; return steps, completion steps and the engine."""
    engine = LLMEngine(FakeModelRunner(), scheduler=scheduler)
    for i, m in enumerate(max_tokens):
        engine.add_request(f"r{i}", [1, 2, 3, 4], SamplingParams(max_tokens=m))
    steps, done = 0, {}
    while engine.has_unfinished():
        steps += 1
        for out in engine.step():
            if out.finished:
                done[out.request_id] = steps
    completion = [done[f"r{i}"] for i in range(len(max_tokens))]
    return {"steps": steps, "mean": sum(completion) / len(completion), "engine": engine}


def test_scheduler_table():
    fifo = run(FIFOScheduler(), MAX_TOKENS_8)
    static_sched = StaticBatchScheduler(max_batch_size=4)
    static = run(static_sched, MAX_TOKENS_8)
    cont = run(ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000), MAX_TOKENS_8)
    print(f"\n{'policy':<12}{'steps':>7}{'mean completion':>17}")
    for name, r in (("fifo", fifo), ("static", static), ("continuous", cont)):
        print(f"{name:<12}{r['steps']:>7}{r['mean']:>17.3f}")
    assert fifo["steps"] == 435
    assert (static["steps"], static["mean"]) == (260, 154.375)
    assert round(static_sched.utilization, 3) == 0.418
    assert (cont["steps"], cont["mean"]) == (204, 74.0)


def random_workload(seed: int, n_min: int = 8, n_max: int = 20, max_len: int = 200) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, max_len) for _ in range(rng.randint(n_min, n_max))]


@pytest.mark.parametrize("seed", range(50))
def test_random_workloads(seed):
    lengths = random_workload(seed)
    result = run(ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000), lengths)
    for i, m in enumerate(lengths):
        assert result["engine"].seqs[f"r{i}"].num_output_tokens == m  # every token, exactly
    expected = simulate(lengths, 4, "continuous")
    assert result["steps"] == expected.total_steps  # the engine behaves like the spec
    assert expected.mean_completion <= simulate(lengths, 4, "static").mean_completion
