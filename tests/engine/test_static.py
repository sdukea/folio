from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import StaticBatchScheduler
from folio.interfaces import SamplingParams


def make_engine(batch: int = 4):
    runner, sched = FakeModelRunner(), StaticBatchScheduler(max_batch_size=batch)
    return LLMEngine(runner, scheduler=sched), runner, sched


def run(engine) -> int:
    steps = 0
    while engine.has_unfinished():
        engine.step()
        steps += 1
    return steps


def test_static_example_utilization():
    engine, _, sched = make_engine()
    for i, m in enumerate([20, 50, 200, 30]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    assert run(engine) == 200  # the group lasts as long as its longest request
    assert sched.utilization == 300 / 800


def test_late_arrival_waits():
    engine, runner, _ = make_engine()
    for i, m in enumerate([20, 50, 200, 30]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    engine.step()
    engine.add_request("r4", [1], SamplingParams(max_tokens=1))
    run(engine)
    first_r4 = next(i for i, s in enumerate(runner.history) if s.seqs[0].request_id == "r4")
    assert first_r4 + 1 == 201  # r4 starts only after the whole first group


def test_batch_prefill_tokens():
    engine, runner, _ = make_engine()
    for i, n in enumerate([3, 5, 7]):
        engine.add_request(f"r{i}", list(range(n)), SamplingParams(max_tokens=2))
    engine.step()
    first = runner.history[0]
    assert first.is_prefill and first.num_batched_tokens == 15 and len(first.seqs) == 3


def test_group_order():
    engine, runner, _ = make_engine()
    for i in range(8):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=2))
    run(engine)
    prefills = [[s.request_id for s in sched.seqs] for sched in runner.history if sched.is_prefill]
    assert prefills == [["r0", "r1", "r2", "r3"], ["r4", "r5", "r6", "r7"]]
