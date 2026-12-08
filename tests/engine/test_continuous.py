from conftest import MAX_TOKENS_8

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.sim import simulate
from folio.interfaces import SamplingParams


def run_counting_steps(engine: LLMEngine) -> tuple[int, dict[str, int]]:
    step, completion = 0, {}
    while engine.has_unfinished():
        step += 1
        for out in engine.step():
            if out.finished:
                completion[out.request_id] = step
    return step, completion


def test_matches_simulator(fake_runner, workload_8):
    sched = ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000)
    engine = LLMEngine(fake_runner, scheduler=sched)
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    steps, completion = run_counting_steps(engine)
    expected = simulate(MAX_TOKENS_8, 4, "continuous")
    assert steps == expected.total_steps == 204
    assert [completion[f"r{i}"] for i in range(8)] == expected.completion_step


def test_token_budget_splits_admissions(fake_runner):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(4, max_num_batched_tokens=10))
    for i in range(3):
        engine.add_request(f"r{i}", list(range(1, 7)), SamplingParams(max_tokens=5))
    for _ in range(3):
        engine.step()
    prefills = [[s.request_id for s in sched.seqs] for sched in fake_runner.history]
    assert prefills == [["r0"], ["r1"], ["r2"]]  # 6 + 6 > 10, so one newcomer per step


def test_oversized_prompt_alone(fake_runner):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(4, max_num_batched_tokens=10))
    engine.add_request("big", list(range(1, 51)), SamplingParams(max_tokens=2))
    steps, completion = run_counting_steps(engine)
    assert completion == {"big": 2}
    assert fake_runner.history[0].num_batched_tokens == 50
