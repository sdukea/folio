from folio.engine.engine import LLMEngine
from folio.engine.scheduler import FIFOScheduler, StaticBatchScheduler


def run_and_measure(engine: LLMEngine, workload) -> dict:
    """Run the workload; return total steps and the step on which each request finished."""
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    steps, done_at = 0, {}
    while engine.has_unfinished():
        steps += 1
        for out in engine.step():
            if out.finished:
                done_at[out.request_id] = steps
    completion = [done_at[rid] for rid, _, _ in workload]
    return {"steps": steps, "completion": completion, "mean": sum(completion) / len(completion)}


def test_static_workload8_numbers(fake_runner, workload_8):
    sched = StaticBatchScheduler(max_batch_size=4)
    result = run_and_measure(LLMEngine(fake_runner, scheduler=sched), workload_8)
    assert result["steps"] == 260  # 200 (first group's longest) + 60 (second group's)
    assert result["completion"] == [20, 50, 200, 30, 240, 210, 260, 225]
    assert result["mean"] == 154.375
    assert round(sched.utilization, 4) == 0.4183  # 435 useful of 1,040 slot-steps


def test_fifo_workload8_numbers(fake_runner, workload_8):
    result = run_and_measure(LLMEngine(fake_runner, scheduler=FIFOScheduler()), workload_8)
    assert result["steps"] == 435  # one at a time: the sum of all max_tokens
    assert result["mean"] == 274.375
