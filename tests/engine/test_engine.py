from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import Engine, SamplingParams, SequenceStatus


def run_to_end(engine: LLMEngine, max_steps: int = 1000) -> list:
    outputs = []
    for _ in range(max_steps):
        if not engine.has_unfinished():
            break
        outputs += engine.step()
    return outputs


def test_engine_satisfies_protocol():
    assert isinstance(LLMEngine(FakeModelRunner()), Engine)


def test_single_request():
    runner = FakeModelRunner()
    engine = LLMEngine(runner)
    engine.add_request("r", [10, 11], SamplingParams(max_tokens=3))
    outputs = run_to_end(engine)
    assert runner.history[0].is_prefill and not runner.history[1].is_prefill
    assert [o.new_token_ids[0] for o in outputs] == [12, 13, 14]
    assert outputs[-1].finished and outputs[-1].finish_reason == "length"
    assert not engine.has_unfinished()
    seq = engine.seqs["r"]
    assert seq.first_token_time is not None and seq.finish_time >= seq.first_token_time


def test_fifo_order():
    engine = LLMEngine(FakeModelRunner())
    for rid in ["r1", "r2", "r3"]:
        engine.add_request(rid, [1], SamplingParams(max_tokens=2))
    outputs = run_to_end(engine)
    assert [o.request_id for o in outputs] == ["r1", "r1", "r2", "r2", "r3", "r3"]


def test_abort_waiting():
    runner = FakeModelRunner()
    engine = LLMEngine(runner)
    engine.add_request("r1", [1], SamplingParams(max_tokens=3))
    engine.add_request("r2", [1], SamplingParams(max_tokens=3))
    engine.step()  # r1 starts
    engine.abort("r2")
    outputs = engine.step()
    assert outputs[0].request_id == "r2" and outputs[0].finish_reason == "abort"
    run_to_end(engine)
    assert all(s.request_id != "r2" for sched in runner.history for s in sched.seqs)


def test_abort_running():
    engine = LLMEngine(FakeModelRunner())
    engine.add_request("r1", [1], SamplingParams(max_tokens=5))
    engine.add_request("r2", [1], SamplingParams(max_tokens=1))
    engine.step()
    engine.abort("r1")
    outputs = run_to_end(engine)
    assert [(o.request_id, o.finish_reason) for o in outputs] == [("r1", "abort"), ("r2", "length")]
    assert engine.seqs["r1"].status is SequenceStatus.FINISHED_ABORTED
