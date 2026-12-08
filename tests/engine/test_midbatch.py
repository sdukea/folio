from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.timeline import render_timeline
from folio.interfaces import SamplingParams


def kinds_and_ids(engine, step: int) -> tuple[str, list[str]]:
    record = engine.timeline[step - 1]
    return record.kind, list(record.request_ids)


def test_midbatch_join():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=4))
    for rid in ("r0", "r1"):
        engine.add_request(rid, [1], SamplingParams(max_tokens=20))
    for _ in range(5):
        engine.step()
    engine.add_request("r2", [1], SamplingParams(max_tokens=20))
    engine.step()
    engine.step()
    assert kinds_and_ids(engine, 6) == ("P", ["r2"])  # the newcomer is prefilled on its own
    assert kinds_and_ids(engine, 7) == ("D", ["r0", "r1", "r2"])  # then decodes with the others


def test_leave_frees_slot():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=2))
    engine.add_request("r0", [1], SamplingParams(max_tokens=2))
    engine.add_request("r1", [1], SamplingParams(max_tokens=10))
    engine.add_request("r2", [1], SamplingParams(max_tokens=3))
    while engine.has_unfinished():
        engine.step()
    r0_done = next(r.step for r in engine.timeline if "r0" in r.finished)
    assert kinds_and_ids(engine, r0_done + 1) == ("P", ["r2"])


class RecordingRunner(FakeModelRunner):
    def __init__(self) -> None:
        super().__init__()
        self.freed: list[str] = []

    def free(self, seq) -> None:
        self.freed.append(seq.request_id)


def test_free_called_once():
    runner = RecordingRunner()
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for i in range(3):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=5))
    engine.step()
    engine.abort("r1")
    while engine.has_unfinished():
        engine.step()
    assert sorted(runner.freed) == ["r0", "r1", "r2"]


def test_timeline_records(fake_runner, workload_8):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    steps = 0
    while engine.has_unfinished():
        engine.step()
        steps += 1
    assert len(engine.timeline) == steps
    assert {r.kind for r in engine.timeline} == {"P", "D"}
    assert (
        render_timeline(engine.timeline[:2]).splitlines()[1].startswith("   1  P     r0 r1 r2 r3")
    )
