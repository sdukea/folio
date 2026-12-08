import pytest

from folio.engine.engine import LLMEngine, request_metrics
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams


class FakeClock:
    """A clock that only moves when told to: timing tests become exact."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def tick(self, dt: float = 0.025) -> None:
        self.t += dt


class TickingRunner(FakeModelRunner):
    """Every forward pass takes exactly 25 ms of fake time."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__()
        self.clock = clock

    def execute(self, sched):
        self.clock.tick()
        return super().execute(sched)


def make_engine(max_num_seqs: int = 4) -> LLMEngine:
    clock = FakeClock()
    return LLMEngine(TickingRunner(clock), scheduler=ContinuousScheduler(max_num_seqs), clock=clock)


def drain(engine: LLMEngine) -> list:
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    return outputs


def test_ttft_and_tpot_exact():
    engine = make_engine()
    engine.add_request("r", [1, 2, 3], SamplingParams(max_tokens=5))
    drain(engine)
    m = request_metrics(engine.seqs["r"])
    assert m["ttft_s"] == pytest.approx(0.025)  # one prefill step
    assert m["e2e_s"] == pytest.approx(0.125)  # five steps
    assert m["tpot_s"] == pytest.approx(0.025)


def test_queueing_shows_in_ttft():
    engine = make_engine(max_num_seqs=1)
    engine.add_request("first", [1], SamplingParams(max_tokens=10))
    engine.add_request("second", [1], SamplingParams(max_tokens=10))
    drain(engine)
    assert request_metrics(engine.seqs["second"])["ttft_s"] == pytest.approx(11 * 0.025)


def test_abort_one_of_four():
    engine = make_engine()
    for i in range(5):  # r4 waits for a free slot
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=30))
    for _ in range(10):
        engine.step()
    engine.abort("r2")
    outputs = drain(engine)
    finals = {o.request_id: o.finish_reason for o in outputs if o.finished}
    assert finals["r2"] == "abort"
    assert all(finals[r] == "length" for r in ("r0", "r1", "r3", "r4"))
    assert engine.timeline[10].kind == "P" and engine.timeline[10].request_ids == ("r4",)


def test_metrics_none_for_single_token():
    engine = make_engine()
    engine.add_request("r", [1], SamplingParams(max_tokens=1))
    drain(engine)
    assert request_metrics(engine.seqs["r"])["tpot_s"] is None
