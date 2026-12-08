import random
from dataclasses import dataclass

import pytest
from helpers import check_invariants, drain

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams
from folio.interfaces import SequenceStatus as S


@dataclass
class Scenario:
    name: str
    prompt: list[int]
    params: SamplingParams
    eos_after: int | None = None
    abort_at_step: int | None = None
    expect_tokens: int = 0
    expect_status: S = S.FINISHED_LENGTH
    expect_reason: str = "length"


ABORT = {"expect_status": S.FINISHED_ABORTED, "expect_reason": "abort"}
STOP = {"expect_status": S.FINISHED_STOPPED, "expect_reason": "stop"}
SCENARIOS = [
    Scenario("length", [10, 11], SamplingParams(max_tokens=3), expect_tokens=3),
    Scenario("max-tokens-1", [10], SamplingParams(max_tokens=1), expect_tokens=1),
    Scenario("eos", [10], SamplingParams(max_tokens=10), eos_after=2, expect_tokens=2, **STOP),
    Scenario(
        "eos-first", [10], SamplingParams(max_tokens=10), eos_after=1, expect_tokens=1, **STOP
    ),
    Scenario("abort-waiting", [10], SamplingParams(), abort_at_step=0, expect_tokens=0, **ABORT),
    Scenario("abort-running", [10], SamplingParams(), abort_at_step=2, expect_tokens=2, **ABORT),
    # The fake emits 11, 12, 13, ... and the placeholder detokenizer shows them as "<11>" ...
    Scenario("stop-string", [10], SamplingParams(stop=("<13>",)), expect_tokens=3, **STOP),
]


@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_lifecycle(sc: Scenario, make_scheduler):
    runner = FakeModelRunner(eos_after={"r": sc.eos_after} if sc.eos_after else None)
    engine = LLMEngine(runner, scheduler=make_scheduler())
    engine.add_request("r", sc.prompt, sc.params)
    seen = []

    def on_step(i: int, eng: LLMEngine) -> None:
        if i == sc.abort_at_step:
            eng.abort("r")

    outputs = drain(engine, on_step=on_step)
    seen += outputs
    check_invariants(engine, seen)
    seq = engine.seqs["r"]
    assert seq.num_output_tokens == sc.expect_tokens
    assert seq.status is sc.expect_status
    assert outputs[-1].finished and outputs[-1].finish_reason == sc.expect_reason


def test_twenty_requests():
    rng = random.Random(0)
    engine = LLMEngine(FakeModelRunner(vocab_size=1000))
    order, outputs = [], []
    for i in range(20):
        prompt = [rng.randrange(1000) for _ in range(rng.randint(1, 50))]
        engine.add_request(f"r{i}", prompt, SamplingParams(max_tokens=rng.randint(1, 20)))
        order.append(f"r{i}")
    while engine.has_unfinished():
        outputs += engine.step()
        check_invariants(engine, outputs)
    for seq in engine.seqs.values():
        assert seq.num_output_tokens == seq.sampling_params.max_tokens
    assert [o.request_id for o in outputs if o.finished] == order
