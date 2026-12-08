import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from compare_policies import run_policy  # noqa: E402

from folio.engine.engine import LLMEngine  # noqa: E402
from folio.engine.fake_runner import FakeModelRunner  # noqa: E402
from folio.engine.scheduler import ContinuousScheduler  # noqa: E402
from folio.interfaces import SamplingParams  # noqa: E402


def test_unknown_policy():
    with pytest.raises(ValueError):
        ContinuousScheduler(policy="random")


def test_decode_first_bounded_wait():
    runner = FakeModelRunner()
    sched = ContinuousScheduler(max_num_seqs=2, policy="decode_first", max_wait_steps=10)
    engine = LLMEngine(runner, scheduler=sched)
    engine.add_request("long", [1], SamplingParams(max_tokens=100))
    engine.step()  # nothing else runs, so "long" starts at once
    engine.add_request("new", [1], SamplingParams(max_tokens=2))
    for _ in range(11):
        engine.step()
    prefill_steps = [i for i, h in enumerate(runner.history) if h.is_prefill]
    assert prefill_steps == [0, 11]  # "new" waited exactly 10 decode steps, never longer


def test_policy_tradeoff():
    prefill_first, decode_first = run_policy("prefill_first"), run_policy("decode_first")
    assert prefill_first["mean_ttft_ms"] < decode_first["mean_ttft_ms"]  # newcomers start sooner
    assert decode_first["stalls"] <= prefill_first["stalls"]  # running replies stutter less often
