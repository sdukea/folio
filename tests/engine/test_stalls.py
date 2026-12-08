import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from measure_stalls import DECODE_S, scenario  # noqa: E402

from folio.engine.engine import LLMEngine  # noqa: E402
from folio.engine.fake_runner import FakeModelRunner  # noqa: E402
from folio.engine.scheduler import ContinuousScheduler  # noqa: E402
from folio.engine.stats import inter_token_gaps  # noqa: E402
from folio.interfaces import SamplingParams  # noqa: E402


def test_stall_equals_prefill_cost():
    worst = scenario(budget=4096, newcomers=[1000])
    for gap in worst.values():  # one decode step plus the 1,000-token prefill in between
        assert gap - DECODE_S == pytest.approx(1000 * 0.002)


def test_budget_splits_admission():
    runner = FakeModelRunner()
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(8, max_num_batched_tokens=512))
    for i in range(2):
        engine.add_request(f"r{i}", list(range(400)), SamplingParams(max_tokens=2))
    engine.step()
    engine.step()
    assert [[s.request_id for s in h.seqs] for h in runner.history] == [["r0"], ["r1"]]


def test_gaps_normal_decode():
    worst = scenario(budget=4096, newcomers=[])
    assert all(gap == pytest.approx(DECODE_S) for gap in worst.values())


def test_token_times_recorded():
    engine = LLMEngine(FakeModelRunner())
    engine.add_request("r", [1], SamplingParams(max_tokens=3))
    while engine.has_unfinished():
        engine.step()
    assert len(engine.seqs["r"].token_times) == 3 and len(inter_token_gaps(engine)["r"]) == 2
