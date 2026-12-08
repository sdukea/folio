"""Fixtures shared by every engine test. pytest finds this file automatically."""

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler, FIFOScheduler, StaticBatchScheduler
from folio.interfaces import SamplingParams

MAX_TOKENS_8 = [20, 50, 200, 30, 40, 10, 60, 25]  # eight requests of very different lengths

SCHEDULERS = {
    "fifo": FIFOScheduler,
    "static": lambda: StaticBatchScheduler(max_batch_size=4),
    "continuous": lambda: ContinuousScheduler(max_num_seqs=4),
    "continuous-decode-first": lambda: ContinuousScheduler(max_num_seqs=4, policy="decode_first"),
}


@pytest.fixture
def fake_runner() -> FakeModelRunner:
    return FakeModelRunner()


@pytest.fixture
def workload_8() -> list[tuple[str, list[int], SamplingParams]]:
    return [
        (f"r{i}", [1, 2, 3, 4], SamplingParams(max_tokens=m)) for i, m in enumerate(MAX_TOKENS_8)
    ]


@pytest.fixture(params=sorted(SCHEDULERS))
def make_scheduler(request):
    """Each test using this runs twice: once per scheduler."""
    return SCHEDULERS[request.param]


@pytest.fixture
def engine(fake_runner, make_scheduler) -> LLMEngine:
    return LLMEngine(fake_runner, scheduler=make_scheduler())
