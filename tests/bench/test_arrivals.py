import httpx
import numpy as np
import pytest

from folio.bench.arrivals import arrival_times
from folio.bench.loadgen import run_with_arrivals
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def gaps(times: list[float]) -> np.ndarray:
    return np.diff([0.0, *times])


def test_mean_gap():
    assert gaps(arrival_times(20_000, rate=4)).mean() == pytest.approx(0.25, rel=0.03)


@pytest.mark.parametrize("burstiness,cv", [(1.0, 1.0), (0.25, 2.0)])
def test_cv_poisson_and_bursty(burstiness, cv):
    g = gaps(arrival_times(20_000, rate=4, burstiness=burstiness))
    assert g.std() / g.mean() == pytest.approx(cv, rel=0.05)  # coefficient of variation


def test_reproducible():
    assert arrival_times(10, 2, seed=7) == arrival_times(10, 2, seed=7)
    assert arrival_times(10, 2, seed=7) != arrival_times(10, 2, seed=8)


def test_infinite_rate_sends_at_once():
    assert arrival_times(3, float("inf")) == [0.0, 0.0, 0.0]


async def test_open_loop_schedule():
    app = create_app(FakeEngine(delay_s=0.02), fake=True)  # each reply takes about 0.1 s
    payload = {"model": "folio", "prompt": "Hi", "max_tokens": 5}
    schedule = [0.0, 0.1, 0.2, 0.3]
    records, duration = await run_with_arrivals(
        "http://test", [payload] * 4, schedule, transport=httpx.ASGITransport(app=app)
    )
    start = records[0].send_time
    for rec, planned in zip(records, schedule, strict=True):
        assert rec.send_time - start == pytest.approx(planned, abs=0.02)  # on time, not queued
    assert duration >= 0.3
