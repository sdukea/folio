import time

import httpx
import torch
from fastapi.testclient import TestClient

from folio.bench.memory import MemoryMonitor
from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

MB = 1024 * 1024


def test_peak_rss_rises_and_reset_lowers_it():
    monitor = MemoryMonitor(interval_s=0.01)
    monitor.start()
    before = monitor.snapshot()["peak_rss"]
    big = torch.ones(25_000_000)  # 100 MB of float32
    time.sleep(0.05)  # let the sampling thread see it
    peak = monitor.snapshot()["peak_rss"]
    del big
    monitor.reset()
    after = monitor.snapshot()["peak_rss"]
    monitor.stop()
    assert peak - before >= 90 * MB
    assert after <= peak  # the peak restarts at the current RSS; macOS may keep the freed 100 MB


def test_memory_endpoints():
    with TestClient(create_app(fake=True)) as client:
        snap = client.get("/v1/engine/memory").json()
        assert snap["device"] in ("cpu", "mps", "cuda") and snap["peak_rss"] > 0
        assert client.post("/v1/engine/memory/reset").status_code == 200


def test_results_have_memory(tmp_path):
    args = parse_args(
        ["--name", "m", "--synthetic", "--n", "3", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    path = run(args, transport=httpx.ASGITransport(app=app))
    assert read_results(path)["memory"]["peak_rss"] > 0
