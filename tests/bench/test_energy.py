import json
import sys

import httpx
import pytest

from folio.bench import run as run_module
from folio.bench.energy import energy_summary, idle_power, nvml_meter
from folio.bench.metrics import RequestRecord
from folio.bench.results import read_results, write_results
from folio.bench.run import parse_args, run
from folio.bench.stats import aggregate_repeats
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


class FakeMeter:
    """A counter that gains `watts` joules per second of a fake clock."""

    def __init__(self, watts: float) -> None:
        self.watts, self.t = watts, 0.0

    def joules(self) -> float:
        return 1_000.0 + self.watts * self.t  # the starting value doesn't matter


def test_idle_power():
    meter = FakeMeter(watts=10.0)

    def sleep(seconds: float) -> None:
        meter.t += seconds

    assert idle_power(meter, 5.0, sleep=sleep, clock=lambda: meter.t) == pytest.approx(10.0)


def test_energy_summary_example():
    # 600 J in 20 s with a 10 W idle draw, 3,000 tokens
    e = energy_summary(600.0, 20.0, 10.0, 3_000)
    assert e["avg_power_w"] == 30.0
    assert e["net_energy_j"] == 400.0  # 600 - 10 W x 20 s
    assert e["tokens_per_j"] == 5.0
    assert e["net_tokens_per_j"] == 7.5


def test_net_never_negative():
    e = energy_summary(150.0, 20.0, 10.0, 100)  # less than idle x duration: noise
    assert e["net_energy_j"] == 0.0 and e["net_tokens_per_j"] is None


def test_no_nvml_means_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "pynvml", None)  # makes `import pynvml` fail
    assert nvml_meter() is None


def run_with_meter(tmp_path, monkeypatch, repeats: int):
    meter = FakeMeter(watts=0.0)  # joules stay flat: these runs take no fake time
    monkeypatch.setattr(run_module, "nvml_meter", lambda: meter)
    monkeypatch.setattr(run_module, "idle_power", lambda m: 0.0)
    real_summary = run_module.energy_summary
    monkeypatch.setattr(  # pretend each run used 50 J
        run_module, "energy_summary", lambda j, d, idle, tokens: real_summary(50.0, d, idle, tokens)
    )
    args = parse_args([
        "--name", "e", "--synthetic", "--n", "4", "--rate", "inf", "--warmup", "0",
        "--energy", "--repeats", str(repeats), "--out-dir", str(tmp_path),
    ])  # fmt: skip
    transport = httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True))
    return run(args, transport=transport)


def test_run_records_energy(tmp_path, monkeypatch):
    doc = read_results(run_with_meter(tmp_path, monkeypatch, repeats=1))
    energy = doc["summary"]["energy"]
    assert energy["energy_j"] == 50.0
    tokens = doc["summary"]["output_tokens_per_s"] * doc["summary"]["duration_s"]
    assert energy["tokens_per_j"] == pytest.approx(tokens / 50.0)


def test_repeats_aggregate_energy(tmp_path, monkeypatch):
    agg = run_with_meter(tmp_path, monkeypatch, repeats=2)
    metrics = json.loads(agg.read_text())["metrics"]
    assert metrics["energy.tokens_per_j"]["n"] == 2
    assert agg.name == "e-agg.json"


def test_no_energy_flag_without_gpu(tmp_path, monkeypatch):
    monkeypatch.setattr(run_module, "nvml_meter", lambda: None)
    args = parse_args(["--name", "x", "--synthetic", "--n", "1", "--energy"])
    with pytest.raises(SystemExit, match="NVML"):
        run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(), fake=True)))


def test_aggregate_without_energy_unchanged(tmp_path):
    recs = [RequestRecord("r", 0.0, [0.1, 0.2], output_tokens=2)]
    paths = [write_results(f"p{i}", {}, recs, 1.0, out_dir=tmp_path) for i in range(2)]
    metrics = json.loads(aggregate_repeats(paths, "p", tmp_path).read_text())["metrics"]
    assert "energy.tokens_per_j" not in metrics
