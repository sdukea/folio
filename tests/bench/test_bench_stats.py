import json

import httpx
import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.plots import progression_chart
from folio.bench.results import write_results
from folio.bench.run import parse_args, run
from folio.bench.stats import aggregate_repeats, intervals_overlap, summarize_repeats
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def test_ci_example():
    s = summarize_repeats([0.82, 0.88, 0.85])
    assert s["mean"] == pytest.approx(0.85) and s["stdev"] == pytest.approx(0.03)
    assert s["ci95"] == pytest.approx(4.303 * 0.03 / 3**0.5, abs=1e-4)  # about 0.0745


def test_single_value():
    assert summarize_repeats([1.0]) == {
        "n": 1,
        "mean": 1.0,
        "stdev": None,
        "cv": None,
        "ci95": None,
    }


def test_overlap():
    a, b, c = ({"mean": m, "ci95": 0.1} for m in (1.0, 1.15, 1.3))
    assert intervals_overlap(a, b) and not intervals_overlap(a, c)


def fake_run(folder, name: str, scale: float):
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.2 * scale], output_tokens=2) for i in range(4)
    ]
    return write_results(name, {"rate": 1.0}, records, 1.0 * scale, out_dir=folder)


def test_noisy_flag(tmp_path):
    steady = [fake_run(tmp_path, f"s{i}", 1.0 + i * 0.01) for i in range(3)]
    jumpy = [fake_run(tmp_path, f"j{i}", s) for i, s in enumerate([1.0, 1.5, 0.6])]
    assert not json.loads(aggregate_repeats(steady, "s", tmp_path).read_text())["noisy"]
    assert json.loads(aggregate_repeats(jumpy, "j", tmp_path).read_text())["noisy"]


def test_repeats_write_aggregate_and_chart(tmp_path):
    args = parse_args(
        ["--name", "x", "--synthetic", "--n", "4", "--rate", "inf", "--repeats", "3"]
        + ["--out-dir", str(tmp_path)]
    )
    agg = run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True)))
    doc = json.loads(agg.read_text())
    assert agg.name == "x-agg.json" and doc["files"] == ["x-r1.json", "x-r2.json", "x-r3.json"]
    assert doc["metrics"]["output_tokens_per_s"]["n"] == 3
    out = progression_chart([("x", str(agg))], tmp_path / "chart")  # bars with error bars
    assert out.with_suffix(".png").exists()
