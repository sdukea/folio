import json

import httpx
import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.slo import attains, goodput_from_sweep, slo_attainment
from folio.bench.sweep import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def record(ttft: float, tpot: float, tokens: int = 3) -> RequestRecord:
    chunks = [ttft + i * tpot for i in range(tokens)]
    return RequestRecord("r", 0.0, chunks, output_tokens=tokens)


def test_attains():
    assert attains(record(1.5, 0.08), ttft_slo_s=2, tpot_slo_s=0.1)
    assert not attains(record(2.5, 0.08), 2, 0.1)  # first token too late
    assert not attains(record(1.5, 0.2), 2, 0.1)  # tokens too slow
    assert not attains(RequestRecord("r", 0.0, ok=False, error="boom"), 2, 0.1)
    assert attains(record(1.5, 0.0, tokens=1), 2, 0.1)  # one token: judged on TTFT alone


def test_attainment_fraction():
    records = [record(1, 0.05), record(1, 0.05), record(1, 0.05), record(3, 0.05)]
    assert slo_attainment(records, 2, 0.1) == 0.75


def test_goodput_interpolated():
    points = [(0.5, 0.99), (1, 0.95), (2, 0.70)]
    assert goodput_from_sweep(points, 0.9) == pytest.approx(1.2)  # 1 + 0.05 / 0.25 * 1


def test_goodput_none():
    assert goodput_from_sweep([(0.5, 0.8), (1, 0.6)], 0.9) is None


def test_goodput_all_pass():
    assert goodput_from_sweep([(0.5, 0.99), (1, 0.97)], 0.9) == 1


def test_sweep_index_has_goodput(tmp_path):
    args = parse_args(
        ["--tag", "t", "--rates", "1,2,4", "--n", "5", "--synthetic", "--idle-fallback", "0"]
        + ["--out-root", str(tmp_path), "--ttft-slo", "10", "--tpot-slo", "10"]
    )  # the fake server answers instantly, so every request meets these limits
    out = run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True)))
    index = json.loads((out / "index.json").read_text())
    assert index["attainment"] == [1.0, 1.0, 1.0]
    assert index["goodput"] == 4.0 and index["goodput_lower_bound"] is True
