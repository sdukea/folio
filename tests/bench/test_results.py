import json

import pytest

from folio.bench.metrics import RequestRecord, pct, summarize
from folio.bench.results import SCHEMA, read_results, write_results


def test_pct_linear():
    stats = pct([float(i) for i in range(1, 101)])
    assert stats["mean"] == 50.5 and stats["p50"] == 50.5
    assert stats["p90"] == pytest.approx(90.1) and stats["p99"] == pytest.approx(99.01)


def test_pct_empty():
    assert pct([]) == {"mean": None, "p50": None, "p90": None, "p99": None}


def test_summarize_itl_over_all_gaps():
    a = RequestRecord("a", 0.0, chunk_times=[1.0, 1.1, 1.2], output_tokens=3)
    b = RequestRecord("b", 0.0, chunk_times=[1.0, 1.3], output_tokens=2)
    summary = summarize([a, b], duration_s=2.0)
    assert summary["itl_s"]["p50"] == pytest.approx(0.1)  # gaps 0.1, 0.1 and 0.3


def test_roundtrip(tmp_path):
    records = [RequestRecord(f"r{i}", 0.0, [0.5, 1.0], output_tokens=10) for i in range(3)]
    path = write_results("demo", {"runner": "cached"}, records, 2.0, out_dir=tmp_path)
    doc = read_results(path)
    assert doc["schema"] == SCHEMA and doc["summary"]["completed"] == 3
    raw = json.loads((tmp_path / "raw" / "demo.json").read_text())
    assert len(raw["requests"]) == 3


def test_wrong_schema(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError):
        read_results(path)


def test_all_failed():
    summary = summarize([RequestRecord("r", 0.0, ok=False, error="boom")], 1.0)
    assert summary["completed"] == 0 and summary["ttft_s"]["p50"] is None
