import json

import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.plots import build_from_spec, latency_vs_rate_chart, progression_chart
from folio.bench.results import write_results


def fake_results(folder, name: str, scale: float) -> str:
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.5 * scale], output_tokens=20) for i in range(4)
    ]
    return str(
        write_results(
            name,
            {"rate": 1.0, "server": {"runner": "cached"}},
            records,
            2.0 * scale,
            out_dir=folder,
        )
    )


def test_progression_chart_files(tmp_path):
    entries = [
        ("slow", fake_results(tmp_path, "a", 2.0)),
        ("fast", fake_results(tmp_path, "b", 1.0)),
    ]
    out = progression_chart(entries, tmp_path / "charts" / "progression")
    for suffix in (".png", ".svg"):
        assert out.with_suffix(suffix).stat().st_size > 1000


def test_latency_chart_from_index(tmp_path):
    sweep = tmp_path / "sweep-x"
    for rate in (1, 2, 4):
        fake_results(sweep, f"rate-{rate}", float(rate))
    index = {"rates": [1, 2, 4], "files": ["rate-1.json", "rate-2.json", "rate-4.json"]}
    (sweep / "index.json").write_text(json.dumps(index))
    out = latency_vs_rate_chart([("x", str(sweep))], tmp_path / "latency")
    assert out.with_suffix(".png").exists()


def test_spec_builds_every_chart(tmp_path):
    spec = {
        "charts": [
            {
                "kind": "progression",
                "out": str(tmp_path / "p"),
                "entries": [["a", fake_results(tmp_path, "a", 1.0)]],
            }
        ]
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert len(build_from_spec(tmp_path / "spec.json")) == 1


def test_missing_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.json"):
        progression_chart([("x", str(tmp_path / "nope.json"))], tmp_path / "out")
