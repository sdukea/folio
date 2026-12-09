import json

import matplotlib.pyplot as plt
import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.plots import (
    build_from_spec,
    draw_memory,
    energy_chart,
    latency_vs_rate_chart,
    memory_chart,
    progression_chart,
)
from folio.bench.results import write_results
from folio.bench.stats import aggregate_repeats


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


def fake_memcap(folder, max_users: int, predicted: int) -> str:
    folder.mkdir(parents=True)
    (folder / "index.json").write_text(json.dumps({"max_users": max_users, "predicted": predicted}))
    return str(folder)


def memcap_entries(tmp_path) -> list[tuple[str, str, str]]:
    return [
        ("2GiB", "paged", fake_memcap(tmp_path / "2p", 68, 70)),
        ("2GiB", "reserved", fake_memcap(tmp_path / "2r", 35, 35)),
        ("3GiB", "paged", fake_memcap(tmp_path / "3p", 150, 156)),
        ("3GiB", "reserved", fake_memcap(tmp_path / "3r", 77, 78)),
    ]


def test_memory_chart_files(tmp_path):
    out = memory_chart(memcap_entries(tmp_path), tmp_path / "memory", note="test")
    for suffix in (".png", ".svg"):
        assert out.with_suffix(suffix).stat().st_size > 1000


def test_memory_chart_zero_baseline(tmp_path):
    fig, ax = plt.subplots()
    draw_memory(ax, memcap_entries(tmp_path))
    assert ax.get_ylim()[0] == 0
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2GiB", "3GiB"]
    assert len(ax.containers) == 2  # one group of bars per mode
    plt.close(fig)


def fake_energy_agg(folder, name: str, joules: float) -> str:
    """An aggregate of two repeats that measured energy, as run.py --energy --repeats 2 writes."""
    paths = []
    for r in (1, 2):
        records = [RequestRecord(f"r{i}", 0.0, [0.1, 0.5], output_tokens=20) for i in range(4)]
        energy = {"energy_j": joules, "avg_power_w": joules / 2, "idle_w": 10.0,
                  "net_energy_j": joules - 20, "tokens_per_j": 80 / joules,
                  "net_tokens_per_j": 80 / (joules - 20)}  # fmt: skip
        paths.append(write_results(f"{name}-r{r}", {"rate": 1.0}, records, 2.0,
                                   out_dir=folder, energy=energy))  # fmt: skip
    return str(aggregate_repeats(paths, name, folder))


def test_energy_chart_files(tmp_path):
    entries = [
        ("1 req/s", "fp16", fake_energy_agg(tmp_path, "fp16-rate1", 100.0)),
        ("1 req/s", "int8", fake_energy_agg(tmp_path, "int8-rate1", 80.0)),
        ("2 req/s", "fp16", fake_energy_agg(tmp_path, "fp16-rate2", 60.0)),
    ]
    out = energy_chart(entries, tmp_path / "energy", note="T4")
    assert out.with_suffix(".png").exists() and out.with_suffix(".svg").exists()


def test_energy_chart_needs_energy(tmp_path):
    plain = fake_results(tmp_path, "plain", 1.0)  # measured without --energy
    with pytest.raises(KeyError):
        energy_chart([("1 req/s", "fp16", plain)], tmp_path / "e")
