import json
from pathlib import Path

import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.results import write_results
from folio.bench.stats import aggregate_repeats
from folio.bench.table import END, START, main, results_table, update_readme


def fake_run(folder, name: str, scale: float) -> str:
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.13 * scale], output_tokens=2) for i in range(4)
    ]
    return str(write_results(name, {"rate": 1.0}, records, 2.0 * scale, out_dir=folder))


def test_single_runs_have_no_interval(tmp_path):
    table = results_table([("paged", fake_run(tmp_path, "a", 1.0))])
    lines = table.splitlines()
    assert lines[0].startswith("| Variant | Output tokens/s")
    assert lines[2].startswith("| paged | 4.0 | 0.10 s |")
    assert "±" not in table


def test_aggregates_show_mean_and_ci(tmp_path):
    paths = [fake_run(tmp_path, f"p-r{r}", s) for r, s in enumerate([1.0, 1.1, 0.9])]
    agg = aggregate_repeats([Path(p) for p in paths], "p", tmp_path)
    row = results_table([("paged", str(agg))]).splitlines()[2]
    assert "±" in row and row.count("|") == 6


def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# X\n{START}\nold\n{END}\nafter\n")
    update_readme(readme, "| new |")
    assert readme.read_text() == f"# X\n{START}\n| new |\n{END}\nafter\n"


def test_readme_without_markers(tmp_path):
    plain = tmp_path / "plain.md"
    plain.write_text("# nothing here\n")
    with pytest.raises(ValueError, match="markers"):
        update_readme(plain, "| new |")


def test_cli_reads_the_spec(tmp_path):
    spec = {"charts": [{"kind": "progression", "out": "x", "entries": [
        ["kv cache", fake_run(tmp_path, "b", 1.0)]]}]}  # fmt: skip
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert "| kv cache |" in main(["--spec", str(tmp_path / "spec.json")])
