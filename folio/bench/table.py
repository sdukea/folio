"""The README's results table, generated from results files so numbers are never typed by hand.

python -m folio.bench.table                 # print the table
python -m folio.bench.table --readme README.md   # rewrite it between the README's markers
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from folio.bench.plots import load, value

# (column title, metric name, multiplier, decimals, unit): TPOT reads better in ms
COLUMNS = [
    ("Output tokens/s", "output_tokens_per_s", 1, 1, ""),
    ("TTFT p50", "ttft_s.p50", 1, 2, " s"),
    ("TTFT p99", "ttft_s.p99", 1, 2, " s"),
    ("TPOT p50", "tpot_s.p50", 1000, 0, " ms"),
]
START, END = "<!-- results-table:start -->", "<!-- results-table:end -->"


def cell(doc: dict, name: str, multiplier: float, decimals: int, unit: str) -> str:
    """'12.3 ± 0.4 s' for an aggregate of repeats (mean ± 95% CI); '12.3 s' for one run."""
    mean, ci = value(doc, name)
    text = f"{mean * multiplier:.{decimals}f}"
    if ci:
        text += f" ± {ci * multiplier:.{decimals}f}"
    return text + unit


def results_table(entries: list[tuple[str, str]]) -> str:
    """One row per (label, results or aggregate file), in the order given."""
    lines = [
        "| Variant | " + " | ".join(column[0] for column in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for label, path in entries:
        doc = load(path)
        cells = [cell(doc, *column[1:]) for column in COLUMNS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def update_readme(readme: str | Path, table: str, start: str = START, end: str = END) -> None:
    """Replace whatever is between the two markers with the new table."""
    path = Path(readme)
    text = path.read_text()
    if start not in text or end not in text:
        raise ValueError(f"{readme} has no {start} ... {end} markers")
    new = re.sub(
        re.escape(start) + ".*?" + re.escape(end),
        lambda _: f"{start}\n{table}\n{end}",
        text,
        flags=re.DOTALL,
    )
    path.write_text(new)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default="results/charts/spec.json")
    ap.add_argument("--readme", help="rewrite this file's table in place")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text())
    chart = next(c for c in spec["charts"] if c["kind"] == "progression")
    table = results_table([tuple(e) for e in chart["entries"]])
    if args.readme:
        update_readme(args.readme, table)
    print(table)
    return table


if __name__ == "__main__":
    main()
