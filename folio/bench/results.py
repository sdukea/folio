"""Folio's results file format (folio.results/v1): a summary file plus a raw file."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from folio.bench.env import environment
from folio.bench.metrics import RequestRecord, summarize
from folio.bench.slo import slo_attainment

SCHEMA = "folio.results/v1"


def write_results(
    name: str,
    config: dict,
    records: list[RequestRecord],
    duration_s: float,
    workload: dict | None = None,
    out_dir: str | Path = "results",
    memory: dict | None = None,
    slo: tuple[float, float] | None = None,
    energy: dict | None = None,
) -> Path:
    """Write results/<name>.json (small, committed) and results/raw/<name>.json (every request)."""
    out_dir = Path(out_dir)
    summary = summarize(records, duration_s)
    if slo is not None:  # (TTFT limit, TPOT limit) in seconds
        summary["slo"] = {
            "ttft_s": slo[0],
            "tpot_s": slo[1],
            "attainment": slo_attainment(records, *slo),
        }
    if energy:  # from folio/bench/energy.py, when the GPU has an energy counter
        summary["energy"] = energy
    doc = {
        "schema": SCHEMA,
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,  # how the server was started: needed to interpret the numbers
        "environment": environment(),  # which machine produced them
        "workload": workload or {},
        "summary": summary,
        "memory": memory or {},  # the server's memory during the run, if it reports it
    }
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    raw = {**doc, "requests": [asdict(r) for r in records]}
    (out_dir / "raw" / f"{name}.json").write_text(json.dumps(raw) + "\n")
    return path


def read_results(path: str | Path) -> dict:
    """Load a results file, refusing files in another format."""
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: expected schema {SCHEMA!r}, got {doc.get('schema')!r}")
    return doc
