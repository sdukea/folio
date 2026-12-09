"""Summaries across repeated runs: mean, spread and a 95% confidence interval."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from folio.bench.results import read_results

AGG_SCHEMA = "folio.aggregate/v1"
# Student's t for a 95% interval, by number of repeats (n - 1 degrees of freedom).
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
HEADLINE = ["output_tokens_per_s", "ttft_s.p50", "ttft_s.p99", "tpot_s.p50"]
ENERGY = ["energy.tokens_per_j", "energy.net_tokens_per_j", "energy.avg_power_w"]
NOISY_CV = 0.10  # repeats that vary by more than 10% of the mean get re-run (docs/benchmarking.md)


def summarize_repeats(values: list[float]) -> dict[str, float | int | None]:
    """mean ± ci95 is the 95% confidence interval for the true mean."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "cv": None, "ci95": None}
    mean = statistics.fmean(values)
    if n == 1:  # one run says nothing about spread
        return {"n": 1, "mean": mean, "stdev": None, "cv": None, "ci95": None}
    s = statistics.stdev(values)  # sample standard deviation (divides by n - 1)
    t = T95.get(n, 1.96)  # past 10 repeats t is close to the normal distribution's 1.96
    return {
        "n": n,
        "mean": mean,
        "stdev": s,
        "cv": s / mean if mean else None,  # coefficient of variation: spread relative to size
        "ci95": t * s / math.sqrt(n),
    }


def metric(summary: dict, name: str) -> float | None:
    """A summary value by dotted name: "ttft_s.p99" is summary["ttft_s"]["p99"]."""
    value = summary
    for part in name.split("."):
        value = value[part]
    return value


def aggregate_repeats(paths: list[Path], name: str, out_dir: str | Path) -> Path:
    """Write <name>-agg.json: each headline metric summarized across the repeat files."""
    docs = [read_results(p) for p in paths]
    metrics = {}
    measured_energy = all("energy" in d["summary"] for d in docs)
    for m in HEADLINE + (ENERGY if measured_energy else []):
        values = [v for d in docs if (v := metric(d["summary"], m)) is not None]
        metrics[m] = summarize_repeats(values)
    agg = {
        "schema": AGG_SCHEMA,
        "name": name,
        "files": [Path(p).name for p in paths],
        "config": docs[0]["config"],
        "environment": docs[0]["environment"],
        "metrics": metrics,
        "noisy": any((s["cv"] or 0) > NOISY_CV for s in metrics.values()),
    }
    out = Path(out_dir) / f"{name}-agg.json"
    out.write_text(json.dumps(agg, indent=2) + "\n")
    return out


def intervals_overlap(a: dict, b: dict) -> bool:
    """Whether two mean ± ci95 intervals overlap. If they don't, the difference is real."""
    return a["mean"] - a["ci95"] <= b["mean"] + b["ci95"] and b["mean"] - b["ci95"] <= (
        a["mean"] + a["ci95"]
    )
