"""Charts built only from folio.results/v1 files, so every chart can be regenerated.

Run: python -m folio.bench.plots results/charts/spec.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files: no screen needed (CI, Colab)
import matplotlib.pyplot as plt  # noqa: E402

from folio.bench.results import read_results  # noqa: E402
from folio.bench.stats import AGG_SCHEMA, metric  # noqa: E402


def load(path: str | Path) -> dict:
    """A results file, or an aggregate of repeats (-agg.json)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"results file not found: {path}")
    doc = json.loads(Path(path).read_text())
    return doc if doc.get("schema") == AGG_SCHEMA else read_results(path)


def value(doc: dict, name: str) -> tuple[float, float]:
    """(value, error bar): an aggregate gives mean and ci95; a single run has no error bar."""
    if doc.get("schema") == AGG_SCHEMA:
        m = doc["metrics"][name]
        return m["mean"], m["ci95"] or 0.0
    return metric(doc["summary"], name), 0.0


def footnote(doc: dict) -> str:
    """Where the numbers came from: device, runner and request rate."""
    env, server = doc["environment"], doc["config"].get("server", {})
    parts = [env.get("device", "?"), f"{server['runner']} runner" if "runner" in server else None]
    parts.append(f"rate {doc['config'].get('rate')} req/s")
    return " · ".join(p for p in parts if p)


def save(fig, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def progression_chart(entries: list[tuple[str, str]], out: str | Path) -> Path:
    """One bar per stage of the project: throughput (left) and tail TTFT (right)."""
    docs = [(label, load(path)) for label, path in entries]
    labels = [label for label, _ in docs]
    throughput, tp_err = zip(*(value(d, "output_tokens_per_s") for _, d in docs), strict=True)
    ttft_p99, ttft_err = zip(*(value(d, "ttft_s.p99") for _, d in docs), strict=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar_label(left.bar(labels, throughput, yerr=tp_err, capsize=4), fmt="%.1f")
    left.set(title="Throughput (higher is better)", ylabel="output tokens / s")
    bars = right.bar(labels, ttft_p99, yerr=ttft_err, capsize=4, color="tab:orange")
    right.bar_label(bars, fmt="%.2f")
    right.set(title="Tail latency (lower is better)", ylabel="TTFT p99 (s)")
    fig.text(0.01, 0.01, footnote(docs[0][1]), fontsize=8, color="gray")
    return save(fig, out)


def latency_vs_rate_chart(sweeps: list[tuple[str, str]], out: str | Path) -> Path:
    """TTFT p99 against request rate, one line per sweep: where each setup breaks."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, folder in sweeps:
        index = json.loads((Path(folder) / "index.json").read_text())
        summaries = [load(Path(folder) / f)["summary"] for f in index["files"]]
        ax.plot(index["rates"], [s["ttft_s"]["p99"] for s in summaries], marker="o", label=label)
    ax.set(xlabel="request rate (req/s)", ylabel="TTFT p99 (s)", title="Tail TTFT vs load")
    ax.legend()
    return save(fig, out)


def build_from_spec(spec_path: str | Path) -> list[Path]:
    """Every chart listed in a JSON spec, so one command rebuilds them all."""
    spec = json.loads(Path(spec_path).read_text())
    made = []
    for chart in spec["charts"]:
        if chart["kind"] == "progression":
            made.append(progression_chart([tuple(e) for e in chart["entries"]], chart["out"]))
        elif chart["kind"] == "latency_vs_rate":
            made.append(latency_vs_rate_chart([tuple(e) for e in chart["sweeps"]], chart["out"]))
        else:
            raise ValueError(f"unknown chart kind {chart['kind']!r}")
    return made


if __name__ == "__main__":
    for path in build_from_spec(sys.argv[1] if len(sys.argv) > 1 else "results/charts/spec.json"):
        print(f"wrote {path}.png and .svg")
