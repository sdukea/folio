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


def load(path: str | Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"results file not found: {path}")
    return read_results(path)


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
    throughput = [d["summary"]["output_tokens_per_s"] for _, d in docs]
    ttft_p99 = [d["summary"]["ttft_s"]["p99"] for _, d in docs]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar_label(left.bar(labels, throughput), fmt="%.1f")
    left.set(title="Throughput (higher is better)", ylabel="output tokens / s")
    right.bar_label(right.bar(labels, ttft_p99, color="tab:orange"), fmt="%.2f")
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
