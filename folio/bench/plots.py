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


MODE_STYLE = {  # one colour and label per KV mode, used by every memory chart
    "paged": ("#3152cc", "paged (blocks on demand)"),
    "reserved": ("#b2531c", "reserved (max length up front)"),
}


def draw_memory(ax, entries: list[tuple[str, str, str]]) -> None:
    """Grouped bars: measured max simultaneous users per cap, paged next to reserved.

    entries: (cap label, mode, memcap folder). Each folder's index.json holds the measured
    max_users and the predicted value, drawn as a dashed tick across the bar.
    """
    caps = list(dict.fromkeys(cap for cap, _, _ in entries))  # in the order given
    width = 0.38
    for j, mode in enumerate(MODE_STYLE):
        color, label = MODE_STYLE[mode]
        rows = [(caps.index(c), f) for c, m, f in entries if m == mode]
        if not rows:
            continue
        xs = [i + (j - 0.5) * width for i, _ in rows]
        index = [json.loads((Path(f) / "index.json").read_text()) for _, f in rows]
        bars = ax.bar(xs, [d["max_users"] for d in index], width, color=color, label=label)
        ax.bar_label(bars, label_type="center", color="white")  # clear of the dashed ticks
        for x, d in zip(xs, index, strict=True):
            ax.hlines(d["predicted"], x - width / 2, x + width / 2, colors="black", linestyles="--")
    ax.set_xticks(range(len(caps)), caps)
    ax.set_ylim(bottom=0)  # bars must start at zero, or their heights mislead
    ax.set(xlabel="memory cap (--memory)", ylabel="max simultaneous users")
    ax.set_title("Users that fit under a memory cap (dashed: predicted)")
    ax.legend()


def memory_chart(entries: list[tuple[str, str, str]], out: str | Path, note: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw_memory(ax, entries)
    if note:  # model, dtype, GPU and request lengths: what the numbers depend on
        fig.text(0.01, 0.01, note, fontsize=8, color="gray")
    return save(fig, out)


POLICY_STYLE = {"fcfs": ("#6b6b6b", "FCFS (arrival order)"), "sjf": ("#3152cc", "SJF + aging")}


def policies_chart(source: str | Path, out: str | Path, goal: float = 0.9) -> Path:
    """TTFT-SLO attainment against request rate, one line per queue policy."""
    doc = json.loads(Path(source).read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (color, label) in POLICY_STYLE.items():
        rows = sorted((r for r in doc["rows"] if r["policy"] == name), key=lambda r: r["rate"])
        if rows:
            rates = [r["rate"] for r in rows]
            ax.plot(rates, [r["attainment"] for r in rows], marker="o", color=color, label=label)
    ax.axhline(goal, color="black", linestyle="--", linewidth=1)  # the share that must pass
    ax.set_ylim(0, 1.02)  # attainment is a share: always show the whole range
    where = "simulated" if doc.get("source") == "simulation" else "measured"
    ax.set(xlabel="request rate (req/s)", ylabel=f"share with TTFT ≤ {doc['ttft_slo_s']:g} s")
    ax.set_title(f"TTFT-SLO attainment by queue policy ({where})")
    ax.legend()
    return save(fig, out)


ENERGY_STYLE = {"fp16": ("#6b6b6b", "FP16 KV cache"), "int8": ("#2f8f5b", "INT8 KV cache")}


def energy_chart(entries: list[tuple[str, str, str]], out: str | Path, note: str = "") -> Path:
    """Grouped bars: output tokens per joule at each load, FP16 next to INT8.

    entries: (load label, KV variant, aggregate file from run.py --energy --repeats N).
    """
    loads = list(dict.fromkeys(load for load, _, _ in entries))  # in the order given
    fig, ax = plt.subplots(figsize=(8, 4.5))
    width = 0.38
    for j, variant in enumerate(ENERGY_STYLE):
        color, label = ENERGY_STYLE[variant]
        rows = [(loads.index(ld), load(f)) for ld, v, f in entries if v == variant]
        if not rows:
            continue
        xs = [i + (j - 0.5) * width for i, _ in rows]
        means, errs = zip(*(value(d, "energy.tokens_per_j") for _, d in rows), strict=True)
        bars = ax.bar(xs, means, width, yerr=errs, capsize=4, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", label_type="center", color="white")
    ax.set_xticks(range(len(loads)), loads)
    ax.set_ylim(bottom=0)  # bars start at zero, or their heights mislead
    ax.set(xlabel="load", ylabel="output tokens per joule (GPU)")
    ax.set_title("Energy efficiency by load and KV precision (higher is better)")
    ax.legend()
    if note:  # GPU, idle power and workload: what the numbers depend on
        fig.text(0.01, 0.01, note, fontsize=8, color="gray")
    return save(fig, out)


def build_from_spec(spec_path: str | Path) -> list[Path]:
    """Every chart listed in a JSON spec, so one command rebuilds them all."""
    spec = json.loads(Path(spec_path).read_text())
    made = []
    for chart in spec["charts"]:
        if chart["kind"] == "progression":
            made.append(progression_chart([tuple(e) for e in chart["entries"]], chart["out"]))
        elif chart["kind"] == "memory":
            entries = [tuple(e) for e in chart["entries"]]
            made.append(memory_chart(entries, chart["out"], chart.get("note", "")))
        elif chart["kind"] == "energy":
            entries = [tuple(e) for e in chart["entries"]]
            made.append(energy_chart(entries, chart["out"], chart.get("note", "")))
        elif chart["kind"] == "policies":
            made.append(policies_chart(chart["source"], chart["out"]))
        elif chart["kind"] == "latency_vs_rate":
            made.append(latency_vs_rate_chart([tuple(e) for e in chart["sweeps"]], chart["out"]))
        else:
            raise ValueError(f"unknown chart kind {chart['kind']!r}")
    return made


if __name__ == "__main__":
    for path in build_from_spec(sys.argv[1] if len(sys.argv) > 1 else "results/charts/spec.json"):
        print(f"wrote {path}.png and .svg")
