"""The quality table: what each KV precision costs in perplexity and buys in users.

    python scripts/perplexity.py --kv-calibration results/kv-calibration.pt > ppl.jsonl
    python -m folio.quality.report ppl.jsonl --device "T4, FP16 weights" --readme README.md

Perplexity rows come from scripts/perplexity.py (one JSON object per line). Users come from
the same bytes-per-token arithmetic as the server (folio/utils/memory.py), so the two agree.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from folio.bench.table import update_readme
from folio.engine.blocks import BLOCK_SIZE
from folio.utils.memory import FP16, INT4, INT8, blocks_for_budget, head_dim, kv_bytes_per_token

QUALITY_SCHEMA = "folio.quality/v1"
GIB = 1024**3
START, END = "<!-- quality-table:start -->", "<!-- quality-table:end -->"


def bytes_per_token(cfg: dict, kv_dtype: str) -> int:
    """KV bytes per token, scales included: 12,288 / 6,336 / 3,456 B for Qwen2.5-0.5B."""
    if kv_dtype == "int8":  # one FP16 scale per head
        return kv_bytes_per_token(cfg, INT8, scale_bytes=2)
    if kv_dtype == "int4":  # one FP16 scale per group of 32 values
        group = min(32, head_dim(cfg))
        return kv_bytes_per_token(cfg, INT4, scale_bytes=2 * (head_dim(cfg) // group))
    return kv_bytes_per_token(cfg, FP16)


def users_that_fit(kv_budget: int, bpt: int, tokens_per_user: int) -> int:
    """Whole users of tokens_per_user tokens (prompt + output) in a KV budget, in blocks."""
    return blocks_for_budget(kv_budget, bpt, BLOCK_SIZE) // math.ceil(tokens_per_user / BLOCK_SIZE)


def build_quality(
    runs: list[dict], cfg: dict, kv_budget: int, tokens_per_user: int, device: str
) -> dict:
    """One row per (kv_dtype, calibrated): perplexity, change vs FP16, bytes and users."""
    base = [r for r in runs if r["kv_dtype"] == "auto"]
    if not base:
        raise ValueError("the runs need an FP16 ('auto') row to compare against")
    fp = base[0]["perplexity"]
    rows = []
    for r in runs:
        bpt = bytes_per_token(cfg, r["kv_dtype"])
        rows.append(
            {
                "kv_dtype": "fp16" if r["kv_dtype"] == "auto" else r["kv_dtype"],
                "calibrated": bool(r.get("calibrated")),
                "perplexity": r["perplexity"],
                "change_pct": 100 * (r["perplexity"] / fp - 1),
                "bytes_per_token": bpt,
                "users": users_that_fit(kv_budget, bpt, tokens_per_user),
            }
        )
    return {
        "schema": QUALITY_SCHEMA,
        "device": device,
        "text": "WikiText-2 test",
        "tokens_scored": base[0]["tokens_scored"],
        "window": base[0]["window"],
        "kv_budget_bytes": kv_budget,
        "tokens_per_user": tokens_per_user,
        "rows": rows,
    }


def quality_table(doc: dict) -> str:
    """Markdown: one line per precision, the unquantized cache first."""
    budget = doc["kv_budget_bytes"] / GIB
    lines = [
        f"| KV cache | Perplexity | Change | Bytes / token | Users in {budget:g} GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in doc["rows"]:
        name = "Unquantized" if r["kv_dtype"] == "fp16" else r["kv_dtype"].upper()
        name += ", calibrated keys" if r["calibrated"] else ""
        change = "—" if r["kv_dtype"] == "fp16" else f"{r['change_pct']:+.1f}%"
        lines.append(
            f"| {name} | {r['perplexity']:.2f} | {change} | {r['bytes_per_token']:,} | "
            f"{r['users']} |"
        )
    lines.append(
        f"\n*{doc['text']}, {doc['tokens_scored']:,} tokens scored in {doc['window']}-token "
        f"windows; {doc['device']}. Bytes assume an FP16 cache, as on the T4; users: "
        f"{doc['tokens_per_user']:,}-token requests.*"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", help="JSON lines from scripts/perplexity.py")
    ap.add_argument("--config", default="models/Qwen2.5-0.5B-Instruct/config.json")
    ap.add_argument("--device", required=True, help='where it ran, e.g. "T4, FP16 weights"')
    ap.add_argument("--kv-budget-gib", type=float, default=1.0)
    ap.add_argument("--tokens-per-user", type=int, default=1024)
    ap.add_argument("--out", default="results/quality.json")
    ap.add_argument("--readme", help="also fill the README's quality-table markers")
    args = ap.parse_args(argv)
    runs = [json.loads(line) for line in Path(args.runs).read_text().splitlines() if line.strip()]
    cfg = json.loads(Path(args.config).read_text())
    budget = int(args.kv_budget_gib * GIB)
    doc = build_quality(runs, cfg, budget, args.tokens_per_user, args.device)
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    table = quality_table(doc)
    if args.readme:
        update_readme(args.readme, table, START, END)
    print(table)
    return table


if __name__ == "__main__":
    main()
