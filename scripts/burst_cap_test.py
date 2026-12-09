"""Replay a BurstGPT burst against a running server and check it stayed under its memory cap.

    python -m folio.server --device cuda --runner paged --memory 2GiB &
    python scripts/burst_cap_test.py --n 300 --rate 8

Passes if: peak GPU memory <= the cap (CUDA only: elsewhere the process's memory includes
far more than Folio's tensors), every request either completed or was rejected cleanly,
and the report says how many preemptions it took.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

from folio.bench.results import read_results
from folio.bench.run import fetch_server_config, run
from folio.bench.run import parse_args as run_args


def check_burst(cap_bytes: int, memory: dict, preemptions: int, summary: dict, sent: int) -> dict:
    """The verdict on one burst, as a dict that is saved next to the results."""
    peak = memory.get("peak_allocated")  # only CUDA reports what tensors really used
    under_cap = None if peak is None else peak <= cap_bytes
    accounted = summary["completed"] + summary["failed"] == sent
    return {
        "cap_bytes": cap_bytes,
        "peak_allocated": peak,
        "under_cap": under_cap,  # None: not measurable on this device
        "preemptions": preemptions,
        "completed": summary["completed"],
        "failed": summary["failed"],
        "sent": sent,
        "no_lost_requests": accounted,
        "passed": accounted and under_cap is not False,
    }


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=300, help="requests in the burst")
    ap.add_argument("--rate", type=float, default=8.0, help="BurstGPT's times, scaled to this")
    ap.add_argument("--max-tokens-cap", type=int, default=512)
    ap.add_argument("--out-dir", default="results/burst")
    args = ap.parse_args(argv)
    config = fetch_server_config(args.base_url)
    if not config.get("memory"):
        sys.exit("the server has no memory cap: start it with --runner paged --memory ...")
    before = httpx.get(f"{args.base_url}/v1/engine/stats").json()["preemptions"]
    path = run(
        run_args([
            "--base-url", args.base_url, "--name", "burst", "--trace", "burstgpt",
            "--n", str(args.n), "--rate", str(args.rate), "--warmup", "0",
            "--max-tokens-cap", str(args.max_tokens_cap), "--out-dir", args.out_dir,
        ])
    )  # fmt: skip
    after = httpx.get(f"{args.base_url}/v1/engine/stats").json()["preemptions"]
    doc = read_results(path)
    verdict = check_burst(
        config["memory"]["cap_bytes"], doc["memory"], after - before, doc["summary"], args.n
    )
    Path(args.out_dir, "burst-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return verdict


if __name__ == "__main__":
    main()
