"""Run the same workload at increasing request rates, to find where latency breaks.

Run: python -m folio.bench.sweep --tag kv-cache --rates 0.25,0.5,1,2 --n 20
Writes results/sweep-<tag>/rate-<rate>.json for each rate and an index.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from folio.bench import run as bench_run
from folio.bench.results import read_results
from folio.bench.slo import goodput_from_sweep


async def wait_idle(
    base_url: str, transport=None, timeout_s: float = 600, fallback_s: float = 5.0
) -> None:
    """Wait until the server has nothing running or waiting, so runs don't overlap.

    Servers without GET /v1/engine/stats get a fixed pause instead.
    """
    async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while loop.time() < deadline:
            r = await client.get("/v1/engine/stats")
            if r.status_code == 404:
                await asyncio.sleep(fallback_s)
                return
            stats = r.json()
            if stats["running"] == 0 and stats["waiting"] == 0:
                return
            await asyncio.sleep(0.5)
    raise TimeoutError(f"server still busy after {timeout_s} s")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--tag", required=True, help="names the folder: results/sweep-<tag>/")
    ap.add_argument("--rates", required=True, help="comma-separated requests/s, e.g. 0.5,1,2")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens-cap", type=int, default=64)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument(
        "--ttft-p99-limit", type=float, default=30.0, help="stop once p99 TTFT (s) passes this"
    )
    ap.add_argument("--max-fail-rate", type=float, default=0.05, help="stop once this share fails")
    ap.add_argument("--ttft-slo", type=float, help="TTFT limit (s); with --tpot-slo: goodput")
    ap.add_argument("--tpot-slo", type=float, help="TPOT limit (s)")
    ap.add_argument("--slo-goal", type=float, default=0.9, help="share of requests that must pass")
    ap.add_argument(
        "--skip-existing", action="store_true", help="reuse rates whose results file exists"
    )
    ap.add_argument("--idle-fallback", type=float, default=5.0, help=argparse.SUPPRESS)
    ap.add_argument("--out-root", default="results", help=argparse.SUPPRESS)
    return ap.parse_args(argv)


def run(args: argparse.Namespace, transport=None) -> Path:
    out = Path(args.out_root) / f"sweep-{args.tag}"
    index = {"tag": args.tag, "rates": [], "files": [], "stopped": None}
    slo = bool(args.ttft_slo and args.tpot_slo)
    for rate in [float(r) for r in args.rates.split(",")]:
        existing = out / f"rate-{rate:g}.json"
        if args.skip_existing and existing.exists():  # resuming after a disconnect
            index["rates"].append(rate)
            index["files"].append(existing.name)
            continue
        asyncio.run(wait_idle(args.base_url, transport, fallback_s=args.idle_fallback))
        run_args = bench_run.parse_args(
            [
                "--base-url", args.base_url,
                "--name", f"rate-{rate:g}",
                "--n", str(args.n),
                "--rate", str(rate),
                "--seed", str(args.seed),
                "--max-tokens-cap", str(args.max_tokens_cap),
                "--warmup", "0",
                "--out-dir", str(out),
            ]
            + (["--synthetic"] if args.synthetic else [])
            + (["--ttft-slo", str(args.ttft_slo), "--tpot-slo", str(args.tpot_slo)] if slo else [])
        )  # fmt: skip
        summary = read_results(bench_run.run(run_args, transport))["summary"]
        index["rates"].append(rate)
        index["files"].append(f"rate-{rate:g}.json")
        total = summary["completed"] + summary["failed"]
        p99 = summary["ttft_s"]["p99"]
        if total and summary["failed"] / total > args.max_fail_rate:
            index["stopped"] = {"rate": rate, "reason": "fail_rate"}
            break
        if p99 is not None and p99 > args.ttft_p99_limit:
            index["stopped"] = {"rate": rate, "reason": "ttft_p99"}
            break
    if slo:
        points = [
            (rate, read_results(out / f)["summary"]["slo"]["attainment"])
            for rate, f in zip(index["rates"], index["files"], strict=True)
        ]
        index["attainment"] = [a for _, a in points]
        index["goodput"] = goodput_from_sweep(points, args.slo_goal)
        # Every rate passed: the real goodput is higher than anything tested.
        index["goodput_lower_bound"] = all(a >= args.slo_goal for _, a in points)
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return out


def main(argv: list[str] | None = None) -> Path:
    out = run(parse_args(argv))
    print(f"wrote {out}/index.json")
    return out


if __name__ == "__main__":
    main()
