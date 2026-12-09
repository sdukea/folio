"""Run one benchmark against an OpenAI-compatible server and write a results file.

Run: python -m folio.bench.run --name kv-cache-rate0.5 --n 30 --rate 0.5
The server must already be running (python -m folio.server).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

import httpx

from folio.bench.arrivals import arrival_times
from folio.bench.datasets import length_stats, load_sharegpt, sample
from folio.bench.energy import energy_summary, idle_power, nvml_meter
from folio.bench.env import git_commit
from folio.bench.loadgen import run_concurrent, run_with_arrivals
from folio.bench.results import write_results
from folio.bench.stats import aggregate_repeats
from folio.bench.traces import burstgpt_workload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--name", required=True, help="results file name, e.g. kv-cache-rate0.5")
    ap.add_argument("--n", type=int, default=30, help="number of requests")
    ap.add_argument(
        "--rate", type=float, default=0.5, help="requests per second; inf = all at once"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burstiness", type=float, default=1.0)
    ap.add_argument("--max-tokens-cap", type=int, default=64, help="keeps runs short on laptops")
    ap.add_argument("--synthetic", action="store_true", help="fixed prompts instead of ShareGPT")
    ap.add_argument("--trace", choices=["poisson", "burstgpt"], default="poisson")
    ap.add_argument("--warmup", type=int, default=3, help="requests sent first and not recorded")
    ap.add_argument("--ttft-slo", type=float, help="TTFT limit (s) for SLO attainment")
    ap.add_argument("--tpot-slo", type=float, help="TPOT limit (s) for SLO attainment")
    ap.add_argument("--repeats", type=int, default=1, help="run N times: <name>-r1.json, ...")
    ap.add_argument("--energy", action="store_true", help="GPU energy via NVML (T4)")
    ap.add_argument("--out-dir", default="results")
    return ap.parse_args(argv)


def build_payloads(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """The requests to send, and a description of the workload for the results file."""
    if args.synthetic:
        payload = {"model": "folio", "prompt": "word " * 128, "max_tokens": args.max_tokens_cap}
        return [payload] * args.n, {"synthetic": True, "max_tokens": args.max_tokens_cap}
    picked = sample(load_sharegpt(), args.n, seed=args.seed)
    payloads = [
        {"model": "folio", "prompt": r.prompt, "max_tokens": min(r.max_tokens, args.max_tokens_cap)}
        for r in picked
    ]
    return payloads, {"dataset": "sharegpt", **length_stats(picked)}


def run(args: argparse.Namespace, transport=None) -> Path:
    if args.trace == "burstgpt":  # real arrival times and lengths, scaled to --rate
        payloads, times = burstgpt_workload(args.n, args.rate, max_tokens_cap=args.max_tokens_cap)
        workload = {"dataset": "burstgpt", "n": args.n}
    else:
        payloads, workload = build_payloads(args)
        times = arrival_times(len(payloads), args.rate, seed=args.seed, burstiness=args.burstiness)
    if args.warmup:  # wake the server up: the first requests pay one-off costs
        asyncio.run(run_concurrent(args.base_url, payloads[: args.warmup], 1, transport))
    config = {k: v for k, v in vars(args).items() if k != "out_dir"}
    config["server"] = fetch_server_config(args.base_url, transport)
    config["git_commit"] = git_commit()  # the exact code that produced these numbers
    slo = (args.ttft_slo, args.tpot_slo) if args.ttft_slo and args.tpot_slo else None
    meter = nvml_meter() if args.energy else None
    if args.energy and meter is None:
        raise SystemExit("--energy needs an NVIDIA GPU with NVML: pip install -e '.[energy]'")
    idle_w = idle_power(meter) if meter else None  # once, before any request
    paths = []
    for r in range(1, args.repeats + 1):  # same workload and arrival times every repeat
        server_memory(args.base_url, transport, reset=True)  # peaks count from here
        j0 = meter.joules() if meter else 0.0
        records, duration = asyncio.run(
            run_with_arrivals(args.base_url, payloads, times, transport=transport)
        )
        energy = None
        if meter:
            tokens = sum(r.output_tokens for r in records if r.ok)
            energy = energy_summary(meter.joules() - j0, duration, idle_w, tokens)
        memory = server_memory(args.base_url, transport)
        name = args.name if args.repeats == 1 else f"{args.name}-r{r}"
        paths.append(
            write_results(
                name, config, records, duration, workload, args.out_dir, memory, slo, energy
            )
        )
    if args.repeats == 1:
        return paths[0]
    return aggregate_repeats(paths, args.name, args.out_dir)  # mean and 95% CI of the repeats


def fetch_server_config(base_url: str, transport=None) -> dict:
    """Ask the server how it was started (GET /v1/engine/config); {} if it can't say."""

    async def get() -> dict:
        async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
            r = await client.get("/v1/engine/config")
            return r.json() if r.status_code == 200 else {}

    return asyncio.run(get())


def server_memory(base_url: str, transport=None, reset: bool = False) -> dict:
    """The server's memory snapshot (reset=True restarts its peaks first); {} if unsupported."""

    async def call() -> dict:
        async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
            if reset:
                r = await client.post("/v1/engine/memory/reset")
            else:
                r = await client.get("/v1/engine/memory")
            return r.json() if r.status_code == 200 else {}

    return asyncio.run(call())


def main(argv: list[str] | None = None) -> Path:
    path = run(parse_args(argv))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
