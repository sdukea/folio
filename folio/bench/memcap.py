"""The memory-cap experiment: how many requests fit at the same time under a memory cap?"""

from __future__ import annotations

import argparse
import asyncio
import json
from collections.abc import Awaitable, Callable
from pathlib import Path

import httpx

from folio.bench.env import environment
from folio.engine.blocks import num_blocks_for


def predict_max_users(
    num_blocks: int,
    tokens_per_request: int,
    mode: str,
    max_model_len: int = 2048,
    watermark_blocks: int = 0,
) -> int:
    """How many requests fit at once, from block arithmetic alone.

    paged: a request holds blocks only for the tokens it really has (prompt + output).
    reserved: every request holds blocks for max_model_len tokens from the moment it starts,
    as a contiguous cache must (it can't know in advance how long the answer will be).
    """
    if mode not in ("paged", "reserved"):
        raise ValueError(f"mode must be 'paged' or 'reserved', got {mode!r}")
    usable = num_blocks - watermark_blocks
    per_request = num_blocks_for(tokens_per_request if mode == "paged" else max_model_len)
    return usable // per_request


def synthetic_prompt(prompt_tokens: int) -> str:
    """About prompt_tokens tokens for Qwen's tokenizer: ' hi' is one token."""
    return "hi" + " hi" * (prompt_tokens - 1)


async def burst_once(
    base_url: str,
    n: int,
    prompt_tokens: int,
    output_tokens: int,
    transport: httpx.AsyncBaseTransport | None = None,
    poll_s: float = 0.1,
) -> dict:
    """Send n identical requests at once; report how many ran together and what it cost.

    peak_running comes from polling GET /v1/engine/stats while the burst runs; preemptions
    is the stats' counter after minus before (0 on engines that never preempt).
    """
    payload = {
        "model": "folio",
        "prompt": synthetic_prompt(prompt_tokens),
        "max_tokens": output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,  # every request generates exactly output_tokens
    }
    async with httpx.AsyncClient(base_url=base_url, transport=transport, timeout=None) as client:
        await client.post("/v1/engine/memory/reset")
        before = (await client.get("/v1/engine/stats")).json()
        peak_running = 0
        done = asyncio.Event()

        async def poll() -> None:
            nonlocal peak_running
            while not done.is_set():
                stats = (await client.get("/v1/engine/stats")).json()
                peak_running = max(peak_running, stats["running"])
                await asyncio.sleep(poll_s)

        poller = asyncio.create_task(poll())
        responses = await asyncio.gather(
            *(client.post("/v1/completions", json=payload) for _ in range(n))
        )
        done.set()
        await poller
        after = (await client.get("/v1/engine/stats")).json()
        memory = (await client.get("/v1/engine/memory")).json()
    completed = sum(
        1
        for r in responses
        if r.status_code == 200 and r.json()["usage"]["completion_tokens"] == output_tokens
    )
    return {
        "n": n,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "peak_running": peak_running,
        "preemptions": after.get("preemptions", 0) - before.get("preemptions", 0),
        "completed": completed,
        "memory": memory,
    }


MEMCAP_SCHEMA = "folio.memcap/v1"
Burst = Callable[..., Awaitable[dict]]


def passed(result: dict) -> bool:
    """All n ran together, nobody was preempted, and every request finished in full."""
    n = result["n"]
    return result["peak_running"] == n and result["preemptions"] == 0 and result["completed"] == n


async def find_max_users(
    base_url: str,
    predicted: int,
    prompt_tokens: int,
    output_tokens: int,
    out_dir: str | Path,
    *,
    config: dict | None = None,
    burst: Burst = burst_once,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """The largest burst that passes, found by probing around the prediction and bisecting.

    Writes one file per burst (n-<n>.json) and index.json with the answer and every probe.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[int, dict] = {}

    async def probe(n: int) -> bool:
        if n not in results:
            results[n] = await burst(base_url, n, prompt_tokens, output_tokens, transport=transport)
            doc = {
                "schema": MEMCAP_SCHEMA,
                "config": config or {},
                "environment": environment(),
                "burst": results[n],
            }
            (out_dir / f"n-{n}.json").write_text(json.dumps(doc, indent=2) + "\n")
        return passed(results[n])

    lo, hi = max(1, int(predicted * 0.8)), int(predicted * 1.2) + 1
    while not await probe(lo):  # the prediction was too high: walk down until something passes
        if lo == 1:
            lo = 0
            break
        hi, lo = lo, max(1, lo // 2)
    while lo and await probe(hi):  # too low: walk up until something fails
        lo, hi = hi, hi * 2
    while hi - lo > 1:  # now lo passes and hi fails: halve the gap until they touch
        mid = (lo + hi) // 2
        if await probe(mid):
            lo = mid
        else:
            hi = mid
    index = {
        "schema": MEMCAP_SCHEMA,
        "max_users": lo,
        "predicted": predicted,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "config": config or {},
        "probes": {str(n): passed(r) for n, r in sorted(results.items())},
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return lo


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Find the max simultaneous users of a server")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--predicted", type=int, required=True, help="from predict_max_users")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--out-dir", required=True, help="e.g. results/memcap/2GiB-paged")
    args = ap.parse_args(argv)
    config = httpx.get(f"{args.base_url}/v1/engine/config").json()
    found = asyncio.run(
        find_max_users(
            args.base_url, args.predicted, args.prompt_tokens, args.output_tokens,
            args.out_dir, config=config,
        )
    )  # fmt: skip
    print(f"max simultaneous users: {found} (predicted {args.predicted})")
    return found


if __name__ == "__main__":
    main()
