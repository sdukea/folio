"""The memory-cap experiment: how many requests fit at the same time under a memory cap?"""

from __future__ import annotations

import asyncio

import httpx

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
