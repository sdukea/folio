"""Replay real arrival traces: BurstGPT's recorded request times and lengths."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

BURSTGPT = "data/processed/burstgpt.parquet"


def synthetic_prompt(n_tokens: int) -> str:
    """Text that Qwen's tokenizer turns into exactly n_tokens tokens: "hello hello hello ..."."""
    if n_tokens < 1:
        raise ValueError("a prompt needs at least one token")
    return "hello" + " hello" * (n_tokens - 1)  # "hello" and " hello" are one token each


def load_burstgpt(path: str | Path = BURSTGPT, start: int = 0, n: int = 200) -> list[tuple]:
    """n consecutive requests from the trace as (time, request tokens, response tokens).

    Times are shifted so the first request is at 0.
    """
    rows = pq.read_table(path).slice(start, n).to_pylist()
    t0 = rows[0]["t"]
    return [(r["t"] - t0, r["request_tokens"], r["response_tokens"]) for r in rows]


def scale_times(times: list[float], target_rate: float) -> list[float]:
    """Stretch or squeeze the times so the average rate becomes target_rate, keeping the bursts."""
    span = times[-1] - times[0]
    original_rate = (len(times) - 1) / span if span > 0 else float("inf")
    factor = original_rate / target_rate
    return [t * factor for t in times]


def burstgpt_workload(
    n: int,
    target_rate: float,
    start: int = 0,
    max_tokens_cap: int = 256,
    prompt_cap: int = 1024,
    path: str | Path = BURSTGPT,
) -> tuple[list[dict], list[float]]:
    """Payloads with the trace's lengths (capped) and its arrival times scaled to target_rate."""
    rows = load_burstgpt(path, start, n)
    payloads = [
        {
            "model": "folio",
            "prompt": synthetic_prompt(max(1, min(req, prompt_cap))),
            "max_tokens": max(1, min(resp, max_tokens_cap)),
        }
        for _, req, resp in rows
    ]
    return payloads, scale_times([t for t, _, _ in rows], target_rate)
