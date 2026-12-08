"""Send streaming requests to an OpenAI-compatible server and time every chunk."""

from __future__ import annotations

import asyncio
import json
import time

import httpx

from folio.bench.metrics import RequestRecord


def has_text(chunk: dict) -> bool:
    """True if a completion or chat chunk carries generated text."""
    for choice in chunk.get("choices", []):
        if choice.get("text") or (choice.get("delta") or {}).get("content"):
            return True
    return False


async def send_request(
    client: httpx.AsyncClient, url: str, payload: dict, request_id: str
) -> RequestRecord:
    """Stream one request; timestamp every chunk with text. Failures are recorded, not raised."""
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    rec = RequestRecord(request_id=request_id, send_time=time.perf_counter())
    chunks_with_text = 0
    try:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    rec.output_tokens = chunk["usage"]["completion_tokens"]
                    rec.prompt_tokens = chunk["usage"]["prompt_tokens"]
                if has_text(chunk):
                    rec.chunk_times.append(time.perf_counter())
                    chunks_with_text += 1
        if not rec.output_tokens:  # the server sent no usage chunk: count text chunks instead
            rec.output_tokens = chunks_with_text
    except Exception as exc:  # noqa: BLE001 - every failure becomes part of the results
        rec.ok, rec.error = False, f"{type(exc).__name__}: {exc}"
    return rec


async def run_concurrent(
    base_url: str, payloads: list[dict], concurrency: int, transport=None
) -> list[RequestRecord]:
    """Send every payload, at most `concurrency` at a time (a closed-loop benchmark)."""
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 8)
    async with httpx.AsyncClient(
        base_url=base_url, transport=transport, timeout=600, limits=limits
    ) as client:

        async def one(i: int, payload: dict) -> RequestRecord:
            async with sem:  # waits here while `concurrency` requests are already in flight
                return await send_request(client, endpoint(payload), payload, f"req-{i}")

        return await asyncio.gather(*(one(i, p) for i, p in enumerate(payloads)))


def endpoint(payload: dict) -> str:
    """Chat payloads have messages; completion payloads have a prompt."""
    return "/v1/chat/completions" if "messages" in payload else "/v1/completions"


async def run_with_arrivals(
    base_url: str, payloads: list[dict], times: list[float], transport=None
) -> tuple[list[RequestRecord], float]:
    """Open loop: start request i at times[i], however busy the server is.

    Returns the records and the run's duration (from the start to the last response).
    """
    limits = httpx.Limits(max_connections=len(payloads) + 8)
    async with httpx.AsyncClient(
        base_url=base_url, transport=transport, timeout=600, limits=limits
    ) as client:
        start = time.perf_counter()

        async def one(i: int, payload: dict) -> RequestRecord:
            await asyncio.sleep(max(0.0, start + times[i] - time.perf_counter()))
            return await send_request(client, endpoint(payload), payload, f"req-{i}")

        records = await asyncio.gather(*(one(i, p) for i, p in enumerate(payloads)))
        return records, time.perf_counter() - start
