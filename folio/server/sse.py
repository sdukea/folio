"""Server-Sent Events encoding for OpenAI-compatible streaming."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

from folio.interfaces import EngineClient, RequestOutput, SamplingParams


def sse_event(payload: dict | str) -> bytes:
    """Encode one SSE event: b'data: <compact JSON or raw string>' followed by a blank line."""
    text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    return f"data: {text}\n\n".encode()


async def completion_stream(
    engine: EngineClient,
    request_id: str,
    model: str,
    prompt: str,
    params: SamplingParams,
    *,
    prompt_tokens: int = 0,
    include_usage: bool = False,
) -> AsyncIterator[bytes]:
    """Yield one OpenAI text_completion chunk per engine output, then the [DONE] marker."""
    created = int(time.time())
    completion_tokens = 0
    try:
        async for out in engine.generate(request_id, prompt, params):
            completion_tokens += len(out.new_token_ids)
            yield sse_event(completion_chunk(request_id, created, model, out))
    except asyncio.CancelledError:
        # The client disconnected and the server cancelled us: free the request's work.
        await engine.abort(request_id)
        raise
    if include_usage:
        yield sse_event(
            usage_chunk(
                request_id, created, model, "text_completion", prompt_tokens, completion_tokens
            )
        )
    yield sse_event("[DONE]")


def usage_chunk(
    request_id: str, created: int, model: str, obj: str, prompt_tokens: int, completion_tokens: int
) -> dict:
    """OpenAI's final usage chunk: token counts and an empty choices list."""
    return {
        "id": request_id,
        "object": obj,
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def completion_chunk(request_id: str, created: int, model: str, out: RequestOutput) -> dict:
    """One OpenAI text_completion chunk for one engine output."""
    return {
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": out.delta_text,
                "logprobs": None,
                "finish_reason": out.finish_reason,
            }
        ],
    }
