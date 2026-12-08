"""Turn OpenAI chat messages into Qwen2.5's prompt format, and stream chat chunks."""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator
from typing import Protocol

from folio.interfaces import EngineClient, SamplingParams
from folio.server.schemas import ChatMessage
from folio.server.sse import sse_event, usage_chunk

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class Renderer(Protocol):
    def render(self, messages: list[ChatMessage]) -> str: ...


class PlainRenderer:
    """Qwen2.5's chat format written out by hand. Needs no tokenizer files (used in tests)."""

    def render(self, messages: list[ChatMessage]) -> str:
        if not messages or messages[0].role != "system":
            messages = [ChatMessage(role="system", content=DEFAULT_SYSTEM), *messages]
        turns = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages]
        return "".join(turns) + "<|im_start|>assistant\n"


class ChatRenderer:
    """The model's own chat template, from its tokenizer files."""

    def __init__(self, model_dir: str = "models/Qwen2.5-0.5B-Instruct") -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)

    def render(self, messages: list[ChatMessage]) -> str:
        return self.tok.apply_chat_template(
            [m.model_dump() for m in messages], tokenize=False, add_generation_prompt=True
        )


async def chat_stream(
    engine: EngineClient,
    request_id: str,
    model: str,
    prompt: str,
    params: SamplingParams,
    *,
    prompt_tokens: int = 0,
    include_usage: bool = False,
) -> AsyncIterator[bytes]:
    """OpenAI's chat stream: a role chunk, content chunks, an empty final chunk, then [DONE]."""
    created = int(time.time())

    def chunk(delta: dict, finish_reason: str | None = None) -> bytes:
        return sse_event(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
        )

    yield chunk({"role": "assistant"})
    reason, completion_tokens = None, 0
    try:
        async for out in engine.generate(request_id, prompt, params):
            completion_tokens += len(out.new_token_ids)
            if out.delta_text:
                yield chunk({"content": out.delta_text})
            reason = out.finish_reason
    except asyncio.CancelledError:
        await engine.abort(request_id)  # the client disconnected
        raise
    yield chunk({}, reason)
    if include_usage:
        yield sse_event(
            usage_chunk(
                request_id,
                created,
                model,
                "chat.completion.chunk",
                prompt_tokens,
                completion_tokens,
            )
        )
    yield sse_event("[DONE]")
