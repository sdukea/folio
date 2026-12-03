"""Folio's OpenAI-compatible HTTP API."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from folio.interfaces import EngineClient
from folio.server.chat import ChatRenderer, PlainRenderer, Renderer, chat_stream
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    Usage,
)
from folio.server.sse import completion_stream


def count_words(text: str) -> int:
    """Stand-in token counter until the real tokenizer is connected in Week 3."""
    return len(text.split())


def create_app(
    engine: EngineClient | None = None,
    *,
    fake: bool = False,
    count_tokens: Callable[[str], int] = count_words,
    renderer: Renderer | None = None,
) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient."""
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    app = FastAPI(title="Folio", version="0.1.0")
    app.state.engine = engine if engine is not None else FakeEngine()
    app.state.count_tokens = count_tokens
    is_fake = isinstance(app.state.engine, FakeEngine)  # needs no tokenizer files, so CI can run it
    app.state.renderer = renderer or (PlainRenderer() if is_fake else ChatRenderer())

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "engine": type(app.state.engine).__name__}

    @app.post("/v1/completions", response_model=None)
    async def completions(req: CompletionRequest) -> CompletionResponse | StreamingResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        if req.stream:
            return StreamingResponse(
                completion_stream(app.state.engine, request_id, req.model, req.prompt, params),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        text, usage, reason = await collect(request_id, req.prompt, params)
        return CompletionResponse(
            id=request_id,
            model=req.model,
            choices=[CompletionChoice(text=text, finish_reason=reason)],
            usage=usage,
        )

    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
    ) -> ChatCompletionResponse | StreamingResponse:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        prompt = app.state.renderer.render(req.messages)
        if req.stream:
            return StreamingResponse(
                chat_stream(app.state.engine, request_id, req.model, prompt, params),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        text, usage, reason = await collect(request_id, prompt, params)
        message = ChatMessage(role="assistant", content=text)
        return ChatCompletionResponse(
            id=request_id,
            model=req.model,
            choices=[ChatChoice(message=message, finish_reason=reason)],
            usage=usage,
        )

    async def collect(request_id: str, prompt: str, params) -> tuple[str, Usage, str | None]:
        """Run a request to the end; return its text, token usage and finish reason."""
        text, n_tokens, reason = "", 0, None
        async for out in app.state.engine.generate(request_id, prompt, params):
            text += out.delta_text
            n_tokens += len(out.new_token_ids)
            reason = out.finish_reason
        prompt_tokens = app.state.count_tokens(prompt)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=n_tokens,
            total_tokens=prompt_tokens + n_tokens,
        )
        return text, usage, reason

    return app


def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
