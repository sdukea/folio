"""Folio's OpenAI-compatible HTTP API."""

from __future__ import annotations

import uuid
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

from folio.bench.memory import MemoryMonitor
from folio.engine.engine import QueueFull, RequestTooLarge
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
    """Stand-in token counter for engines without a tokenizer (the FakeEngine)."""
    return len(text.split())


def create_app(
    engine: EngineClient | None = None,
    *,
    fake: bool = False,
    count_tokens: Callable[[str], int] | None = None,
    renderer: Renderer | None = None,
    server_config: dict | None = None,
) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient.

    If the engine has start() and stop() (like AsyncEngine), they run with the server.
    """
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    engine = engine if engine is not None else FakeEngine()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.memory.start()
        if hasattr(engine, "start"):
            await engine.start()
        try:
            yield  # the server handles requests while we're paused here
        finally:
            if hasattr(engine, "stop"):
                await engine.stop()
            app.state.memory.stop()

    app = FastAPI(title="Folio", version="0.3.0", lifespan=lifespan)
    app.state.engine = engine

    def openai_error(status: int, message: str, kind: str, headers=None) -> JSONResponse:
        """The error body OpenAI's API uses, so SDKs raise their usual exceptions."""
        body = {"error": {"message": message, "type": kind, "param": None, "code": None}}
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(RequestTooLarge)
    async def too_large(request: Request, exc: RequestTooLarge) -> JSONResponse:
        return openai_error(400, str(exc), "invalid_request_error")

    @app.exception_handler(QueueFull)
    async def queue_full(request: Request, exc: QueueFull) -> JSONResponse:
        # Retry-After tells well-behaved clients (and the OpenAI SDK) when to try again.
        return openai_error(429, str(exc), "rate_limit_error", headers={"Retry-After": "1"})

    def check(prompt: str, params) -> None:
        """Reject before streaming starts: once a 200 header is sent, no 400 is possible."""
        check_engine = getattr(app.state.engine, "check", None)
        if check_engine is not None:
            check_engine(prompt, params)

    app.state.memory = MemoryMonitor()
    tokenizer = getattr(engine, "tokenizer", None)
    if count_tokens is None:
        count_tokens = (lambda t: len(tokenizer.encode(t))) if tokenizer else count_words
    app.state.count_tokens = count_tokens
    is_fake = isinstance(app.state.engine, FakeEngine)  # needs no tokenizer files, so CI can run it
    app.state.renderer = renderer or (PlainRenderer() if is_fake else ChatRenderer())

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "engine": type(app.state.engine).__name__}

    @app.get("/v1/engine/stats")
    async def engine_stats() -> dict:
        """Live engine numbers: how many requests run and wait, and how big the last step was."""
        if not hasattr(app.state.engine, "stats"):
            raise HTTPException(status_code=404, detail="this engine has no statistics")
        return app.state.engine.stats()

    @app.get("/v1/engine/memory")
    async def engine_memory() -> dict:
        """The server's memory now and at its peak since the last reset, in bytes."""
        return app.state.memory.snapshot()

    @app.post("/v1/engine/memory/reset")
    async def engine_memory_reset() -> dict:
        """Start a new peak measurement: a benchmark calls this before it starts."""
        app.state.memory.reset()
        return app.state.memory.snapshot()

    @app.get("/v1/engine/config")
    async def engine_config() -> dict:
        """How this server was started, so every benchmark result can record it."""
        return server_config or {"engine": type(app.state.engine).__name__}

    @app.post("/v1/completions", response_model=None)
    async def completions(req: CompletionRequest) -> CompletionResponse | StreamingResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        check(req.prompt, params)
        if req.stream:
            stream = completion_stream(
                app.state.engine,
                request_id,
                req.model,
                req.prompt,
                params,
                prompt_tokens=app.state.count_tokens(req.prompt),
                include_usage=bool(req.stream_options and req.stream_options.include_usage),
            )
            return StreamingResponse(
                stream,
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
        check(prompt, params)
        if req.stream:
            stream = chat_stream(
                app.state.engine,
                request_id,
                req.model,
                prompt,
                params,
                prompt_tokens=app.state.count_tokens(prompt),
                include_usage=bool(req.stream_options and req.stream_options.include_usage),
            )
            return StreamingResponse(
                stream,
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
