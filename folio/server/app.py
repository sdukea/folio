"""Folio's OpenAI-compatible HTTP API."""

from __future__ import annotations

import uuid
from collections.abc import Callable

from fastapi import FastAPI
from fastapi.responses import StreamingResponse

from folio.interfaces import EngineClient
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import CompletionChoice, CompletionRequest, CompletionResponse, Usage
from folio.server.sse import completion_stream


def count_words(text: str) -> int:
    """Stand-in token counter until the real tokenizer is connected in Week 3."""
    return len(text.split())


def create_app(
    engine: EngineClient | None = None,
    *,
    fake: bool = False,
    count_tokens: Callable[[str], int] = count_words,
) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient."""
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    app = FastAPI(title="Folio", version="0.1.0")
    app.state.engine = engine if engine is not None else FakeEngine()
    app.state.count_tokens = count_tokens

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
        text, n_tokens, reason = "", 0, None
        async for out in app.state.engine.generate(request_id, req.prompt, params):
            text += out.delta_text
            n_tokens += len(out.new_token_ids)
            reason = out.finish_reason
        prompt_tokens = app.state.count_tokens(req.prompt)
        return CompletionResponse(
            id=request_id,
            model=req.model,
            choices=[CompletionChoice(text=text, finish_reason=reason)],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=n_tokens,
                total_tokens=prompt_tokens + n_tokens,
            ),
        )

    return app


def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
