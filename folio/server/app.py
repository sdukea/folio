"""Folio's OpenAI-compatible HTTP API."""

from __future__ import annotations

from fastapi import FastAPI

from folio.interfaces import EngineClient
from folio.server.fake_engine import FakeEngine


def create_app(engine: EngineClient | None = None, *, fake: bool = False) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient."""
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    app = FastAPI(title="Folio", version="0.1.0")
    app.state.engine = engine if engine is not None else FakeEngine()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "engine": type(app.state.engine).__name__}

    return app


def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
