import asyncio

import pytest
from fastapi.testclient import TestClient

from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def collect(engine, params, abort_after=None):
    """Run engine.generate to the end and return every output."""

    async def run():
        outs = []
        async for out in engine.generate("r", "Hi", params):
            outs.append(out)
            if abort_after is not None and len(outs) == abort_after:
                await engine.abort("r")
        return outs

    return asyncio.run(run())


def test_health():
    with TestClient(create_app(fake=True)) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "engine": "FakeEngine"}


def test_needs_an_engine():
    with pytest.raises(ValueError):
        create_app()


def test_fake_full_reply():
    outs = collect(FakeEngine(delay_s=0), SamplingParams())
    assert "".join(o.delta_text for o in outs) == "Hello from Folio!"
    assert [o.finished for o in outs] == [False] * 4 + [True]
    assert outs[-1].finish_reason == "stop"


def test_fake_respects_max_tokens():
    outs = collect(FakeEngine(delay_s=0), SamplingParams(max_tokens=2))
    assert "".join(o.delta_text for o in outs) == "Hello from"
    assert outs[-1].finish_reason == "length"


def test_fake_abort():
    outs = collect(FakeEngine(delay_s=0), SamplingParams(), abort_after=1)
    assert len(outs) == 2
    assert outs[-1].finished and outs[-1].finish_reason == "abort"
