import json

import httpx
from fastapi.testclient import TestClient

from folio.bench.loadgen import run_concurrent, send_request
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

PAYLOAD = {"model": "folio", "prompt": "Hi there", "max_tokens": 5}


def fake_app():
    return create_app(FakeEngine(delay_s=0.001), fake=True)


def test_usage_chunk():
    body = {**PAYLOAD, "stream": True, "stream_options": {"include_usage": True}}
    with TestClient(fake_app()) as client, client.stream("POST", "/v1/completions", json=body) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    usage = json.loads(lines[-2].removeprefix("data: "))
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 5
    assert lines[-1] == "data: [DONE]"


async def test_concurrent_records():
    transport = httpx.ASGITransport(app=fake_app())
    records = await run_concurrent(
        "http://test", [PAYLOAD] * 10, concurrency=4, transport=transport
    )
    assert len(records) == 10
    for rec in records:
        assert rec.ok and len(rec.chunk_times) == 5 and rec.output_tokens == 5
        assert rec.chunk_times[0] >= rec.send_time


async def test_failures_recorded():
    transport = httpx.ASGITransport(app=fake_app())
    async with httpx.AsyncClient(base_url="http://test", transport=transport) as client:
        bad = await send_request(client, "/v1/nope", PAYLOAD, "bad")
        good = await send_request(client, "/v1/completions", PAYLOAD, "good")
    assert not bad.ok and "404" in bad.error
    assert good.ok
