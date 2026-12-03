import json

from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
from folio.server.sse import sse_event

BODY = {"model": "folio", "prompt": "Hi", "stream": True}


def test_sse_event_format():
    assert sse_event({"a": 1}) == b'data: {"a":1}\n\n'
    assert sse_event("[DONE]") == b"data: [DONE]\n\n"


def stream_lines(body: dict) -> list[str]:
    """POST a streaming request and return its non-empty lines."""
    with TestClient(create_app(FakeEngine(delay_s=0))) as client:
        with client.stream("POST", "/v1/completions", json=body) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            return [line for line in r.iter_lines() if line]


def chunks(lines: list[str]) -> list[dict]:
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]


def test_stream_reassembles_fake_text():
    lines = stream_lines(BODY)
    assert lines[-1] == "data: [DONE]"
    assert all(line.startswith("data: {") for line in lines[:-1])
    assert "".join(c["choices"][0]["text"] for c in chunks(lines)) == "Hello from Folio!"


def test_only_last_chunk_has_finish_reason():
    reasons = [c["choices"][0]["finish_reason"] for c in chunks(stream_lines(BODY))]
    assert reasons == [None] * 4 + ["stop"]
