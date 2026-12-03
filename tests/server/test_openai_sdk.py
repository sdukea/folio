"""The real test of OpenAI compatibility: the official SDK must work against our server."""

import openai
import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

MESSAGES = [{"role": "user", "content": "Hi"}]


@pytest.fixture
def http():
    with TestClient(create_app(FakeEngine(delay_s=0), fake=True)) as client:
        yield client


@pytest.fixture
def sdk(http):
    # TestClient is an httpx client, so the SDK can send requests straight into the app.
    return openai.OpenAI(base_url="http://testserver/v1", api_key="test", http_client=http)


def test_chat_streaming(sdk):
    chunks = list(sdk.chat.completions.create(model="folio", messages=MESSAGES, stream=True))
    text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert text == "Hello from Folio!"
    assert chunks[-1].choices[0].finish_reason == "stop"


def test_chat_non_streaming(sdk):
    reply = sdk.chat.completions.create(model="folio", messages=MESSAGES)
    assert reply.choices[0].message.content == "Hello from Folio!"
    assert reply.usage.completion_tokens == 5


def test_completions_streaming(sdk):
    stream = sdk.completions.create(model="folio", prompt="Hi", stream=True)
    assert "".join(c.choices[0].text for c in stream) == "Hello from Folio!"


def test_raw_stream_has_separate_events(http):
    body = {"model": "folio", "messages": MESSAGES, "stream": True}
    with http.stream("POST", "/v1/chat/completions", json=body) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert len(lines) == 8  # role + 5 content pieces + final empty chunk + [DONE]
    assert lines[-1] == "data: [DONE]"
