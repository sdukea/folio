import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.chat import ChatRenderer, PlainRenderer
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import ChatMessage

HELLO = [ChatMessage(role="user", content="Hello!")]
BODY = {"model": "folio", "messages": [{"role": "user", "content": "Hi"}]}


@pytest.fixture
def client():
    with TestClient(create_app(FakeEngine(delay_s=0), renderer=PlainRenderer())) as c:
        yield c


def test_plain_render_qwen_format():
    text = PlainRenderer().render(HELLO)
    assert text.startswith("<|im_start|>system\n")
    assert "<|im_start|>user\nHello!<|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n")


@pytest.mark.skipif(
    not Path("models/Qwen2.5-0.5B-Instruct/tokenizer_config.json").exists(),
    reason="tokenizer files not downloaded",
)
@pytest.mark.parametrize(
    "messages",
    [HELLO, [ChatMessage(role="system", content="Be brief."), *HELLO]],
    ids=["default-system", "own-system"],
)
def test_plain_renderer_matches_the_real_template(messages):
    assert PlainRenderer().render(messages) == ChatRenderer().render(messages)


def test_chat_stream_order(client):
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as r:
        lines = [line for line in r.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "Hello from Folio!"


def test_chat_non_streaming(client):
    body = client.post("/v1/chat/completions", json=BODY).json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "Hello from Folio!"}
    assert choice["finish_reason"] == "stop"


def test_empty_messages_rejected(client):
    r = client.post("/v1/chat/completions", json={"model": "folio", "messages": []})
    assert r.status_code == 422
