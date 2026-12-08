import openai
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


def real_engine_app():
    bridge = AsyncEngine(LLMEngine(FakeModelRunner()), CharTokenizer())
    return create_app(bridge, renderer=PlainRenderer()), bridge


def test_lifespan_starts_and_stops():
    app, bridge = real_engine_app()
    with TestClient(app):
        assert bridge._task is not None and not bridge._task.done()
    assert bridge._task.done()


def test_stream_through_real_engine():
    app, _ = real_engine_app()
    with TestClient(app) as http:
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=http)
        stream = sdk.chat.completions.create(
            model="folio", messages=[{"role": "user", "content": "Hi"}], max_tokens=5, stream=True
        )
        chunks = list(stream)
    contents = [c.choices[0].delta.content for c in chunks if c.choices[0].delta.content]
    assert len(contents) == 5
    assert chunks[-1].choices[0].finish_reason == "length"


def test_prompt_tokens_usage():
    app, _ = real_engine_app()
    with TestClient(app) as http:
        body = http.post("/v1/completions", json={"model": "folio", "prompt": "Hello"}).json()
    assert body["usage"]["prompt_tokens"] == 5  # CharTokenizer: one token per character
