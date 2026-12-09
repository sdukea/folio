import openai
import pytest
from fastapi.testclient import TestClient

from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, QueueFull, RequestTooLarge
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer


def engine_with_blocks(n: int, watermark: float = 0.0, **kwargs) -> LLMEngine:
    bm = BlockManager(n, 16, watermark=watermark)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    return LLMEngine(runner, scheduler=ContinuousScheduler(block_manager=bm), **kwargs)


def run_all(engine: LLMEngine) -> list[str]:
    """Step to the end; return request ids in the order they finished."""
    order = []
    while engine.has_unfinished():
        order += [o.request_id for o in engine.step() if o.finished]
    return order


def test_reject_never_fits():
    engine = engine_with_blocks(4)  # 64 tokens of KV in total
    with pytest.raises(RequestTooLarge, match="64 tokens"):
        engine.add_request("big", list(range(60)), SamplingParams(max_tokens=5))  # 65 tokens
    engine.add_request("ok", list(range(60)), SamplingParams(max_tokens=4))  # exactly 64
    assert run_all(engine) == ["ok"]


def test_watermark_counts_for_the_prompt():
    engine = engine_with_blocks(10, watermark=0.2)  # 2 blocks kept free at admission
    with pytest.raises(RequestTooLarge):
        engine.add_request("r", list(range(16 * 9)), SamplingParams(max_tokens=1))  # 9 blocks
    engine.add_request("r", list(range(16 * 8)), SamplingParams(max_tokens=1))  # 8: fits


def test_wait_then_admit():
    engine = engine_with_blocks(4)
    engine.add_request("r1", list(range(40)), SamplingParams(max_tokens=8))  # 3 blocks
    engine.add_request("r2", list(range(20)), SamplingParams(max_tokens=4))  # 2 blocks
    engine.step()
    assert [s.request_id for s in engine.scheduler.running] == ["r1"]  # r2 waits for memory
    assert run_all(engine) == ["r1", "r2"]  # and starts once r1 gives its blocks back


def test_max_model_len():
    engine = engine_with_blocks(100, max_model_len=100)
    with pytest.raises(RequestTooLarge, match="max_model_len"):
        engine.add_request("r", list(range(60)), SamplingParams(max_tokens=50))
    engine.add_request("r", list(range(60)), SamplingParams(max_tokens=40))


def test_queue_full():
    engine = engine_with_blocks(100, max_waiting=2)
    engine.add_request("a", [1], SamplingParams(max_tokens=2))
    engine.add_request("b", [1], SamplingParams(max_tokens=2))
    with pytest.raises(QueueFull):
        engine.check_queue()
    engine.step()  # both start running, so the queue is empty again
    engine.check_queue()


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]


def tiny_app(**kwargs):
    engine = engine_with_blocks(4, **kwargs)
    return create_app(AsyncEngine(engine, CharTokenizer()), renderer=PlainRenderer())


def test_http_400():
    with TestClient(tiny_app()) as client:
        r = client.post("/v1/completions", json={"model": "f", "prompt": "x" * 80, "stream": True})
        ok = client.post("/v1/completions", json={"model": "f", "prompt": "x" * 8})
    assert r.status_code == 400
    assert "KV capacity" in r.json()["error"]["message"]
    assert ok.status_code == 200


def test_openai_sdk_sees_bad_request():
    with TestClient(tiny_app()) as http:
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=http)
        with pytest.raises(openai.BadRequestError):
            sdk.completions.create(model="f", prompt="x" * 80)


def test_http_429():
    app = tiny_app(max_waiting=1)
    bridge = app.state.engine
    with TestClient(app) as client:
        bridge.pending.append(("add", "queued", [1], SamplingParams()))  # one already queued
        r = client.post("/v1/completions", json={"model": "f", "prompt": "hi"})
        bridge.pending.clear()
    assert r.status_code == 429
    assert r.headers["retry-after"] == "1"
