import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
KEYS = {
    "running",
    "waiting",
    "finished",
    "steps",
    "prefill_steps",
    "decode_steps",
    "last_batch_size",
    "last_step_s",
    "preemptions",
    "recomputed_tokens",
}


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


def test_stats_counts():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=2))
    for i, m in enumerate([2, 5, 5]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    for _ in range(3):
        engine.step()
    stats = engine.stats()
    assert set(stats) == KEYS
    assert stats["running"] + stats["waiting"] + stats["finished"] == 3
    assert stats["steps"] == len(engine.timeline) == stats["prefill_steps"] + stats["decode_steps"]


def test_stats_endpoint():
    bridge = AsyncEngine(LLMEngine(FakeModelRunner()), CharTokenizer())
    with TestClient(create_app(bridge, renderer=PlainRenderer())) as client:
        client.post("/v1/completions", json={"model": "folio", "prompt": "Hi", "max_tokens": 3})
        stats = client.get("/v1/engine/stats").json()
    assert set(stats) == KEYS and stats["finished"] == 1


@pytest.mark.model
def test_real_continuous():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    from folio.model.qwen2 import Qwen2ForCausalLM
    from folio.model.runner import CachedRunner

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    engine = LLMEngine(
        CachedRunner(Qwen2ForCausalLM.from_pretrained(MODEL_DIR)),
        scheduler=ContinuousScheduler(max_num_seqs=4),
        tokenizer=tok,
    )
    bridge = AsyncEngine(engine, tok)

    async def go():
        await bridge.start()
        params = SamplingParams(temperature=0, max_tokens=8)

        async def one(i):
            return [o async for o in bridge.generate(f"r{i}", f"Count to {i + 3}.", params)]

        results = await asyncio.gather(*(one(i) for i in range(4)))
        await bridge.stop()
        return results

    results = asyncio.run(go())
    assert all(r[-1].finished for r in results)
    assert engine.stats()["steps"] < 4 * 8  # they shared steps instead of taking turns
