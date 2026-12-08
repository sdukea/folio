import asyncio
import contextlib
import json
from pathlib import Path

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams, SequenceStatus
from folio.server.bridge import AsyncEngine
from folio.server.chat import chat_stream
from folio.server.sse import completion_stream

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


@pytest.mark.parametrize("stream_fn", [completion_stream, chat_stream], ids=["completion", "chat"])
async def test_disconnect_aborts_request(stream_fn):
    engine = LLMEngine(FakeModelRunner(decode_s=0.005))
    bridge = AsyncEngine(engine, CharTokenizer())
    await bridge.start()
    received = []

    async def handler():
        async for event in stream_fn(bridge, "r", "folio", "Hi", SamplingParams(max_tokens=200)):
            received.append(event)

    task = asyncio.create_task(handler())
    while len(received) < 2:
        await asyncio.sleep(0.005)
    task.cancel()  # exactly what the server does when the client goes away
    with contextlib.suppress(asyncio.CancelledError):
        await task
    for _ in range(40):  # give the engine loop a moment to process the abort
        if not engine.has_unfinished():
            break
        await asyncio.sleep(0.005)
    await bridge.stop()
    assert engine.seqs["r"].status is SequenceStatus.FINISHED_ABORTED
    assert engine.seqs["r"].num_output_tokens < 200


@pytest.mark.model
def test_real_model_stream():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from fastapi.testclient import TestClient

    from folio.server.__main__ import build_real_app, parse_args

    body = {
        "model": "folio",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8,
        "stream": True,
    }
    with TestClient(build_real_app(parse_args(["--model", str(MODEL_DIR)]))) as http:
        with http.stream("POST", "/v1/chat/completions", json=body) as r:
            lines = [line for line in r.iter_lines() if line.startswith("data: {")]
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.strip()  # the real model said something
    assert chunks[-1]["choices"][0]["finish_reason"] in {"length", "stop"}
