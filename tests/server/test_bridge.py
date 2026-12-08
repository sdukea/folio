import asyncio

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams
from folio.server.bridge import AsyncEngine


class CharTokenizer:
    """A stand-in tokenizer: one id per character."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


async def started(runner) -> AsyncEngine:
    bridge = AsyncEngine(LLMEngine(runner), CharTokenizer())
    await bridge.start()
    return bridge


async def collect(bridge, rid: str, max_tokens: int = 4) -> list:
    return [o async for o in bridge.generate(rid, "hi", SamplingParams(max_tokens=max_tokens))]


async def test_concurrent_requests():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    results = await asyncio.gather(*(collect(bridge, f"r{i}") for i in range(5)))
    await bridge.stop()
    for i, outs in enumerate(results):
        assert len(outs) == 4
        assert all(o.request_id == f"r{i}" for o in outs)
        assert outs[-1].finished and outs[-1].finish_reason == "length"


async def test_loop_stays_responsive():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.001)
            ticks += 1

    task = asyncio.create_task(ticker())
    await collect(bridge, "r", max_tokens=5)
    task.cancel()
    await bridge.stop()
    assert ticks >= 10  # the event loop kept running while the engine stepped


class BrokenRunner(FakeModelRunner):
    def execute(self, sched):
        if len(self.history) == 1:
            raise RuntimeError("model crashed")
        return super().execute(sched)


async def test_engine_error_fails_streams():
    bridge = await started(BrokenRunner())
    with pytest.raises(RuntimeError, match="model crashed"):
        await asyncio.wait_for(collect(bridge, "r"), timeout=2)
    await bridge.stop()


async def test_abort():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    outs = []
    async for out in bridge.generate("r", "hi", SamplingParams(max_tokens=100)):
        outs.append(out)
        if len(outs) == 2:
            await bridge.abort("r")
    await bridge.stop()
    assert outs[-1].finished and outs[-1].finish_reason == "abort"
    assert len(outs) < 100
