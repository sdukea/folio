import asyncio
import json

import httpx
import pytest

from folio.bench.memcap import burst_once, find_max_users, predict_max_users
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stop import StopChecker
from folio.interfaces import SamplingParams, SequenceStatus
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer


def test_predictions():
    assert predict_max_users(4_531, 1_024, "paged") == 70  # 4,531 // 64 blocks
    assert predict_max_users(4_531, 1_024, "reserved", max_model_len=2_048) == 35  # // 128
    assert predict_max_users(4_531, 1_024, "paged", watermark_blocks=46) == 70
    with pytest.raises(ValueError):
        predict_max_users(4_531, 1_024, "contiguous")


def test_ignore_eos():
    checker = StopChecker(SamplingParams(max_tokens=5, ignore_eos=True), eos_ids=frozenset({0}))
    finishes = [checker.update(0, "", i)[1] for i in range(1, 6)]  # EOS every time
    assert finishes == [None] * 4 + [SequenceStatus.FINISHED_LENGTH]


def test_ignore_eos_through_engine():
    runner = FakeModelRunner(eos_after={"r": 2})  # EOS as the 2nd output token
    engine = LLMEngine(runner)
    engine.add_request("r", [1, 2], SamplingParams(max_tokens=5, ignore_eos=True))
    while engine.has_unfinished():
        engine.step()
    assert engine.seqs["r"].num_output_tokens == 5


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "x" * len(ids)


def test_burst_once_fake():
    runner = FakeModelRunner(vocab_size=256, decode_s=0.005)
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=8))
    app = create_app(AsyncEngine(engine, CharTokenizer()), renderer=PlainRenderer())

    async def go():
        async with app.router.lifespan_context(app):  # starts the engine loop, as a server does
            transport = httpx.ASGITransport(app=app)
            return await burst_once("http://t", 4, 10, 20, transport=transport, poll_s=0.01)

    result = asyncio.run(go())
    assert result["peak_running"] == 4
    assert result["preemptions"] == 0
    assert result["completed"] == 4


def test_find_max_users_fake(tmp_path):
    calls = []

    async def fake_burst(base_url, n, prompt_tokens, output_tokens, transport=None):
        calls.append(n)
        ok = n <= 37  # this "server" fits 37 at once
        return {"n": n, "peak_running": n if ok else 37, "preemptions": 0 if ok else 3,
                "completed": n}  # fmt: skip

    found = asyncio.run(find_max_users("http://t", 35, 512, 512, tmp_path, burst=fake_burst))
    assert found == 37
    assert len(calls) <= 8 and len(calls) == len(set(calls))  # no burst is sent twice
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["max_users"] == 37 and index["probes"]["38"] is False
    assert (tmp_path / "n-37.json").exists()


def test_find_max_users_far_off(tmp_path):
    async def fake_burst(base_url, n, prompt_tokens, output_tokens, transport=None):
        ok = n <= 5
        return {"n": n, "peak_running": n, "preemptions": 0 if ok else 1, "completed": n}

    assert asyncio.run(find_max_users("http://t", 70, 1, 1, tmp_path, burst=fake_burst)) == 5
