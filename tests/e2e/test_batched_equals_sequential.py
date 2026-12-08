"""Batch invariance: a request's tokens must not depend on what else shares its batch."""

import asyncio
from pathlib import Path

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import first_divergence
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner
from folio.server.bridge import AsyncEngine

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10], [11, 12, 13], [14, 15], [16], [17, 18, 19, 20]]
MAX_TOKENS = [5, 9, 3, 12, 7, 4, 10, 6]


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def run(model, max_num_seqs: int, prompts=PROMPTS, max_tokens=MAX_TOKENS) -> dict[str, list[int]]:
    engine = LLMEngine(
        BatchedRunner(model), scheduler=ContinuousScheduler(max_num_seqs=max_num_seqs)
    )
    for i, (prompt, m) in enumerate(zip(prompts, max_tokens, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    tokens = {f"r{i}": [] for i in range(len(prompts))}
    while engine.has_unfinished():
        for out in engine.step():
            tokens[out.request_id] += out.new_token_ids
    return tokens


def explain(sequential: dict, batched: dict) -> str:
    for rid in sequential:
        if sequential[rid] != batched[rid]:
            return f"{rid} differs at token {first_divergence(sequential[rid], batched[rid])}"
    return ""


def test_tiny_batched_equals_sequential():
    model = tiny_model()
    sequential, batched = run(model, max_num_seqs=1), run(model, max_num_seqs=8)
    assert sequential == batched, explain(sequential, batched)


class IdTokenizer:
    """The bridge only needs encode(); prompts here are already token ids written as text."""

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in text.split()]


def test_tiny_through_bridge():
    model = tiny_model()

    async def go() -> dict[str, list[int]]:
        engine = LLMEngine(BatchedRunner(model), scheduler=ContinuousScheduler(max_num_seqs=8))
        bridge = AsyncEngine(engine, IdTokenizer())
        await bridge.start()

        async def one(i: int) -> list[int]:
            prompt = " ".join(map(str, PROMPTS[i]))
            params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS[i])
            return [
                t
                async for out in bridge.generate(f"r{i}", prompt, params)
                for t in out.new_token_ids
            ]

        results = await asyncio.gather(*(one(i) for i in range(len(PROMPTS))))
        await bridge.stop()
        return {f"r{i}": r for i, r in enumerate(results)}

    assert asyncio.run(go()) == run(model, max_num_seqs=1)


@pytest.mark.model
def test_real_batched_equals_sequential():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    def chat(question: str) -> list[int]:
        messages = [{"role": "user", "content": question}]
        return tok.encode(
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    questions = ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."]
    prompts = [chat(q) for q in questions]
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)  # float32 on the CPU
    sequential = run(model, 1, prompts, [32] * 3)
    batched = run(model, 3, prompts, [32] * 3)
    assert sequential == batched, explain(sequential, batched)
