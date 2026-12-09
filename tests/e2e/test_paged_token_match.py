"""The whole paged engine (factory, block manager, paged runner) against known-good outputs."""

import asyncio
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, first_divergence
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5] * 9, [6], [7, 8, 9] * 6, [10, 11], [12] * 33]  # 1 to 33 tokens
MAX_TOKENS = [20, 15, 30, 12, 40, 18]
ARRIVALS = [0, 0, 2, 3, 3, 7]  # the engine step at which each request arrives


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def serve(engine: LLMEngine, prompts, max_tokens, arrivals) -> dict[str, list[int]]:
    """Add each request at its arrival step, run to the end, return every output's tokens."""
    step = 0
    while engine.has_unfinished() or step <= max(arrivals):
        for i, arrival in enumerate(arrivals):
            if arrival == step:
                params = SamplingParams(temperature=0, max_tokens=max_tokens[i])
                engine.add_request(f"r{i}", prompts[i], params)
        engine.step()
        step += 1
    return {
        rid: [t for t in s.output_token_ids if t not in EOS_IDS] for rid, s in engine.seqs.items()
    }


def test_tiny_paged_e2e():
    model = tiny_model()
    budget = 64 * 16 * kv_bytes_per_token(model)  # 64 blocks: plenty, so nobody waits
    paged = build_paged_engine(model, kv_budget_bytes=budget)
    contiguous = LLMEngine(BatchedRunner(model), scheduler=ContinuousScheduler())
    expected = serve(contiguous, PROMPTS, MAX_TOKENS, ARRIVALS)
    assert serve(paged, PROMPTS, MAX_TOKENS, ARRIVALS) == expected
    assert paged.scheduler.block_manager.num_free_blocks == 64  # every block came back


def chat_prompts():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    questions = ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."]
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    return tok, texts, [tok.encode(t) for t in texts]


def hf_greedy(prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = ref.generate(
                torch.tensor([p]), max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.0,
            )  # fmt: skip
            out.append([t for t in ids[0, len(p) :].tolist() if t not in EOS_IDS])
    return out


def real_paged_engine(tokenizer=None) -> LLMEngine:
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)  # float32 on the CPU, like HF
    return build_paged_engine(model, tokenizer, kv_budget_bytes=64 * 2**20)


@pytest.mark.model
def test_real_paged_vs_hf():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    _, _, prompts = chat_prompts()
    expected = hf_greedy(prompts, 64)
    ours = serve(real_paged_engine(), prompts, [64] * 3, [0, 0, 0])  # all three batched
    for i, want in enumerate(expected):
        got = ours[f"r{i}"]
        assert got == want, f"r{i}: first difference at token {first_divergence(got, want)}"


@pytest.mark.model
def test_real_paged_http():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    tok, texts, prompts = chat_prompts()
    expected = [tok.decode(t, skip_special_tokens=True) for t in hf_greedy(prompts, 64)]
    app = create_app(AsyncEngine(real_paged_engine(tok), tok), renderer=PlainRenderer())

    async def ask_all(client) -> list[str]:  # the three requests at once, as real users would
        def ask(text: str) -> str:
            body = {"model": "folio", "prompt": text, "max_tokens": 64, "temperature": 0}
            return client.post("/v1/completions", json=body).json()["choices"][0]["text"]

        return await asyncio.gather(*(asyncio.to_thread(ask, t) for t in texts))

    with TestClient(app) as client:
        assert asyncio.run(ask_all(client)) == expected
