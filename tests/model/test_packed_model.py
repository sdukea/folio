from pathlib import Path

import pytest
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.store import SeqCacheStore
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams(temperature=0))
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def packed_prefill(model, prompts: list[list[int]]):
    seqs = [running(f"r{i}", p) for i, p in enumerate(prompts)]
    store = SeqCacheStore(model.cfg, dtype=model.model.embed_tokens.weight.dtype)
    for seq in seqs:
        store.add(seq.request_id, seq.num_tokens + 8)
    sched = SchedulerOutput(seqs, is_prefill=True, num_batched_tokens=sum(len(p) for p in prompts))
    logits = model.forward_packed(build_packed_batch(sched), store, [s.request_id for s in seqs])
    return logits, store


def solo_prefill(model, prompt: list[int]):
    """The Week 4 way: one prompt, one contiguous cache."""
    c = model.cfg
    max_len = len(prompt) + 8
    cache = ContiguousKVCache(
        c.num_hidden_layers, max_len, c.num_key_value_heads, c.head_dim, torch.float32
    )
    logits = model(torch.tensor(prompt), torch.arange(len(prompt)), cache=cache, last_only=True)
    return logits[0], cache


PROMPTS = [[5, 6, 7, 8, 9], [10, 11], [12, 13, 14, 15, 16, 17, 18, 19, 20]]


@torch.no_grad()
def test_packed_prefill_equals_solo():
    model = tiny_model()
    logits, _ = packed_prefill(model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        expected, _ = solo_prefill(model, prompt)
        torch.testing.assert_close(logits[i], expected, atol=1e-4, rtol=1e-4)
        assert logits[i].argmax() == expected.argmax()


@torch.no_grad()
def test_cache_contents_match():
    model = tiny_model()
    _, store = packed_prefill(model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        _, cache = solo_prefill(model, prompt)
        for layer in range(model.cfg.num_hidden_layers):
            packed_k, packed_v = store.read(layer, f"r{i}", len(prompt))
            solo_k, solo_v = cache.read(layer, len(prompt))
            torch.testing.assert_close(packed_k, solo_k, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(packed_v, solo_v, atol=1e-5, rtol=1e-5)


@pytest.mark.model
@torch.no_grad()
def test_real_packed_prefill():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    def chat(question: str) -> list[int]:
        messages = [{"role": "user", "content": question}]
        return tok.encode(
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    prompts = [chat("What is a KV cache?"), chat("Name three prime numbers.")]
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    logits, _ = packed_prefill(model, prompts)
    for i, prompt in enumerate(prompts):
        expected, _ = solo_prefill(model, prompt)
        assert logits[i].argmax() == expected.argmax()
