from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, PagedRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5, 6, 7, 8] * 4, [9], [10, 11] * 10]  # 3, 20, 1 and 20 tokens
MAX_TOKENS = [20, 15, 30, 12]


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def record_logits(runner) -> list[torch.Tensor]:
    """Keep every step's logits by wrapping the model's forward_packed."""
    seen, original = [], runner.model.forward_packed

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    runner.model.forward_packed = wrapped
    return seen


def serve(runner, prompts=PROMPTS, max_tokens=MAX_TOKENS, join_step=3) -> dict:
    """Three requests start; the fourth joins at step join_step, as under real traffic."""
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    params = [SamplingParams(temperature=0, max_tokens=m) for m in max_tokens]
    for i in range(len(prompts) - 1):
        engine.add_request(f"r{i}", prompts[i], params[i])
    step = 0
    while engine.has_unfinished() or step <= join_step:
        if step == join_step:
            engine.add_request(f"r{len(prompts) - 1}", prompts[-1], params[-1])
        engine.step()
        step += 1
    return {rid: seq.output_token_ids for rid, seq in engine.seqs.items()}


def test_paged_equals_contiguous():
    model = tiny_model()
    contiguous, paged = BatchedRunner(model), PagedRunner(model, num_blocks=32, seed=7)
    a_logits, b_logits = record_logits(contiguous), record_logits(paged)
    assert serve(paged) == serve(contiguous)
    assert len(a_logits) == len(b_logits)
    for a, b in zip(a_logits, b_logits, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_blocks_are_scattered_and_returned():
    paged = PagedRunner(tiny_model(), num_blocks=32, seed=7)
    serve(paged)
    assert paged.allocator.num_free == 32 and paged.tables == {}
    paged.allocator.check()


@pytest.mark.model
def test_real_paged():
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
    paged = serve(PagedRunner(model, num_blocks=64, seed=3), prompts, [32, 32], join_step=0)
    contiguous = serve(BatchedRunner(model), prompts, [32, 32], join_step=0)
    assert paged == contiguous
