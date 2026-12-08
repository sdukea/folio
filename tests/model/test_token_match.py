from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, first_divergence, generate_cached, greedy_generate
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import CachedRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 4]) == 2
    assert first_divergence([1, 2], [1, 2]) is None
    assert first_divergence([1, 2], [1, 2, 3]) == 2


def test_cached_equals_uncached_tiny():
    model = tiny_model()
    prompt = [5, 9, 13, 2]
    assert generate_cached(model, prompt, 12, eos_ids=frozenset()) == greedy_generate(
        model, prompt, 12, eos_ids=frozenset()
    )


def test_cached_runner_in_engine():
    runner = CachedRunner(tiny_model())
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    engine.add_request("a", [1, 2, 3], SamplingParams(temperature=0, max_tokens=3))
    engine.add_request("b", [4, 5], SamplingParams(temperature=0, max_tokens=5))
    while engine.has_unfinished():
        engine.step()
    assert engine.seqs["a"].num_output_tokens == 3
    assert engine.seqs["b"].num_output_tokens == 5
    assert runner.caches == {}  # the engine called free() for both


@pytest.mark.model
@pytest.mark.parametrize(
    "question",
    ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."],
)
def test_token_identical_vs_hf(question):
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    text = tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    prompt = tok.encode(text)
    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    with torch.no_grad():
        hf = ref.generate(
            torch.tensor([prompt]), max_new_tokens=64, do_sample=False, repetition_penalty=1.0
        )
    expected = [t for t in hf[0, len(prompt) :].tolist() if t not in EOS_IDS]
    ours = generate_cached(Qwen2ForCausalLM.from_pretrained(MODEL_DIR), prompt, 64)
    index = first_divergence(ours, expected)
    assert index is None, f"first difference at token {index}"
