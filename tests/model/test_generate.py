from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.interfaces import ModelRunner, SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, greedy_generate
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import NoCacheRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_runner_in_engine():
    runner = NoCacheRunner(tiny_model())
    assert isinstance(runner, ModelRunner)
    engine = LLMEngine(runner)
    engine.add_request("a", [1, 2, 3], SamplingParams(temperature=0, max_tokens=3))
    engine.add_request("b", [4, 5], SamplingParams(temperature=0, max_tokens=3))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    for rid in "ab":
        assert engine.seqs[rid].num_output_tokens == 3
    assert {o.finish_reason for o in outputs if o.finished} == {"length"}


def test_stops_at_eos():
    model = tiny_model()
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()  # every score becomes 0, so argmax is token 0
    assert greedy_generate(model, [1, 2], max_new_tokens=5, eos_ids=frozenset({0})) == []


@pytest.mark.model
@pytest.mark.parametrize("question", ["What is a KV cache?", "Name three prime numbers."])
def test_greedy_matches_hf(question):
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
        # Qwen's generation_config adds a repetition penalty even in greedy mode: switch it off.
        hf = ref.generate(
            torch.tensor([prompt]), max_new_tokens=32, do_sample=False, repetition_penalty=1.0
        )
    expected = [t for t in hf[0, len(prompt) :].tolist() if t not in EOS_IDS]
    assert greedy_generate(Qwen2ForCausalLM.from_pretrained(MODEL_DIR), prompt, 32) == expected
