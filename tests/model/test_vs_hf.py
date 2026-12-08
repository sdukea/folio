"""Our full model against Hugging Face's, on the real weights."""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def outputs():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    messages = [{"role": "user", "content": "What is a KV cache?"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = torch.tensor(tok.encode(text))
    ref = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    ours = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    with torch.no_grad():
        hf = ref(ids[None], output_hidden_states=True)
        states: list[torch.Tensor] = []
        logits = ours(ids, torch.arange(len(ids)), capture=states)
    return hf, logits, states


def test_logits_match_hf(outputs):
    hf, logits, _ = outputs
    torch.testing.assert_close(logits, hf.logits[0], atol=1e-3, rtol=1e-3)
    assert torch.equal(logits.argmax(-1), hf.logits[0].argmax(-1))


@pytest.mark.parametrize("layer", [0, 12, 22])  # HF's layer-23 output already has the final norm
def test_hidden_states_match(outputs, layer):
    hf, _, states = outputs
    diff = (states[layer + 1] - hf.hidden_states[layer + 1][0]).abs().max().item()
    assert diff < 1e-3
