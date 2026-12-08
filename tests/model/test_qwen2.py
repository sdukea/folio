from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer as HFLayer

from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
from folio.model.rope import RotaryCache

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=64)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def test_tiny_strict_load():
    tiny_model()  # raises if any name or shape doesn't match


def test_logits_shape():
    with torch.no_grad():
        logits = tiny_model()(torch.tensor([1, 2, 3, 4, 5]), torch.arange(5))
    assert logits.shape == (5, 256)


def test_block_matches_hf():
    torch.manual_seed(0)
    cfg = tiny_config()
    ours = Qwen2DecoderLayer(cfg).eval()
    hf_cfg = Qwen2Config(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        attn_implementation="eager",
    )
    ref = HFLayer(hf_cfg, layer_idx=0).eval()
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(7, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(7))
    mask = torch.full((7, 7), float("-inf")).triu(1)[None, None]
    with torch.no_grad():
        expected = ref(x[None], attention_mask=mask, position_embeddings=(cos[None], sin[None]))
        torch.testing.assert_close(ours(x, cos, sin), expected[0], atol=1e-5, rtol=1e-5)


@pytest.mark.model
def test_real_from_pretrained():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    assert sum(p.numel() for p in model.parameters()) == 494_032_768  # embedding counted once
