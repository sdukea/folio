"""Check our understanding of the checkpoint against the real file."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from inspect_model import MODEL_DIR, tensor_shapes  # noqa: E402

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def shapes():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded (bash scripts/download_data.sh --model)")
    return tensor_shapes()


def test_tensor_count(shapes):
    assert len(shapes) == 290


def test_key_shapes(shapes):
    assert shapes["model.embed_tokens.weight"] == [151936, 896]
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == [896, 896]
    assert shapes["model.layers.0.self_attn.k_proj.weight"] == [128, 896]
    assert shapes["model.layers.0.self_attn.q_proj.bias"] == [896]
    assert shapes["model.layers.0.mlp.gate_proj.weight"] == [4864, 896]


def test_total_parameters(shapes):
    assert sum(math.prod(s) for s in shapes.values()) == 494_032_768


def test_embeddings_are_tied(shapes):
    assert "lm_head.weight" not in shapes
