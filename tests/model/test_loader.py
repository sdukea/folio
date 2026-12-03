import math
from pathlib import Path

import pytest

from folio.model.config import ModelConfig, tiny_config
from folio.model.loader import expected_shapes, load_weights, random_weights

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
needs_config = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(), reason="run scripts/download_data.sh first"
)


@needs_config
def test_qwen_config_derived_fields():
    cfg = ModelConfig.from_json(MODEL_DIR / "config.json")
    assert cfg.hidden_size == 896 and cfg.num_hidden_layers == 24
    assert cfg.head_dim == 64 and cfg.num_kv_groups == 7


def test_random_weights_match_expected_shapes():
    cfg = tiny_config()
    weights = random_weights(cfg)
    expected = expected_shapes(cfg)
    assert len(weights) == 2 * 12 + 2
    assert weights.keys() == expected.keys()
    for name, tensor in weights.items():
        assert tuple(tensor.shape) == expected[name], name


@pytest.mark.model
def test_real_checkpoint_matches_expected_shapes():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    cfg = ModelConfig.from_json(MODEL_DIR / "config.json")
    weights = load_weights(MODEL_DIR)
    expected = expected_shapes(cfg)
    assert len(weights) == 290
    assert {k: tuple(v.shape) for k, v in weights.items()} == expected
    assert sum(math.prod(s) for s in expected.values()) == 494_032_768
