import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from folio.model.rope import RotaryCache, rope_inv_freq

HEAD_DIM, THETA = 64, 1_000_000.0  # Qwen2.5-0.5B: 896 / 14 heads, rope_theta


def test_inv_freq_values():
    f = rope_inv_freq(HEAD_DIM, THETA)
    assert f.shape == (32,) and f.dtype == torch.float32
    assert f[0].item() == 1.0
    torch.testing.assert_close(f[1], torch.tensor(1e6 ** (-1 / 32)), rtol=1e-5, atol=0)
    torch.testing.assert_close(f[31], torch.tensor(1.5399e-6), rtol=1e-4, atol=0)


def test_position_zero_is_identity():
    cos, sin = RotaryCache(HEAD_DIM, THETA, max_positions=128).lookup(torch.tensor([0]))
    assert torch.equal(cos, torch.ones(1, HEAD_DIM))
    assert torch.equal(sin, torch.zeros(1, HEAD_DIM))


def test_rotate_half_layout():
    cache = RotaryCache(HEAD_DIM, THETA, max_positions=128)
    assert torch.equal(cache.cos[:, :32], cache.cos[:, 32:])
    assert torch.equal(cache.sin[:, :32], cache.sin[:, 32:])


def test_matches_hf():
    cfg = Qwen2Config(
        hidden_size=896, num_attention_heads=14, num_key_value_heads=2, rope_theta=THETA
    )
    hf = Qwen2RotaryEmbedding(config=cfg)
    pos = torch.tensor([[0, 1, 5, 100, 2047]])
    hf_cos, hf_sin = hf(torch.zeros(1, 5, HEAD_DIM), pos)  # each [1, 5, 64]
    cos, sin = RotaryCache(HEAD_DIM, THETA, max_positions=2048).lookup(pos[0])
    torch.testing.assert_close(cos, hf_cos[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, hf_sin[0], atol=1e-6, rtol=0)
