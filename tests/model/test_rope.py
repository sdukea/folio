import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb

from folio.model.rope import RotaryCache, apply_rotary, rope_inv_freq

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


def test_apply_rotary_matches_hf():
    torch.manual_seed(0)
    seq_len = 6
    q, k = torch.randn(seq_len, 14, 64), torch.randn(seq_len, 2, 64)
    cos, sin = RotaryCache(64, THETA, 128).lookup(torch.arange(seq_len))
    q_ours, k_ours = apply_rotary(q, k, cos, sin)
    # HF works on [batch, heads, T, d]; ours on [T, heads, d]. Transpose to compare.
    q_hf, k_hf = apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos[None], sin[None]
    )
    torch.testing.assert_close(q_ours, q_hf[0].transpose(0, 1), atol=1e-6, rtol=0)
    torch.testing.assert_close(k_ours, k_hf[0].transpose(0, 1), atol=1e-6, rtol=0)


def score(q, k, m: int, n: int, cache: RotaryCache) -> torch.Tensor:
    """Attention score between a query at position m and a key at position n."""
    cos_m, sin_m = cache.lookup(torch.tensor([m]))
    cos_n, sin_n = cache.lookup(torch.tensor([n]))
    q_rot, _ = apply_rotary(q, q, cos_m, sin_m)
    k_rot, _ = apply_rotary(k, k, cos_n, sin_n)
    return (q_rot * k_rot).sum()


def test_score_depends_only_on_distance():
    torch.manual_seed(1)
    cache = RotaryCache(64, THETA, 64)
    q, k = torch.randn(1, 1, 64), torch.randn(1, 1, 64)
    torch.testing.assert_close(
        score(q, k, 5, 3, cache), score(q, k, 12, 10, cache), atol=1e-4, rtol=0
    )
    assert not torch.allclose(score(q, k, 5, 3, cache), score(q, k, 5, 0, cache), atol=1e-4)


def test_rotation_preserves_length():
    torch.manual_seed(2)
    cache = RotaryCache(64, THETA, 2048)
    q = torch.randn(3, 14, 64)
    cos, sin = cache.lookup(torch.tensor([0, 7, 1000]))
    q_rot, _ = apply_rotary(q, q[:, :2], cos, sin)
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=0)
