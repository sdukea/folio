import pytest
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention as HFAttention
from transformers.models.qwen2.modeling_qwen2 import repeat_kv as hf_repeat_kv

from folio.model.attention import Qwen2Attention, repeat_kv
from folio.model.config import tiny_config
from folio.model.reference import causal_attention
from folio.model.rope import RotaryCache, apply_rotary


def test_repeat_kv_grouped():
    x = torch.randn(3, 2, 4)  # [T, Hkv, d]
    out = repeat_kv(x, 3)
    assert out.shape == (3, 6, 4)
    for h in range(6):
        assert torch.equal(out[:, h], x[:, h // 3])  # heads 0-2 use KV head 0, heads 3-5 head 1
    hf = hf_repeat_kv(x.transpose(0, 1)[None], 3)[0].transpose(0, 1)  # HF: [B, H, T, d]
    assert torch.equal(out, hf)


def test_core_matches_reference_per_head():
    torch.manual_seed(0)
    cfg = tiny_config()
    attn = Qwen2Attention(cfg, impl="einsum")
    seq_len = 5
    x = torch.randn(seq_len, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(seq_len))
    with torch.no_grad():
        out = attn.core(x, cos, sin).view(seq_len, cfg.num_attention_heads, cfg.head_dim)
        q = attn.q_proj(x).view(seq_len, cfg.num_attention_heads, cfg.head_dim)
        k = attn.k_proj(x).view(seq_len, cfg.num_key_value_heads, cfg.head_dim)
        v = attn.v_proj(x).view(seq_len, cfg.num_key_value_heads, cfg.head_dim)
        q, k = apply_rotary(q, k, cos, sin)
        for h in range(cfg.num_attention_heads):
            kv = h // cfg.num_kv_groups
            expected = causal_attention(q[:, h], k[:, kv], v[:, kv])
            torch.testing.assert_close(out[:, h], expected, atol=1e-5, rtol=1e-5)


def test_parameter_names():
    names = set(Qwen2Attention(tiny_config()).state_dict())
    expected = {f"{p}_proj.{t}" for p in "qkv" for t in ("weight", "bias")} | {"o_proj.weight"}
    assert names == expected


def hf_config(cfg) -> Qwen2Config:
    """A Hugging Face config with the same numbers as ours."""
    return Qwen2Config(
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        intermediate_size=cfg.intermediate_size,
        rope_theta=cfg.rope_theta,
        vocab_size=cfg.vocab_size,
        attn_implementation="eager",
    )


def inputs(cfg, seq_len: int = 7):
    torch.manual_seed(0)
    x = torch.randn(seq_len, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(seq_len))
    return x, cos, sin


@pytest.mark.parametrize("impl", ["einsum", "sdpa"])
def test_matches_hf_attention(impl):
    cfg = tiny_config()
    ours = Qwen2Attention(cfg, impl=impl).eval()
    ref = HFAttention(hf_config(cfg), layer_idx=0).eval()
    ref.load_state_dict(ours.state_dict())  # same weights in both
    x, cos, sin = inputs(cfg)
    mask = torch.full((7, 7), float("-inf")).triu(1)[None, None]  # [1, 1, T, T] causal mask
    with torch.no_grad():
        expected, _ = ref(x[None], position_embeddings=(cos[None], sin[None]), attention_mask=mask)
        out = ours(x, cos, sin)
    torch.testing.assert_close(out, expected[0], atol=1e-5, rtol=1e-5)


def test_einsum_equals_sdpa():
    cfg = tiny_config()
    slow = Qwen2Attention(cfg, impl="einsum")
    fast = Qwen2Attention(cfg, impl="sdpa")
    fast.load_state_dict(slow.state_dict())
    x, cos, sin = inputs(cfg)
    with torch.no_grad():
        torch.testing.assert_close(fast(x, cos, sin), slow(x, cos, sin), atol=1e-5, rtol=1e-5)


def test_output_shape():
    cfg = tiny_config()
    x, cos, sin = inputs(cfg)
    assert Qwen2Attention(cfg)(x, cos, sin).shape == (7, cfg.hidden_size)


def test_rejects_unknown_impl():
    with pytest.raises(ValueError):
        Qwen2Attention(tiny_config(), impl="flash")
