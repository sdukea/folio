import torch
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
    attn = Qwen2Attention(cfg)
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
