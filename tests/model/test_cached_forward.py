import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.model.attention import Qwen2Attention, causal_mask_from_positions
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def make_model():
    cfg = tiny_config()
    model = Qwen2ForCausalLM(cfg, max_positions=64).eval()
    model.load_state_dict(random_weights(cfg), strict=True)
    return model, cfg


def make_cache(cfg, max_len: int = 64) -> ContiguousKVCache:
    return ContiguousKVCache(
        cfg.num_hidden_layers, max_len, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.float32
    )


def test_mask_prefill_and_decode():
    prefill = causal_mask_from_positions(torch.tensor([0, 1, 2]), 3)
    assert torch.equal(prefill, torch.ones(3, 3, dtype=torch.bool).triu(1))
    decode = causal_mask_from_positions(torch.tensor([7]), 8)
    assert not decode.any()


@torch.no_grad()
def test_cached_equals_uncached():
    torch.manual_seed(0)
    model, cfg = make_model()
    cache = make_cache(cfg)
    ids = torch.randint(0, cfg.vocab_size, (10,))
    step_logits = [model(ids, torch.arange(10), cache=cache, last_only=True)[-1]]  # prefill
    for _ in range(5):  # five decode steps: one new token each
        nxt = step_logits[-1].argmax().reshape(1)
        position = torch.tensor([len(ids)])
        ids = torch.cat([ids, nxt])
        step_logits.append(model(nxt, position, cache=cache, last_only=True)[-1])
    full = model(ids, torch.arange(len(ids)))  # no cache: all 15 tokens at once
    for i, logits in enumerate(step_logits):
        torch.testing.assert_close(logits, full[9 + i], atol=1e-4, rtol=1e-4)


@torch.no_grad()
def test_sdpa_and_einsum_agree_with_cache():
    cfg = tiny_config()
    slow, fast = Qwen2Attention(cfg, impl="einsum"), Qwen2Attention(cfg, impl="sdpa")
    fast.load_state_dict(slow.state_dict())
    model, _ = make_model()
    cos, sin = model.model.rope_cos[:6], model.model.rope_sin[:6]
    x = torch.randn(6, cfg.hidden_size)
    outs = []
    for attn in (slow, fast):
        cache = make_cache(cfg)
        attn(x[:5], cos[:5], sin[:5], cache, 0, torch.arange(5))  # prefill 5 tokens
        outs.append(attn(x[5:], cos[5:], sin[5:], cache, 0, torch.tensor([5])))  # decode 1
    torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-5)
