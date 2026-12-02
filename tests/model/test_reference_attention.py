import torch
import torch.nn.functional as F

from folio.model.reference import causal_attention


def random_qkv(seq_len: int = 5, head_dim: int = 64, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(seq_len, head_dim, generator=gen) for _ in range(3))


def test_matches_pytorch_sdpa():
    q, k, v = random_qkv()
    expected = F.scaled_dot_product_attention(
        q[None, None], k[None, None], v[None, None], is_causal=True
    )[0, 0]
    torch.testing.assert_close(causal_attention(q, k, v), expected, atol=1e-5, rtol=1e-5)


def test_first_token_sees_only_itself():
    q, k, v = random_qkv()
    out = causal_attention(q, k, v)
    torch.testing.assert_close(out[0], v[0])


def test_future_tokens_do_not_matter():
    q, k, v = random_qkv()
    before = causal_attention(q, k, v)
    k[4] += 10.0
    v[4] += 10.0
    after = causal_attention(q, k, v)
    assert torch.equal(before[:4], after[:4])
    assert not torch.equal(before[4], after[4])
