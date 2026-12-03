import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from folio.model.layers import RMSNorm, embed


def test_rmsnorm_worked_example():
    out = RMSNorm(4)(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    expected = torch.tensor([0.3651, 0.7303, 1.0954, 1.4606])
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    torch.manual_seed(0)
    ours, ref = RMSNorm(896), Qwen2RMSNorm(896, eps=1e-6)
    weight = torch.randn(896)
    ours.weight.data.copy_(weight)
    ref.weight.data.copy_(weight)
    ours, ref = ours.to(dtype), ref.to(dtype)  # like the real model: weights in the same dtype
    x = torch.randn(7, 896, dtype=dtype) * 3
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))


def test_embed_selects_rows():
    weight = torch.arange(12.0).reshape(4, 3)
    out = embed(torch.tensor([2, 0]), weight)
    assert torch.equal(out, torch.tensor([[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]]))
