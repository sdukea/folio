import torch

from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
from folio.model.config import tiny_config
from folio.model.masks import packed_causal_mask, seq_ids
from folio.model.rope import RotaryCache

CFG = tiny_config()
ROPE = RotaryCache(CFG.head_dim, CFG.rope_theta, 64)


def meta_for(lengths: list[int]) -> AttnMetadata:
    q = torch.tensor(lengths, dtype=torch.int32)
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(q, 0)
    return AttnMetadata(is_prefill=True, seq_lens=q, query_lens=q, cu_query_lens=cu)


def packed_run(attn, prompts: list[torch.Tensor]) -> list[torch.Tensor]:
    """Run prompts packed together; split the output back per prompt."""
    x = torch.cat(prompts)
    positions = torch.cat([torch.arange(len(p)) for p in prompts])
    cos, sin = ROPE.lookup(positions)
    out = attn.forward_packed(x, cos, sin, meta_for([len(p) for p in prompts]))
    return list(out.split([len(p) for p in prompts]))


def solo_run(attn, prompt: torch.Tensor) -> torch.Tensor:
    cos, sin = ROPE.lookup(torch.arange(len(prompt)))
    return attn(prompt, cos, sin)


def test_mask_example():
    assert seq_ids(torch.tensor([3, 2])).tolist() == [0, 0, 0, 1, 1]
    allowed = packed_causal_mask(torch.tensor([3, 2]), torch.tensor([0, 1, 2, 0, 1]))
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(allowed, expected)


@torch.no_grad()
def test_packed_equals_solo():
    torch.manual_seed(0)
    attn = Qwen2Attention(CFG).eval()
    prompts = [torch.randn(n, CFG.hidden_size) for n in (4, 1, 6)]
    for packed, prompt in zip(packed_run(attn, prompts), prompts, strict=True):
        torch.testing.assert_close(packed, solo_run(attn, prompt), atol=1e-5, rtol=1e-5)


@torch.no_grad()
def test_order_invariance():
    torch.manual_seed(1)
    attn = Qwen2Attention(CFG).eval()
    a, b, c = (torch.randn(n, CFG.hidden_size) for n in (3, 5, 2))
    out_abc = packed_run(attn, [a, b, c])
    out_cab = packed_run(attn, [c, a, b])
    for x, y in ((out_abc[0], out_cab[1]), (out_abc[1], out_cab[2]), (out_abc[2], out_cab[0])):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)
