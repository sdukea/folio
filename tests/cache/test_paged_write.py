import pytest
import torch

from folio.cache.paged import PagedKVPool

LAYERS, BLOCKS, BS, H, D = 2, 8, 16, 2, 4  # 8 blocks of 16 = 128 slots per layer


def pool(fill: float = 7.0) -> PagedKVPool:
    p = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    p.k.fill_(fill)
    p.v.fill_(fill)
    return p


def slots_view(t: torch.Tensor, layer: int) -> torch.Tensor:
    return t[layer].reshape(-1, H, D)


def test_write_lands_in_slots():
    p, slots = pool(), torch.tensor([149 % 128, 5, 70])
    k, v = torch.randn(3, H, D), torch.randn(3, H, D)
    for layer in range(LAYERS):
        p.write(layer, k, v, slots)
        torch.testing.assert_close(slots_view(p.k, layer)[slots], k)
        torch.testing.assert_close(slots_view(p.v, layer)[slots], v)


def test_other_slots_untouched():
    p, slots = pool(), torch.tensor([21, 5, 70])
    p.write(0, torch.randn(3, H, D), torch.randn(3, H, D), slots)
    others = torch.ones(BLOCKS * BS, dtype=torch.bool)
    others[slots] = False
    assert (slots_view(p.k, 0)[others] == 7.0).all() and (slots_view(p.v, 0)[others] == 7.0).all()
    assert (p.k[1] == 7.0).all() and (p.v[1] == 7.0).all()  # the other layer too


def test_bad_slots_rejected():
    p, kv = pool(), torch.randn(2, H, D)
    with pytest.raises(ValueError, match="same slot"):
        p.write(0, kv, kv, torch.tensor([4, 4]), check=True)
    with pytest.raises(ValueError, match="out of range"):
        p.write(0, kv, kv, torch.tensor([4, 128]), check=True)


def test_view_not_copy():
    p = pool()
    assert p.k[0].view(-1, H, D).data_ptr() == p.k[0].data_ptr()


def test_dtype_cast():
    p = PagedKVPool(1, 2, BS, H, D, torch.float16)
    p.write(0, torch.ones(1, H, D), torch.ones(1, H, D), torch.tensor([3]))  # float32 in
    assert p.k.dtype == torch.float16 and p.k[0].reshape(-1, H, D)[3].sum() == H * D
