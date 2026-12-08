import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.paged import PagedKVPool, slots_for

LAYERS, BLOCKS, BS, H, D = 2, 12, 16, 2, 4


def write_both(n: int, table: list[int], pool: PagedKVPool) -> ContiguousKVCache:
    """Write the same n tokens into the pool (through the table) and into a contiguous cache."""
    cache = ContiguousKVCache(LAYERS, 64, H, D, torch.float32)
    slots = torch.tensor(slots_for(table, list(range(n))))
    for layer in range(LAYERS):
        k, v = torch.randn(n, H, D), torch.randn(n, H, D)
        pool.write(layer, k, v, slots)
        cache.write(layer, k, v, 0)
    return cache


def test_gather_equals_contiguous():
    pool, table = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32), [7, 2, 9]
    cache = write_both(37, table, pool)
    for layer in range(LAYERS):
        k, v = pool.gather(layer, torch.tensor(table), 37)
        ck, cv = cache.read(layer, 37)
        assert torch.equal(k, ck) and torch.equal(v, cv)


def test_no_stale_data():
    pool = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    pool.k.fill_(1e9)  # garbage, as if an earlier sequence had used these blocks
    pool.v.fill_(1e9)
    write_both(20, [4, 1], pool)
    k, v = pool.gather(0, torch.tensor([4, 1]), 20)
    assert k.shape == (20, H, D) and not (k == 1e9).any() and not (v == 1e9).any()


def test_two_sequences_share_the_pool():
    pool = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    a, b = write_both(30, [0, 5], pool), write_both(18, [3, 8], pool)
    for table, n, cache in (([0, 5], 30, a), ([3, 8], 18, b)):
        k, _ = pool.gather(1, torch.tensor(table), n)
        assert torch.equal(k, cache.read(1, n)[0])
