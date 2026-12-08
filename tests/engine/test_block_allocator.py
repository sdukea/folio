import random

import pytest

from folio.engine.block_allocator import BlockAllocator, OutOfBlocks


def test_allocate_all_then_out():
    a = BlockAllocator(10)
    assert sorted(a.allocate(10)) == list(range(10))
    with pytest.raises(OutOfBlocks):
        a.allocate(1)
    assert a.num_free == 0


def test_all_or_nothing():
    a = BlockAllocator(3)
    with pytest.raises(OutOfBlocks):
        a.allocate(4)
    assert a.num_free == 3 and a.num_allocated == 0


def test_double_free():
    a = BlockAllocator(10)
    (b,) = a.allocate(1)
    a.free([b])
    with pytest.raises(ValueError, match="not allocated"):
        a.free([b])


def test_foreign_free():
    with pytest.raises(ValueError):
        BlockAllocator(10).free([999])


def test_seed_shuffles():
    assert BlockAllocator(16, seed=1).allocate(16) != list(range(16))
    assert BlockAllocator(16, seed=1).allocate(16) == BlockAllocator(16, seed=1).allocate(16)


def test_random_storm():
    rng, a, held = random.Random(0), BlockAllocator(64), []
    for _ in range(1000):
        if held and rng.random() < 0.5:
            ids = held.pop(rng.randrange(len(held)))
            a.free(ids)
        else:
            try:
                held.append(a.allocate(rng.randint(1, 8)))
            except OutOfBlocks:
                pass
        a.check()
        everything = [b for ids in held for b in ids]
        assert len(everything) == len(set(everything)) == a.num_allocated  # no block held twice
