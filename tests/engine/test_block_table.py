from folio.engine.block_allocator import BlockAllocator
from folio.engine.block_table import BlockTable


def test_prompt_allocation():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(37, alloc)
    assert table.blocks == [0, 1, 2] and table.capacity == 48


def test_slots_with_table():
    table = BlockTable()
    table.blocks = [7, 2, 9]
    assert table.slots(37, 38) == [149]
    assert table.slots(0, 3) == [112, 113, 114]


def test_decode_rule():
    table = BlockTable()
    table.blocks = [0, 1, 2]
    assert not table.needs_block_for_decode(48)  # position 47: the last slot of block 2
    assert table.needs_block_for_decode(49)  # position 48: the first slot of a 4th block


def test_growth():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(30, alloc)
    grew_at = []
    for n in range(31, 51):  # the sequence grows one token per decode step
        if table.needs_block_for_decode(n):
            table.ensure_capacity(n, alloc)
            grew_at.append(n)
    assert grew_at == [33, 49]


def test_release():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(40, alloc)
    table.release(alloc)
    assert alloc.num_free == 10 and table.blocks == []
    alloc.check()
