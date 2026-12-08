import pytest

from folio.engine.block_manager import BlockManager, OutOfBlocks
from folio.interfaces import SamplingParams, Sequence, SequenceStatus


def seq(rid: str, n: int) -> Sequence:
    s = Sequence(rid, prompt_token_ids=list(range(n)), sampling_params=SamplingParams())
    s.set_status(SequenceStatus.RUNNING)  # only running sequences get tokens appended
    return s


def test_can_allocate_with_watermark():
    bm = BlockManager(6, watermark=0.01)  # ceil(0.06) = 1 block kept free
    assert bm.watermark_blocks == 1
    assert bm.can_allocate(seq("a", 80))  # 5 blocks: leaves 1 free
    assert not bm.can_allocate(seq("b", 81))  # 6 blocks: would leave 0


def test_may_append_exhaustion():
    bm = BlockManager(6, watermark=0.0)
    full = seq("full", 96)  # exactly 6 blocks: the pool is now empty
    bm.allocate(full)
    full.append_token(1)  # 97 tokens: the next decode step needs a 7th block
    assert not bm.can_append(full)
    before = list(full.block_table)
    with pytest.raises(OutOfBlocks):
        bm.may_append(full)
    assert full.block_table == before and bm.tables["full"].blocks == before
    bm.allocator.check()


def test_append_within_block_needs_nothing():
    bm = BlockManager(6, watermark=0.0)
    s = seq("a", 20)  # 2 blocks, room for 32 tokens
    bm.allocate(s)
    s.append_token(1)
    assert bm.can_append(s)
    bm.may_append(s)
    assert len(s.block_table) == 2


def test_free_restores():
    bm = BlockManager(6, watermark=0.0)
    seqs = [seq(f"r{i}", 30) for i in range(3)]  # 2 blocks each
    for s in seqs:
        bm.allocate(s)
    assert bm.num_free_blocks == 0
    for s in seqs:
        bm.free(s)
    assert bm.num_free_blocks == 6 and all(s.block_table == [] for s in seqs)
    bm.allocator.check()


def test_free_twice_is_noop():
    bm = BlockManager(6)
    s = seq("a", 10)
    bm.allocate(s)
    bm.free(s)
    bm.free(s)  # e.g. a request aborted just as it finished
    assert bm.num_free_blocks == 6
    bm.allocator.check()
