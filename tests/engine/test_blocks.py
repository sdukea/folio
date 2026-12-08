import pytest

from folio.engine.blocks import block_offset, logical_block, num_blocks_for, slot


@pytest.mark.parametrize(
    ("tokens", "blocks"), [(0, 0), (1, 1), (16, 1), (17, 2), (32, 2), (33, 3), (37, 3)]
)
def test_num_blocks_for(tokens, blocks):
    assert num_blocks_for(tokens) == blocks


def test_position_split():
    assert (logical_block(37), block_offset(37)) == (2, 5)


def test_slot_example():
    assert slot([7, 2, 9], 37) == 149
    assert slot([7, 2, 9], 0) == 112
    assert slot([7, 2, 9], 16) == 32


def test_slot_out_of_table():
    with pytest.raises(IndexError, match="needs block 1"):
        slot([7], 16)
