"""Block arithmetic shared by the scheduler (Track B) and the paged pool (Track A)."""

from __future__ import annotations

BLOCK_SIZE = 16  # tokens per KV block, as in vLLM


def num_blocks_for(num_tokens: int, block_size: int = BLOCK_SIZE) -> int:
    """Blocks needed to hold num_tokens: a ceiling division, done in integers."""
    return (num_tokens + block_size - 1) // block_size


def logical_block(pos: int, block_size: int = BLOCK_SIZE) -> int:
    """Which of its blocks a sequence keeps position pos in: 0 for 0-15, 1 for 16-31, ..."""
    return pos // block_size


def block_offset(pos: int, block_size: int = BLOCK_SIZE) -> int:
    """Where in that block: 0 to block_size - 1."""
    return pos % block_size


def slot(block_table: list[int], pos: int, block_size: int = BLOCK_SIZE) -> int:
    """A position's place in the pool: its physical block's first slot plus the offset."""
    logical = logical_block(pos, block_size)
    if logical >= len(block_table):
        raise IndexError(
            f"position {pos} needs block {logical}, but the table has {len(block_table)}"
        )
    return block_table[logical] * block_size + block_offset(pos, block_size)
