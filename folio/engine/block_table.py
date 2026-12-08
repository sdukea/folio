"""One sequence's block table: which physical block holds each of its logical blocks."""

from __future__ import annotations

from folio.engine.block_allocator import BlockAllocator
from folio.engine.blocks import BLOCK_SIZE, num_blocks_for, slot


class BlockTable:
    def __init__(self, block_size: int = BLOCK_SIZE) -> None:
        self.block_size = block_size
        self.blocks: list[int] = []  # blocks[i] is the physical id of logical block i

    @property
    def capacity(self) -> int:
        """Tokens the table can hold without another block."""
        return len(self.blocks) * self.block_size

    def blocks_needed(self, num_tokens: int) -> int:
        """Extra blocks needed to hold num_tokens (0 if they already fit)."""
        return max(0, num_blocks_for(num_tokens, self.block_size) - len(self.blocks))

    def ensure_capacity(self, num_tokens: int, allocator: BlockAllocator) -> None:
        """Grow the table to hold num_tokens. All or nothing: on OutOfBlocks it is unchanged."""
        n = self.blocks_needed(num_tokens)
        if n:
            self.blocks += allocator.allocate(n)

    def needs_block_for_decode(self, num_tokens: int) -> bool:
        """A decode step writes the newest token, at position num_tokens - 1. It needs a new
        block exactly when that position is past the table's capacity."""
        return num_tokens > self.capacity

    def slots(self, start: int, end: int) -> list[int]:
        """Slots of positions start .. end - 1."""
        return [slot(self.blocks, p, self.block_size) for p in range(start, end)]

    def release(self, allocator: BlockAllocator) -> None:
        allocator.free(self.blocks)
        self.blocks = []
