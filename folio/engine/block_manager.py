"""The block manager owns KV memory: which sequence holds which blocks."""

from __future__ import annotations

import math

from folio.engine.block_allocator import BlockAllocator, OutOfBlocks
from folio.engine.block_table import BlockTable
from folio.engine.blocks import BLOCK_SIZE
from folio.interfaces import Sequence


class BlockManager:
    """mode="paged": blocks for the tokens a sequence has now, one more every block_size tokens.
    mode="reserved": blocks for max_model_len tokens at admission, never more. This is what a
    contiguous cache must do (it can't know the answer's length), kept as a baseline to measure
    what paging buys.
    """

    def __init__(
        self,
        num_blocks: int,
        block_size: int = BLOCK_SIZE,
        watermark: float = 0.01,
        seed: int | None = None,
        mode: str = "paged",
        max_model_len: int | None = None,
    ) -> None:
        if mode not in ("paged", "reserved"):
            raise ValueError(f"mode must be 'paged' or 'reserved', got {mode!r}")
        if mode == "reserved" and max_model_len is None:
            raise ValueError("reserved mode needs max_model_len: how much to reserve per request")
        self.mode, self.max_model_len = mode, max_model_len
        self.allocator = BlockAllocator(num_blocks, seed=seed)
        self.block_size = block_size
        # Keep a few blocks free when admitting, so running sequences can still grow.
        self.watermark_blocks = math.ceil(watermark * num_blocks)
        self.tables: dict[str, BlockTable] = {}

    def tokens_to_admit(self, num_tokens: int) -> int:
        """How many tokens' worth of blocks a sequence with num_tokens tokens needs to start."""
        return self.max_model_len if self.mode == "reserved" else num_tokens

    def can_allocate(self, seq: Sequence) -> bool:
        """Would the sequence's blocks fit and still leave the watermark free?"""
        needed = BlockTable(self.block_size).blocks_needed(self.tokens_to_admit(seq.num_tokens))
        return self.allocator.num_free - needed >= self.watermark_blocks

    def allocate(self, seq: Sequence) -> None:
        """Blocks to start: the prompt (paged) or max_model_len (reserved). seq.block_table
        mirrors them for the runner."""
        table = BlockTable(self.block_size)
        # raises OutOfBlocks if it can't
        table.ensure_capacity(self.tokens_to_admit(seq.num_tokens), self.allocator)
        self.tables[seq.request_id] = table
        seq.block_table = list(table.blocks)

    def can_append(self, seq: Sequence) -> bool:
        """Can the sequence take its next decode step? Only a full last block needs a free one."""
        if self.mode == "reserved":
            return True  # its reservation already covers every position up to max_model_len
        table = self.tables[seq.request_id]
        return not table.needs_block_for_decode(seq.num_tokens) or self.allocator.num_free >= 1

    def may_append(self, seq: Sequence) -> None:
        """Add a block if this decode step's token needs one. Nothing changes on OutOfBlocks."""
        table = self.tables[seq.request_id]
        if table.needs_block_for_decode(seq.num_tokens):
            table.ensure_capacity(seq.num_tokens, self.allocator)
            seq.block_table = list(table.blocks)

    def free(self, seq: Sequence) -> None:
        """Return the sequence's blocks. Safe to call twice: the second call does nothing."""
        table = self.tables.pop(seq.request_id, None)
        if table is not None:
            table.release(self.allocator)
        seq.block_table = []

    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free


__all__ = ["BlockManager", "OutOfBlocks"]
