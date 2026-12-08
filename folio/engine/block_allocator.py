"""A free list of fixed-size KV blocks."""

from __future__ import annotations

import random
from collections import deque


class OutOfBlocks(Exception):
    """Raised when a request needs more blocks than are free."""


class BlockAllocator:
    """Hands out block ids 0 .. num_blocks - 1 and takes them back.

    Every block is the same size, so any free block is as good as any other: no searching,
    no splitting and no merging, unlike malloc. seed shuffles the free list, which tests use
    to prove nothing depends on a sequence's blocks being next to each other.
    """

    def __init__(self, num_blocks: int, seed: int | None = None) -> None:
        self.num_blocks = num_blocks
        ids = list(range(num_blocks))
        if seed is not None:
            random.Random(seed).shuffle(ids)
        self._free: deque[int] = deque(ids)
        self._allocated: set[int] = set()

    def allocate(self, n: int) -> list[int]:
        """n block ids, or OutOfBlocks with nothing taken (all or nothing)."""
        if n > len(self._free):
            raise OutOfBlocks(f"need {n} blocks, {len(self._free)} free")
        ids = [self._free.popleft() for _ in range(n)]
        self._allocated.update(ids)
        return ids

    def free(self, ids: list[int]) -> None:
        for b in ids:
            if b not in self._allocated:  # freeing twice, or a block that was never handed out
                raise ValueError(f"block {b} is not allocated")
            self._allocated.remove(b)
            self._free.append(b)

    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_allocated(self) -> int:
        return len(self._allocated)

    def check(self) -> None:
        """Every block is either free or allocated, never both and never neither."""
        free = set(self._free)
        assert len(free) == len(self._free), "a block is on the free list twice"
        assert not (free & self._allocated), "a block is both free and allocated"
        assert len(free) + len(self._allocated) == self.num_blocks, "a block went missing"
