"""Schedulers decide which sequences run in each engine step."""

from __future__ import annotations

from collections import deque

from folio.interfaces import SchedulerOutput, Sequence, SequenceStatus


class FIFOScheduler:
    """One request at a time, in arrival order. Week 3 replaces this with batching."""

    def __init__(self) -> None:
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput | None:
        """Decode the running sequence, or start (prefill) the next waiting one."""
        if self.running:
            return SchedulerOutput(self.running[:], is_prefill=False, num_batched_tokens=1)
        if self.waiting:
            seq = self.waiting.popleft()
            seq.set_status(SequenceStatus.RUNNING)
            self.running.append(seq)
            return SchedulerOutput([seq], is_prefill=True, num_batched_tokens=seq.num_tokens)
        return None

    def finish(self, seq: Sequence) -> None:
        """Forget a sequence that has finished or been aborted."""
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
