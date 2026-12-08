"""Schedulers decide which sequences run in each engine step."""

from __future__ import annotations

from collections import deque
from typing import Protocol

from folio.interfaces import SchedulerOutput, Sequence, SequenceStatus


class Scheduler(Protocol):
    """What the engine needs from any scheduler."""

    def add(self, seq: Sequence) -> None: ...

    def schedule(self) -> SchedulerOutput | None: ...

    def finish(self, seq: Sequence) -> None: ...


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


class StaticBatchScheduler:
    """Run a group of up to max_batch_size requests until all of them finish, then the next group.

    Tracks how many batch slots did useful work, to show how much static batching wastes.
    """

    def __init__(self, max_batch_size: int = 4, max_num_batched_tokens: int = 4096) -> None:
        self.max_batch_size = max_batch_size
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens one step may hold
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.capacity_slot_steps = 0  # max_batch_size slots offered in every step
        self.useful_slot_steps = 0  # slots that actually produced a token

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput | None:
        if self.running:  # the group is still going: one decode step for everyone left
            out = SchedulerOutput(
                self.running[:], is_prefill=False, num_batched_tokens=len(self.running)
            )
        elif self.waiting:  # start the next group with one prefill step
            group = self._next_group()
            for seq in group:
                seq.set_status(SequenceStatus.RUNNING)
            self.running = group
            out = SchedulerOutput(
                group[:], is_prefill=True, num_batched_tokens=sum(s.num_tokens for s in group)
            )
        else:
            return None
        self.capacity_slot_steps += self.max_batch_size
        self.useful_slot_steps += len(out.seqs)
        return out

    def _next_group(self) -> list[Sequence]:
        """Take waiting requests in order while both the seat and the token budget allow.

        The first request is always taken, even if its prompt alone exceeds the budget,
        so a long prompt can never be stuck forever.
        """
        group, tokens = [], 0
        while self.waiting and len(group) < self.max_batch_size:
            n = self.waiting[0].num_tokens
            if group and tokens + n > self.max_num_batched_tokens:
                break
            group.append(self.waiting.popleft())
            tokens += n
        return group

    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    @property
    def utilization(self) -> float:
        """Useful slot-steps / offered slot-steps: 1.0 means no slot was ever idle."""
        return (
            self.useful_slot_steps / self.capacity_slot_steps if self.capacity_slot_steps else 0.0
        )


class ContinuousScheduler:
    """Iteration-level scheduling (Orca): a finished request's slot is refilled on the next step.

    policy="prefill_first": when a slot is free and someone is waiting, the next step prefills
    the newcomers; otherwise every running request gets one decode step.
    policy="decode_first": keep decoding while requests run; admit newcomers only when nothing
    runs, or when the first waiting request has waited max_wait_steps decode steps.
    """

    def __init__(
        self,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 4096,
        policy: str = "prefill_first",
        max_wait_steps: int = 32,
    ) -> None:
        if policy not in ("prefill_first", "decode_first"):
            raise ValueError(f"unknown policy {policy!r}")
        self.max_num_seqs = max_num_seqs  # the most requests running at once
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens in one step
        self.policy = policy
        self.max_wait_steps = max_wait_steps  # decode-first never makes a newcomer wait longer
        self._head_wait = 0  # decode steps the first waiting request has waited with a slot free
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.capacity_slot_steps = 0
        self.useful_slot_steps = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def schedule(self) -> SchedulerOutput | None:
        free = self.max_num_seqs - len(self.running)
        if self._should_admit(free):
            out = self._admit(free)
            self._head_wait = 0
        elif self.running:
            out = SchedulerOutput(
                self.running[:], is_prefill=False, num_batched_tokens=len(self.running)
            )
            if self.waiting and free > 0:
                self._head_wait += 1  # someone could have started this step but didn't
        else:
            return None
        self.capacity_slot_steps += self.max_num_seqs
        self.useful_slot_steps += len(out.seqs)
        return out

    def _should_admit(self, free: int) -> bool:
        if not self.waiting or free <= 0:
            return False
        if self.policy == "prefill_first" or not self.running:
            return True
        return self._head_wait >= self.max_wait_steps  # decode-first, but no starvation

    def _admit(self, free: int) -> SchedulerOutput:
        """Prefill as many waiting requests as the free slots and the token budget allow."""
        admitted, tokens = [], 0
        while self.waiting and len(admitted) < free:
            n = self.waiting[0].num_tokens
            if admitted and tokens + n > self.max_num_batched_tokens:
                break  # the first one always fits, so a long prompt can't wait forever
            seq = self.waiting.popleft()
            seq.set_status(SequenceStatus.RUNNING)
            admitted.append(seq)
            tokens += n
        self.running += admitted
        return SchedulerOutput(admitted, is_prefill=True, num_batched_tokens=tokens)

    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    @property
    def utilization(self) -> float:
        return (
            self.useful_slot_steps / self.capacity_slot_steps if self.capacity_slot_steps else 0.0
        )
