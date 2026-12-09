"""Schedulers decide which sequences run in each engine step."""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from folio.engine.block_manager import BlockManager, OutOfBlocks
from folio.engine.policy import FCFS, SJF
from folio.interfaces import SchedulerOutput, Sequence, SequenceStatus

log = logging.getLogger("folio.scheduler")
PREEMPTION_WINDOW = 50  # steps
PREEMPTION_WARN = 10  # more preemptions than this in the window means the pool is too small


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

    With a block_manager, requests also need KV blocks: a newcomer starts only if its prompt's
    blocks fit, and every decode step first makes sure each running sequence has room.

    queue_policy decides who is first in the waiting queue: FCFS (arrival order, the default)
    or SJF (shortest prompt first, with aging). See folio/engine/policy.py.
    """

    def __init__(
        self,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 4096,
        policy: str = "prefill_first",
        max_wait_steps: int = 32,
        block_manager: BlockManager | None = None,
        queue_policy: FCFS | SJF | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if policy not in ("prefill_first", "decode_first"):
            raise ValueError(f"unknown policy {policy!r}")
        self.max_num_seqs = max_num_seqs  # the most requests running at once
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens in one step
        self.policy = policy
        self.max_wait_steps = max_wait_steps  # decode-first never makes a newcomer wait longer
        self._head_wait = 0  # decode steps the first waiting request has waited with a slot free
        self.block_manager = block_manager  # None: memory is not limited (Weeks 3-5)
        self.queue_policy = queue_policy or FCFS()
        self.clock = clock  # the engine replaces it with its own, so ages match arrival times
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.capacity_slot_steps = 0
        self.useful_slot_steps = 0
        self._recent_preemptions: deque[int] = deque(maxlen=PREEMPTION_WINDOW)  # per step
        self._warned = False

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)

    def _watch_preemptions(self, count: int) -> None:
        """Warn once when preemptions pile up: the server is recomputing instead of serving."""
        self._recent_preemptions.append(count)
        recent = sum(self._recent_preemptions)
        if recent > PREEMPTION_WARN and not self._warned:
            log.warning(
                "%d preemptions in the last %d steps: KV memory is too small for this load "
                "(raise --memory or lower --max-num-seqs)",
                recent,
                len(self._recent_preemptions),
            )
            self._warned = True
        elif recent <= PREEMPTION_WARN:
            self._warned = False  # calm again: warn next time it happens

    def schedule(self) -> SchedulerOutput | None:
        if len(self.waiting) > 1 and not isinstance(self.queue_policy, FCFS):
            self.waiting = deque(self.queue_policy.order(self.waiting, self.clock()))
        free = self.max_num_seqs - len(self.running)
        if self._should_admit(free):
            out = self._admit(free)
            self._head_wait = 0
        elif self.running:
            preempted = self._reserve_decode_blocks()
            self._watch_preemptions(len(preempted))
            if not self.running:  # every running sequence was preempted: admit from the queue
                return self.schedule()
            out = SchedulerOutput(
                self.running[:],
                is_prefill=False,
                num_batched_tokens=len(self.running),
                preempted=preempted,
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
        bm = self.block_manager
        if bm is not None and not bm.can_allocate(self.waiting[0]):
            if not self.running:  # nothing will ever finish and free memory for it
                raise OutOfBlocks(f"{self.waiting[0].request_id} needs more blocks than are free")
            return False  # wait until a running request finishes and frees its blocks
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
            if self.block_manager is not None:
                if not self.block_manager.can_allocate(self.waiting[0]):
                    break  # nobody overtakes the head of the queue (whoever the policy put there)
                self.block_manager.allocate(self.waiting[0])
            seq = self.waiting.popleft()
            seq.set_status(SequenceStatus.RUNNING)
            admitted.append(seq)
            tokens += n
        self.running += admitted
        return SchedulerOutput(admitted, is_prefill=True, num_batched_tokens=tokens)

    def _reserve_decode_blocks(self) -> list[Sequence]:
        """Give every running sequence room for this step's token, preempting if memory is short.

        Oldest first. When a sequence needs a block and none is free, the newest running
        sequence is preempted to free its blocks (it may be the sequence itself). Returns the
        sequences preempted this step.
        """
        bm = self.block_manager
        if bm is None:
            return []
        preempted: list[Sequence] = []
        for seq in list(self.running):  # a copy: the loop removes victims from self.running
            if seq not in self.running:
                continue  # already preempted for an older sequence in this loop
            while not bm.can_append(seq):
                victim = self.running[-1]  # the newest: it has done the least work
                self._preempt(victim)
                preempted.append(victim)
                if victim is seq:
                    break
            else:  # the while loop ended because there is room now (no break)
                bm.may_append(seq)
        return preempted

    def _preempt(self, seq: Sequence) -> None:
        """Preemption by recompute: drop the sequence's KV now, rebuild it by prefill later.

        It goes to the FRONT of the waiting queue, so it resumes before any newcomer. Victims
        of one step are taken newest first, so appendleft keeps them in admission order.
        """
        self.running.remove(seq)
        self.block_manager.free(seq)
        seq.set_status(SequenceStatus.PREEMPTED)
        seq.num_preemptions += 1
        seq.recomputed_tokens += seq.num_tokens  # all of them are prefilled again on resume
        self.waiting.appendleft(seq)

    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
        if self.block_manager is not None:
            self.block_manager.free(seq)  # its blocks go back for the next request

    @property
    def utilization(self) -> float:
        return (
            self.useful_slot_steps / self.capacity_slot_steps if self.capacity_slot_steps else 0.0
        )
