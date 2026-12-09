"""Queue policies: in which order waiting requests are admitted.

FCFS (first come, first served): arrival order. Fair and simple, but one long prompt at the
head makes every short request behind it wait (head-of-line blocking).

SJF (shortest job first): shortest prompt first. The prompt is the only length known when a
request arrives (the answer's length isn't), and it decides the prefill's cost. Short requests
get their first token sooner, so more of them meet a TTFT target. Pure SJF can starve a long
prompt forever under steady load, so it ages:

    priority = prompt_tokens - aging_tokens_per_s * seconds_waited     (lower runs first)

With aging 100, a 2,000-token prompt that has waited 19.5 s ranks with a 50-token newcomer.

Preempted sequences always go first, in the order the scheduler put them back: they already
hold a place (B-W7-D3), and recomputing them sooner frees the queue sooner.
"""

from __future__ import annotations

from collections.abc import Iterable

from folio.interfaces import Sequence, SequenceStatus


class FCFS:
    name = "fcfs"

    def order(self, waiting: Iterable[Sequence], now: float) -> list[Sequence]:
        return list(waiting)  # the queue is already in arrival order


class SJF:
    name = "sjf"

    def __init__(self, aging_tokens_per_s: float = 100.0) -> None:
        if aging_tokens_per_s < 0:
            raise ValueError("aging_tokens_per_s must be >= 0 (0 means no aging)")
        self.aging_tokens_per_s = aging_tokens_per_s

    def priority(self, seq: Sequence, now: float) -> float:
        return seq.num_tokens - self.aging_tokens_per_s * (now - seq.arrival_time)

    def order(self, waiting: Iterable[Sequence], now: float) -> list[Sequence]:
        # sorted() is stable: equal keys keep their queue order (preempted ones, ties)
        return sorted(
            waiting,
            key=lambda s: (s.status is not SequenceStatus.PREEMPTED, self.priority(s, now)),
        )


def make_policy(name: str, aging_tokens_per_s: float = 100.0) -> FCFS | SJF:
    if name == "fcfs":
        return FCFS()
    if name == "sjf":
        return SJF(aging_tokens_per_s)
    raise ValueError(f"unknown queue policy {name!r}: use 'fcfs' or 'sjf'")
