"""A step-by-step simulator of scheduling policies: the specification the real schedulers match.

Every request arrives at step 0 and needs `max_tokens` steps of work. One prefill produces a
request's first token; each decode step produces one more for every running request.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class SimResult:
    total_steps: int
    completion_step: list[int]  # the step on which each request finished

    @property
    def mean_completion(self) -> float:
        return sum(self.completion_step) / len(self.completion_step)


def simulate(max_tokens: list[int], max_num_seqs: int, policy: str) -> SimResult:
    """policy: "static" (groups run to completion) or "continuous" (refill a slot at once)."""
    n = len(max_tokens)
    done = [0] * n
    if policy == "static":
        step = 0
        for start in range(0, n, max_num_seqs):
            group = range(start, min(start + max_num_seqs, n))
            for i in group:
                done[i] = step + max_tokens[i]
            step += max(max_tokens[i] for i in group)  # the group lasts as long as its longest
        return SimResult(step, done)
    if policy == "continuous":
        waiting, running, step = list(range(n)), {}, 0  # running: request -> tokens produced
        while waiting or running:
            step += 1
            free = max_num_seqs - len(running)
            if waiting and free > 0:  # prefill-first: newcomers get this step
                for i in waiting[:free]:
                    running[i] = 1
                waiting = waiting[free:]
            else:  # decode: every running request produces one token
                for i in running:
                    running[i] += 1
            for i in [i for i, made in running.items() if made == max_tokens[i]]:
                done[i] = step
                del running[i]
        return SimResult(step, done)
    raise ValueError(f"unknown policy {policy!r}")
