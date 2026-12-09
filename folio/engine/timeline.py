"""A readable record of what the engine ran on every step."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StepRecord:
    step: int
    kind: str  # "P" for a prefill step, "D" for a decode step
    request_ids: tuple[str, ...]
    finished: tuple[str, ...] = ()
    preempted: tuple[str, ...] = ()  # sent back to the waiting queue before this step ran


def render_timeline(records: list[StepRecord]) -> str:
    """One line per step, e.g. `   7  D     r0 r1 r2   <- r1 finished`."""
    lines = ["step  kind  requests"]
    for r in records:
        done = f"   <- {' '.join(r.finished)} finished" if r.finished else ""
        if r.preempted:
            done += f"   <- {' '.join(r.preempted)} preempted"
        lines.append(f"{r.step:>4}  {r.kind:<4}  {' '.join(r.request_ids)}{done}")
    return "\n".join(lines)
