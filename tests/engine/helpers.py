"""Shared test helpers: run an engine to completion and check what must always be true."""

from __future__ import annotations

from collections.abc import Callable

from folio.engine.engine import LLMEngine
from folio.engine.inputs import make_inputs
from folio.interfaces import RequestOutput, SchedulerOutput, SequenceStatus


def drain(
    engine: LLMEngine,
    max_steps: int = 10_000,
    on_step: Callable[[int, LLMEngine], None] | None = None,
) -> list[RequestOutput]:
    """Call step() until no work is left. on_step(i, engine) runs before step i (from 0)."""
    outputs: list[RequestOutput] = []
    for i in range(max_steps):
        if on_step:
            on_step(i, engine)
        if not engine.has_unfinished():
            return outputs
        outputs += engine.step()
    raise AssertionError(f"engine still busy after {max_steps} steps")


def check_invariants(engine: LLMEngine, outputs: list[RequestOutput]) -> None:
    """Rules that must hold after every step."""
    running = [s for s in engine.seqs.values() if s.status is SequenceStatus.RUNNING]
    assert len(running) <= 1, "the FIFO scheduler runs one request at a time"
    finals = [o.request_id for o in outputs if o.finished]
    assert len(finals) == len(set(finals)), "a request finished twice"
    for rid in finals:
        assert engine.seqs[rid].is_finished, f"{rid} reported finished but isn't"
    queued = [*engine.scheduler.waiting, *engine.scheduler.running]
    assert not any(s.is_finished for s in queued), "a finished request is still queued"


def check_step(sched: SchedulerOutput) -> None:
    """Rules every scheduled step must follow, checked on the inputs the model would get."""
    inputs = make_inputs(sched)
    assert len(inputs.input_ids) == sched.num_batched_tokens
    if sched.is_prefill:
        expected = [p for n in inputs.query_lens for p in range(n)]  # each prompt counts from 0
        assert inputs.positions == expected, "prefill positions restart at 0 for every sequence"
    else:
        assert inputs.query_lens == [1] * len(sched.seqs), "decode adds exactly one token each"
        assert inputs.positions == [n - 1 for n in inputs.seq_lens], "newest token is last"
