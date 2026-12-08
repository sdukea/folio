"""Engine-side statistics derived from timestamps."""

from __future__ import annotations

from folio.engine.engine import LLMEngine


def inter_token_gaps(engine: LLMEngine) -> dict[str, list[float]]:
    """For every request: the time between each pair of consecutive output tokens."""
    return {
        rid: [b - a for a, b in zip(seq.token_times, seq.token_times[1:], strict=False)]
        for rid, seq in engine.seqs.items()
    }
