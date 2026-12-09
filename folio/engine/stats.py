"""Engine-side statistics derived from timestamps."""

from __future__ import annotations

from folio.engine.engine import LLMEngine


def inter_token_gaps(engine: LLMEngine) -> dict[str, list[float]]:
    """For every request: the time between each pair of consecutive output tokens."""
    return {
        rid: [b - a for a, b in zip(seq.token_times, seq.token_times[1:], strict=False)]
        for rid, seq in engine.seqs.items()
    }


def preemption_metrics(engine: LLMEngine) -> dict[str, float]:
    """What preemption cost: how often it happened and how much work it threw away.

    recompute_fraction: of all tokens the model processed (prompts, outputs and the
    recomputation), the share that was recomputation. 0 means preemption cost nothing.
    """
    seqs = list(engine.seqs.values())
    preemptions = sum(s.num_preemptions for s in seqs)
    recomputed = sum(s.recomputed_tokens for s in seqs)
    generated = sum(s.num_output_tokens for s in seqs)
    processed = sum(s.num_prompt_tokens for s in seqs) + generated + recomputed
    return {
        "total_preemptions": preemptions,
        "recomputed_tokens": recomputed,
        "preemptions_per_1k_tokens": 1000 * preemptions / generated if generated else 0.0,
        "recompute_fraction": recomputed / processed if processed else 0.0,
    }
