"""Prefill-first vs decode-first under steady traffic: who waits, and who stutters?

Run: python scripts/compare_policies.py
Fake model and fake timings (decode 25 ms per step, prefill 2 ms per prompt token).
"""

from __future__ import annotations

import statistics

from measure_stalls import FakeClock, TimedRunner

from folio.engine.engine import LLMEngine, request_metrics
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stats import inter_token_gaps
from folio.interfaces import SamplingParams


def run_policy(policy: str, newcomers: int = 30, every: int = 12) -> dict[str, float]:
    """Six long replies stream while a 100-token newcomer arrives every `every` steps."""
    clock = FakeClock()
    sched = ContinuousScheduler(max_num_seqs=8, policy=policy, max_wait_steps=10)
    engine = LLMEngine(TimedRunner(clock), scheduler=sched, clock=clock)
    for i in range(6):
        engine.add_request(f"long{i}", [1, 2, 3], SamplingParams(max_tokens=400))
    step = 0
    while engine.has_unfinished() or step < newcomers * every:
        if step % every == 0 and step // every < newcomers:
            prompt = list(range(100))
            engine.add_request(f"new{step // every}", prompt, SamplingParams(max_tokens=20))
        engine.step()
        step += 1
    newcomer_seqs = [s for rid, s in engine.seqs.items() if rid.startswith("new")]
    long_gaps = [
        g for rid, gs in inter_token_gaps(engine).items() if rid.startswith("long") for g in gs
    ]
    return {
        "mean_ttft_ms": 1000 * statistics.mean(request_metrics(s)["ttft_s"] for s in newcomer_seqs),
        "stalls": sum(1 for g in long_gaps if g > 0.03),  # gaps longer than a normal step
        "longest_gap_ms": 1000 * max(long_gaps),
    }


def main() -> None:
    print(f"{'policy':<15}{'newcomer TTFT':>15}{'stalls':>8}{'longest gap':>13}")
    for policy in ("prefill_first", "decode_first"):
        r = run_policy(policy)
        ttft, gap = f"{r['mean_ttft_ms']:.0f} ms", f"{r['longest_gap_ms']:.0f} ms"
        print(f"{policy:<15}{ttft:>15}{r['stalls']:>8}{gap:>13}")


if __name__ == "__main__":
    main()
