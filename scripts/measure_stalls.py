"""How long do running requests stall when a long prompt is prefilled?

Run: python scripts/measure_stalls.py
Uses the fake model with fake timings: decode 25 ms per step, prefill 2 ms per prompt token.
"""

from __future__ import annotations

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stats import inter_token_gaps
from folio.interfaces import SamplingParams

DECODE_S, PREFILL_S_PER_TOKEN = 0.025, 0.002


class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class TimedRunner(FakeModelRunner):
    """Advances a fake clock by what each step would cost, instead of sleeping."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__()
        self.clock = clock

    def execute(self, sched):
        cost = PREFILL_S_PER_TOKEN * sched.num_batched_tokens if sched.is_prefill else DECODE_S
        self.clock.t += cost
        return super().execute(sched)


def scenario(budget: int, newcomers: list[int]) -> dict[str, float]:
    """Four short requests start; after 5 steps, long prompts arrive. Returns each max gap."""
    clock = FakeClock()
    sched = ContinuousScheduler(max_num_seqs=8, max_num_batched_tokens=budget)
    engine = LLMEngine(TimedRunner(clock), scheduler=sched, clock=clock)
    for i in range(4):
        engine.add_request(f"run{i}", [1, 2, 3], SamplingParams(max_tokens=40))
    for _ in range(5):
        engine.step()
    for i, n in enumerate(newcomers):
        engine.add_request(f"new{i}", list(range(1, n + 1)), SamplingParams(max_tokens=5))
    while engine.has_unfinished():
        engine.step()
    gaps = inter_token_gaps(engine)
    return {rid: max(g) for rid, g in gaps.items() if rid.startswith("run")}


def main() -> None:
    for budget, newcomers in ((4096, [1000]), (512, [400, 400])):
        worst = scenario(budget, newcomers)
        print(f"budget {budget:>4}, newcomers {newcomers}:")
        for rid, gap in worst.items():
            print(f"  {rid} longest gap {gap * 1000:7.1f} ms (normal {DECODE_S * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
