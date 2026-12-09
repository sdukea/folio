"""FCFS vs SJF on the real engine and scheduler, in virtual time.

The fake runner does no model work; instead every step advances a virtual clock by what a
step would cost on the target GPU (a simple cost model). Arrivals follow a seeded Poisson
process, so a run is exact and repeatable on any laptop, in well under a second. The
official comparison runs on the T4 (notebook cell 11); this one shows the mechanism.

    python -m folio.bench.policy_sim                    # simulate: results/policies-sim.json
    python -m folio.bench.policy_sim --from-sweeps fcfs=results/sweep-fcfs-t4 \
        sjf=results/sweep-sjf-t4 --out results/policies-t4.json   # the T4 sweeps, same format
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.policy import FCFS, SJF, make_policy
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams, SchedulerOutput

POLICIES_SCHEMA = "folio.policies/v1"


@dataclass(frozen=True)
class CostModel:
    """Seconds per step. Rough T4 numbers for Qwen2.5-0.5B; only their ratios matter here."""

    prefill_base_s: float = 0.02
    prefill_per_token_s: float = 0.0002  # 5,000 prompt tokens per second
    decode_s: float = 0.03

    def step_s(self, sched: SchedulerOutput) -> float:
        if sched.is_prefill:
            return self.prefill_base_s + self.prefill_per_token_s * sched.num_batched_tokens
        return self.decode_s


@dataclass(frozen=True)
class SimRequest:
    arrival_s: float
    prompt_tokens: int
    output_tokens: int


class VirtualClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


class TimedRunner(FakeModelRunner):
    """The fake runner, plus the cost of each step charged to the virtual clock."""

    def __init__(self, clock: VirtualClock, cost: CostModel) -> None:
        super().__init__(vocab_size=256)
        self.clock, self.cost = clock, cost

    def execute(self, sched: SchedulerOutput) -> list[int]:
        self.clock.t += self.cost.step_s(sched)
        return super().execute(sched)


def mixed_workload(n: int, rate: float, seed: int = 0) -> list[SimRequest]:
    """Poisson arrivals; 80% short prompts (50-200 tokens), 20% long ones (1,000-3,000)."""
    rng = random.Random(seed)
    t, out = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        long = rng.random() < 0.2
        prompt = rng.randint(1_000, 3_000) if long else rng.randint(50, 200)
        out.append(SimRequest(t, prompt, rng.randint(20, 200)))
    return out


def simulate(
    policy: FCFS | SJF,
    workload: list[SimRequest],
    max_num_seqs: int = 16,
    cost: CostModel = CostModel(),
) -> list[float]:
    """Each request's TTFT in virtual seconds, in workload order."""
    clock = VirtualClock()
    scheduler = ContinuousScheduler(max_num_seqs=max_num_seqs, queue_policy=policy)
    engine = LLMEngine(TimedRunner(clock, cost), scheduler=scheduler, clock=clock)
    pending = sorted(enumerate(workload), key=lambda p: p[1].arrival_s)
    while pending or engine.has_unfinished():
        if not engine.has_unfinished() and pending and clock.t < pending[0][1].arrival_s:
            clock.t = pending[0][1].arrival_s  # idle: jump to the next arrival
        while pending and pending[0][1].arrival_s <= clock.t:
            i, r = pending.pop(0)
            params = SamplingParams(max_tokens=r.output_tokens, ignore_eos=True)
            engine.add_request(f"r{i}", [1] * r.prompt_tokens, params, arrival_time=r.arrival_s)
        engine.step()
    seqs = [engine.seqs[f"r{i}"] for i in range(len(workload))]
    return [s.first_token_time - s.arrival_time for s in seqs]


def attainment(ttfts: list[float], slo_s: float) -> float:
    return sum(t <= slo_s for t in ttfts) / len(ttfts)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def compare(
    rates: list[float], policies: list[str], n: int, ttft_slo_s: float, seed: int = 0
) -> dict:
    """One row per (policy, rate), with the long prompts' p99 TTFT to show what SJF costs."""
    rows = []
    for rate in rates:
        workload = mixed_workload(n, rate, seed)
        long = [i for i, r in enumerate(workload) if r.prompt_tokens >= 1_000]
        for name in policies:
            ttfts = simulate(make_policy(name), workload)
            rows.append({
                "policy": name, "rate": rate,
                "attainment": attainment(ttfts, ttft_slo_s),
                "ttft_p50_s": percentile(ttfts, 0.5), "ttft_p99_s": percentile(ttfts, 0.99),
                "long_ttft_p99_s": percentile([ttfts[i] for i in long], 0.99),
            })  # fmt: skip
    return {
        "schema": POLICIES_SCHEMA,
        "source": "simulation",
        "ttft_slo_s": ttft_slo_s,
        "n": n,
        "seed": seed,
        "cost_model": asdict(CostModel()),
        "rows": rows,
    }


def from_sweeps(entries: list[tuple[str, str]], ttft_slo_s: float) -> dict:
    """The same format from real sweeps (run with --ttft-slo and --tpot-slo): (policy, folder)."""
    rows = []
    for name, folder in entries:
        index = json.loads((Path(folder) / "index.json").read_text())
        if "attainment" not in index:
            raise ValueError(f"{folder}: sweep was run without --ttft-slo/--tpot-slo")
        for rate, a in zip(index["rates"], index["attainment"], strict=True):
            rows.append({"policy": name, "rate": rate, "attainment": a})
    return {"schema": POLICIES_SCHEMA, "source": "sweeps", "ttft_slo_s": ttft_slo_s, "rows": rows}


def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description="FCFS vs SJF in virtual time")
    ap.add_argument("--rates", type=float, nargs="+", default=[1, 2, 2.5, 3, 3.5])
    ap.add_argument("--policies", nargs="+", default=["fcfs", "sjf"])
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--ttft-slo", type=float, default=1.0)
    ap.add_argument("--from-sweeps", nargs="+", metavar="POLICY=FOLDER", help="real sweeps")
    ap.add_argument("--out", default="results/policies-sim.json")
    args = ap.parse_args(argv)
    if args.from_sweeps:
        entries = [tuple(e.split("=", 1)) for e in args.from_sweeps]
        doc = from_sweeps(entries, args.ttft_slo)
    else:
        doc = compare(args.rates, args.policies, args.n, args.ttft_slo)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    for row in doc["rows"]:
        print(f"{row['policy']:>4}  rate {row['rate']:>4}  attainment {row['attainment']:.2f}")
    return doc


if __name__ == "__main__":
    main()
