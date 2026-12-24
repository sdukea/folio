# Track B, week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Days: B-W5-D1 Prefill/decode interference and the token budget, B-W5-D2 Prefill-first vs decode-first: two admission policies, B-W5-D3 A conformance suite for ModelRunners, B-W5-D4 Engine statistics at GET /v1/engine/stats, B-W5-D5 End-to-end equality: batched results equal sequential results, B-W5-D6 Integration: real continuous batching end to end, progression chart, tag v0.5

## B-W5-D1: Prefill/decode interference and the token budget

Week 5, day 1 · Must · learn 20 min, build 36 min

**Today's goal:** Record when every output token is made, and measure how long running requests freeze while a long prompt is prefilled.

### Before you start

- Week 4 is merged and tagged v0.4.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w5d1-work
```

You should see:

```
Switched to a new branch 'b/w5d1-work'
```

### Step 1: Understand the idea (8 min)

**The asymmetry.** A prefill step processes hundreds of tokens; a decode step processes one per sequence. Sarathi-Serve's §3.1 measures it: prefill is compute-bound and fast *per token*, decode is memory-bound and slow per token but cheap per step. With Folio's prefill-first rule, a step that prefills a 1,500-token prompt might take 3 s on a laptop CPU, and every running sequence's next token waits those 3 s. That's a **decode stall**: a huge inter-token latency spike.

**The trade-off (Sarathi §3.2).** Prefill-first maximizes how quickly newcomers start (good TTFT) at the cost of running users' smoothness (bad ITL). Decode-first does the opposite. There's no free lunch with whole-prompt prefills; the real fix is to split prompts into chunks (Sarathi's chunked prefill, designed in B-W8-D3).

**The token budget.** `max_num_batched_tokens` caps how many tokens one step may process. With prefill-first admission, it bounds how big a prefill step can be: admit newcomers only while their total prompt tokens fit. A smaller budget means shorter stalls but slower admission (newcomers queue longer). A single prompt bigger than the budget is still admitted alone (W4-D2), so the budget can't starve it.

**Measuring the stall with the fake.** Configure FakeModelRunner to cost `prefill_s_per_token = 0.002` (2 ms per prompt token) and `decode_s = 0.025` per step, roughly a laptop's ratio. Run 4 long-running requests, then submit one with a 1,000-token prompt mid-stream. With the engine's clock-stamped timeline, compute each running request's inter-token gaps: most are 25 ms, and one is ~2 s (the prefill step). Then set `max_num_batched_tokens = 512` and submit two 400-token prompts: they're admitted in two separate steps, giving two ~0.8 s stalls instead of one 1.6 s stall.

**Why this matters for Folio's research question.** Every admission policy shifts latency between TTFT and ITL. Track C's p99 ITL and TTFT charts will show it; Week 8's queue policies build on it.

### Step 2: Read (12 min)

Read: [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI '24)](https://arxiv.org/abs/2403.02310) by Amey Agrawal et al. (paper, checked 2026-11-29)

Sections 3.1 "Cost Analysis of Prefill and Decode" and 3.2 "Throughput-Latency Trade-off".

Look for:

- Why decode iterations are memory-bound and prefill iterations compute-bound.
- The figure showing generation stalls when prefills are scheduled.
- How existing schedulers trade TTFT against TBT (time between tokens).

### Step 3: Write the code (20 min)

#### File 1 of 5 (edit this file): `docs/design.md`

You record the measurement and what it means.

**1. The write-up** (lines 87–101)

```markdown
### Prefill stalls running requests

`scripts/measure_stalls.py`: four requests are decoding (25 ms per step) when long prompts
arrive; prefill costs 2 ms per prompt token (fake timings, prefill-first scheduling).

| Token budget | Newcomers | Longest gap for a running request |
|---|---|---|
| 4,096 | one 1,000-token prompt | 2,025 ms |
| 512 | two 400-token prompts | 1,625 ms |

A prefill step processes only the newcomers, so every running request waits for it: one
decode step (25 ms) becomes a two-second freeze in the middle of a reply. The token budget
splits the two prompts into separate steps, but prefill-first runs those steps back to back,
so the freeze barely shrinks. Interleaving decode steps between prefills (decode-first, next)
or splitting a long prompt into chunks (chunked prefill) are the ways out.
```

- The table comes straight from the script.
- The key point: a prefill step contains only newcomers, so everyone already running waits for it. The budget splits the work but doesn't shorten the freeze, because the split steps still run back to back.

#### File 2 of 5 (edit this file): `folio/engine/engine.py`

One line in `step`.

**1. Stamping** (lines 71–71)

```python
            seq.token_times.append(now)
```

- Every new token gets the step's clock reading, the same `now` used for the first-token time.

#### File 3 of 5 (new file): `folio/engine/stats.py`

Statistics computed from the timestamps.

**1. Imports** (lines 1–5)

```python
"""Engine-side statistics derived from timestamps."""

from __future__ import annotations

from folio.engine.engine import LLMEngine
```

- Just the engine type.

**2. `inter_token_gaps`** (lines 8–13)

```python
def inter_token_gaps(engine: LLMEngine) -> dict[str, list[float]]:
    """For every request: the time between each pair of consecutive output tokens."""
    return {
        rid: [b - a for a, b in zip(seq.token_times, seq.token_times[1:], strict=False)]
        for rid, seq in engine.seqs.items()
    }
```

- `zip(times, times[1:])` pairs each timestamp with the next; the differences are the gaps a user sees between words.
- `strict=False` because the two lists differ in length by one, on purpose.

#### File 4 of 5 (edit this file): `folio/interfaces.py`

Each sequence remembers when each of its tokens was made.

**1. `token_times`** (lines 88–88)

```python
    token_times: list[float] = field(default_factory=list)  # when each output token was made
```

- `field(default_factory=list)` gives every sequence its own empty list (a plain `= []` would be shared by all of them).

#### File 5 of 5 (new file): `scripts/measure_stalls.py`

A repeatable experiment with fake timings, so the numbers are exact on any laptop.

**1. Imports and costs** (lines 1–15)

```python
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
```

- Decode costs 25 ms per step; prefill 2 ms per prompt token. Round numbers that make the arithmetic easy to check.

**2. `FakeClock`** (lines 18–23)

```python
class FakeClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
```

- A clock that only moves when told to. The engine reads it like `time.monotonic`.

**3. `TimedRunner`** (lines 26–36)

```python
class TimedRunner(FakeModelRunner):
    """Advances a fake clock by what each step would cost, instead of sleeping."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__()
        self.clock = clock

    def execute(self, sched):
        cost = PREFILL_S_PER_TOKEN * sched.num_batched_tokens if sched.is_prefill else DECODE_S
        self.clock.t += cost
        return super().execute(sched)
```

- The fake model, but each step moves the clock forward by what that step would cost, instead of sleeping.

**4. `scenario`** (lines 39–53)

```python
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
```

- Four short requests start decoding. After 5 steps the long prompts arrive. Then the engine runs to the end.
- Returns each running request's longest gap: normally 25 ms, much longer if a prefill landed between two of its tokens.

**5. Two experiments** (lines 56–61)

```python
def main() -> None:
    for budget, newcomers in ((4096, [1000]), (512, [400, 400])):
        worst = scenario(budget, newcomers)
        print(f"budget {budget:>4}, newcomers {newcomers}:")
        for rid, gap in worst.items():
            print(f"  {rid} longest gap {gap * 1000:7.1f} ms (normal {DECODE_S * 1000:.0f} ms)")
```

- One 1,000-token prompt with the default budget, and two 400-token prompts with a 512-token budget.

**6. Run `main`** (lines 64–65)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/engine/test_stalls.py`

The experiment's numbers, pinned.

**1. Imports** (lines 1–13)

```python
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from measure_stalls import DECODE_S, scenario  # noqa: E402

from folio.engine.engine import LLMEngine  # noqa: E402
from folio.engine.fake_runner import FakeModelRunner  # noqa: E402
from folio.engine.scheduler import ContinuousScheduler  # noqa: E402
from folio.engine.stats import inter_token_gaps  # noqa: E402
from folio.interfaces import SamplingParams  # noqa: E402
```

- Scripts aren't a package, so the test adds `scripts/` to the import path first (hence `noqa: E402`).

**2. The stall is the prefill** (lines 16–19)

```python
def test_stall_equals_prefill_cost():
    worst = scenario(budget=4096, newcomers=[1000])
    for gap in worst.values():  # one decode step plus the 1,000-token prefill in between
        assert gap - DECODE_S == pytest.approx(1000 * 0.002)
```

- Every running request's longest gap is one decode step plus exactly 1,000 × 2 ms.

**3. The budget splits admission** (lines 22–29)

```python
def test_budget_splits_admission():
    runner = FakeModelRunner()
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(8, max_num_batched_tokens=512))
    for i in range(2):
        engine.add_request(f"r{i}", list(range(400)), SamplingParams(max_tokens=2))
    engine.step()
    engine.step()
    assert [[s.request_id for s in h.seqs] for h in runner.history] == [["r0"], ["r1"]]
```

- Two 400-token prompts don't fit a 512-token budget together, so they're prefilled in separate steps.

**4. Without newcomers** (lines 32–34)

```python
def test_gaps_normal_decode():
    worst = scenario(budget=4096, newcomers=[])
    assert all(gap == pytest.approx(DECODE_S) for gap in worst.values())
```

- Every gap is exactly 25 ms.

**5. Timestamps** (lines 37–42)

```python
def test_token_times_recorded():
    engine = LLMEngine(FakeModelRunner())
    engine.add_request("r", [1], SamplingParams(max_tokens=3))
    while engine.has_unfinished():
        engine.step()
    assert len(engine.seqs["r"].token_times) == 3 and len(inter_token_gaps(engine)["r"]) == 2
```

- 3 tokens give 3 timestamps and 2 gaps.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_stalls.py -q
```

You should see:

```
4 passed
```

**2. Run the experiment**

Fake timings, so you get exactly these numbers.

```bash
python scripts/measure_stalls.py
```

You should see:

```
budget 4096, newcomers [1000]:
  run0 longest gap  2025.0 ms (normal 25 ms)
...
budget  512, newcomers [400, 400]:
  run0 longest gap  1625.0 ms (normal 25 ms)
```

**3. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W5D1.md`: what a user would see during a 2-second stall, and why the 512 budget barely helps.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/engine/engine.py
  modified:   folio/interfaces.py
Untracked files:
  folio/engine/stats.py
  notes/b/W5D1.md
  scripts/measure_stalls.py
  tests/engine/test_stalls.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/engine/engine.py folio/interfaces.py folio/engine/stats.py notes/b/W5D1.md scripts/measure_stalls.py tests/engine/test_stalls.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): stamp every token and measure prefill stalls"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w5d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): stamp every token and measure prefill stalls (B-W5-D1)" --body "Adds Sequence.token_times, engine/stats.py (inter_token_gaps) and scripts/measure_stalls.py; documents 2,025 ms / 1,625 ms stalls in docs/design.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What is a decode stall?**

A long gap between two tokens of a running request, caused by a step that was spent prefilling another request's prompt.

**Q: Why does a smaller max_num_batched_tokens shorten stalls but can raise TTFT?**

Each prefill step can hold fewer prompt tokens, so each stall is shorter, but newcomers whose prompts don't fit in the current step wait for later steps, delaying their first token.

**Q: What breaks if a prompt larger than the budget is never admitted?**

It sits at the head of the queue forever, blocking everything behind it (FIFO), so the server effectively stops admitting requests.

**Q: decode_s 25 ms, prefill 2 ms/token. A running user's ITL p99 in a run where 2% of steps are 600-token prefills?**

Those steps take 1.2 s. Since 2% of gaps are that long (more than the slowest 1%), the p99 ITL is about 1.2 s even though most gaps are 25 ms.

**Q: [Interview] What is prefill-decode interference and how do serving systems handle it?**

When a long prompt's prefill shares the GPU with ongoing decodes, the step takes much longer, stalling every running sequence (a time-between-tokens spike). Schedulers bound per-step work with a token budget, choose prefill- or decode-priority policies, or split prompts into chunks (Sarathi-Serve's chunked prefill with stall-free batching) so decodes keep flowing; disaggregated systems (DistServe) run prefill and decode on different GPUs.

Needs: B-W4-D5 (timing stamps)

Unblocks: B-W5-D2 (priority policies), C-W5-D2 (ITL percentiles in rate sweeps)

## B-W5-D2: Prefill-first vs decode-first: two admission policies

Week 5, day 2 · Must · learn 20 min, build 38 min

**Today's goal:** Add a decode-first policy that never makes a newcomer wait forever, compare it with prefill-first, and report the trade-off honestly.

### Before you start

- The stall measurement is merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w5d2-work
```

You should see:

```
Switched to a new branch 'b/w5d2-work'
```

### Step 1: Understand the idea (8 min)

**Two policies for the continuous scheduler.**
- **prefill-first** (current): if anyone is waiting and a slot is free, the step is a prefill for the newcomers. Best TTFT, worst stalls.
- **decode-first with a cap**: keep decoding the running batch, and admit newcomers only when (a) nothing is running, or (b) the waiting queue's oldest request has waited more than `max_wait_steps` decode steps. Smoother ITL for running users; higher TTFT for newcomers.

Pure decode-first (never admit while anything runs) would starve newcomers whenever traffic is steady, which is why the cap exists. The Anyscale post describes TGI's version of this knob (`waiting_served_ratio`).

**What Sarathi does instead (§4.2–4.3).** *Stall-free batching*: every step first includes all running decodes, then fills the remaining **token budget** with *chunks* of waiting prompts. Decodes never pause, and prefills progress a chunk at a time. §4.3 explains how to choose the budget: big enough to keep the GPU efficient, small enough that a step stays within the TBT target. Folio's two policies are the simpler ancestors of this; chunked prefill is the upgrade, designed in B-W8-D3.

**Measuring the trade-off.** Use the stall scenario from yesterday with a steady stream of newcomers (one every 20 steps, 300-token prompts), fake timings, fixed seed. For each policy, compute:
- newcomers' TTFT (mean, max), in seconds via the fake clock;
- running requests' ITL (p50, p99).

You'll see prefill-first win TTFT and decode-first win p99 ITL. Put the table in `docs/design.md`; the numbers are hardware-independent, so they're valid for every teammate.

**Correctness first.** Both policies must pass every existing lifecycle scenario and the workload_8 simulator check for prefill-first. Add `decode_first` to the parametrized engine fixture so it can never regress.

### Step 2: Read (10 min)

Read: [Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve (OSDI '24)](https://arxiv.org/abs/2403.02310) by Amey Agrawal et al. (paper, checked 2026-11-29)

Sections 4.2 "Stall-free batching" and 4.3 "Determining Token Budget".

Look for:

- The stall-free schedule: decodes first, then prefill chunks up to the budget.
- Why a fixed token budget gives predictable step times.
- The factors §4.3 weighs when choosing the budget.

### Step 3: Write the code (20 min)

#### File 1 of 3 (edit this file): `docs/design.md`

You record the comparison and the decision.

**1. The write-up** (lines 103–116)

```markdown
### Prefill-first vs decode-first

`scripts/compare_policies.py`: six long replies stream while a 100-token newcomer arrives
every 12 steps (fake timings: decode 25 ms per step, prefill 2 ms per prompt token).

| Policy | Newcomer TTFT (mean) | Stalls in long replies | Longest gap |
|---|---|---|---|
| Prefill-first | 201 ms | 174 | 225 ms |
| Decode-first (max wait 10 steps) | 2,120 ms | 162 | 225 ms |

Decode-first makes newcomers wait ten times longer and saves only a few stalls: slots free up
one at a time, so it can rarely group several newcomers into one prefill, and every newcomer
still needs its own 200 ms prefill. **Folio keeps prefill-first as the default.** Shrinking the
stalls themselves needs chunked prefill: splitting a long prompt across several steps.
```

- Decode-first made newcomers wait 10× longer and saved only 12 stalls out of 174, because slots free up one at a time and each newcomer still needs its own prefill.
- The decision: keep prefill-first. The real fix for stalls is chunked prefill, which is designed in B-W8-D3 (docs/future-work.md).

#### File 2 of 3 (edit this file): `folio/engine/scheduler.py`

The continuous scheduler gets a `policy` option.

**1. Docstring** (lines 118–121)

```python
    policy="prefill_first": when a slot is free and someone is waiting, the next step prefills
    the newcomers; otherwise every running request gets one decode step.
    policy="decode_first": keep decoding while requests run; admit newcomers only when nothing
    runs, or when the first waiting request has waited max_wait_steps decode steps.
```

- Both policies in two sentences.

**2. New settings** (lines 124–137)

```python
    def __init__(
        self,
        max_num_seqs: int = 8,
        max_num_batched_tokens: int = 4096,
        policy: str = "prefill_first",
        max_wait_steps: int = 32,
    ) -> None:
        if policy not in ("prefill_first", "decode_first"):
            raise ValueError(f"unknown policy {policy!r}")
        self.max_num_seqs = max_num_seqs  # the most requests running at once
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens in one step
        self.policy = policy
        self.max_wait_steps = max_wait_steps  # decode-first never makes a newcomer wait longer
        self._head_wait = 0  # decode steps the first waiting request has waited with a slot free
```

- `policy` defaults to prefill-first, so existing code behaves as before. A typo raises `ValueError` instead of silently picking one.
- `max_wait_steps` bounds decode-first: without it, a newcomer could wait as long as the longest running reply.
- `_head_wait` counts decode steps that ran while a slot was free and someone was waiting.

**3. Admitting resets the count** (lines 148–150)

```python
        if self._should_admit(free):
            out = self._admit(free)
            self._head_wait = 0
```

- The decision moves into `_should_admit`.

**4. Counting the wait** (lines 155–156)

```python
            if self.waiting and free > 0:
                self._head_wait += 1  # someone could have started this step but didn't
```

- Only counts steps where the newcomer could have started but didn't.

**5. `_should_admit`** (lines 163–168)

```python
    def _should_admit(self, free: int) -> bool:
        if not self.waiting or free <= 0:
            return False
        if self.policy == "prefill_first" or not self.running:
            return True
        return self._head_wait >= self.max_wait_steps  # decode-first, but no starvation
```

- No one waiting or no free slot: don't admit.
- Prefill-first, or nothing running (no one to stall): admit.
- Decode-first: admit only once the first waiting request has waited `max_wait_steps`.

#### File 3 of 3 (new file): `scripts/compare_policies.py`

The experiment.

**1. Imports** (lines 1–16)

```python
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
```

- Reuses Monday's fake clock and timed runner.

**2. `run_policy`** (lines 19–41)

```python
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
```

- Six long replies (400 tokens) stream while a 100-token newcomer arrives every 12 steps, 30 newcomers in all.
- Measures the newcomers' mean TTFT, how many gaps in the long replies were longer than a normal step (stalls), and the longest gap.

**3. The table** (lines 44–49)

```python
def main() -> None:
    print(f"{'policy':<15}{'newcomer TTFT':>15}{'stalls':>8}{'longest gap':>13}")
    for policy in ("prefill_first", "decode_first"):
        r = run_policy(policy)
        ttft, gap = f"{r['mean_ttft_ms']:.0f} ms", f"{r['longest_gap_ms']:.0f} ms"
        print(f"{policy:<15}{ttft:>15}{r['stalls']:>8}{gap:>13}")
```

- One row per policy.

**4. Run `main`** (lines 52–53)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

### Step 4: Test it (12 min)

#### File 1 of 2 (edit this file): `tests/engine/conftest.py`

Every engine test now also runs with decode-first.

**1. One line** (lines 16–16)

```python
    "continuous-decode-first": lambda: ContinuousScheduler(max_num_seqs=4, policy="decode_first"),
```

- The lifecycle tests from Week 3 must pass under the new policy too.

#### File 2 of 2 (new file): `tests/engine/test_policies.py`

The rules and the trade-off.

**1. Imports** (lines 1–12)

```python
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from compare_policies import run_policy  # noqa: E402

from folio.engine.engine import LLMEngine  # noqa: E402
from folio.engine.fake_runner import FakeModelRunner  # noqa: E402
from folio.engine.scheduler import ContinuousScheduler  # noqa: E402
from folio.interfaces import SamplingParams  # noqa: E402
```

- Adds `scripts/` to the import path, as on Monday.

**2. Typos fail** (lines 15–17)

```python
def test_unknown_policy():
    with pytest.raises(ValueError):
        ContinuousScheduler(policy="random")
```

- An unknown policy name raises.

**3. The wait is bounded** (lines 20–30)

```python
def test_decode_first_bounded_wait():
    runner = FakeModelRunner()
    sched = ContinuousScheduler(max_num_seqs=2, policy="decode_first", max_wait_steps=10)
    engine = LLMEngine(runner, scheduler=sched)
    engine.add_request("long", [1], SamplingParams(max_tokens=100))
    engine.step()  # nothing else runs, so "long" starts at once
    engine.add_request("new", [1], SamplingParams(max_tokens=2))
    for _ in range(11):
        engine.step()
    prefill_steps = [i for i, h in enumerate(runner.history) if h.is_prefill]
    assert prefill_steps == [0, 11]  # "new" waited exactly 10 decode steps, never longer
```

- With `max_wait_steps=10`, the newcomer's prefill comes exactly 11 steps after the first one: 10 waited decode steps, then admission.

**4. The trade-off** (lines 33–36)

```python
def test_policy_tradeoff():
    prefill_first, decode_first = run_policy("prefill_first"), run_policy("decode_first")
    assert prefill_first["mean_ttft_ms"] < decode_first["mean_ttft_ms"]  # newcomers start sooner
    assert decode_first["stalls"] <= prefill_first["stalls"]  # running replies stutter less often
```

- Prefill-first gives newcomers lower TTFT; decode-first gives the long replies no more stalls.

**1. Run today's tests**

Every engine test, now also under decode-first.

```bash
pytest tests/engine -q
```

You should see:

```
149 passed
```

**2. Compare the policies**

Run from the repository root.

```bash
python scripts/compare_policies.py
```

You should see:

```
policy           newcomer TTFT  stalls  longest gap
prefill_first           201 ms     174       225 ms
decode_first           2120 ms     162       225 ms
```

**3. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W5D2.md`: the case for and against decode-first in your own words, and what chunked prefill would change.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/engine/scheduler.py
  modified:   tests/engine/conftest.py
Untracked files:
  notes/b/W5D2.md
  scripts/compare_policies.py
  tests/engine/test_policies.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/engine/scheduler.py tests/engine/conftest.py notes/b/W5D2.md scripts/compare_policies.py tests/engine/test_policies.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add a decode-first admission policy with bounded waiting; compare it"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w5d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add a decode-first admission policy with bounded waiting; compare it (B-W5-D2)" --body "Adds ContinuousScheduler(policy='decode_first', max_wait_steps) with bounded waiting, scripts/compare_policies.py and the result in docs/design.md (prefill-first stays the default)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: When does decode-first admit a newcomer while others are running?**

When the oldest waiting request has waited at least max_wait_steps decode steps (and a slot is free).

**Q: Why can't pure decode-first be used in a server?**

Under steady traffic the running batch never empties, so waiting requests are never admitted: starvation, with unbounded TTFT.

**Q: What would stall-free batching need that Folio's engine doesn't have yet?**

Mixing decode tokens and a partial prefill of another sequence in the same step (chunked prefill): the runner must handle a sequence whose step covers only part of its prompt, and the scheduler must track per-sequence prefill progress.

**Q: max_wait_steps 32, decode step 25 ms. Worst extra TTFT decode-first adds over prefill-first?**

About 32 × 25 ms = 0.8 s.

**Q: [Interview] How do you choose between favoring new requests and ongoing ones in an LLM scheduler?**

It's a TTFT vs inter-token latency trade-off. Prefill-first admits newcomers immediately but stalls running streams; decode-first keeps streams smooth but delays newcomers, so it needs a starvation bound. A token budget limits stall size. The best systems avoid the dilemma with chunked prefill and stall-free batching, filling each step's budget with all decodes plus prompt chunks.

Needs: B-W5-D1 (stall measurements)

## B-W5-D3: A conformance suite for ModelRunners

Week 5, day 3 · Must · learn 15 min, build 38 min

**Today's goal:** Write down the rules every ModelRunner must follow as tests, and run them against every runner so A's BatchedRunner is checked the moment it's added.

### Before you start

- The policies are merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w5d3-work
```

You should see:

```
Switched to a new branch 'b/w5d3-work'
```

### Step 1: Understand the idea (7 min)

**Structural typing has a gap.** `ModelRunner` is a `typing.Protocol` (PEP 544): any class with matching methods satisfies it, without inheriting from anything. That's what lets fakes and real runners be swapped. But a protocol only checks *names and signatures*, not *behaviour*. A runner could have `execute(sched)` and still return tokens in the wrong order, or forget to handle a sequence that joined mid-batch.

**A conformance suite closes the gap.** One set of tests, parametrized over runner factories:

```python
RUNNERS = {
    "fake":    lambda: FakeModelRunner(),
    "nocache": lambda: NoCacheRunner(tiny_model()),
    "cached":  lambda: CachedRunner(tiny_model()),
    "batched": lambda: BatchedRunner(tiny_model()),   # once A-W5-D5 lands
}

@pytest.fixture(params=sorted(RUNNERS))
def runner(request): return RUNNERS[request.param]()
```

**The contract:**
1. `execute` returns exactly `len(sched.seqs)` ints, each in `[0, vocab)`.
2. A prefill step followed by decode steps works for a single sequence.
3. A batch of sequences with different prompt lengths works, and **staggered** joins (a new prefill while others are decoding) work.
4. The result for a sequence doesn't depend on what else is in the batch (greedy): its tokens alone equal its tokens in a batch. (Exact for the model runners on the tiny float32 model; the fake trivially satisfies it.)
5. `free(seq)`, if present, can be called once per finished sequence and the runner keeps working.
6. Real-model runners agree with each other: `nocache`, `cached` and `batched` give identical greedy tokens.

**Who owns what.** B owns the suite (it encodes what the engine relies on); A adds factories for new runners and must make them pass. When Week 6's paged runner and Week 8's INT8 runner arrive, they join the list and the suite tells you immediately whether they break the engine's assumptions.

### Step 2: Read (12 min)

Read: [PEP 544: Protocols: Structural subtyping (static duck typing)](https://peps.python.org/pep-0544/) by Ivan Levkivskyi, Jukka Lehtosalo, Łukasz Langa (docs, checked 2026-11-29)

Sections "Abstract", "Rationale and Goals" (including "Nominal vs structural subtyping") and, under "Specification", "Terminology" and "Defining a protocol".

Look for:

- Nominal vs structural subtyping, with the Python duck-typing motivation.
- What makes a class an implementation of a protocol without inheriting.
- What protocols do *not* check (behaviour), which is why the suite exists.

### Step 3: Test it (28 min)

**1. Create the folder**

A new test folder.

```bash
mkdir -p tests/conformance
```

#### File 1 of 1 (new file): `tests/conformance/test_runner_contract.py`

The contract, as tests.

**1. Imports** (lines 1–15)

```python
"""The contract every ModelRunner must keep. The engine relies on each rule.

Add a runner to RUNNERS and every test here runs against it.
"""

from collections.abc import Callable

import pytest

from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import ModelRunner, SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import CachedRunner, NoCacheRunner
```

- The fake runner and both real runners.

**2. A tiny model** (lines 17–23)

```python
VOCAB = tiny_config().vocab_size


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- Seeded random weights, so two calls build identical models.

**3. The runner table** (lines 26–30)

```python
RUNNERS: dict[str, Callable[[], ModelRunner]] = {
    "fake": lambda: FakeModelRunner(vocab_size=VOCAB),
    "nocache": lambda: NoCacheRunner(tiny_model()),
    "cached": lambda: CachedRunner(tiny_model()),
}
```

- Name to factory. A factory, not an instance, so each test gets a fresh runner with no leftover caches.

**4. `make_runner`** (lines 33–37)

```python
@pytest.fixture(params=sorted(RUNNERS))
def make_runner(request) -> Callable[[], ModelRunner]:
    """Each test runs once per runner. Calling the factory twice gives identical runners
    (the tiny model's random weights are seeded)."""
    return RUNNERS[request.param]
```

- `params=sorted(RUNNERS)` makes pytest run every test once per runner; the test ids show which, e.g. `test_staggered_join[cached]`.

**5. Helpers** (lines 40–53)

```python
def make_seq(rid: str, prompt: list[int], max_tokens: int = 8) -> Sequence:
    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    seq = Sequence(rid, prompt_token_ids=list(prompt), sampling_params=params)
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def step(runner: ModelRunner, seqs: list[Sequence], prefill: bool) -> list[int]:
    """One execute() call, appending each returned token to its sequence like the engine does."""
    tokens = sum(s.num_tokens for s in seqs) if prefill else len(seqs)
    out = runner.execute(SchedulerOutput(seqs, is_prefill=prefill, num_batched_tokens=tokens))
    for seq, token in zip(seqs, out, strict=True):
        seq.append_token(token)
    return out
```

- `make_seq`: a running sequence with greedy sampling.
- `step`: one `execute` call, appending each returned token like the engine does.

**6. `run_sequences`** (lines 56–74)

```python
def run_sequences(
    runner: ModelRunner,
    prompts: list[list[int]],
    max_tokens: int,
    join_at: dict[int, int] | None = None,
) -> list[list[int]]:
    """Generate max_tokens for every prompt. join_at maps a prompt index to the step it joins."""
    join_at = join_at or {}
    seqs = [make_seq(f"s{i}", p, max_tokens) for i, p in enumerate(prompts)]
    active: list[Sequence] = []
    for t in range(max_tokens + max(join_at.values(), default=0)):
        newcomers = [s for i, s in enumerate(seqs) if join_at.get(i, 0) == t]
        if newcomers:
            step(runner, newcomers, prefill=True)
            active += newcomers
        decoding = [s for s in active if s not in newcomers and s.num_output_tokens < max_tokens]
        if decoding:
            step(runner, decoding, prefill=False)
    return [s.output_token_ids for s in seqs]
```

- Generates `max_tokens` for every prompt. `join_at` lets a prompt join late: it's prefilled alone while the others keep decoding, the situation continuous batching creates.

**7. Rule 1** (lines 77–79)

```python
def test_one_token_per_sequence(make_runner):
    out = step(make_runner(), [make_seq("a", [1, 2, 3]), make_seq("b", [4])], prefill=True)
    assert len(out) == 2 and all(0 <= t < VOCAB for t in out)
```

- One valid token id per sequence, in order.

**8. Rule 2** (lines 82–84)

```python
def test_prefill_then_decode(make_runner):
    (tokens,) = run_sequences(make_runner(), [[1, 2, 3]], max_tokens=6)
    assert len(tokens) == 6
```

- A prefill followed by decodes produces the right number of tokens.

**9. Rule 3** (lines 87–89)

```python
def test_staggered_join(make_runner):
    outs = run_sequences(make_runner(), [[1, 2], [3, 4, 5], [6]], max_tokens=5, join_at={2: 3})
    assert [len(o) for o in outs] == [5, 5, 5]
```

- A request joining at step 3 doesn't disturb the others.

**10. Rule 4** (lines 92–95)

```python
def test_batch_independence(make_runner):
    alone = run_sequences(make_runner(), [[7, 8, 9]], max_tokens=6)[0]
    together = run_sequences(make_runner(), [[1, 2], [7, 8, 9], [3]], max_tokens=6)[1]
    assert alone == together  # a sequence's tokens don't depend on its neighbours
```

- A sequence's tokens are the same alone or with neighbours. This is the rule a batching bug breaks.

**11. The two real runners agree** (lines 98–103)

```python
def test_real_runners_agree():
    model = tiny_model()
    prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    assert run_sequences(NoCacheRunner(model), prompts, 6) == run_sequences(
        CachedRunner(model), prompts, 6
    )
```

- Same model, same prompts: the no-cache and cached runners give the same tokens.

**1. Run today's tests**

4 rules × 3 runners, plus the agreement test.

```bash
pytest tests/conformance -q
```

You should see:

```
13 passed
```

### Step 4: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W5D3.md`: which rule you think a batching bug would break first, and why.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/b/W5D3.md
  tests/conformance/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/b/W5D3.md tests/conformance
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test: a conformance suite every ModelRunner must pass"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w5d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test: a conformance suite every ModelRunner must pass (B-W5-D3)" --body "Adds tests/conformance/test_runner_contract.py: four contract rules run against every runner in RUNNERS, plus nocache == cached."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: What does a typing.Protocol check, and what doesn't it?**

It checks that a class has the required methods/attributes with compatible signatures (structurally). It doesn't check behaviour: ordering, correctness or side effects.

**Q: Why should Track B own the runner contract rather than Track A?**

The contract encodes what the engine relies on (token order, staggered joins, free semantics). The consumer of an interface knows its assumptions best; the implementer then proves compliance by passing the suite.

**Q: Which contract test would catch a runner that reuses one KV cache for all sequences?**

Batch independence (and staggered joins): a sequence's tokens would change depending on what else ran, because its attention reads other sequences' keys.

**Q: Week 8 adds an INT8 runner whose tokens may differ slightly from FP16. Which contract test must change, and how?**

Real-runner agreement: INT8 is compared with a tolerance (greedy agreement rate over many tokens) instead of exact equality; all structural rules stay strict.

**Q: [Interview] How do you keep multiple implementations of an interface interchangeable?**

Define the interface (e.g. a Python Protocol) and a shared conformance test suite, owned by the consumer, that every implementation must pass: parametrize the tests over implementation factories. New implementations join the list; any behavioural mismatch fails CI before integration.

Needs: A-W4-D4 (CachedRunner)

Unblocks: A-W5-D5 (BatchedRunner must pass this suite), A-W8-D4 (conformance suite)

## B-W5-D4: Engine statistics at GET /v1/engine/stats

Week 5, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Give the engine a stats snapshot (queue sizes, step counts, the last step's size and time) and serve it, so you can watch continuous batching happen through the real server.

### Before you start

- The conformance suite is merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w5d4-work
```

You should see:

```
Switched to a new branch 'b/w5d4-work'
```

### Step 1: Understand the idea (7 min)

**The full stack, one more time:**

```
HTTP (C) → AsyncEngine bridge (C) → LLMEngine + ContinuousScheduler (B) → runner (A) → tokens back
```

With Track C's server flags: `python -m folio.server --model models/Qwen2.5-0.5B-Instruct --runner cached --scheduler continuous --max-num-seqs 8`. (Switch to `--runner batched` as soon as A-W5-D5 merges; the scheduler doesn't care.)

**How vLLM structures the same thing** (today's reading). vLLM's API server process receives HTTP requests; an *engine core* process owns the scheduler and the model executor, running the step loop; outputs flow back to the API server. Folio has the same roles in one process: C's bridge is the API side, B's engine is the core, A's runner is the executor. Reading vLLM's architecture overview now gives you the vocabulary to explain Folio in interviews.

**Thread safety, revisited.** The bridge applies `add_request` and `abort` only between steps, from its loop task (C-W3-D2). The scheduler's queues are never touched by two threads at once, so no locks are needed. If you ever see a `deque mutated during iteration` error, a call slipped past the bridge.

**A stats endpoint.** Add `engine.stats()` returning a small dict (`running`, `waiting`, `finished`, `steps`, `prefill_steps`, `decode_steps`, last step's batch size and duration), and ask C to expose it at `GET /v1/engine/stats` (or add it yourself in a small PR C reviews). During a load test you can watch the batch fill and drain.

**Today's demo.** Start the server, fire 6 concurrent streaming requests with different `max_tokens` (the demo client in a loop, or 6 curl commands in background), and poll `/v1/engine/stats`. You should see `running` rise to 6, then fall as short requests finish while long ones continue. Paste the engine timeline into `docs/design.md`: it's the first picture of real continuous batching in Folio.

### Step 2: Read (12 min)

Read: [Architecture Overview](https://docs.vllm.ai/en/latest/design/arch_overview.html) by vLLM documentation (docs, checked 2026-11-29)

Sections "Entrypoints" (Online Serving), "V1 Process Architecture" (API Server Process, Engine Core Process, GPU Worker Processes), "Scheduler" and "LLM Engine".

Look for:

- Which process owns the scheduler and how requests reach it from the API server.
- The scheduler's responsibilities and preemption, in vLLM's own words.
- LLMEngine vs AsyncLLMEngine: the synchronous core and its async wrapper (like Folio's bridge).

### Step 3: Write the code (18 min)

#### File 1 of 5 (edit this file): `docs/design.md`

A short section on monitoring.

**1. The write-up** (lines 118–123)

```markdown
### Watching the engine: GET /v1/engine/stats

`engine.stats()` returns how many requests are running, waiting and finished, how many prefill
and decode steps ran, and the size and duration of the latest step. The server exposes it at
`GET /v1/engine/stats`; C's sweep waits on it until the server is idle between rates. Polling it
during a load test shows batches filling as requests arrive and draining as they finish.
```

- What the numbers are and that C's sweep uses them to wait until the server is idle.

#### File 2 of 5 (edit this file): `folio/engine/engine.py`

The engine times each step and reports a snapshot.

**1. A new field** (lines 44–44)

```python
        self._last_step_s = 0.0
```

- How long the latest forward pass took.

**2. Timing the step** (lines 68–68)

```python
        started = self.clock()
```

- Read the clock before the model runs…

**3. Step time** (lines 71–71)

```python
        self._last_step_s = now - started
```

- …and after: just the model's time.

**4. `stats`** (lines 108–120)

```python
    def stats(self) -> dict[str, int | float]:
        """A snapshot for monitoring: queue sizes, step counts, and the latest step."""
        last = self.timeline[-1] if self.timeline else None
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "finished": sum(1 for s in self.seqs.values() if s.is_finished),
            "steps": len(self.timeline),
            "prefill_steps": sum(1 for r in self.timeline if r.kind == "P"),
            "decode_steps": sum(1 for r in self.timeline if r.kind == "D"),
            "last_batch_size": len(last.request_ids) if last else 0,
            "last_step_s": self._last_step_s,
        }
```

- Running and waiting come from the scheduler's queues; finished from the sequences.
- Step counts come from the timeline B built in Week 4: `kind` is `P` for prefill, `D` for decode.
- Plain numbers only, so it turns into JSON directly.

#### File 3 of 5 (edit this file): `folio/server/app.py`

The endpoint.

**1. Import** (lines 9–9)

```python
from fastapi import FastAPI, HTTPException
```

- `HTTPException` sends an error status.

**2. `GET /v1/engine/stats`** (lines 72–77)

```python
    @app.get("/v1/engine/stats")
    async def engine_stats() -> dict:
        """Live engine numbers: how many requests run and wait, and how big the last step was."""
        if not hasattr(app.state.engine, "stats"):
            raise HTTPException(status_code=404, detail="this engine has no statistics")
        return app.state.engine.stats()
```

- An engine without `stats` gets a clear 404 rather than a crash.

#### File 4 of 5 (edit this file): `folio/server/bridge.py`

The bridge passes it through.

**1. `stats`** (lines 89–91)

```python
    def stats(self) -> dict:
        """The engine's statistics (read-only, so safe to call while a step runs)."""
        return self.engine.stats()
```

- Only reads numbers, so it's safe while the engine thread is mid-step; at worst a number is one step old.

#### File 5 of 5 (edit this file): `folio/server/fake_engine.py`

The fake engine answers in the same format.

**1. `stats`** (lines 37–48)

```python
    def stats(self) -> dict:
        """Fixed numbers in the real engine's format, so clients can be tested."""
        return {
            "running": 0,
            "waiting": 0,
            "finished": 0,
            "steps": 0,
            "prefill_steps": 0,
            "decode_steps": 0,
            "last_batch_size": 0,
            "last_step_s": 0.0,
        }
```

- All zeros, with exactly the real keys, so C's code can be tested against the fake server.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/engine/test_stats.py`

The snapshot, the endpoint, and the real model sharing steps.

**1. Setup** (lines 1–30)

```python
import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
KEYS = {
    "running",
    "waiting",
    "finished",
    "steps",
    "prefill_steps",
    "decode_steps",
    "last_batch_size",
    "last_step_s",
}


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]
```

- The expected keys, and a one-character-per-token tokenizer for the bridge.

**2. The counts add up** (lines 33–42)

```python
def test_stats_counts():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=2))
    for i, m in enumerate([2, 5, 5]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    for _ in range(3):
        engine.step()
    stats = engine.stats()
    assert set(stats) == KEYS
    assert stats["running"] + stats["waiting"] + stats["finished"] == 3
    assert stats["steps"] == len(engine.timeline) == stats["prefill_steps"] + stats["decode_steps"]
```

- Running + waiting + finished is every request; steps is prefill + decode steps.

**3. Through the server** (lines 45–50)

```python
def test_stats_endpoint():
    bridge = AsyncEngine(LLMEngine(FakeModelRunner()), CharTokenizer())
    with TestClient(create_app(bridge, renderer=PlainRenderer())) as client:
        client.post("/v1/completions", json={"model": "folio", "prompt": "Hi", "max_tokens": 3})
        stats = client.get("/v1/engine/stats").json()
    assert set(stats) == KEYS and stats["finished"] == 1
```

- After one completion, the endpoint reports 1 finished.

**4. The real model** (lines 53–83)

```python
@pytest.mark.model
def test_real_continuous():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    from folio.model.qwen2 import Qwen2ForCausalLM
    from folio.model.runner import CachedRunner

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    engine = LLMEngine(
        CachedRunner(Qwen2ForCausalLM.from_pretrained(MODEL_DIR)),
        scheduler=ContinuousScheduler(max_num_seqs=4),
        tokenizer=tok,
    )
    bridge = AsyncEngine(engine, tok)

    async def go():
        await bridge.start()
        params = SamplingParams(temperature=0, max_tokens=8)

        async def one(i):
            return [o async for o in bridge.generate(f"r{i}", f"Count to {i + 3}.", params)]

        results = await asyncio.gather(*(one(i) for i in range(4)))
        await bridge.stop()
        return results

    results = asyncio.run(go())
    assert all(r[-1].finished for r in results)
    assert engine.stats()["steps"] < 4 * 8  # they shared steps instead of taking turns
```

- Four requests of 8 tokens through the real model and bridge take fewer than 32 steps: they shared steps instead of taking turns.

**1. Run today's tests**

The real-model test takes about 20 seconds.

```bash
pytest tests/engine/test_stats.py -q
```

You should see:

```
3 passed
```

**2. Watch it live**

Start the server in one terminal; in another, run the curl while a benchmark is running (use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere).

Mac:

```bash
python -m folio.server --device mps --runner cached
curl -s localhost:8000/v1/engine/stats
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner cached
curl -s localhost:8000/v1/engine/stats
```

You should see:

```
{"running":4,"waiting":2,"finished":12,"steps":388,...}
```

**3. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W5D4.md`: what the stats showed while requests arrived and drained.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/engine/engine.py
  modified:   folio/server/app.py
  modified:   folio/server/bridge.py
  modified:   folio/server/fake_engine.py
Untracked files:
  notes/b/W5D4.md
  tests/engine/test_stats.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/engine/engine.py folio/server/app.py folio/server/bridge.py folio/server/fake_engine.py notes/b/W5D4.md tests/engine/test_stats.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): engine statistics, served at GET /v1/engine/stats"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w5d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): engine statistics, served at GET /v1/engine/stats (B-W5-D4)" --body "Adds LLMEngine.stats() (queues, step counts, last step size/time), GET /v1/engine/stats via the bridge (404 if unsupported), fake-engine stats, and a design note."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: In vLLM's V1 architecture, which process runs the scheduler?**

The engine core process; the API server process handles HTTP and forwards requests to it.

**Q: Why is 'steps < sum of token counts' evidence of continuous batching?**

Without batching, each token needs its own step, so steps would equal the total tokens. Fewer steps means several requests produced tokens in the same steps.

**Q: What breaks if the stats endpoint called scheduler.schedule() to 'peek' at the next batch?**

schedule() mutates state (admits requests, changes statuses) from the HTTP thread while the loop may be stepping: race conditions, double admissions, corrupted queues.

**Q: Stats show running 8, waiting 12, max_num_seqs 8. What's happening?**

The batch is full; 12 requests are queued for free slots. Their TTFT includes this queueing, so it grows until load drops or capacity rises (more slots, more memory, a faster runner).

**Q: [Interview] Describe the architecture of an LLM serving engine like vLLM.**

An API server handles HTTP/OpenAI requests, tokenization and streaming; it forwards requests to an engine core that runs a step loop: the scheduler picks which sequences run each iteration (continuous batching, KV-block allocation, preemption), the executor/workers run the model forward pass on GPUs, and outputs are detokenized and streamed back. Separating these lets the async front end stay responsive while the core keeps the GPU busy.

Needs: C-W3-D5 (real-model server), B-W4-D3 (timeline), C-W5-D3 (the --scheduler and --runner server flags)

Unblocks: C-W5-D2 (stats endpoint for wait_idle)

## B-W5-D5: End-to-end equality: batched results equal sequential results

Week 5, day 5 · Must · learn 10 min, build 40 min

**Today's goal:** Prove batch invariance end to end: every request gets the same greedy tokens whether it runs alone or in a full batch, with the tiny model and the real one.

### Before you start

- A's BatchedRunner (A-W5-D5) is merged: these tests use it.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w5d5-work
```

You should see:

```
Switched to a new branch 'b/w5d5-work'
```

### Step 1: Understand the idea (6 min)

**The test.** Run 8 greedy requests (different prompts and max_tokens) through the full stack twice:
- **sequential**: `--max-num-seqs 1` (one at a time);
- **batched**: `--max-num-seqs 8` with the continuous scheduler and the batched runner.

Collect each request's output tokens. They must be identical, request by request.

**Why it can fail without a bug: batch invariance.** Thinking Machines' post (today's reading) shows that LLM inference servers are often nondeterministic *because of batching*. The "original sin" is floating-point non-associativity: `(a + b) + c ≠ a + (b + c)` in the last bits. Kernels such as matrix multiplication, RMSNorm and attention may choose different reduction orders depending on the batch size. So the same request can get slightly different logits alone vs in a batch of 8, and when two top logits are nearly tied, a different token. The post calls the fix *batch-invariant kernels*: kernels whose reduction order doesn't depend on batch size.

**What that means for Folio's test:**
- On the tiny float32 model on CPU, Folio's reference kernels are effectively batch-invariant: require **exact** equality.
- On the real model, require exact equality in float32 on CPU; on GPU or in FP16, measure agreement instead: report per request the first divergence and the top-2 logit gap there (A-W4-D4's helper). Divergences only at tiny gaps are numerical ties; any divergence at a large gap is a bug.

**What a real bug looks like.** Divergence at the very first generated token, or at a large logit gap, or text that's clearly mixing two prompts. Those point to wrong positions, wrong cache slices or a mask leak, exactly what the conformance suite and A's isolation tests target.

**Make it a permanent guard.** The tiny-model version runs in CI; the real-model version is marked `model` and runs nightly. Every future change to scheduling, batching, paging or quantization must keep it green.

### Step 2: Read (13 min)

Read: [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) by Horace He and Thinking Machines Lab (article, checked 2026-11-29)

Sections "The original sin: floating-point non-associativity", "Why don't kernels always add numbers in the same order?" and "Batch invariance and 'determinism'".

Look for:

- The non-associativity example and why it matters for argmax.
- Why the commonly blamed 'concurrency + atomics' isn't the main cause in forward passes.
- Batch invariance: the server's batch size changes each request's numerics.

### Step 3: Test it (30 min)

**1. Create the folder**

End-to-end tests get their own folder.

```bash
mkdir -p tests/e2e
```

#### File 1 of 1 (new file): `tests/e2e/test_batched_equals_sequential.py`

The strongest check that batching is correct.

**1. Workload** (lines 1–20)

```python
"""Batch invariance: a request's tokens must not depend on what else shares its batch."""

import asyncio
from pathlib import Path

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import first_divergence
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner
from folio.server.bridge import AsyncEngine

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10], [11, 12, 13], [14, 15], [16], [17, 18, 19, 20]]
MAX_TOKENS = [5, 9, 3, 12, 7, 4, 10, 6]
```

- Eight prompts with different lengths and different `max_tokens`, so requests join and leave at different steps.

**2. Helpers** (lines 23–46)

```python
def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def run(model, max_num_seqs: int, prompts=PROMPTS, max_tokens=MAX_TOKENS) -> dict[str, list[int]]:
    engine = LLMEngine(
        BatchedRunner(model), scheduler=ContinuousScheduler(max_num_seqs=max_num_seqs)
    )
    for i, (prompt, m) in enumerate(zip(prompts, max_tokens, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    tokens = {f"r{i}": [] for i in range(len(prompts))}
    while engine.has_unfinished():
        for out in engine.step():
            tokens[out.request_id] += out.new_token_ids
    return tokens


def explain(sequential: dict, batched: dict) -> str:
    for rid in sequential:
        if sequential[rid] != batched[rid]:
            return f"{rid} differs at token {first_divergence(sequential[rid], batched[rid])}"
    return ""
```

- `run` serves the workload with the batched runner. `max_num_seqs=1` makes it sequential; `max_num_seqs=8` batches everyone.
- `explain` turns a failure into "r3 differs at token 4" using A's `first_divergence`.

**3. Tiny model** (lines 49–52)

```python
def test_tiny_batched_equals_sequential():
    model = tiny_model()
    sequential, batched = run(model, max_num_seqs=1), run(model, max_num_seqs=8)
    assert sequential == batched, explain(sequential, batched)
```

- Sequential and batched give identical tokens for all eight requests.

**4. Through the bridge** (lines 55–83)

```python
class IdTokenizer:
    """The bridge only needs encode(); prompts here are already token ids written as text."""

    def encode(self, text: str) -> list[int]:
        return [int(t) for t in text.split()]


def test_tiny_through_bridge():
    model = tiny_model()

    async def go() -> dict[str, list[int]]:
        engine = LLMEngine(BatchedRunner(model), scheduler=ContinuousScheduler(max_num_seqs=8))
        bridge = AsyncEngine(engine, IdTokenizer())
        await bridge.start()

        async def one(i: int) -> list[int]:
            prompt = " ".join(map(str, PROMPTS[i]))
            params = SamplingParams(temperature=0, max_tokens=MAX_TOKENS[i])
            return [
                t
                async for out in bridge.generate(f"r{i}", prompt, params)
                for t in out.new_token_ids
            ]

        results = await asyncio.gather(*(one(i) for i in range(len(PROMPTS))))
        await bridge.stop()
        return {f"r{i}": r for i, r in enumerate(results)}

    assert asyncio.run(go()) == run(model, max_num_seqs=1)
```

- Prompts are written as numbers in text, so the bridge's tokenizer just splits them. Eight concurrent `generate` calls give the same tokens as the sequential run.

**5. The real model** (lines 86–105)

```python
@pytest.mark.model
def test_real_batched_equals_sequential():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    def chat(question: str) -> list[int]:
        messages = [{"role": "user", "content": question}]
        return tok.encode(
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    questions = ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."]
    prompts = [chat(q) for q in questions]
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)  # float32 on the CPU
    sequential = run(model, 1, prompts, [32] * 3)
    batched = run(model, 3, prompts, [32] * 3)
    assert sequential == batched, explain(sequential, batched)
```

- Three chat prompts, 32 tokens each, through real Qwen in float32 on the CPU.
- Float32 matters: in float16, different batch shapes can round differently and flip a near-tie. That is a known effect in every serving system, not a bug.

**1. Run today's tests**

The real-model test takes about a minute.

```bash
pytest tests/e2e -q
```

You should see:

```
3 passed
```

### Step 4: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W5D5.md`: why the real-model test uses float32, and what you'd do if it failed in float16.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/b/W5D5.md
  tests/e2e/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/b/W5D5.md tests/e2e
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(e2e): batched results equal sequential results, tiny and real model"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w5d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(e2e): batched results equal sequential results, tiny and real model (B-W5-D5)" --body "Adds tests/e2e/test_batched_equals_sequential.py: batched == sequential for 8 requests (direct and through the bridge) and for real Qwen in float32."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: What is batch invariance?**

The property that a request's numerical results don't depend on what else (or how much) is in the batch. Kernels lacking it can change a request's logits with batch size.

**Q: Why is 'batched equals sequential' a stronger test than checking each request's output looks reasonable?**

It catches subtle cross-request bugs (wrong cache slice, mask leak, position mix-ups) that still produce fluent text. Any difference in tokens points directly to batching affecting results.

**Q: A divergence appears at the first generated token with a top-2 gap of 2.3. Tie or bug?**

A bug: a gap of 2.3 is enormous compared with floating-point noise, and the first token depends only on the prefill, so the prefill for that request is computing something different when batched.

**Q: Why can the tiny float32 test demand exact equality but a GPU FP16 run can't?**

On CPU in float32, Folio's reference ops use the same reduction order regardless of batch shape, so results match bit for bit. GPU FP16 kernels choose batch-dependent strategies and have far less precision, so near-ties can flip.

**Q: [Interview] Why might an LLM server give different outputs for the same greedy request at different times?**

Mostly batch-size-dependent numerics: floating-point addition isn't associative, and kernels (matmul, norms, attention) pick reduction strategies based on batch shape, so a request's logits depend on concurrent load. Near-tied argmaxes then flip. Fixes are batch-invariant kernels, or tests that compare with tolerances and distinguish ties (tiny logit gaps) from real bugs.

Needs: B-W5-D3 (conformance suite), A-W5-D5 (BatchedRunner (use A's branch until merged))

Unblocks: B-W5-D6 (Week 5 milestone)

## B-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5

Week 5, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart.

### Before you start

- Every PR from this week is approved, or nearly. Bring your notes for the teach-back.

**1. Get the latest code**

Moves you to `main` and downloads everything merged this week.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

### Step 1: Read (10 min)

Read: [git-bisect: use binary search to find the commit that introduced a bug](https://git-scm.com/docs/git-bisect) by Git documentation (docs, checked 2026-11-29)

Sections "DESCRIPTION" with "Basic bisect commands: start, bad, good", "Bisect reset" and "Bisect run".

Look for:

- How bisect halves the range of commits each step.
- `git bisect run <script>`: automating it with a test command.
- `git bisect reset` to return to where you started.

### Step 2: Merge the week and test it together (20 min)

**Week 5 milestone:** every scheduled sequence runs in one forward pass; batched output equals sequential output on the real model; the static vs continuous sweep and the progression chart are in `results/`.

**Batched runner sweep.** With everything merged, run the real comparison as a team:

```bash
python -m folio.server --device mps --runner batched --max-num-seqs 8
python -m folio.bench.sweep --tag batched --rates 0.5,1,2 --n 12
```

On an Apple laptop GPU this gave 40.0 output tokens/s at 2 req/s, against 32.4 for the cached runner, with p99 TTFT falling from 7.6 s to 4.5 s. Add `["batched", "results/sweep-batched/rate-2.json"]` to the progression chart's entries and rebuild the charts.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge B's conformance suite before A's BatchedRunner, and A's BatchedRunner before B's end-to-end test and C's smoke job.

```bash
gh pr merge <number> --squash --delete-branch
```

**3. Get the latest code**

Downloads `main` with everyone's merged work.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**4. Reinstall**

Picks up any new dependencies added this week.

```bash
uv pip install -e ".[dev]"
```

**5. Run every test**

All the fast tests, then the tests that load the real model weights. Everything must pass on `main` before the teach-back.

```bash
pytest -q
pytest -q -m model
```

You should see:

```
... passed
```

### Step 3: Teach-back call (20 min)

About 6 minutes each.

- **A:** draw a packed row with `cu_query_lens`, show the staircase mask, and explain why decode still loops per sequence until Week 6.
- **B:** the stall measurement, the policy comparison (and why prefill-first stayed), and the four conformance rules.
- **C:** BurstGPT scaling, the sweep and its stopping rules, the static vs continuous table and the two charts.

### Step 4: Review a teammate's work (10 min)

A reviews B's batch-invariance test, B reviews C's sweep, C reviews A's BatchedRunner.

### Step 5: Check yourself

**Q: Which four variants appear on the progression chart so far?**

naive (no cache), KV cache, static batching (batched runner), continuous batching (batched runner).

**Q: Why is git bisect especially useful in a three-track project?**

Many small PRs from three people land each week; when an integration test breaks, bisect finds the exact commit automatically (with `bisect run` and the failing test), without anyone needing to guess whose change caused it.

**Q: Which test would fail first if a change made BatchedRunner return tokens in the wrong order?**

The conformance suite (tokens per sequence) and the e2e batched == sequential test (outputs mixed between requests).

**Q: What does Week 6 add to the system, and which chart does it eventually change?**

Paged KV memory (A's tensor side, B's block allocator) and a reproducible benchmark protocol (C); it feeds the memory chart (paged vs contiguous) and the paged point on the progression chart in Week 7.

Needs: C-W5-D4 (progression chart), A-W5-D5 (BatchedRunner), B-W5-D5 (e2e equality)

Unblocks: B-W6-D1 (Week 6 starts from v0.5)
