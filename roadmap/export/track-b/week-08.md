# Track B, week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Days: B-W8-D1 Pluggable queue policies: FCFS and shortest-prompt-first with aging, B-W8-D2 SLO attainment, FCFS vs SJF, simulated on the real scheduler, B-W8-D3 Chunked prefill and prefix caching, designed, and the backlog, B-W8-D4 design.md: the queue-policy decision, and resume bullets, B-W8-D5 Track B's questions and answers, and a cross-teach, B-W8-D6 Final integration: v1.0

## B-W8-D1: Pluggable queue policies: FCFS and shortest-prompt-first with aging

Week 8, day 1 · Must · learn 25 min, build 34 min

**Today's goal:** Make the order in which waiting requests start a choice: FCFS (arrival order) or SJF (shortest prompt first, aged so long prompts can't starve).

### Before you start

- Week 7 is merged and tagged v0.7 (admission and preemption, B-W7-D2 and D3).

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
git switch -c b/w8d1-work
```

You should see:

```
Switched to a new branch 'b/w8d1-work'
```

### Step 1: Understand the idea (7 min)

**Who starts first?** When more requests are waiting than can start, the scheduler admits them in some order. So far that order was arrival: **FCFS** (first come, first served). Today it becomes a choice.

**FCFS's weakness: head-of-line blocking.** One 2,000-token prompt at the head of the queue makes every short request behind it wait for its prefill, the convoy effect in today's reading. The short requests' TTFT is ruined by someone else's prompt.

**SJF: shortest job first.** Run the shortest job first. The reading shows it minimizes average waiting when lengths are known. For an LLM request only the **prompt length** is known on arrival (the answer's length isn't), and the prompt is what the prefill costs. So Folio's SJF orders the waiting queue by prompt length: it optimizes time to first token.

**Starvation, and aging.** Pure SJF can make a long prompt wait forever if short ones keep arriving. Aging lowers a request's priority number the longer it waits:

```
priority = prompt_tokens − aging_tokens_per_s × seconds_waited       (lower runs first)
```

With aging 100, a 2,000-token prompt that has waited 19.5 s has priority 2,000 − 1,950 = 50: it ranks with a 50-token newcomer, and after that it wins.

**Preempted sequences always go first.** They already held a place and their blocks were taken (B-W7-D3); recomputing them sooner frees the queue sooner. The sort key is `(not preempted, priority)`, and Python's `sorted` is stable, so ties keep their queue order.

**Where it plugs in.** `ContinuousScheduler(queue_policy=...)` reorders `waiting` at the start of `schedule()`, then admission runs exactly as before: the head of the queue is admitted if its blocks fit, and nobody overtakes the head. The memory guarantees don't change; only who is at the head does.

**One clock.** Aging needs "now" on the same clock as each request's `arrival_time`. The engine already has a clock (B-W4-D5, injectable for tests), so it hands it to the scheduler. Tests use a fake clock and know exactly how long everyone waited.

**Server flags:** `--queue-policy fcfs|sjf` and `--aging 100`. FCFS stays the default.

### Step 2: Read (18 min)

Read: [Operating Systems: Three Easy Pieces, Chapter 7 "Scheduling: Introduction"](https://pages.cs.wisc.edu/~remzi/OSTEP/cpu-sched.pdf) by Remzi and Andrea Arpaci-Dusseau (article, checked 2026-11-29)

Sections 7.1 Workload Assumptions through 7.7 Round Robin, and 7.10 Summary.

Look for:

- Turnaround and response time.
- FIFO's convoy effect.
- SJF and STCF, and why they need job lengths.
- Round robin's trade-off.

### Step 3: Write the code (18 min)

#### File 1 of 6 (edit this file): `folio/engine/engine.py`

One clock for arrivals and aging.

**1. Sharing the clock** (lines 52–53)

```python
        if hasattr(self.scheduler, "clock"):  # one clock for arrivals and the queue policy
            self.scheduler.clock = clock
```

- Arrival times come from the engine's clock, so ages must too. Schedulers without a clock are left alone.

#### File 2 of 6 (edit this file): `folio/engine/factory.py`

The paged engine takes a policy.

**1. Import** (lines 8–8)

```python
from folio.engine.policy import FCFS, SJF
```

- For the type.

**2. Parameter** (lines 40–40)

```python
    queue_policy: FCFS | SJF | None = None,
```

- Passed to the scheduler.

**3. Scheduler** (lines 58–58)

```python
        max_num_seqs, max_num_batched_tokens, block_manager=block_manager, queue_policy=queue_policy
```

- The policy goes in.

#### File 3 of 6 (new file): `folio/engine/policy.py`

The two policies.

**1. The idea** (lines 1–23)

```python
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
```

- FCFS's weakness and SJF's fix, the aging formula, and the worked example.
- Why preempted sequences always go first.

**2. `FCFS`** (lines 26–30)

```python
class FCFS:
    name = "fcfs"

    def order(self, waiting: Iterable[Sequence], now: float) -> list[Sequence]:
        return list(waiting)  # the queue is already in arrival order
```

- The queue is already in arrival order: nothing to do.

**3. `SJF`** (lines 33–39)

```python
class SJF:
    name = "sjf"

    def __init__(self, aging_tokens_per_s: float = 100.0) -> None:
        if aging_tokens_per_s < 0:
            raise ValueError("aging_tokens_per_s must be >= 0 (0 means no aging)")
        self.aging_tokens_per_s = aging_tokens_per_s
```

- Aging of 0 means pure SJF; negative is refused.

**4. `priority`** (lines 41–42)

```python
    def priority(self, seq: Sequence, now: float) -> float:
        return seq.num_tokens - self.aging_tokens_per_s * (now - seq.arrival_time)
```

- Prompt tokens minus aging × seconds waited: lower runs first.

**5. `order`** (lines 44–49)

```python
    def order(self, waiting: Iterable[Sequence], now: float) -> list[Sequence]:
        # sorted() is stable: equal keys keep their queue order (preempted ones, ties)
        return sorted(
            waiting,
            key=lambda s: (s.status is not SequenceStatus.PREEMPTED, self.priority(s, now)),
        )
```

- The key `(not preempted, priority)`: `False` sorts before `True`, so preempted sequences come first.
- `sorted` is stable: ties keep their queue order.

**6. `make_policy`** (lines 52–57)

```python
def make_policy(name: str, aging_tokens_per_s: float = 100.0) -> FCFS | SJF:
    if name == "fcfs":
        return FCFS()
    if name == "sjf":
        return SJF(aging_tokens_per_s)
    raise ValueError(f"unknown queue policy {name!r}: use 'fcfs' or 'sjf'")
```

- From the server's flag to an object; an unknown name is a clear error.

#### File 4 of 6 (edit this file): `folio/engine/scheduler.py`

The scheduler reorders its queue before each step.

**1. Imports** (lines 6–12)

```python
import time
from collections import deque
from collections.abc import Callable
from typing import Protocol

from folio.engine.block_manager import BlockManager, OutOfBlocks
from folio.engine.policy import FCFS, SJF
```

- `time` and `Callable` for the clock; the policies.

**2. The docstring** (lines 135–136)

```python
    queue_policy decides who is first in the waiting queue: FCFS (arrival order, the default)
    or SJF (shortest prompt first, with aging). See folio/engine/policy.py.
```

- One sentence: who decides the order.

**3. Parameters** (lines 146–147)

```python
        queue_policy: FCFS | SJF | None = None,
        clock: Callable[[], float] = time.monotonic,
```

- `None` means FCFS. The clock defaults to `time.monotonic`.

**4. Stored** (lines 157–158)

```python
        self.queue_policy = queue_policy or FCFS()
        self.clock = clock  # the engine replaces it with its own, so ages match arrival times
```

- The engine replaces the clock with its own.

**5. Reordering** (lines 185–186)

```python
        if len(self.waiting) > 1 and not isinstance(self.queue_policy, FCFS):
            self.waiting = deque(self.queue_policy.order(self.waiting, self.clock()))
```

- Only when there's a choice to make and the policy isn't FCFS (whose order is the queue's).
- Everything after this line is unchanged: admission takes the head if its blocks fit.

**6. A comment made true** (lines 231–231)

```python
                    break  # nobody overtakes the head of the queue (whoever the policy put there)
```

- "First come" was no longer always right: the head is whoever the policy put there.

#### File 5 of 6 (edit this file): `folio/interfaces.py`

A comment brought up to date.

**1. SLO fields** (lines 93–93)

```python
    ttft_slo_s: float | None = None  # latency targets, for SLO attainment (C-W6-D5, B-W8-D2)
```

- They're used for SLO attainment (C-W6-D5, B-W8-D2), not by a policy.

#### File 6 of 6 (edit this file): `folio/server/__main__.py`

`--queue-policy` and `--aging`.

**1. Import** (lines 15–15)

```python
from folio.engine.policy import make_policy
```

- The factory function.

**2. `--queue-policy`** (lines 44–46)

```python
    ap.add_argument(
        "--queue-policy", default="fcfs", choices=["fcfs", "sjf"], help="who starts first"
    )
```

- FCFS by default.

**3. `--aging`** (lines 47–49)

```python
    ap.add_argument(
        "--aging", type=float, default=100.0, help="SJF aging, prompt tokens per second"
    )
```

- Prompt tokens per second; used only by SJF.

**4. Non-paged runners** (lines 74–78)

```python
    return ContinuousScheduler(
        args.max_num_seqs,
        args.max_num_batched_tokens,
        queue_policy=make_policy(args.queue_policy, args.aging),
    )
```

- The continuous scheduler gets the policy too.

**5. In the config** (lines 89–90)

```python
        "queue_policy": args.queue_policy,
        "aging": args.aging if args.queue_policy == "sjf" else None,
```

- Aging is recorded only when it matters.

**6. The paged engine** (lines 126–126)

```python
            queue_policy=make_policy(args.queue_policy, args.aging),
```

- The factory gets the policy.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/engine/test_policy.py`

The policies alone, then in the engine.

**1. Helpers** (lines 1–17)

```python
import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.policy import FCFS, SJF, make_policy
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams, Sequence, SequenceStatus


def seq(rid: str, prompt_len: int, arrival: float) -> Sequence:
    s = Sequence(rid, prompt_token_ids=[1] * prompt_len, sampling_params=SamplingParams())
    s.arrival_time = arrival
    return s


def ids(seqs) -> list[str]:
    return [s.request_id for s in seqs]
```

- A sequence with a chosen prompt length and arrival time.

**2. FCFS** (lines 20–22)

```python
def test_fcfs_keeps_arrival_order():
    queue = [seq("long", 300, 0.0), seq("short", 10, 1.0)]
    assert ids(FCFS().order(queue, now=2.0)) == ["long", "short"]
```

- The long prompt stays first.

**3. SJF** (lines 25–27)

```python
def test_sjf_shortest_first():
    queue = [seq("long", 300, 0.0), seq("short", 10, 0.0), seq("mid", 50, 0.0)]
    assert ids(SJF(aging_tokens_per_s=0).order(queue, now=0.0)) == ["short", "mid", "long"]
```

- Shortest first, without aging.

**4. The worked example** (lines 30–36)

```python
def test_sjf_aging_example():
    # 2,000 tokens after 19.5 s at 100 tokens/s ranks like a 50-token newcomer: 2000 - 1950 = 50
    old, new = seq("old", 2_000, 0.0), seq("new", 50, 19.5)
    sjf = SJF(aging_tokens_per_s=100)
    assert sjf.priority(old, now=19.5) == sjf.priority(new, now=19.5) == 50
    later = seq("later", 50, 20.0)  # half a second later, a 50-token newcomer comes second
    assert ids(sjf.order([later, old], now=20.0)) == ["old", "later"]
```

- 2,000 tokens after 19.5 s equals a 50-token newcomer: priority 50 each.
- Half a second later the old request wins against a new 50-token one.

**5. Preempted first** (lines 39–44)

```python
def test_preempted_go_first():
    victim = seq("victim", 500, 5.0)
    victim.set_status(SequenceStatus.RUNNING)
    victim.set_status(SequenceStatus.PREEMPTED)
    queue = [victim, seq("short", 5, 6.0)]
    assert ids(SJF().order(queue, now=6.0)) == ["victim", "short"]
```

- Even a 500-token preempted sequence beats a 5-token newcomer.

**6. Names** (lines 47–53)

```python
def test_make_policy():
    assert isinstance(make_policy("fcfs"), FCFS)
    assert make_policy("sjf", 7.0).aging_tokens_per_s == 7.0
    with pytest.raises(ValueError, match="queue policy"):
        make_policy("lifo")
    with pytest.raises(ValueError):
        SJF(aging_tokens_per_s=-1)
```

- Bad names and negative aging are refused.

**7. A fake clock** (lines 56–61)

```python
class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
```

- Tests decide exactly how much time passes.

**8. ** (lines 64–66)

```python
def engine_with(policy, clock: Clock) -> LLMEngine:
    scheduler = ContinuousScheduler(max_num_seqs=1, queue_policy=policy)
    return LLMEngine(FakeModelRunner(vocab_size=256), scheduler=scheduler, clock=clock)
```

- One slot, so admission order is easy to see.

**9. ** (lines 69–76)

```python
def admission_order(engine: LLMEngine, clock: Clock, max_steps: int = 1_000) -> list[str]:
    order: list[str] = []
    while engine.has_unfinished() and max_steps:
        engine.step()
        clock.t += 1.0
        max_steps -= 1
        order += [r for r in engine.timeline[-1].request_ids if r not in order]
    return order
```

- The order in which request ids first appear in the step timeline.

**10. Through the engine** (lines 79–88)

```python
@pytest.mark.parametrize(
    "policy, expected",
    [(FCFS(), ["long", "short", "mid"]), (SJF(0), ["short", "mid", "long"])],
)
def test_engine_admission_order(policy, expected):
    clock = Clock()
    engine = engine_with(policy, clock)
    for rid, n in [("long", 300), ("short", 10), ("mid", 50)]:  # all waiting before step 1
        engine.add_request(rid, [1] * n, SamplingParams(max_tokens=2))
    assert admission_order(engine, clock) == expected
```

- Three requests waiting at once: FCFS keeps arrival order, SJF goes short, mid, long.

**11. Starvation** (lines 91–103)

```python
def starts_within(aging: float, steps: int) -> bool:
    """A long prompt waits while a short request arrives every second: does it start?"""
    clock = Clock()
    engine = engine_with(SJF(aging), clock)
    engine.add_request("long", [1] * 300, SamplingParams(max_tokens=2))
    engine.add_request("s0", [1] * 10, SamplingParams(max_tokens=2))
    for i in range(1, steps):
        engine.add_request(f"s{i}", [1] * 10, SamplingParams(max_tokens=2))
        engine.step()
        clock.t += 1.0
        if engine.seqs["long"].status is not SequenceStatus.WAITING:
            return True
    return False
```

- A 300-token prompt waits while a 10-token request arrives every second.

**12. ** (lines 106–108)

```python
def test_aging_prevents_starvation():
    assert starts_within(aging=100, steps=30)
    assert not starts_within(aging=0, steps=30)  # pure SJF: the long prompt starves
```

- With aging it starts within 30 s; without, it never does.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/engine/test_policy.py -q -m 'not model'
```

You should see:

```
8 passed
```

**2. Run every check CI runs**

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

In `notes/b/W8D1.md`: the aging formula, and when a 3,000-token prompt ranks with a 100-token newcomer at aging 100.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/engine.py
  modified:   folio/engine/factory.py
  modified:   folio/engine/scheduler.py
  modified:   folio/interfaces.py
  modified:   folio/server/__main__.py
Untracked files:
  folio/engine/policy.py
  notes/b/W8D1.md
  tests/engine/test_policy.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/factory.py folio/engine/scheduler.py folio/interfaces.py folio/server/__main__.py folio/engine/policy.py notes/b/W8D1.md tests/engine/test_policy.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): pluggable queue policies: FCFS and shortest-prompt-first with aging"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w8d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): pluggable queue policies: FCFS and shortest-prompt-first with aging (B-W8-D1)" --body "Adds folio/engine/policy.py (FCFS, SJF with aging, preempted first), a queue_policy for ContinuousScheduler sharing the engine's clock, and --queue-policy/--aging on the server."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What is head-of-line blocking in an LLM server?**

A long prompt at the head of the queue delays every request behind it, because its prefill runs first: short requests get a bad TTFT because of someone else's prompt.

**Q: Why does Folio's SJF sort by prompt length and not total length?**

Only the prompt length is known on arrival; the answer's length isn't. The prompt sets the prefill cost, which is what TTFT waits for.

**Q: With aging 100, when does a 1,000-token prompt rank with a 100-token newcomer?**

After 9 s: 1,000 − 100 × 9 = 100.

**Q: Why do preempted sequences go first?**

They already held a place and lost their blocks to memory pressure; recomputing them sooner returns them to running and keeps their wait bounded.

**Q: Does SJF change the memory guarantees? Why not?**

No. It only reorders the waiting queue; admission still checks blocks for the head and nobody overtakes it.

**Q: [Interview] How would you add scheduling policies to a continuous-batching engine?**

Keep admission (memory checks, head-of-line rule) unchanged and make the queue order pluggable: a policy object that reorders waiting requests each step. FCFS is the identity; SJF sorts by prompt length with aging against starvation; preempted requests first. Share one clock between engine and policy so waits are consistent and testable.

Needs: B-W7-D3 (preemption)

Unblocks: B-W8-D2 (policies to compare)

## B-W8-D2: SLO attainment, FCFS vs SJF, simulated on the real scheduler

Week 8, day 2 · Must · learn 17 min, build 40 min

**Today's goal:** Find out where SJF helps and what it costs before an hour of T4 time: the real engine and scheduler in virtual time, a mixed workload, TTFT-SLO attainment and a chart.

### Before you start

- Queue policies are merged (B-W8-D1).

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
git switch -c b/w8d2-work
```

You should see:

```
Switched to a new branch 'b/w8d2-work'
```

### Step 1: Understand the idea (7 min)

**The metric: SLO attainment.** An SLO (service-level objective) is a promise like "first token within 1 second". **Attainment** is the share of requests that keep it. Today's reading (DistServe) uses it as the main metric because users notice the promise being broken, not the average. A policy is better if more requests meet the SLO at the same load.

**Why simulate first.** The real comparison runs on the T4 (notebook cell 11, an hour per policy). Before spending that hour, a simulation shows whether SJF helps at all, where, and what it costs, in under a second on a laptop.

**The real scheduler in virtual time.** Nothing about scheduling is faked:

- The real `LLMEngine`, `ContinuousScheduler` and queue policies run.
- `TimedRunner` is the fake runner plus a **cost model**: each step advances a virtual clock by what it would cost on the GPU: prefill 20 ms + 0.2 ms per prompt token, decode 30 ms.
- The engine and the policy read the same virtual clock, so ages and TTFTs are in virtual seconds.
- When nothing runs, the clock jumps to the next arrival.

Arrivals are seeded Poisson, so a run is exact and repeatable.

**The workload.** 80% short prompts (50–200 tokens), 20% long (1,000–3,000), outputs 20–200 tokens, 500 requests per rate. With these costs the server's capacity is about 4.8 requests per second.

**What it shows** (TTFT ≤ 1 s):

| Rate | FCFS | SJF + aging | Long prompts' TTFT p99 |
|---|---:|---:|---|
| 1 req/s | 1.00 | 1.00 | 1.0 s → 1.0 s |
| 2.5 req/s | 0.81 | 0.89 | 3.1 s → 9.2 s |
| 3 req/s | 0.27 | 0.71 | 9.3 s → 19.9 s |

With no queue there is nothing to reorder. Near capacity SJF keeps far more short requests within the SLO, and the long prompts pay: their p99 roughly doubles. That trade is the result, not just the attainment.

**Same format from the T4.** `--from-sweeps fcfs=... sjf=...` turns two real sweeps (run with `--ttft-slo`) into the same JSON, so the chart draws simulated or measured data alike and says which in its title.

### Step 2: Read (10 min)

Read: [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized LLM Serving (OSDI '24)](https://arxiv.org/abs/2401.09670) by Yinmin Zhong et al. (paper, checked 2026-11-29)

Section 6.1 "Experiments Setup" (the "Metrics" paragraph on SLO attainment and goodput) and the latency-requirement discussion in Section 2.3 "Problems and Opportunities".

Look for:

- SLO attainment as the main metric.
- Goodput under a 90% attainment goal.
- Why TTFT and TPOT SLOs differ by application.

### Step 3: Write the code (24 min)

#### File 1 of 5 (edit this file): `folio/bench/plots.py`

The policies chart.

**1. Colours** (lines 123–123)

```python
POLICY_STYLE = {"fcfs": ("#6b6b6b", "FCFS (arrival order)"), "sjf": ("#3152cc", "SJF + aging")}
```

- One colour and label per policy, used by every policies chart.

**2. `policies_chart`** (lines 126–141)

```python
def policies_chart(source: str | Path, out: str | Path, goal: float = 0.9) -> Path:
    """TTFT-SLO attainment against request rate, one line per queue policy."""
    doc = json.loads(Path(source).read_text())
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, (color, label) in POLICY_STYLE.items():
        rows = sorted((r for r in doc["rows"] if r["policy"] == name), key=lambda r: r["rate"])
        if rows:
            rates = [r["rate"] for r in rows]
            ax.plot(rates, [r["attainment"] for r in rows], marker="o", color=color, label=label)
    ax.axhline(goal, color="black", linestyle="--", linewidth=1)  # the share that must pass
    ax.set_ylim(0, 1.02)  # attainment is a share: always show the whole range
    where = "simulated" if doc.get("source") == "simulation" else "measured"
    ax.set(xlabel="request rate (req/s)", ylabel=f"share with TTFT ≤ {doc['ttft_slo_s']:g} s")
    ax.set_title(f"TTFT-SLO attainment by queue policy ({where})")
    ax.legend()
    return save(fig, out)
```

- One line per policy: attainment against rate.
- A dashed line at the goal (90% of requests must pass).
- The y axis always runs 0–1: attainment is a share.
- The title says "simulated" or "measured", from the file.

**3. In the spec** (lines 154–155)

```python
        elif chart["kind"] == "policies":
            made.append(policies_chart(chart["source"], chart["out"]))
```

- A new chart kind.

#### File 2 of 5 (new file): `folio/bench/policy_sim.py`

The simulation, and the same format from real sweeps.

**1. The idea and the imports** (lines 1–27)

```python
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
```

- What's real (engine, scheduler, policies) and what's modelled (step time).

**2. `CostModel`** (lines 30–41)

```python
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
```

- Seconds per step: prefill 20 ms + 0.2 ms per prompt token, decode 30 ms. Rough T4 numbers; only their ratios matter for comparing policies.
- `frozen=True`: a cost model can't be changed by accident halfway through a run.

**3. `SimRequest`** (lines 44–48)

```python
@dataclass(frozen=True)
class SimRequest:
    arrival_s: float
    prompt_tokens: int
    output_tokens: int
```

- When it arrives, and how long its prompt and answer are.

**4. `VirtualClock`** (lines 51–56)

```python
class VirtualClock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t
```

- A number that only moves when told: the engine and the policy both read it.

**5. `TimedRunner`** (lines 59–68)

```python
class TimedRunner(FakeModelRunner):
    """The fake runner, plus the cost of each step charged to the virtual clock."""

    def __init__(self, clock: VirtualClock, cost: CostModel) -> None:
        super().__init__(vocab_size=256)
        self.clock, self.cost = clock, cost

    def execute(self, sched: SchedulerOutput) -> list[int]:
        self.clock.t += self.cost.step_s(sched)
        return super().execute(sched)
```

- The fake runner, plus the step's cost added to the clock before it runs.

**6. `mixed_workload`** (lines 71–80)

```python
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
```

- Poisson arrivals: the gap to the next request is `expovariate(rate)`.
- One in five prompts is long (1,000–3,000 tokens). Seeded: the same workload for both policies.

**7. `simulate`** (lines 83–103)

```python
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
```

- The real scheduler and engine, sharing the virtual clock.
- If nothing runs, the clock jumps to the next arrival; every request that has arrived is added; then one engine step.
- `ignore_eos=True`: each request produces exactly its output length.
- TTFT = first token time − arrival, in virtual seconds.

**8. Attainment and percentiles** (lines 106–112)

```python
def attainment(ttfts: list[float], slo_s: float) -> float:
    return sum(t <= slo_s for t in ttfts) / len(ttfts)


def percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]
```

- The share within the SLO; a simple nearest-rank percentile.

**9. `compare`** (lines 115–139)

```python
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
```

- The same workload for every policy at each rate.
- The long prompts' p99 TTFT is recorded too: that's what SJF costs.
- The cost model and seed go in the file, so the numbers can be reproduced.

**10. `from_sweeps`** (lines 142–151)

```python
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
```

- Real T4 sweeps in the same format. A sweep run without SLOs is refused by name.

**11. Command line** (lines 154–176)

```python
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
```

- Simulate by default, or convert sweeps; print one line per row.

#### File 3 of 5 (edit this file): `notebooks/colab_benchmark.py`

The real comparison, as a notebook cell.

**1. Parameter** (lines 16–16)

```python
POLICIES = False  # True: FCFS vs SJF sweeps (cell 11), about 1 hour on a T4
```

- Off by default: about an hour.

**2. Two servers, two sweeps** (lines 165–184)

```python
# %% 11. Queue policies: the same sweep with FCFS and with SJF, judged against a TTFT SLO
if POLICIES:
    for policy in ("fcfs", "sjf"):
        flags = f"--device cuda --runner paged --memory 2GiB --queue-policy {policy}"
        with open(f"results/server-{policy}.log", "w") as qlog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", *flags.split()], stdout=qlog, stderr=qlog
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            print(sh(
                f"{sys.executable} -m folio.bench.sweep --tag {policy}-t4 --rates {RATES} --n {N}"
                " --ttft-slo 1.0 --tpot-slo 0.1"
            ))  # fmt: skip
            srv.terminate()
            srv.wait()
```

- A fresh paged server per policy, the same sweep, with a 1 s TTFT and 100 ms TPOT SLO.

**3. The same format** (lines 185–188)

```python
    print(sh(
        f"{sys.executable} -m folio.bench.policy_sim --from-sweeps fcfs=results/sweep-fcfs-t4"
        " sjf=results/sweep-sjf-t4 --out results/policies-t4.json"
    ))  # fmt: skip
```

- `--from-sweeps` turns both sweeps into `results/policies-t4.json`.

**4. ** (lines 190–190)

```python
# %% 12. Copy everything one last time
```

- The final copy is now cell 12.

#### File 4 of 5 (edit this file): `results/charts/spec.json`

The chart in the spec.

**1. The policies chart** (lines 79–83)

```json
    },
    {
      "kind": "policies",
      "out": "results/charts/policies",
      "source": "results/policies-sim.json"
```

- From the simulation for now; the T4 file has the same format.

#### File 5 of 5 (generated): `results/policies-sim.json`

The simulation's results.

```bash
python -m folio.bench.policy_sim
```

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/bench/test_policy_sim.py`

The model, the workload and the result.

**1. Imports** (lines 1–16)

```python
import json

import pytest

from folio.bench.plots import policies_chart
from folio.bench.policy_sim import (
    CostModel,
    SimRequest,
    compare,
    from_sweeps,
    main,
    mixed_workload,
    simulate,
)
from folio.engine.policy import FCFS, SJF
from folio.interfaces import SchedulerOutput
```

- The simulation, the chart and the policies.

**2. The cost model** (lines 19–24)

```python
def test_cost_model():
    cost = CostModel()
    assert cost.step_s(
        SchedulerOutput([], is_prefill=True, num_batched_tokens=500)
    ) == pytest.approx(0.12)
    assert cost.step_s(SchedulerOutput([], is_prefill=False, num_batched_tokens=4)) == 0.03
```

- 500 prompt tokens: 0.02 + 0.1 = 0.12 s (`approx`: floating point).

**3. The workload** (lines 27–32)

```python
def test_workload_is_seeded():
    a, b = mixed_workload(200, 2.0, seed=1), mixed_workload(200, 2.0, seed=1)
    assert a == b
    assert all(x.arrival_s < y.arrival_s for x, y in zip(a, a[1:], strict=False))
    long = sum(r.prompt_tokens >= 1_000 for r in a) / len(a)
    assert 0.1 < long < 0.3  # about 20%
```

- Same seed, same requests; arrivals increase; about 20% long.

**4. One request alone** (lines 35–37)

```python
def test_alone_ttft_is_one_prefill():
    ttfts = simulate(FCFS(), [SimRequest(5.0, 100, 10)])
    assert ttfts == [pytest.approx(0.02 + 0.0002 * 100)]
```

- Its TTFT is exactly one prefill: 0.02 + 0.0002 × 100.

**5. The finding** (lines 40–46)

```python
def test_sjf_helps_under_load():
    rows = compare([0.5, 3.0], ["fcfs", "sjf"], n=300, ttft_slo_s=1.0)["rows"]
    got = {(r["policy"], r["rate"]): r for r in rows}
    assert got["fcfs", 0.5]["attainment"] == got["sjf", 0.5]["attainment"]  # no queue, no effect
    assert got["sjf", 3.0]["attainment"] > got["fcfs", 3.0]["attainment"] + 0.2
    # the price: long prompts wait longer under SJF
    assert got["sjf", 3.0]["long_ttft_p99_s"] > got["fcfs", 3.0]["long_ttft_p99_s"]
```

- No queue at 0.5 requests/s: the same attainment.
- At 3: SJF better by more than 0.2, and the long prompts' p99 worse.

**6. Determinism** (lines 49–51)

```python
def test_same_workload_same_answer():
    w = mixed_workload(100, 2.5, seed=3)
    assert simulate(SJF(), w) == simulate(SJF(), w)
```

- Two runs, identical TTFTs.

**7. ** (lines 54–57)

```python
def fake_sweep(folder, attainment):
    folder.mkdir()
    (folder / "index.json").write_text(json.dumps({"rates": [1, 2], "attainment": attainment}))
    return str(folder)
```

- A sweep folder with only what `from_sweeps` reads.

**8. From sweeps** (lines 60–69)

```python
def test_from_sweeps(tmp_path):
    doc = from_sweeps(
        [("fcfs", fake_sweep(tmp_path / "f", [0.9, 0.5])),
         ("sjf", fake_sweep(tmp_path / "s", [0.95, 0.8]))], 1.0
    )  # fmt: skip
    assert [r["attainment"] for r in doc["rows"]] == [0.9, 0.5, 0.95, 0.8]
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "index.json").write_text(json.dumps({"rates": [1], "files": []}))
    with pytest.raises(ValueError, match="ttft-slo"):
        from_sweeps([("fcfs", str(tmp_path / "x"))], 1.0)
```

- Rows in order; a sweep without attainment is refused.

**9. End to end** (lines 72–76)

```python
def test_cli_and_chart(tmp_path):
    out = tmp_path / "p.json"
    main(["--rates", "1", "3", "--n", "100", "--out", str(out)])
    chart = policies_chart(out, tmp_path / "policies")
    assert chart.with_suffix(".png").stat().st_size > 1000
```

- The command writes the file and the chart draws it.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/bench/test_policy_sim.py -q -m 'not model'
```

You should see:

```
7 passed
```

**2. Run the simulation**

Five rates, both policies, 500 requests each: a second or two. Writes `results/policies-sim.json`.

```bash
python -m folio.bench.policy_sim
```

You should see:

```
fcfs  rate  1.0  attainment 1.00
 sjf  rate  1.0  attainment 1.00
...
fcfs  rate  3.0  attainment 0.27
 sjf  rate  3.0  attainment 0.71
...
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

In `notes/b/W8D2.md`: the attainment table, and what SJF costs the long prompts at 3 requests/s.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/plots.py
  modified:   notebooks/colab_benchmark.py
  modified:   results/charts/spec.json
Untracked files:
  folio/bench/policy_sim.py
  notes/b/W8D2.md
  results/policies-sim.json
  tests/bench/test_policy_sim.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/plots.py notebooks/colab_benchmark.py results/charts/spec.json folio/bench/policy_sim.py notes/b/W8D2.md results/policies-sim.json tests/bench/test_policy_sim.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): SLO attainment under FCFS and SJF, simulated in virtual time on the real scheduler, plus a chart"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w8d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): SLO attainment under FCFS and SJF, simulated in virtual time on the real scheduler, plus a chart (B-W8-D2)" --body "Adds folio/bench/policy_sim.py (FCFS vs SJF on the real engine in virtual time, SLO attainment, and the same format from T4 sweeps), the policies chart, results/policies-sim.json, and notebook cell 11."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Define SLO attainment.**

The share of requests that meet the latency target, e.g. TTFT ≤ 1 s.

**Q: What in the simulation is real and what is modelled?**

The engine, scheduler and policies are the production code. Only step timing is modelled: a cost model advances a virtual clock per prefill and decode step.

**Q: Why do FCFS and SJF score the same at 1 request/s?**

There's almost never more than one request waiting, so there is nothing to reorder.

**Q: What does SJF cost at 3 requests/s?**

The long prompts' TTFT p99 roughly doubles (9.3 s → 19.9 s): short requests overtake them.

**Q: Why does the clock jump when nothing runs?**

With no work the virtual clock would never advance; jumping to the next arrival keeps the simulation exact and fast.

**Q: [Interview] How would you evaluate a new scheduling policy cheaply before a GPU run?**

Run the real scheduler with a fake model runner that charges a measured cost model to a virtual clock, on a seeded mixed workload. Report SLO attainment across load and the cost to the disadvantaged class (e.g. long prompts' p99), then confirm the interesting rates on the GPU.

Needs: B-W8-D1 (queue policies)

Unblocks: C-W8-D3 (the scheduling results)

## B-W8-D3: Chunked prefill and prefix caching, designed, and the backlog

Week 8, day 3 · Must · learn 18 min, build 36 min

**Today's goal:** Write the designs for chunked prefill and prefix caching precisely enough to build from, with first tests and a measurement plan, and order the work after v1.0.

### Before you start

- The policy simulation is merged (B-W8-D2).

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
git switch -c b/w8d3-work
```

You should see:

```
Switched to a new branch 'b/w8d3-work'
```

### Step 1: Understand the idea (8 min)

**Two features, designed instead of built.** Chunked prefill and prefix caching are in every serious engine. Folio v1.0 doesn't build them, but the design is written so that someone could, and so the team can explain them in an interview.

**Why not build them now.** Both need **a prefill that starts in the middle of a sequence**: positions from *k*, attention over blocks already filled, slots from *k* on. Folio's prefill always starts at position 0. That groundwork touches the runner, the scheduler and the block manager at once, in the last week, with no time left to measure it. Measuring what we built won.

**Chunked prefill** (Sarathi-Serve). The problem is measured (B-W5-D1): a 1,000-token prompt is a 2-second step, and every running reply freezes for it. The design:

- `num_computed_tokens` per sequence; a request keeps prefilling while it's below the prompt length.
- **Mixed steps:** one decode token for every running request, and the leftover token budget for the next chunk of a prompt (256 tokens, say).
- Blocks allocated chunk by chunk; the first token sampled after the last chunk.
- Predicted: the longest gap drops from about 2,025 ms to about 540 ms (256 × 2 ms + one decode step), for a later first token on the long prompt.

**Prefix caching** (today's reading). Many requests share a system prompt. The design:

- A full block's identity is `hash(parent block's hash, its 16 token ids)`. Chaining in the parent means equal hashes imply equal everything-before, so equal K/V.
- Reference counts per block; a block at count 0 stays cached until it's reused, least recently used first.
- Admission reuses cached full blocks and prefills only the rest, from position *k*: the same groundwork. The last token is always recomputed (its logits are needed).
- A 300-token system prompt fills 18 full blocks: each request that reuses them skips 288 tokens of prefill and saves about 3.5 MB of FP16 KV.

**A design isn't finished without tests and a measurement plan.** Each feature lists the test that comes first (40 + 60 tokens prefilled in two steps = 100 in one) and how to measure it. The backlog orders the work after v1.0, each item with its first test.

### Step 2: Read (10 min)

Read: [Automatic Prefix Caching (design)](https://docs.vllm.ai/en/latest/design/prefix_caching.html) by vLLM documentation (docs, checked 2026-11-29)

Sections "Data Structure", "Operations" (Block Allocation, Free, Eviction (LRU)) and "Example".

Look for:

- What goes into a block's hash.
- How allocation reuses cached blocks.
- Reference counts and LRU eviction of free cached blocks.

### Step 3: Write the design (28 min)

#### File 1 of 2 (edit this file): `docs/design.md`

A pointer from the stalls section.

**1. The link** (lines 116–117)

```markdown
stalls themselves needs chunked prefill: splitting a long prompt across several steps. It is
designed, not built: see [future-work.md](future-work.md).
```

- The decode-first section now says where chunked prefill is designed.

#### File 2 of 2 (new file): `docs/future-work.md`

The two designs and the backlog.

**1. What this page is** (lines 1–7)

```markdown
# Designed, not built: chunked prefill and prefix caching

Folio v1.0 ships the paged engine, INT8 and INT4 KV caches, and two queue policies. Two
well-known engine features are designed here but **not implemented**: chunked prefill and
prefix caching. This page explains what each one would change in Folio's code, how it would
be tested and measured, and why it was left out of v1.0. The backlog at the end lists the rest
of the work after v1.0.
```

- What v1.0 ships, and what this page does: designs, tests, measurements, and why they were left out.

**2. Why not now** (lines 9–16)

```markdown
## Why both were left out

Both features change the hardest code in the engine: the scheduler and the block manager. Each
one needs **a prefill that starts in the middle of a sequence** (positions from *k*, attention
over blocks that are already filled), and Folio's prefill always starts at position 0. Within
eight weeks we chose to measure what we built (the quality table, SLO attainment and energy)
over adding two features we could not measure properly. Prefill stalls are real and measured
(`docs/design.md`, "Prefill stalls running requests"), so chunked prefill is first in the backlog.
```

- Both need prefill from the middle of a sequence; measuring what we built won.

**3. The groundwork** (lines 18–32)

```markdown
## Shared groundwork: prefill from position *k*

Today `PagedRunner._prepare` builds positions `0 .. n-1` for a prefill and the attention
kernel sees only the new tokens. A prefill from position *k* needs:

1. **Positions** `k .. k+c-1` for the *c* new tokens, so RoPE rotates them correctly.
2. **Attention over the past.** The new tokens attend to the *k* tokens already in the
   sequence's blocks plus themselves (causal). The decode path already reads earlier blocks
   (`gather_batch`), so this is a prefill version of that gather, with a causal mask that is
   offset by *k*.
3. **A slot mapping** that writes the *c* new tokens into slots `k .. k+c-1` of the block table.

**Test first:** prefill a 100-token prompt in one step, and again as 40 + 60 tokens (the
second step starting at position 40). Logits for the last token must match (atol 1e-4), as the
existing paged-vs-contiguous tests do.
```

- Positions from k (for RoPE), attention over the past plus the new tokens with an offset causal mask, and slots from k.
- The first test: 40 + 60 tokens prefilled in two steps must equal 100 in one.

**4. Chunked prefill** (lines 34–65)

```markdown
## Chunked prefill

**Problem.** A 1,000-token prompt is one 2-second step (fake timings: 2 ms per prompt token).
Every running request waits for it, so a reply freezes for 2 s mid-stream.

**Design.**

- `Sequence` gets `num_computed_tokens`: how much of the prompt is already in the cache. A
  request is still prefilling while `num_computed_tokens < prompt length`.
- `ContinuousScheduler.schedule()` builds **mixed steps**: one decode token for every running
  request, then the leftover budget (`max_num_batched_tokens - len(running)`) goes to the next
  chunk of the prefilling request. With a `chunk_tokens` limit of 256, the 1,000-token prompt
  takes four steps.
- `SchedulerOutput.is_prefill` stops being one flag for the whole step: each sequence carries
  its own `(start, num_new_tokens)`. The runner packs decode tokens and the prompt chunk into
  one forward pass, using the groundwork above.
- Blocks: the block manager allocates blocks chunk by chunk (`ensure_capacity(start + c)`),
  so a long prompt no longer needs all its blocks at admission. Preemption is unchanged: a
  preempted request recomputes from position 0.
- A request samples its first token only after its last chunk; TTFT is measured from there.

**What it should buy (prediction, fake timings).** With 256-token chunks the longest gap for
a running request drops from about 2,025 ms to about 540 ms (256 × 2 ms + one 25 ms decode).
The cost is a later first token for the long prompt (four steps instead of one).

**How to measure.** `scripts/measure_stalls.py` with a new `--chunk-tokens` option (0, 128, 256, 512):
longest gap and the long prompt's TTFT. Then the real engine on a T4: TPOT p99 of short
requests while long prompts arrive (the mixed workload in `folio/bench/policy_sim.py`).

**Tests.** Chunked and unchunked prefill give the same tokens (greedy); every step stays
within `max_num_batched_tokens`; a prefilling request is never also decoded in the same step;
the memory-cap invariant still holds under the randomized block-manager tests.
```

- The measured problem, then `num_computed_tokens`, mixed steps, per-sequence `(start, num_new_tokens)`, chunk-by-chunk blocks.
- The prediction (about 540 ms instead of 2,025), how to measure it, and the tests.

**5. Prefix caching** (lines 67–102)

```markdown
## Prefix caching

**Problem.** Chat requests often start with the same system prompt. Every request prefills it
again and stores its own copy of the same keys and values.

**Design.**

- **Block hashes.** A *full* block of 16 tokens is identified by
  `hash(parent_block_hash, the 16 token ids)`. Chaining in the parent means two blocks match
  only if everything before them matches too, which is what makes their K/V identical.
- **Reference counts.** `BlockAllocator` counts how many sequences use each block. `free()`
  lowers the count; a block whose count reaches 0 stays cached (its hash still points to it)
  until it is reused for something else, least recently used first.
- **Admission.** `BlockManager.allocate` walks the prompt's full blocks, reuses every block
  whose hash is cached, and sets `num_computed_tokens` to the tokens it covers. Only the rest
  of the prompt is prefilled, from that position: the same groundwork as chunked prefill. The
  last token is always recomputed, because its logits are needed to sample.
- **Writes.** A shared block is never written again: tokens after the cached prefix go into
  the sequence's own new blocks. The partly filled last block is never shared.
- **Memory accounting.** `can_allocate` counts only the blocks that are not already cached.
  Blocks with count 0 count as free, so a full cache still admits new requests.
- **Quantized caches.** INT8 and INT4 blocks can be shared the same way: the codes and scales
  live in the same block slots. Calibrated key scales are per layer and channel, not per
  sequence, so they do not stop sharing.

**What it should buy (arithmetic).** A 300-token system prompt fills 18 full blocks. Each
request that reuses them skips 288 prompt tokens of prefill and saves
18 × 16 × 12,288 B ≈ 3.5 MB of FP16 KV.

**How to measure.** A workload where 80% of requests share a 300-token system prompt: TTFT
p50, the cache hit rate (new `engine.stats()` fields) and users under the 2 GiB cap, with and
without prefix caching.

**Tests.** A cached request gives the same tokens as an uncached one (greedy); a block is
never freed while its count is above 0; a hash collision test (same tokens, different parent)
does not share; the randomized memory-cap test with shared prefixes never goes over the cap.
```

- Chained block hashes, reference counts, LRU reuse of free cached blocks, admission from position k, shared blocks never written.
- Memory accounting, quantized caches, the 3.5 MB arithmetic, the measurement and the tests.

**6. The backlog** (lines 104–120)

```markdown
## Backlog after v1.0

In order. Each item names its first test.

| # | Item | Why | First test |
|---|---|---|---|
| 1 | Prefill from position *k* | Both features below need it | 40 + 60 split matches one 100-token prefill |
| 2 | Chunked prefill | Removes the measured 2 s stalls | Longest gap ≤ chunk cost + one decode step |
| 3 | Prefix caching | Shared system prompts: faster TTFT, less memory | Cached and uncached outputs match |
| 4 | Dequantize inside attention | INT4/INT8 save memory but not time today: `gather` expands to float first | Fused path matches `gather` + attention |
| 5 | Adaptive precision | Old tokens in INT4, recent ones in INT8 | Perplexity between the two pure caches |
| 6 | SJF on predicted output length | Prompt length is only half of a request's cost | Simulation: attainment ≥ prompt-length SJF |
| 7 | Measured quality on a T4 | The quality table is a laptop run in float32 | Same table, FP16 weights, all windows |
| 8 | CUDA graphs for decode | Launch overhead dominates small decode batches | Same tokens with and without graphs |

Speculative decoding and tensor parallelism are out of scope: Folio serves one small model on
one GPU.
```

- Eight items in order, each with why and its first test; what's out of scope.

### Step 4: Test it (2 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W8D3.md`: explain the shared groundwork to yourself in three sentences, as if to Track A.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
Untracked files:
  docs/future-work.md
  notes/b/W8D3.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md docs/future-work.md notes/b/W8D3.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: chunked prefill and prefix caching, designed not built, and the backlog after v1.0"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w8d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: chunked prefill and prefix caching, designed not built, and the backlog after v1.0 (B-W8-D3)" --body "Adds docs/future-work.md: chunked prefill and prefix caching designed (groundwork, tests, measurement plans) but not built, and the ordered backlog after v1.0."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What groundwork do chunked prefill and prefix caching share?**

A prefill that starts at position k: positions from k, attention over the k tokens already in the blocks plus the new ones (causal), and slots from k.

**Q: What does chunked prefill change in a step?**

Steps become mixed: a decode token for every running request plus a chunk of a prompt in the leftover budget, so a long prompt no longer freezes running replies.

**Q: Why does a block's hash include its parent's hash?**

K/V depend on every earlier token. Chaining makes equal hashes mean an equal whole prefix, so the blocks really are interchangeable.

**Q: Why is the prompt's last token always recomputed with prefix caching?**

Its logits are needed to sample the first output token, and cached blocks store K/V, not logits.

**Q: What's the first test for the shared groundwork?**

Prefill a 100-token prompt in one step, and as 40 + 60 (the second step starting at position 40): the last token's logits must match.

**Q: [Interview] Explain prefix caching in a paged KV cache.**

Identify each full block by a hash of its tokens chained with its parent's hash; keep a hash → block map with reference counts. On admission, reuse every cached full block of the prompt and prefill only the remainder from that position; free blocks at count 0 stay cached until LRU eviction. Shared system prompts then skip their prefill and share memory.

Needs: B-W8-D2 (the engine as built)

Unblocks: C-W8-D3 (status links to the design)

## B-W8-D4: design.md: the queue-policy decision, and resume bullets

Week 8, day 4 · Must · learn 15 min, build 30 min

**Today's goal:** Record the queue-policy decision with its context, evidence, consequences and rejected alternatives, keep older sections true, and write Track B's resume bullets.

### Before you start

- Track A's design section and resume file are merged (A-W8-D4).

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
git switch -c b/w8d4-work
```

You should see:

```
Switched to a new branch 'b/w8d4-work'
```

### Step 1: Understand the idea (7 min)

**A decision record, not a diary.** Today's reading (Nygard's ADRs) says a decision is worth recording with its **context**, the **decision**, its **status** and its **consequences**, so that a newcomer understands why the code is the way it is and doesn't undo it by accident. Track B's section follows that shape:

- **Context:** who goes first when not everyone can run; FCFS's head-of-line blocking.
- **How it was measured:** the real scheduler in virtual time, the cost model, the workload, and the numbers (and that the T4 measures the same thing).
- **Decision:** FCFS stays the default; SJF is a flag.
- **Consequences:** SJF helps only near capacity and makes long prompts wait about twice as long, so it suits chat-like loads and hurts document-like ones.
- **Alternatives rejected:** SJF on predicted output length, strict priority classes, SJF without aging, each with its reason.

**Keep old sections true.** Adding queue policies makes an older line wrong: "waits in FIFO order". It now says "queue order (arrival order by default)". Updating it is part of today's change, not a separate cleanup.

**Every claim needs its evidence.** The draft of this section said that without aging "long prompts would wait without bound in the simulation". The simulation never ran without aging; the *test* (`test_aging_prevents_starvation`) does. The section cites the test.

**Resume bullets, Track B.** The continuous-batching scheduler and its equivalence test, paged memory management (4,531 blocks, 100 random workloads), admission and preemption with its measured cost, and the queue policies with the simulated attainment, labelled simulated.

### Step 2: Read (8 min)

Read: [Documenting Architecture Decisions](https://www.cognitect.com/blog/2011/11/15/documenting-architecture-decisions) by Michael Nygard (Cognitect blog, 2011) (article, checked 2026-11-29)

The whole post: the motivation, the ADR template (Context, Decision, Status, Consequences) and the Experience Report.

Look for:

- Why decisions get lost without records.
- The four sections and what belongs in each.
- Superseding instead of editing.

### Step 3: Write the documents (22 min)

#### File 1 of 2 (edit this file): `docs/design.md`

Track B's decision record.

**1. An old line made true** (lines 161–162)

```markdown
- **Fits, but not now:** waits in queue order (arrival order by default; see "Queue policies").
  Nobody overtakes the head of the queue.
```

- Waiting is in queue order now, arrival order by default.

**2. Context** (lines 286–299)

```markdown
## Queue policies (Track B)

### Who goes first when not everyone can run

`ContinuousScheduler` takes a `queue_policy` (`folio/engine/policy.py`, `--queue-policy`).
Before each step it reorders the waiting queue; admission is unchanged, so the memory
guarantees above still hold.

- **FCFS:** arrival order. Fair, but one long prompt at the head delays every short request
  behind it (head-of-line blocking).
- **SJF + aging:** shortest prompt first, `priority = prompt_tokens - aging × seconds_waited`.
  The prompt is the only length known on arrival, and it sets the prefill's cost. Aging (100
  tokens per second by default) guarantees a long prompt eventually starts: a 2,000-token prompt
  that has waited 19.5 s ranks with a 50-token newcomer. Preempted sequences always go first.
```

- Where the policy plugs in, and what FCFS and SJF + aging do.

**3. Evidence** (lines 301–314)

```markdown
### How it was measured: the real scheduler in virtual time

`folio/bench/policy_sim.py` runs the real `ContinuousScheduler` and `BlockManager` with a fake
runner that advances a virtual clock by a cost model (prefill 20 ms + 0.2 ms per prompt token,
decode 30 ms per step). 500 requests, 80% short prompts (50–200 tokens) and 20% long
(1,000–3,000), Poisson arrivals; the scheduler, engine and clock are the production code.
Capacity is about 4.8 requests per second with this mix. The T4 measures the same comparison
with real timings (notebook cell 11, `--from-sweeps`).

| Rate | TTFT ≤ 1 s, FCFS | TTFT ≤ 1 s, SJF | Long prompts' TTFT p99, FCFS → SJF |
|---|---:|---:|---|
| 1 req/s | 1.00 | 1.00 | 1.0 s → 1.0 s |
| 2.5 req/s | 0.81 | 0.89 | 3.1 s → 9.2 s |
| 3 req/s | 0.27 | 0.71 | 9.3 s → 19.9 s |
```

- What's real and what's modelled, the workload, capacity, and the table.

**4. Decision** (lines 316–321)

```markdown
### Decision

**FCFS stays the default.** SJF only matters near capacity, where it keeps more short requests
inside the SLO by making the long ones wait about twice as long. That trade is right when
most requests are short and interactive (chat) and wrong when long requests are the important
ones (summarizing documents), so it is a flag, not the default.
```

- FCFS stays the default, and why SJF is a flag.

**5. Rejected** (lines 323–330)

```markdown
### Alternatives we rejected

- **SJF on predicted output length.** Better in principle (the answer is most of a request's
  cost), but needs a length predictor we could not validate in time. On the backlog.
- **Strict priority classes.** Needs clients to label requests; the OpenAI API has no field for it.
- **SJF without aging.** Under a steady stream of short requests a long prompt never starts
  (`test_aging_prevents_starvation` checks both cases); aging bounds its wait to roughly
  its prompt length ÷ the aging rate, plus the time to drain what is already running.
```

- Predicted output length, priority classes, and SJF without aging (citing the test).

#### File 2 of 2 (edit this file): `docs/resume.md`

Track B's bullets.

**1. Track B** (lines 19–30)

```markdown
## Engine (Track B)

- Built a continuous-batching scheduler (Orca-style, iteration-level) with an explicit request
  state machine; batched output equals sequential output on the real model (`tests/e2e/`).
- Designed paged KV memory management: an all-or-nothing block allocator, per-sequence block
  tables and a memory budget that turns `--memory 2GiB` into 4,531 blocks; never exceeds the
  cap across 100 randomized workloads (`tests/engine/`).
- Implemented admission control (HTTP 400 / 429) and preemption by recompute, and measured its
  cost: 23% of processed tokens recomputed when the pool is a third too small (laptop, informal).
- Added FCFS and shortest-prompt-first-with-aging queue policies and evaluated them on the real
  scheduler in virtual time: at 3 requests/s TTFT-SLO attainment rose from 0.27 to 0.71
  (`results/policies-sim.json`, simulated).
```

- Four bullets: the scheduler, memory management, admission and preemption, and the policies (labelled simulated).

### Step 4: Test it (2 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W8D4.md`: the decision in one sentence you'd say in an interview.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   docs/resume.md
Untracked files:
  notes/b/W8D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md docs/resume.md notes/b/W8D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: queue policies in design.md (simulation, decision, rejected options) and Track B resume bullets"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w8d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: queue policies in design.md (simulation, decision, rejected options) and Track B resume bullets (B-W8-D4)" --body "Adds Track B's queue-policy section to docs/design.md (context, evidence, decision, rejected alternatives), updates the Who may start section, and adds Track B's resume bullets."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What are the four parts of an ADR?**

Context, decision, status and consequences.

**Q: Why does today's change edit an old line in "Who may start"?**

It said requests wait in FIFO order, which is no longer always true. A design doc must stay correct as the code changes.

**Q: Why is FCFS the default?**

SJF only helps near capacity and costs long prompts about twice the wait; that's right for chat-like loads and wrong for document work, so it's a flag.

**Q: What evidence supports "pure SJF starves long prompts"?**

test_aging_prevents_starvation: with aging 0 the long prompt never starts under a stream of short requests; with aging 100 it does.

**Q: [Interview] Tell me about a trade-off you measured and the decision you made.**

FCFS vs SJF: at 3 requests/s SJF raised TTFT-SLO attainment from 0.27 to 0.71 but doubled the long prompts' p99. We kept FCFS as the default and shipped SJF as a flag, because the right answer depends on whether short interactive requests or long ones matter more.

Needs: B-W8-D2 (the evidence), A-W8-D4 (design.md and resume.md)

Unblocks: B-W8-D5 (the decision to defend)

## B-W8-D5: Track B's questions and answers, and a cross-teach

Week 8, day 5 · Must · learn 14 min, build 40 min

**Today's goal:** Write the questions an engineer would ask about the engine, with answers that cite evidence, then teach the scheduler and block manager to another track.

### Before you start

- Track A's questions are merged (A-W8-D5): today adds to the same file.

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
git switch -c b/w8d5-work
```

You should see:

```
Switched to a new branch 'b/w8d5-work'
```

### Step 1: Understand the idea (8 min)

**Teach it to learn it.** Today's reading (the Feynman technique): explain a concept in simple words to someone who doesn't know it; where you stumble or reach for jargon is exactly what you don't understand yet. Go back, fix it, explain again.

**Track B's questions** are the ones an engineer from another team would ask about the engine:

- What continuous batching is and why it beats static batching (with the test that proves it's correct).
- Why batching helps decode so much (bandwidth, not arithmetic).
- How the server never exceeds its cap, and what happens when memory runs out mid-reply.
- Why recompute instead of swapping, and what 400 and 429 mean.
- Why FCFS is still the default, and why the simulation can be trusted.
- Why chunked prefill and prefix caching aren't built.

**Every answer cites evidence**: a test path, a measured number, or a section of `design.md`.

**The cross-teach (after you push).** 15 minutes: explain the scheduler and the block manager to a developer from Track A or C, without slides, as if they'd never seen the code. They then ask Track B's questions at random. Every place you stumbled goes back into the answer, in simpler words.

### Step 2: Read (6 min)

Read: [The Feynman Learning Technique](https://fs.blog/feynman-learning-technique/) by Farnam Street (article, checked 2026-11-29)

Sections "The Feynman Technique" (the steps), "What does it mean to 'know?'" and "Discover What You're Missing".

Look for:

- The steps of the technique.
- Knowing the name of something vs understanding it.
- Using gaps in your explanation to guide study.

### Step 3: Write the questions (18 min)

#### File 1 of 1 (edit this file): `docs/qa.md`

Track B's questions.

**1. Batching and memory** (lines 51–76)

```markdown
## Engine (Track B)

**What is continuous batching, and why is it better than static batching?**
The scheduler decides who runs at every step, not once per group. A finished request's slot
is refilled on the next step instead of idling until the whole group ends. Batched output
equals sequential output (`tests/e2e/test_batched_equals_sequential.py`).

**Why does batching help so much for decode?**
One decode step reads every weight once (about 1 GB) to do about 1 GFLOP per user: it is
limited by memory bandwidth, not arithmetic. Adding users adds little time per step
(`docs/design.md`, "What a step costs").

**How can the server never exceed its memory cap?**
The cap becomes a fixed pool of blocks at startup (weights and an activation reserve come off
the top). Every KV write goes into an allocated block, and a request starts only if its
prompt's blocks fit. Checked across 100 random workloads (`tests/engine/`).

**What happens when memory runs out in the middle of a reply?**
The newest running request is preempted: its blocks are freed and it goes to the front of the
queue. Later its prompt and generated tokens are prefilled again. The client never sees a
repeated token. Cost measured: 23% of processed tokens recomputed when the pool was a third
too small.

**Why recompute instead of swapping to CPU memory?**
On an edge device CPU memory *is* the cap, and a prefill on a GPU is fast because all tokens
run in parallel. Swap would need a second budget and 12 KiB per token copied each way.
```

- Continuous batching, why batching helps, the cap, preemption and recompute.

**2. Admission and policies** (lines 78–92)

```markdown
**What do 400 and 429 mean?**
400: the request can never fit (more blocks than the pool, or over `--max-model-len`).
429 with `Retry-After`: it could fit, but the waiting queue is full.

**Why is FCFS still the default when SJF scores better?**
SJF only helps near capacity, and it makes long prompts wait about twice as long. For chat
that trade is often right; for document work it is wrong. So it is a flag.

**How do you know the simulation means anything?**
It runs the production scheduler, block manager and engine; only the model's timing is a cost
model. The T4 notebook measures the same comparison with real timings (cell 11).

**Why not chunked prefill or prefix caching?**
Both need prefill from the middle of a sequence, which changes the runner, scheduler and block
manager at once. They are designed in `docs/future-work.md`; chunked prefill is first.
```

- 400 vs 429, FCFS as default, trusting the simulation, and the features not built.

### Step 4: Cross-teach (15 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

**2. Teach it, then be asked**

15 minutes: explain the scheduler and block manager to a developer from Track A or C, no slides. Then they ask Track B's questions at random. Rewrite every answer where you stumbled, in simpler words, and commit.

### Step 5: Save and share your work (7 min)

**1. Write your notes**

In `notes/b/W8D5.md`: where you stumbled while teaching, and the simpler explanation.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/qa.md
Untracked files:
  notes/b/W8D5.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/qa.md notes/b/W8D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: Track B's questions and answers for the final review"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w8d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: Track B's questions and answers for the final review (B-W8-D5)" --body "Adds Track B's questions and evidence-backed answers to docs/qa.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What are the steps of the Feynman technique?**

Explain it simply as if to a beginner, find where you stumble, go back to the source to fill the gap, simplify and explain again.

**Q: Explain in two sentences why the server can't exceed its memory cap.**

The cap becomes a fixed pool of blocks at startup, after weights and an activation reserve, and every KV write goes into an allocated block. Requests start only if their blocks fit, and running ones that need more preempt the newest instead of allocating beyond the pool.

**Q: What do you answer to "how do you know the simulation means anything?"**

It runs the production engine, scheduler and policies; only step timing is a cost model. The T4 notebook measures the same comparison with real timings (cell 11).

**Q: What does 429 with Retry-After tell a client?**

The request could fit, but the waiting queue is full: back off and retry after the given time.

Needs: A-W8-D5 (docs/qa.md)

Unblocks: C-W8-D5 (Track B's questions)

## B-W8-D6: Final integration: v1.0

Week 8, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built.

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

### Step 1: Read (6 min)

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release" (web UI and GitHub CLI).

Look for:

- How a release relates to a tag.
- Release notes and attached assets.
- Creating a release with `gh release create`.

### Step 2: Merge the week and test it together (20 min)

**Project complete: v1.0.** Folio serves OpenAI-compatible requests from a from-scratch Qwen2.5-0.5B with a paged, quantized KV cache (INT8 and INT4 with calibrated keys) and a memory-aware continuous-batching scheduler with two queue policies. The README, design notes, demo and Q&A tell the story, every table regenerates from results/, and all three developers can answer questions about every part. C creates the **v1.0** release.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge in day order within each track; A's quality table before C's README (C quotes it), B's simulation before C's README, and the three docs/qa.md PRs A, then B, then C.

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

About 6 minutes each, as you'd tell an interviewer.

- **A:** perplexity through the cache, the outlier key channels, calibration (+3.9% → +0.1%), INT4 in nibbles and the quality table.
- **B:** FCFS vs SJF with aging, the simulation on the real scheduler (0.27 → 0.71 at 3 requests/s, and what it costs), and the designs for chunked prefill and prefix caching.
- **C:** energy from the NVML counter (total vs net), the energy runs, the v1.0 README and the demo.

### Step 4: Review a teammate's work (10 min)

A reviews C's README numbers against results/, B reviews A's design section, C reviews B's future-work design. Then run the demo once, all together.

### Step 5: Check yourself

**Q: Which three numbers answer Folio's research question?**

Users that fit under the cap per precision (4,531 / 8,788 / 16,112 blocks in 2 GiB for FP16 / INT8 / INT4), the perplexity change (+0.1% INT8, +11.7% INT4 with calibrated keys), and the latency under load from the T4 sweeps.

**Q: Why is this release 1.0 and not 0.8?**

Semantic versioning reserves 0.y.z for development where anything may change. v1.0 marks the finished project: its interfaces, results and documents are what the team will present and stand behind.

**Q: Which numbers in the README are not T4 measurements, and how are they labelled?**

The policy comparison (simulated on the real scheduler) and the laptop perplexity numbers (Apple laptop CPU, informal). Energy stays a placeholder until cell 12 runs.

**Q: What would you build next, and where is it designed?**

Chunked prefill, then prefix caching, which share the prefill-from-position-k groundwork; docs/future-work.md has the designs, first tests and the ordered backlog.

Needs: A-W8-D5 (every Week 8 PR), B-W8-D5 (every Week 8 PR), C-W8-D5 (every Week 8 PR)
