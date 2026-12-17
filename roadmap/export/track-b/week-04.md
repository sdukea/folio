# Track B, week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Days: B-W4-D1 Orca's idea, and a simulator to check schedulers against, B-W4-D2 The continuous-batching scheduler, B-W4-D3 Joining and leaving mid-batch: freeing memory and a step timeline, B-W4-D4 Proving continuous batching wins, B-W4-D5 Timestamps for latency, and aborts mid-batch, B-W4-D6 Integration: the cache, continuous batching and first numbers, tag v0.4

## B-W4-D1: Orca's idea, and a simulator to check schedulers against

Week 4, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Write a tiny simulator of static and continuous batching, and pin its numbers: it becomes the specification the real scheduler must match.

### Before you start

- Week 3 is merged and tagged v0.3.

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
git switch -c b/w4d1-work
```

You should see:

```
Switched to a new branch 'b/w4d1-work'
```

### Step 1: Understand the idea (7 min)

**Orca's diagnosis (C1: early-finished and late-joining requests).** In earlier systems, the server hands the engine a batch and waits until *every* request in it is done. A request that finishes early keeps its slot idle; a request that arrives just after a batch starts waits for the whole batch. For language models, where output lengths vary hugely, this wastes both throughput and latency. That's exactly the 62.5% waste you measured last week.

**Orca's fix (iteration-level scheduling, S1).** Let the scheduler and engine interact after **every iteration**, one forward pass producing one token per sequence. Before each iteration, the scheduler decides which requests run. A finished request leaves immediately; a new one joins at the next iteration. This is what the industry now calls continuous batching.

**Folio's continuous rule** (prefill-first, as in nano-vllm), every step:
1. If there are waiting requests and free slots (`running < max_num_seqs`, token budget allowing): admit as many as fit and run a **prefill step** for just those newcomers. Running sequences pause for this one step.
2. Otherwise: run a **decode step** for every running sequence.
3. Sequences that finish leave `running` right away.

**A simulator as the spec.** Before touching the engine, write `simulate(max_tokens, max_num_seqs, policy)`: a 30-line pure function that steps through the rules above (and static batching's) on a list of output lengths, returning total steps and each request's completion step. On workload_8 (`[20, 50, 200, 30, 40, 10, 60, 25]`, 4 slots):

| policy | total steps | mean completion step |
|---|---|---|
| static | 260 | 154.4 |
| continuous | 204 | 74.0 |

Continuous batching halves the average completion time *and* finishes sooner overall. Tomorrow's real scheduler must reproduce the simulator's numbers exactly; that's its acceptance test.

**One surprise to keep in mind.** Continuous isn't strictly better on every workload. Each admission costs a prefill step that pauses everyone's decoding. With 2 slots and lengths [10, 1, 1, 1], static needs 11 steps while continuous needs 12 (but mean completion drops from 8.25 to 4.5). That pause is what chunked prefill (designed in B-W8-D3) removes.

### Step 2: Read (12 min)

Read: [Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22)](https://www.usenix.org/system/files/osdi22-yu.pdf) by Gyeong-In Yu, Joo Seong Jeong, et al. (paper, checked 2026-11-29)

Section 3 "Challenges and Proposed Solutions": the introduction, paragraph "C1: Early-finished and late-joining requests" and paragraph "S1: Iteration-level scheduling" (PDF pages 5–6).

Look for:

- The C1 argument: why request-level scheduling hurts both latency and throughput.
- The S1 figure: the scheduler picking requests before every iteration.
- Why the KV cache makes it cheap for a request to leave and rejoin batches.

### Step 3: Write the code (18 min)

#### File 1 of 1 (new file): `folio/engine/sim.py`

A few dozen lines that count steps: no model, no engine, no tokens.

**1. The rules** (lines 1–9)

```python
"""A step-by-step simulator of scheduling policies: the specification the real schedulers match.

Every request arrives at step 0 and needs `max_tokens` steps of work. One prefill produces a
request's first token; each decode step produces one more for every running request.
"""

from __future__ import annotations

from dataclasses import dataclass
```

- Every request needs `max_tokens` steps of work: one prefill for its first token, then one decode step per token.

**2. The result** (lines 12–19)

```python
@dataclass
class SimResult:
    total_steps: int
    completion_step: list[int]  # the step on which each request finished

    @property
    def mean_completion(self) -> float:
        return sum(self.completion_step) / len(self.completion_step)
```

- When each request finished, and the average of those: the number users feel.

**3. Static batching** (lines 22–33)

```python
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
```

- Groups of `max_num_seqs` in arrival order. Each member finishes after its own `max_tokens` steps, but the group lasts as long as its longest member, and only then does the next group start.

**4. Continuous batching** (lines 34–50)

```python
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
```

- `running` maps each request to the tokens it has produced.
- Prefill-first: if a slot is free and someone's waiting, this step prefills the newcomers (1 token each) and the others pause. Otherwise everyone decodes one token.
- A request leaves the moment it reaches its length, freeing its slot for the next step.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/engine/test_sim.py`

The numbers every later scheduler test refers to.

**1. Static on workload_8** (lines 1–12)

```python
import pytest

from folio.engine.sim import simulate

WORKLOAD_8 = [20, 50, 200, 30, 40, 10, 60, 25]


def test_workload8_static():
    result = simulate(WORKLOAD_8, 4, "static")
    assert result.total_steps == 260
    assert result.completion_step == [20, 50, 200, 30, 240, 210, 260, 225]
    assert result.mean_completion == 154.375
```

- The same 260 steps and completion times as last week's real static scheduler.

**2. Continuous on workload_8** (lines 15–19)

```python
def test_workload8_continuous():
    result = simulate(WORKLOAD_8, 4, "continuous")
    assert result.total_steps == 204
    assert result.completion_step == [20, 53, 204, 31, 63, 41, 102, 78]
    assert result.mean_completion == 74.0
```

- 204 steps, and mean completion falls from 154.4 to 74.0 steps.

**3. More steps, yet better** (lines 22–26)

```python
def test_counterexample():
    static = simulate([10, 1, 1, 1], 2, "static")
    continuous = simulate([10, 1, 1, 1], 2, "continuous")
    assert (static.total_steps, static.mean_completion) == (11, 8.25)
    assert (continuous.total_steps, continuous.mean_completion) == (12, 4.5)
```

- Lengths 10, 1, 1, 1 with 2 slots: continuous takes one more step in total (12 vs 11) but the average request finishes in 4.5 steps instead of 8.25.

**4. Typos fail loudly** (lines 29–31)

```python
def test_unknown_policy():
    with pytest.raises(ValueError):
        simulate([1], 1, "random")
```

- An unknown policy name raises.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_sim.py -q
```

You should see:

```
4 passed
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

In `notes/b/W4D1.md`: in two sentences, why continuous batching can take more total steps yet still be better for users.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/sim.py
  notes/b/W4D1.md
  tests/engine/test_sim.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/sim.py notes/b/W4D1.md tests/engine/test_sim.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add a step-level simulator of static and continuous batching"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w4d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add a step-level simulator of static and continuous batching (B-W4-D1)" --body "Adds a step-level simulator of static and continuous (prefill-first) batching; pins workload_8 (260/154.375 vs 204/74.0) and the [10,1,1,1] counterexample."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does "iteration-level scheduling" mean?**

The scheduler decides which requests run before every model iteration (one forward pass, one token per sequence), so requests can join or leave the batch at any iteration.

**Q: Why does continuous batching cut the mean completion step on workload_8 from 154.4 to 74.0?**

Short requests no longer wait behind the 200-token request: as soon as any slot frees, the next waiting request starts. Static batching made r4–r7 wait until step 200.

**Q: Why can continuous batching take more total steps than static batching?**

Every admission inserts a prefill step during which running sequences don't advance. With many short requests joining one by one, these pauses can add steps. Chunked prefill (mixing prefill with decode) removes that cost.

**Q: Two slots, lengths [3, 3, 3, 3]. Steps for each policy?**

Static: 3 + 3 = 6. Continuous: prefill r0, r1 (step 1), decode (2, 3) → both done at 3; prefill r2, r3 (4), decode (5, 6) → 6. Equal when lengths are equal.

**Q: [Interview] What is continuous batching and why does it improve LLM serving?**

Instead of running a fixed batch until all its requests finish, the scheduler re-forms the batch every iteration (Orca's iteration-level scheduling): finished sequences leave immediately and waiting ones join at the next step. Slots stop idling on early finishers and new requests don't wait for a whole batch, so both throughput and latency improve, often several-fold for variable-length chat workloads.

Needs: B-W3-D5 (workload_8 and static numbers)

Unblocks: B-W4-D2 (the continuous scheduler must match the simulator)

## B-W4-D2: The continuous-batching scheduler

Week 4, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Build the scheduler that refills a slot the step after a request finishes, and prove it behaves exactly like the simulator.

### Before you start

- The simulator is merged.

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
git switch -c b/w4d2-work
```

You should see:

```
Switched to a new branch 'b/w4d2-work'
```

### Step 1: Understand the idea (7 min)

**State:** `waiting` (a deque) and `running` (a list), plus the limits `max_num_seqs` and `max_num_batched_tokens`.

**`schedule()`, prefill-first:**

```
admitted, tokens = [], 0
while waiting and len(running) + len(admitted) < max_num_seqs:
    seq = waiting[0]
    if tokens + seq.num_tokens > max_num_batched_tokens and admitted: break
    waiting.popleft(); seq.set_status(RUNNING); admitted.append(seq); tokens += seq.num_tokens
if admitted:
    running += admitted
    return SchedulerOutput(admitted, is_prefill=True, num_batched_tokens=tokens)
if running:
    return SchedulerOutput(list(running), is_prefill=False, num_batched_tokens=len(running))
return None
```

**`finish(seq)`** removes a finished sequence from `running`, so its slot is free for the very next `schedule()` call. The engine already calls `finish` when a sequence stops.

**Why prefill-first.** New requests' first token (their TTFT) is what users notice most, so admit them as soon as a slot frees. The cost: running sequences skip one decode step whenever someone joins. That's the trade-off the Anyscale post describes for continuous batching, and the one Week 5's token budget starts to manage.

**The first-request exception.** If a single prompt is longer than `max_num_batched_tokens`, the `and admitted` condition still admits it alone; otherwise it could never run. (nano-vllm handles this case with chunked prefill instead.)

**Matching the simulator.** With all 8 requests of workload_8 arriving at once, `max_num_seqs=4` and a large token budget, the engine's step count and completion steps must equal `simulate(..., 'continuous')` exactly: 204 steps, mean completion 74.0. If they differ, one of the rules differs: usually whether running sequences advance during a prefill step (they don't), or when finished sequences free their slot (immediately).

### Step 2: Read (8 min)

Read: [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) by Cade Daniel et al. (Anyscale blog) (article, checked 2026-11-29)

Sections "Naive batching / static batching" and "Continuous batching". Stop at "PagedAttention and vLLM".

Look for:

- The static batching figure: idle slots after early finishers.
- The continuous batching figure: new sequences filling freed slots each iteration.
- The prefill-vs-decode trade-off described for continuous batching (the waiting_served_ratio idea).

### Step 3: Write the code (20 min)

#### File 1 of 1 (edit this file): `folio/engine/scheduler.py`

You add `ContinuousScheduler` at the end.

**1. Settings and `add`** (lines 115–131)

```python
class ContinuousScheduler:
    """Iteration-level scheduling (Orca): a finished request's slot is refilled on the next step.

    Prefill-first: when a slot is free and someone is waiting, the next step prefills the
    newcomers only; otherwise every running request gets one decode step.
    """

    def __init__(self, max_num_seqs: int = 8, max_num_batched_tokens: int = 4096) -> None:
        self.max_num_seqs = max_num_seqs  # the most requests running at once
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens in one step
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.capacity_slot_steps = 0
        self.useful_slot_steps = 0

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)
```

- `max_num_seqs`: how many requests may run at once. `max_num_batched_tokens`: the most tokens one step may hold.
- The same utilization counters as the static scheduler, for comparison.

**2. `schedule`** (lines 133–145)

```python
    def schedule(self) -> SchedulerOutput | None:
        free = self.max_num_seqs - len(self.running)
        if self.waiting and free > 0:
            out = self._admit(free)
        elif self.running:
            out = SchedulerOutput(
                self.running[:], is_prefill=False, num_batched_tokens=len(self.running)
            )
        else:
            return None
        self.capacity_slot_steps += self.max_num_seqs
        self.useful_slot_steps += len(out.seqs)
        return out
```

- If there's a free slot and someone is waiting: a prefill step for newcomers only.
- Otherwise: one decode step for every running request.
- This is iteration-level scheduling: the decision is made again before every single step.

**3. `_admit`: who gets in** (lines 147–159)

```python
    def _admit(self, free: int) -> SchedulerOutput:
        """Prefill as many waiting requests as the free slots and the token budget allow."""
        admitted, tokens = [], 0
        while self.waiting and len(admitted) < free:
            n = self.waiting[0].num_tokens
            if admitted and tokens + n > self.max_num_batched_tokens:
                break  # the first one always fits, so a long prompt can't wait forever
            seq = self.waiting.popleft()
            seq.set_status(SequenceStatus.RUNNING)
            admitted.append(seq)
            tokens += n
        self.running += admitted
        return SchedulerOutput(admitted, is_prefill=True, num_batched_tokens=tokens)
```

- Takes waiting requests in order while there are free slots and their prompts fit the token budget. The first always gets in, so a long prompt can't be stuck forever.

**4. `finish` and utilization** (lines 161–171)

```python
    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    @property
    def utilization(self) -> float:
        return (
            self.useful_slot_steps / self.capacity_slot_steps if self.capacity_slot_steps else 0.0
        )
```

- Removing a finished request is what frees its slot for the next step.

### Step 4: Test it (14 min)

#### File 1 of 2 (edit this file): `tests/engine/conftest.py`

The parametrized fixture gains a third scheduler.

**1. Import** (lines 7–7)

```python
from folio.engine.scheduler import ContinuousScheduler, FIFOScheduler, StaticBatchScheduler
```

- The new scheduler.

**2. A third entry** (lines 15–15)

```python
    "continuous": lambda: ContinuousScheduler(max_num_seqs=4),
```

- Every lifecycle test now also runs against continuous batching: 21 runs.

#### File 2 of 2 (new file): `tests/engine/test_continuous.py`

The scheduler equals the simulator, and the budget works.

**1. A helper** (lines 1–16)

```python
from conftest import MAX_TOKENS_8

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.sim import simulate
from folio.interfaces import SamplingParams


def run_counting_steps(engine: LLMEngine) -> tuple[int, dict[str, int]]:
    step, completion = 0, {}
    while engine.has_unfinished():
        step += 1
        for out in engine.step():
            if out.finished:
                completion[out.request_id] = step
    return step, completion
```

- Records the step on which each request finished.

**2. Exactly like the simulator** (lines 19–27)

```python
def test_matches_simulator(fake_runner, workload_8):
    sched = ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000)
    engine = LLMEngine(fake_runner, scheduler=sched)
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    steps, completion = run_counting_steps(engine)
    expected = simulate(MAX_TOKENS_8, 4, "continuous")
    assert steps == expected.total_steps == 204
    assert [completion[f"r{i}"] for i in range(8)] == expected.completion_step
```

- Same 204 steps and the same completion step for every request.

**3. The budget** (lines 30–45)

```python
def test_token_budget_splits_admissions(fake_runner):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(4, max_num_batched_tokens=10))
    for i in range(3):
        engine.add_request(f"r{i}", list(range(1, 7)), SamplingParams(max_tokens=5))
    for _ in range(3):
        engine.step()
    prefills = [[s.request_id for s in sched.seqs] for sched in fake_runner.history]
    assert prefills == [["r0"], ["r1"], ["r2"]]  # 6 + 6 > 10, so one newcomer per step


def test_oversized_prompt_alone(fake_runner):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(4, max_num_batched_tokens=10))
    engine.add_request("big", list(range(1, 51)), SamplingParams(max_tokens=2))
    steps, completion = run_counting_steps(engine)
    assert completion == {"big": 2}
    assert fake_runner.history[0].num_batched_tokens == 50
```

- Three 6-token prompts with a budget of 10: only one fits per prefill step.
- One 50-token prompt with a budget of 10: admitted alone anyway, and served.

**1. Run today's tests**

Includes every lifecycle scenario under all three schedulers.

```bash
pytest tests/engine -q
```

You should see:

```
76 passed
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

In `notes/b/W4D2.md`: trace the first 25 steps of workload_8 under continuous batching: which requests run in each step.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/scheduler.py
  modified:   tests/engine/conftest.py
Untracked files:
  notes/b/W4D2.md
  tests/engine/test_continuous.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/scheduler.py tests/engine/conftest.py notes/b/W4D2.md tests/engine/test_continuous.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add the continuous-batching scheduler"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w4d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add the continuous-batching scheduler (B-W4-D2)" --body "Adds ContinuousScheduler (prefill-first, token budget, utilization); matches the simulator on workload_8 and joins the lifecycle fixtures."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: When does a newly arrived request join the batch in Folio's continuous scheduler?**

At the next step where a slot is free: that step becomes a prefill step for it (and any other admitted newcomers).

**Q: Why test the scheduler against a separate simulator instead of only checking outputs?**

Outputs can be correct while the scheduling is subtly wrong (an extra idle step, slots freed one step late). The simulator encodes the intended rules independently, so matching its step counts exactly verifies the policy itself.

**Q: What happens if a prompt longer than max_num_batched_tokens is never admitted?**

It stays at the head of the waiting queue forever, and with FIFO admission it also blocks every request behind it: a livelock. Admitting it alone avoids that.

**Q: max_num_seqs 4, three running, two waiting with 100-token prompts, budget 150. What does the next step do?**

One free slot: admit the first waiting request (100 tokens ≤ 150) and run a prefill step for it alone. The second waits for another free slot.

**Q: [Interview] How would you implement a continuous-batching scheduler?**

Keep waiting and running queues. Every step, admit waiting requests into free slots subject to a max batch size and a per-step token budget; if any were admitted, run a prefill step for them, otherwise a decode step for all running sequences. Remove finished sequences immediately so their slots and memory are reused on the next step. Verify the policy against a simple step-level simulator.

Needs: A-W4-D1 (requests with sampling params flow through the engine), B-W4-D1 (simulator)

Unblocks: B-W4-D3 (mid-batch joins and the timeline), C-W5-D3 (static vs continuous benchmark)

## B-W4-D3: Joining and leaving mid-batch: freeing memory and a step timeline

Week 4, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Free a request's runner memory the moment it ends, and record what every step ran so batching can be seen.

### Before you start

- The continuous scheduler is merged.
- A's `CachedRunner` (A-W4-D4) will rely on today's `free` hook.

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
git switch -c b/w4d3-work
```

You should see:

```
Switched to a new branch 'b/w4d3-work'
```

### Step 1: Understand the idea (7 min)

**Arrivals don't wait for a convenient moment.** In a real server, requests arrive while others are halfway through. The engine must accept `add_request` between any two steps (the bridge applies commands between steps), and the scheduler admits the newcomer at the next step with a free slot.

**Retirement: three things happen when a sequence finishes:**
1. the scheduler removes it from `running` (`finish(seq)`), freeing its slot;
2. the engine emits its final `RequestOutput`;
3. **resources are released**: Track A's `CachedRunner` holds a KV cache per request, so the engine calls `runner.free(seq)` (when the runner has such a method). From Week 6 the same hook returns KV blocks to the allocator.

Forgetting step 3 is a memory leak that only shows up after thousands of requests, exactly the kind of bug a test should catch now.

**Why packing makes this cheap.** Hugging Face's continuous batching post (today's reading) explains the problem with *padded* batches: inserting a new prompt into a decoding batch needs `(n − 1)(B − 1)` padding tokens (693 for B = 8, n = 100). Concatenating sequences instead (**ragged batching**) needs no padding at all. Folio's packed `make_inputs` (W3-D3) is ragged batching, which is why requests can join and leave freely.

**A timeline you can read.** Record one entry per step: step number, kind (P for prefill, D for decode) and which requests ran. Render it as text:

```
step  kind  requests
  1   P     r0 r1 r2 r3
  2   D     r0 r1 r2 r3
 ...
 20   D     r0 r1 r2 r3      <- r0 finishes here
 21   P     r4
 22   D     r1 r2 r3 r4
```

When a scheduling test fails, the timeline shows *why* in seconds. Keep it in `engine.timeline` (a list of small records) with a `render_timeline()` helper; it costs nothing and Track C can export it for charts later.

### Step 2: Read (10 min)

Read: [Continuous batching from first principles](https://huggingface.co/blog/continuous_batching) by Hugging Face blog (ror, ArthurZ, mcpotato) (article, checked 2026-11-29)

Section "Continuous batching" (from its start to "Conclusion"): batched generation with padding, dynamic scheduling, ragged batching.

Look for:

- The padding-cost formula (n − 1)(B − 1) when inserting a new prompt into a padded batch.
- Ragged batching: concatenating sequences and using the attention mask to keep them apart.
- Continuous batching = ragged batching + dynamic scheduling.

### Step 3: Write the code (18 min)

#### File 1 of 2 (edit this file): `folio/engine/engine.py`

The engine frees runner memory and records the timeline.

**1. Import** (lines 11–11)

```python
from folio.engine.timeline import StepRecord
```

- The record type.

**2. The timeline** (lines 41–41)

```python
        self.timeline: list[StepRecord] = []  # one record per forward pass
```

- One record per forward pass.

**3. Recording each step** (lines 80–91)

```python
            self._release(seq)
            outputs.append(RequestOutput(seq.request_id, [token], text, True, REASONS[finish]))
        finished = tuple(o.request_id for o in outputs if o.finished and o.finish_reason != "abort")
        self.timeline.append(
            StepRecord(
                step=len(self.timeline) + 1,
                kind="P" if sched.is_prefill else "D",
                request_ids=tuple(s.request_id for s in sched.seqs),
                finished=finished,
            )
        )
        return outputs
```

- Finishing a request now goes through `_release`.
- After the step, one `StepRecord` is appended: the step kind, every request that ran, and every request that finished.

**4. Aborts release too** (lines 100–100)

```python
        self._release(seq)
```

- An aborted request frees its memory immediately.

**5. `_release`** (lines 106–111)

```python
    def _release(self, seq: Sequence) -> None:
        """A request is done: free its scheduler slot and whatever the runner holds for it."""
        self.scheduler.finish(seq)
        free = getattr(self.runner, "free", None)  # runners with a KV cache define free()
        if free is not None:
            free(seq)
```

- Frees the scheduler slot, then calls the runner's `free(seq)` if it has one. `getattr(self.runner, "free", None)` returns `None` for runners without it, like the fake.

#### File 2 of 2 (new file): `folio/engine/timeline.py`

A record of every step, and a way to print it.

**1. Imports** (lines 1–5)

```python
"""A readable record of what the engine ran on every step."""

from __future__ import annotations

from dataclasses import dataclass
```

- A frozen dataclass per step.

**2. `StepRecord`** (lines 8–13)

```python
@dataclass(frozen=True)
class StepRecord:
    step: int
    kind: str  # "P" for a prefill step, "D" for a decode step
    request_ids: tuple[str, ...]
    finished: tuple[str, ...] = ()
```

- Step number, prefill or decode, which requests ran, and which finished.

**3. `render_timeline`** (lines 16–22)

```python
def render_timeline(records: list[StepRecord]) -> str:
    """One line per step, e.g. `   7  D     r0 r1 r2   <- r1 finished`."""
    lines = ["step  kind  requests"]
    for r in records:
        done = f"   <- {' '.join(r.finished)} finished" if r.finished else ""
        lines.append(f"{r.step:>4}  {r.kind:<4}  {' '.join(r.request_ids)}{done}")
    return "\n".join(lines)
```

- One aligned line per step. `{r.step:>4}` right-aligns the number in 4 characters.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/engine/test_midbatch.py`

Joining, leaving, freeing and the timeline.

**1. A helper** (lines 1–10)

```python
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.timeline import render_timeline
from folio.interfaces import SamplingParams


def kinds_and_ids(engine, step: int) -> tuple[str, list[str]]:
    record = engine.timeline[step - 1]
    return record.kind, list(record.request_ids)
```

- Reads a step's kind and requests from the timeline.

**2. Joining mid-batch** (lines 13–23)

```python
def test_midbatch_join():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=4))
    for rid in ("r0", "r1"):
        engine.add_request(rid, [1], SamplingParams(max_tokens=20))
    for _ in range(5):
        engine.step()
    engine.add_request("r2", [1], SamplingParams(max_tokens=20))
    engine.step()
    engine.step()
    assert kinds_and_ids(engine, 6) == ("P", ["r2"])  # the newcomer is prefilled on its own
    assert kinds_and_ids(engine, 7) == ("D", ["r0", "r1", "r2"])  # then decodes with the others
```

- Two requests running; a third arrives after step 5. Step 6 prefills only it; step 7 decodes all three together.

**3. Leaving frees a slot** (lines 26–34)

```python
def test_leave_frees_slot():
    engine = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(max_num_seqs=2))
    engine.add_request("r0", [1], SamplingParams(max_tokens=2))
    engine.add_request("r1", [1], SamplingParams(max_tokens=10))
    engine.add_request("r2", [1], SamplingParams(max_tokens=3))
    while engine.has_unfinished():
        engine.step()
    r0_done = next(r.step for r in engine.timeline if "r0" in r.finished)
    assert kinds_and_ids(engine, r0_done + 1) == ("P", ["r2"])
```

- With 2 slots, the waiting request is prefilled the step right after one finishes.

**4. `free` is called exactly once per request** (lines 37–55)

```python
class RecordingRunner(FakeModelRunner):
    def __init__(self) -> None:
        super().__init__()
        self.freed: list[str] = []

    def free(self, seq) -> None:
        self.freed.append(seq.request_id)


def test_free_called_once():
    runner = RecordingRunner()
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for i in range(3):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=5))
    engine.step()
    engine.abort("r1")
    while engine.has_unfinished():
        engine.step()
    assert sorted(runner.freed) == ["r0", "r1", "r2"]
```

- Including the aborted one.

**5. The timeline** (lines 58–70)

```python
def test_timeline_records(fake_runner, workload_8):
    engine = LLMEngine(fake_runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    steps = 0
    while engine.has_unfinished():
        engine.step()
        steps += 1
    assert len(engine.timeline) == steps
    assert {r.kind for r in engine.timeline} == {"P", "D"}
    assert (
        render_timeline(engine.timeline[:2]).splitlines()[1].startswith("   1  P     r0 r1 r2 r3")
    )
```

- One record per step, only P and D, and the printed form.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_midbatch.py -q
```

You should see:

```
4 passed
```

**2. Look at a timeline**

The first 25 steps of workload_8. Paste them into your notes.

```bash
python -c "from folio.engine.engine import LLMEngine; from folio.engine.fake_runner import FakeModelRunner; from folio.engine.scheduler import ContinuousScheduler; from folio.engine.timeline import render_timeline; from folio.interfaces import SamplingParams as P; e = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(4)); [e.add_request(f'r{i}', [1], P(max_tokens=m)) for i, m in enumerate([20, 50, 200, 30, 40, 10, 60, 25])]; [e.step() for _ in range(25)]; print(render_timeline(e.timeline))"
```

You should see:

```
step  kind  requests
   1  P     r0 r1 r2 r3
   2  D     r0 r1 r2 r3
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

In `notes/b/W4D3.md`: paste the first 25 timeline lines and point out where a request joins and where one leaves.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/engine.py
Untracked files:
  folio/engine/timeline.py
  notes/b/W4D3.md
  tests/engine/test_midbatch.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/timeline.py notes/b/W4D3.md tests/engine/test_midbatch.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): free runner state when requests end; record a step timeline"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w4d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): free runner state when requests end; record a step timeline (B-W4-D3)" --body "Calls runner.free(seq) when requests finish or abort, and records a StepRecord timeline with render_timeline; mid-batch join/leave tested."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What three things happen when a sequence finishes?**

Its slot is freed in the scheduler, its final RequestOutput is emitted, and its runner resources (KV cache, sampler state) are released via runner.free.

**Q: Why is ragged (packed) batching essential for continuous batching?**

With padded batches, inserting a newcomer's prefill into a decoding batch requires padding every other row to the prompt length ((n − 1)(B − 1) wasted tokens). Packing concatenates only real tokens, so joins and departures cost nothing extra.

**Q: What breaks over time if free() is skipped for aborted requests only?**

Every disconnect leaks a KV cache. Under real traffic with frequent disconnects, memory grows steadily until the server runs out, a bug that won't show up in short tests unless you count free calls.

**Q: Padded batch, B = 8, a new 100-token prompt joins 7 decoding sequences. How many padding tokens? With Folio's packing?**

(100 − 1) × (8 − 1) = 693 padding tokens; with packing, 0.

**Q: [Interview] What has to happen when a request leaves a continuously batched engine?**

Remove it from the running set so its slot is reusable on the next iteration, emit its final output with the finish reason, and release all per-request resources: KV-cache blocks or buffers, sampler state, stream handles. Leaks here are invisible in short tests, so assert release counts explicitly.

Needs: B-W4-D2 (ContinuousScheduler)

Unblocks: A-W4-D4 (CachedRunner caches are freed by this hook), B-W6-D5 (the same hook frees KV blocks)

## B-W4-D4: Proving continuous batching wins

Week 4, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Compare the three schedulers on the same workload, check the engine against the simulator on 50 random workloads, and write the result up.

### Before you start

- The free hook and timeline are merged.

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
git switch -c b/w4d4-work
```

You should see:

```
Switched to a new branch 'b/w4d4-work'
```

### Step 1: Understand the idea (7 min)

**Orca's second problem (C2: batching an arbitrary set of requests).** With iteration-level scheduling, one iteration may contain requests at different stages: one in its prefill with 50 tokens, another decoding its 300th token. Their tensors have different shapes, so they can't simply be stacked into one batch tensor.

**Orca's solution (S2: selective batching).** Most of a transformer works on each token independently: the linear projections, the MLP and the norms. Those operations don't care which request a token belongs to, so Orca *flattens* all tokens of all requests into one long batch for them. Only attention needs per-request structure (each token may only see its own request's earlier tokens), so Orca splits the batch per request just for attention, then merges again.

That's exactly Folio's design: `make_inputs` flattens all tokens into one row, every linear layer runs on that row, and attention uses per-sequence lengths and positions to keep sequences apart (Track A builds that in Week 5). Selective batching is why packed (ragged) batching works.

**Today's tests: scheduler comparison as a table.** Run workload_8 through the engine with each scheduler and collect total steps, mean completion step and utilization:

| scheduler | steps | mean completion | utilization |
|---|---|---|---|
| FIFO (one at a time) | 435 | (compute) | 0.25 |
| static (4) | 260 | 154.4 | 0.418 |
| continuous (4) | 204 | 74.0 | (compute) |

FIFO's utilization is 0.25 by definition (1 of 4 slots), assuming capacity is counted with `max_num_seqs = 4` for comparison. Print the table in the test output (`-s`) and save it to `docs/design.md`.

**Randomized workloads.** Generate 50 seeded workloads (8–20 requests, lengths 1–200). For each, assert every request finishes with exactly `max_tokens` tokens under the continuous scheduler, and that the engine matches the simulator. Don't assert "continuous always takes fewer steps": the [10, 1, 1, 1] counterexample shows it's false. Do assert its **mean completion step is never worse than static's** on these workloads, and record any exception you find in your notes rather than hiding it.

### Step 2: Read (10 min)

Read: [Orca: A Distributed Serving System for Transformer-Based Generative Models (OSDI '22)](https://www.usenix.org/system/files/osdi22-yu.pdf) by Gyeong-In Yu, Joo Seong Jeong, et al. (paper, checked 2026-11-29)

Section 3: paragraph "C2: Batching an arbitrary set of requests" and paragraph "S2: Selective batching" (PDF pages 6–7).

Look for:

- The three cases that make batching hard: different stages, different lengths, different positions.
- Which operations are batched by flattening tokens and which are split per request.
- The figure showing the split-and-merge around attention.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `docs/design.md`

You add the comparison and what it means.

**1. The write-up** (lines 64–85)

```markdown
### Static vs continuous batching

Eight requests needing 20, 50, 200, 30, 40, 10, 60 and 25 tokens, all arriving at once,
up to 4 running at a time (`tests/engine/test_compare.py`, fake model, one token per step):

| Policy | Total steps | Mean completion step | Slot utilization |
|---|---|---|---|
| One at a time (FIFO) | 435 | 274.4 | — |
| Static batching | 260 | 154.4 | 41.8% |
| Continuous batching | 204 | 74.0 | — |

Continuous batching refills a slot the step after a request finishes, so short requests
never wait for the longest member of a group: mean completion drops by more than half.

**It can take more steps in total.** With 2 slots and requests of 10, 1, 1 and 1 tokens,
static batching takes 11 steps and continuous takes 12, because each newcomer's prefill step
pauses the running request. But the mean completion falls from 8.25 to 4.5 steps: three users
get their answer almost at once instead of waiting for the long one. Users feel completion
time, not total steps.

The real scheduler matches the simulator (`folio/engine/sim.py`) step for step on workload_8
and on 50 random workloads.
```

- The table, the counterexample, and the reason: users feel their own completion time, not the total number of steps.

#### File 2 of 2 (new file): `tests/engine/test_compare.py`

The evidence for the design document.

**1. Running a workload** (lines 1–25)

```python
import random

import pytest
from conftest import MAX_TOKENS_8

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler, FIFOScheduler, StaticBatchScheduler
from folio.engine.sim import simulate
from folio.interfaces import SamplingParams


def run(scheduler, max_tokens: list[int]) -> dict:
    """Run one request per entry; return steps, completion steps and the engine."""
    engine = LLMEngine(FakeModelRunner(), scheduler=scheduler)
    for i, m in enumerate(max_tokens):
        engine.add_request(f"r{i}", [1, 2, 3, 4], SamplingParams(max_tokens=m))
    steps, done = 0, {}
    while engine.has_unfinished():
        steps += 1
        for out in engine.step():
            if out.finished:
                done[out.request_id] = steps
    completion = [done[f"r{i}"] for i in range(len(max_tokens))]
    return {"steps": steps, "mean": sum(completion) / len(completion), "engine": engine}
```

- One engine per run, so schedulers don't share state.

**2. The comparison table** (lines 28–39)

```python
def test_scheduler_table():
    fifo = run(FIFOScheduler(), MAX_TOKENS_8)
    static_sched = StaticBatchScheduler(max_batch_size=4)
    static = run(static_sched, MAX_TOKENS_8)
    cont = run(ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000), MAX_TOKENS_8)
    print(f"\n{'policy':<12}{'steps':>7}{'mean completion':>17}")
    for name, r in (("fifo", fifo), ("static", static), ("continuous", cont)):
        print(f"{name:<12}{r['steps']:>7}{r['mean']:>17.3f}")
    assert fifo["steps"] == 435
    assert (static["steps"], static["mean"]) == (260, 154.375)
    assert round(static_sched.utilization, 3) == 0.418
    assert (cont["steps"], cont["mean"]) == (204, 74.0)
```

- Prints the table (run with `-s` to see it) and pins all three schedulers' numbers.

**3. 50 random workloads** (lines 42–55)

```python
def random_workload(seed: int, n_min: int = 8, n_max: int = 20, max_len: int = 200) -> list[int]:
    rng = random.Random(seed)
    return [rng.randint(1, max_len) for _ in range(rng.randint(n_min, n_max))]


@pytest.mark.parametrize("seed", range(50))
def test_random_workloads(seed):
    lengths = random_workload(seed)
    result = run(ContinuousScheduler(max_num_seqs=4, max_num_batched_tokens=10_000), lengths)
    for i, m in enumerate(lengths):
        assert result["engine"].seqs[f"r{i}"].num_output_tokens == m  # every token, exactly
    expected = simulate(lengths, 4, "continuous")
    assert result["steps"] == expected.total_steps  # the engine behaves like the spec
    assert expected.mean_completion <= simulate(lengths, 4, "static").mean_completion
```

- 8 to 20 requests of 1 to 200 tokens each, seeded so failures can be reproduced.
- Every request gets exactly its tokens; the engine takes exactly the simulator's number of steps; and continuous batching's mean completion is never worse than static's.

**1. Run the comparison**

`-s` shows the printed table.

```bash
pytest tests/engine/test_compare.py -q -s
```

You should see:

```
policy        steps  mean completion
fifo            435          274.375
static          260          154.375
continuous      204           74.000
...
51 passed
```

### Step 4: Save and share your work (12 min)

**1. Write your notes**

In `notes/b/W4D4.md`: any random workload where a result surprised you, and why.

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
  notes/b/W4D4.md
  tests/engine/test_compare.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md notes/b/W4D4.md tests/engine/test_compare.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(engine): compare schedulers on workload_8 and 50 random workloads"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w4d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(engine): compare schedulers on workload_8 and 50 random workloads (B-W4-D4)" --body "Adds test_compare.py (FIFO/static/continuous table on workload_8; engine == simulator on 50 random workloads) and the comparison in docs/design.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: Which transformer operations does selective batching run on the flattened token batch, and which per request?**

Token-wise operations (linear projections, MLP, norms, residual adds) run on all tokens flattened together; attention is computed per request so each token only sees its own sequence.

**Q: Why can linear layers ignore which request a token belongs to?**

They transform each token's vector independently with shared weights; there's no interaction between tokens, so concatenating tokens from different requests gives the same per-token results.

**Q: What breaks if attention also ran on the flattened batch without per-sequence boundaries?**

Tokens would attend to other requests' tokens, mixing users' contexts. Outputs become wrong and one user's text can leak into another's answer.

**Q: FIFO on workload_8: why 435 steps?**

One request at a time; each request with m tokens takes m steps (1 prefill + m − 1 decodes). Total = 20 + 50 + 200 + 30 + 40 + 10 + 60 + 25 = 435.

**Q: [Interview] How can one forward pass contain requests at different stages and lengths?**

Flatten all tokens of all requests into one batch for token-wise operations (projections, MLPs, norms), and handle attention per sequence using sequence offsets, positions and a block-diagonal or paged causal structure. Orca called this selective batching; modern engines implement it with packed (ragged) batches and varlen or paged attention kernels.

Needs: B-W4-D3 (mid-batch behaviour)

Unblocks: B-W4-D6 (Week 4 milestone), A-W5-D1 (packed attention implements the per-sequence part of selective batching)

## B-W4-D5: Timestamps for latency, and aborts mid-batch

Week 4, day 5 · Must · learn 10 min, build 40 min

**Today's goal:** Let tests control the engine's clock, compute each request's TTFT, TPOT and end-to-end time, and check an abort doesn't disturb the others.

### Before you start

- The comparison is merged.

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
git switch -c b/w4d5-work
```

You should see:

```
Switched to a new branch 'b/w4d5-work'
```

### Step 1: Understand the idea (6 min)

**Which clock.** Python offers several:
- `time.time()` is wall-clock time. It can jump (NTP corrections, daylight saving), which makes it unsuitable for measuring durations.
- `time.monotonic()` never goes backwards: right for durations.
- `time.perf_counter()` is monotonic with the highest available resolution: right for short intervals like a single step.

Folio's engine uses `monotonic()` for request timestamps and `perf_counter()` for step durations.

**What to stamp on each Sequence:**
- `arrival_time`: when `add_request` was called (or given by the caller, so the load generator's arrival time can be passed through);
- `first_token_time`: when its first token was appended;
- `finish_time`: when it finished (any reason);
- per-step: the engine records each step's duration in its timeline entries.

From these, the engine-side metrics are:

```
ttft  = first_token_time − arrival_time
e2e   = finish_time − arrival_time
tpot  = (finish_time − first_token_time) / (num_output_tokens − 1)     (if > 1 token)
```

Track C's client-side numbers include network and HTTP overhead; the difference between the two views tells you where time goes.

**Testable time.** Real clocks make tests flaky. Give the engine a `clock` parameter (default `time.monotonic`). Tests pass a fake clock that advances by a fixed amount each step, so a TTFT of exactly 3 steps × 0.025 s can be asserted precisely.

**Aborts mid-batch.** Abort one of four running requests at step 10. On the next step, the others must decode normally, the aborted one must get its final `abort` output, its resources must be freed (`runner.free`), and its slot must be available to a waiting request. With the timeline from yesterday, the test can assert all of this by reading the step records.

### Step 2: Read (6 min)

Read: [time: Time access and conversions](https://docs.python.org/3/library/time.html#time.monotonic) by Python documentation (docs, checked 2026-11-29)

Under "Functions": the entries for `time.monotonic()`, `time.perf_counter()` and `time.time()` (read their notes on resolution and adjustments).

Look for:

- Why monotonic() can't go backwards and time() can.
- perf_counter()'s resolution and intended use for benchmarking.
- That only differences between monotonic/perf_counter values are meaningful.

### Step 3: Write the code (16 min)

#### File 1 of 1 (edit this file): `folio/engine/engine.py`

One clock for every timestamp, and a metrics function.

**1. A clock parameter** (lines 32–35)

```python
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.runner = runner
        self.clock = clock  # every timestamp comes from here, so tests can use a fake clock
```

- A function that returns the time. By default the real clock; tests pass a fake that only moves when told, so timings are exact.

**2. Arrival** (lines 53–53)

```python
        seq.arrival_time = self.clock() if arrival_time is None else arrival_time
```

- Stamped with the engine's clock, unless the caller gives an arrival time.

**3. Each step** (lines 68–68)

```python
        now = self.clock()
```

- One reading per step for first-token and finish times.

**4. Aborts** (lines 100–100)

```python
        seq.finish_time = self.clock()
```

- Same clock.

**5. `request_metrics`** (lines 122–129)

```python
def request_metrics(seq: Sequence) -> dict[str, float | None]:
    """Engine-side latency of one finished request, from its timestamps (None if undefined)."""
    ttft = seq.first_token_time - seq.arrival_time if seq.first_token_time is not None else None
    e2e = seq.finish_time - seq.arrival_time if seq.finish_time is not None else None
    tpot = None
    if seq.num_output_tokens >= 2 and seq.first_token_time is not None and seq.finish_time:
        tpot = (seq.finish_time - seq.first_token_time) / (seq.num_output_tokens - 1)
    return {"ttft_s": ttft, "e2e_s": e2e, "tpot_s": tpot}
```

- TTFT = first token − arrival; end-to-end = finish − arrival; TPOT = (finish − first token) ÷ (tokens − 1), undefined for a single token.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/engine/test_timing.py`

Exact timings with a fake clock.

**1. A fake clock and a ticking runner** (lines 1–31)

```python
import pytest

from folio.engine.engine import LLMEngine, request_metrics
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams


class FakeClock:
    """A clock that only moves when told to: timing tests become exact."""

    def __init__(self) -> None:
        self.t = 100.0

    def __call__(self) -> float:
        return self.t

    def tick(self, dt: float = 0.025) -> None:
        self.t += dt


class TickingRunner(FakeModelRunner):
    """Every forward pass takes exactly 25 ms of fake time."""

    def __init__(self, clock: FakeClock) -> None:
        super().__init__()
        self.clock = clock

    def execute(self, sched):
        self.clock.tick()
        return super().execute(sched)
```

- Each forward pass advances the clock by exactly 25 ms.

**2. Helpers** (lines 34–43)

```python
def make_engine(max_num_seqs: int = 4) -> LLMEngine:
    clock = FakeClock()
    return LLMEngine(TickingRunner(clock), scheduler=ContinuousScheduler(max_num_seqs), clock=clock)


def drain(engine: LLMEngine) -> list:
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    return outputs
```

- A continuous engine wired to the fake clock.

**3. Exact numbers** (lines 46–53)

```python
def test_ttft_and_tpot_exact():
    engine = make_engine()
    engine.add_request("r", [1, 2, 3], SamplingParams(max_tokens=5))
    drain(engine)
    m = request_metrics(engine.seqs["r"])
    assert m["ttft_s"] == pytest.approx(0.025)  # one prefill step
    assert m["e2e_s"] == pytest.approx(0.125)  # five steps
    assert m["tpot_s"] == pytest.approx(0.025)
```

- One prefill step to the first token (25 ms), five steps in total (125 ms), 25 ms per token.

**4. Waiting shows in TTFT** (lines 56–61)

```python
def test_queueing_shows_in_ttft():
    engine = make_engine(max_num_seqs=1)
    engine.add_request("first", [1], SamplingParams(max_tokens=10))
    engine.add_request("second", [1], SamplingParams(max_tokens=10))
    drain(engine)
    assert request_metrics(engine.seqs["second"])["ttft_s"] == pytest.approx(11 * 0.025)
```

- With one slot, the second request waits for the first's 10 steps: its TTFT is 11 steps.

**5. Abort one of four** (lines 64–75)

```python
def test_abort_one_of_four():
    engine = make_engine()
    for i in range(5):  # r4 waits for a free slot
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=30))
    for _ in range(10):
        engine.step()
    engine.abort("r2")
    outputs = drain(engine)
    finals = {o.request_id: o.finish_reason for o in outputs if o.finished}
    assert finals["r2"] == "abort"
    assert all(finals[r] == "length" for r in ("r0", "r1", "r3", "r4"))
    assert engine.timeline[10].kind == "P" and engine.timeline[10].request_ids == ("r4",)
```

- The others finish normally, and the waiting request takes the freed slot on the next step.

**6. One token, no TPOT** (lines 78–82)

```python
def test_metrics_none_for_single_token():
    engine = make_engine()
    engine.add_request("r", [1], SamplingParams(max_tokens=1))
    drain(engine)
    assert request_metrics(engine.seqs["r"])["tpot_s"] is None
```

- TPOT needs at least two tokens.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_timing.py -q
```

You should see:

```
4 passed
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

In `notes/b/W4D5.md`: why a fake clock makes timing tests reliable, and what TTFT includes besides prefill.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/engine.py
Untracked files:
  notes/b/W4D5.md
  tests/engine/test_timing.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py notes/b/W4D5.md tests/engine/test_timing.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): injectable clock and per-request latency metrics"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w4d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): injectable clock and per-request latency metrics (B-W4-D5)" --body "Adds an injectable clock to LLMEngine and request_metrics (TTFT/TPOT/E2E); exact timing and mid-batch abort tests."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which Python clock should timestamp request arrival and why?**

time.monotonic(): it never goes backwards, so durations computed from it are always valid. time.time() can jump with clock adjustments.

**Q: Why inject the clock instead of calling time.monotonic() directly?**

Tests can then control time exactly (advance it by a fixed amount per step), so latency assertions are deterministic instead of depending on how fast the CI machine runs.

**Q: What breaks in TPOT if first_token_time is stamped at arrival for requests that were queued?**

TTFT becomes zero and TPOT absorbs all the queueing time, so the metrics misattribute delay: the scheduler looks like it generates tokens slowly when it's actually admitting requests late.

**Q: Arrival 10.0 s, first token 10.4 s, finish 12.4 s, 101 tokens. TTFT, E2E, TPOT?**

TTFT 0.4 s; E2E 2.4 s; TPOT = 2.0 / 100 = 20 ms.

**Q: [Interview] How do you measure latency inside a serving engine reliably?**

Use a monotonic clock (never wall-clock time) for request timestamps (arrival, first token, finish) and a high-resolution counter for step durations; derive TTFT, TPOT and E2E per request. Make the clock injectable so tests can assert latencies exactly, and compare with client-side measurements to separate engine time from network/HTTP overhead.

Needs: B-W4-D3 (timeline)

## B-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4

Week 4, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 4 PR, run everything on `main`, and compare numbers as a team.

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

### Step 1: Read (8 min)

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release". Skip "Editing a release" and "Deleting a release".

Look for:

- How a release relates to a git tag.
- Writing release notes (and the auto-generate option).
- Attaching files (e.g. results JSON) to a release.

### Step 2: Merge the week and test it together (20 min)

**Week 4 milestone:** greedy output with the KV cache is token-identical to Hugging Face; continuous batching matches the simulator; the first benchmark numbers are in `results/`.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's cached runner and B's free hook before C's benchmark PR.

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

- **A:** the sampler, the cache-aware forward pass, and the evidence: token-identical to Hugging Face, and the speedup table.
- **B:** the simulator, continuous batching, the step timeline (show a few lines), and the comparison table.
- **C:** the metrics, open-loop arrivals, the results file, and the cache vs no-cache numbers through the API.

### Step 4: Review a teammate's work (10 min)

A reviews B's continuous scheduler, B reviews C's load generator, C reviews A's cached runner.

### Step 5: Check yourself

**Q: Which three numbers would you quote from Week 4?**

The KV-cache speedup (TPOT naive vs cached), continuous vs static on workload_8 (204 vs 260 steps; mean completion 74.0 vs 154.4), and the baseline TTFT/TPOT percentiles from the results files.

**Q: Why attach results files to a release instead of only pasting numbers in the notes?**

The files carry the full configuration and environment, so anyone can check how numbers were produced, recompute summaries or plot them later. Pasted numbers lose that context.

**Q: The real server still runs one sequence per forward pass even with the continuous scheduler. What does that limit, and which week fixes it?**

Decode steps don't share weight reads across sequences, so throughput barely improves with more concurrent users. Week 5's packed runner (A) runs all scheduled sequences in one forward pass.

**Q: Where in the code does a finished request's KV cache get freed?**

The engine calls runner.free(seq) on finish or abort (B-W4-D3); CachedRunner.free drops the request's ContiguousKVCache and sampler state (A-W4-D4).

Needs: A-W4-D5 (cache speedup), B-W4-D5 (timing and aborts), C-W4-D5 (baseline numbers)

Unblocks: B-W5-D1 (Week 5 starts from v0.4)
