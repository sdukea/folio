# Track B, week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Days: B-W3-D1 Why batch: measuring what one step costs, B-W3-D2 Static batching, and measuring its wasted slots, B-W3-D3 Packed inputs for a batch, and a token budget, B-W3-D4 Streaming real text without broken characters, B-W3-D5 Shared test fixtures, and static batching's numbers, B-W3-D6 Integration: your own model through the API, tag v0.3

## B-W3-D1: Why batch: measuring what one step costs

Week 3, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Measure how one decode step's time changes as more sequences share it, and write down why that makes batching worth it.

### Before you start

- Week 2 is merged and tagged v0.2.
- The weights are downloaded.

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
git switch -c b/w3d1-work
```

You should see:

```
Switched to a new branch 'b/w3d1-work'
```

### Step 1: Understand the idea (7 min)

**One forward pass, many sequences.** In a decode step each sequence contributes one token. Whether the batch holds 1 sequence or 16, the GPU (or CPU) must stream all of the model's weights from memory once: 0.99 GB in BF16 for Qwen2.5-0.5B. Each extra sequence adds only a little compute and its own small KV read. So the time per step barely grows with the batch, while the tokens produced per step grow linearly.

**Rough numbers.** On a T4 (320 GB/s), reading 0.99 GB takes ~3.1 ms. A batch of 16 decode tokens needs 16 GFLOP; at 65 TFLOPS that's 0.25 ms. The step is still memory-bound, so ~16× more tokens come out for nearly the same time. That's the whole reason serving systems batch.

**Where it stops helping.** Eventually compute catches up with memory traffic (intensity near the roofline's ridge, around 200 tokens per step on a T4), and each sequence's KV cache adds memory reads too. Beyond that, adding sequences slows every step. Somewhere between, there's a sweet spot, and memory, not compute, usually limits you first, because every sequence in the batch needs its KV cache resident.

**Today's experiment.** Use HF's model to time one decode-shaped forward pass (one new token per sequence, with a short prefix) for batch sizes 1, 2, 4, 8 and 16, and compute tokens per second for each. On a laptop CPU the curve is less flat than on a GPU, but the trend is visible. Write the numbers into `docs/design.md`. They justify everything the scheduler does next.

**What changes in the engine.** The engine already loops over `sched.seqs`. What's missing is a scheduler that puts more than one sequence in a `SchedulerOutput`, plus the rules for who joins and when. Tomorrow you build the simplest such rule, static batching.

### Step 2: Read (10 min)

Read: [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) by Cade Daniel et al. (Anyscale blog) (article, checked 2026-11-29)

Sections "The basics of LLM inference" and "LLM batching explained". Stop at "Naive batching / static batching".

Look for:

- Why LLM inference is memory-I/O bound rather than compute bound.
- How much GPU memory goes to the model vs the KV cache.
- Why batching improves throughput: loading parameters once for many inputs.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `docs/design.md`

You add a *Why batch* section with your table.

**1. Your measurements and what they mean** (lines 46–62)

```markdown
### Why batch

`scripts/batch_scaling.py` times one decode step (one new token for every sequence, with a
32-token KV cache) as the batch grows. Apple laptop GPU (MPS), FP16:

| Sequences per step | Step time | Tokens/s | Step time vs 1 sequence |
|---|---|---|---|
| 1 | 14.2 ms | 70 | 1.00× |
| 2 | 18.9 ms | 106 | 1.33× |
| 4 | 19.1 ms | 209 | 1.34× |
| 8 | 19.5 ms | 409 | 1.37× |
| 16 | 23.5 ms | 681 | 1.65× |

Sixteen sequences cost only 1.65× the time of one, so throughput rises almost 10×. A decode
step is dominated by reading the weights from memory, and that read is shared by the whole
batch. On the CPU (float32) the step time triples from 1 to 16 sequences, but throughput
still rises 5× (24 → 125 tokens/s).
```

- Use **your** numbers; these are from an Apple laptop GPU.
- The key fact: 16 sequences cost only 1.65× one sequence's time, because each step mostly reads the 494 M weights from memory, and that read is shared by the whole batch.
- Note what the CPU does too: step time grows more there, but throughput still rises.

#### File 2 of 2 (new file): `scripts/batch_scaling.py`

Times one decode step for batches of 1, 2, 4, 8 and 16 sequences, using Hugging Face's model and KV cache.

**1. Imports and settings** (lines 1–17)

```python
"""How does one decode step's time grow with the number of sequences in the batch?

Run: python scripts/batch_scaling.py [--device cpu|mps|cuda]
Uses Hugging Face's model with its KV cache, so it measures pure decode steps.
"""

from __future__ import annotations

import argparse
import copy
import statistics
import time

import torch
from transformers import AutoModelForCausalLM

MODEL = "models/Qwen2.5-0.5B-Instruct"
```

- `copy` duplicates the cache; `statistics.median` ignores the odd slow run.

**2. Device helpers** (lines 20–34)

```python
def pick_device(name: str | None) -> str:
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
```

- The same two helpers as `hf_baseline.py`: choose the fastest device, and wait for the GPU before reading the clock.

**3. `time_decode_step`** (lines 37–51)

```python
@torch.no_grad()
def time_decode_step(model, batch_size: int, device: str, prefix_len: int = 32, repeats: int = 7):
    """Median seconds for one forward pass producing one token for each of batch_size sequences."""
    prefix = torch.randint(0, 150_000, (batch_size, prefix_len), device=device)
    cache = model(prefix, use_cache=True).cache  # prefill: fill the KV cache once
    nxt = torch.randint(0, 150_000, (batch_size, 1), device=device)
    times = []
    for _ in range(repeats):
        step_cache = copy.deepcopy(cache)  # each repeat starts from the same 32-token cache
        sync(device)
        start = time.perf_counter()
        model(nxt, cache=step_cache, use_cache=True)  # one decode step
        sync(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)
```

- First a prefill fills the KV cache with 32 random tokens per sequence. `.cache` is the cache Hugging Face returns.
- Each repeat times **one** decode step: one new token for every sequence in the batch. `copy.deepcopy` gives every repeat the same starting cache, because a step adds to the cache.
- The median of 7 runs is a stable number even if one run is disturbed.

**4. Run every batch size** (lines 54–67)

```python
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    time_decode_step(model, 1, device)  # warm-up
    print(f"device: {device}\n{'batch':>5}  {'step ms':>8}  {'tokens/s':>9}  {'vs batch 1':>10}")
    base = None
    for batch in (1, 2, 4, 8, 16):
        t = time_decode_step(model, batch, device)
        base = base or t
        print(f"{batch:>5}  {t * 1000:>8.1f}  {batch / t:>9.0f}  {t / base:>9.2f}x")
```

- The first call is a warm-up and isn't printed.
- Tokens per second = sequences ÷ step time: the whole batch's speed.
- The last column shows how much slower a step got compared with one sequence.

**5. Run `main`** (lines 70–71)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

**1. Measure**

Takes about a minute each. Copy both tables into the design document.

```bash
python scripts/batch_scaling.py
python scripts/batch_scaling.py --device cpu
```

You should see:

```
device: mps
batch   step ms   tokens/s  vs batch 1
    1      14.2         70       1.00x
    2      18.9        106       1.33x
  ...
   16      23.5        681       1.65x
```

### Step 4: Save and share your work (12 min)

**1. Write your notes**

In `notes/b/W3D1.md`: why one decode step costs almost the same for 1 and 16 sequences on a GPU.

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
  notes/b/W3D1.md
  scripts/batch_scaling.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md notes/b/W3D1.md scripts/batch_scaling.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs(design): measure how decode step time grows with batch size"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w3d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs(design): measure how decode step time grows with batch size (B-W3-D1)" --body "Adds scripts/batch_scaling.py and a 'Why batch' section: on an Apple GPU, 16 sequences per step cost 1.65x one sequence, for ~10x throughput."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: What does every decode step have to read from memory, regardless of batch size?**

All of the model's weights (≈ 0.99 GB for Qwen2.5-0.5B in BF16), plus each sequence's KV cache.

**Q: Why does batching help decode much more than prefill?**

Decode processes one token per sequence, so the weight reads dominate and are wasted on a single token; batching shares them across many sequences. Prefill already processes hundreds of tokens per weight read, so it's compute-bound and gains little from more sequences.

**Q: What limits how large a decode batch can grow?**

Memory first: every sequence's KV cache must be resident (12,288 bytes per token). Beyond that, compute: once the step becomes compute-bound (around the roofline ridge), more sequences make each step slower.

**Q: Step time is 30 ms at batch 1 and 36 ms at batch 16. Tokens/s for each?**

Batch 1: 1 / 0.030 ≈ 33 tokens/s. Batch 16: 16 / 0.036 ≈ 444 tokens/s, about 13× more.

**Q: [Interview] Why do LLM serving systems batch requests?**

Decode is memory-bandwidth-bound: each step streams all weights for very little arithmetic. Batching many sequences into one step shares the weight traffic, so throughput grows nearly linearly with batch size until compute saturates or KV-cache memory runs out. That's why memory management of the KV cache, not FLOPs, usually caps throughput.

Needs: B-W2-D6 (Week 2 engine)

Unblocks: B-W3-D2 (static batching)

## B-W3-D2: Static batching, and measuring its wasted slots

Week 3, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Run requests in groups of four, measure how many batch slots sit idle, and let the engine take any scheduler.

### Before you start

- Yesterday's measurements are merged.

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
git switch -c b/w3d2-work
```

You should see:

```
Switched to a new branch 'b/w3d2-work'
```

### Step 1: Understand the idea (7 min)

**The rule.**
- If nothing is running: take up to `max_batch_size` requests from the front of the waiting queue. Their first step is one prefill for all of them.
- Then run decode steps for the batch until every member has finished.
- Only then admit the next group. Requests that arrive meanwhile wait, even though finished members' slots sit empty.

**The waste, concretely.** A batch of 4 requests wants 20, 50, 200 and 30 output tokens. The batch lives for 200 steps (the longest member), so it holds 4 × 200 = 800 slot-steps. Only 20 + 50 + 200 + 30 = 300 of them produce tokens: **62.5% wasted**. Worse, a request arriving at step 1 waits ~200 steps for its first token.

**Measuring it.** Define the **slot utilization** of a run as useful slot-steps ÷ (max_batch_size × steps), and wasted slots as the remainder. Track it in the scheduler. Every step adds `max_batch_size` to capacity and the number of sequences that actually produced a token to useful. This one number will compare static, continuous and later memory-aware scheduling on the same workload.

**Static batching in industry.** The Databricks post describes it alongside dynamic batching (wait briefly to fill a batch) and continuous batching. Static batching is reasonable for offline jobs where every request has the same length. It's poor for chat, where output lengths vary by 100×.

**Implementation shape.** `StaticBatchScheduler(max_batch_size)` keeps `waiting` (a deque) and `running` (a list). Finished sequences leave `running` immediately (the engine calls `finish(seq)`), but no new member joins until `running` is empty. It returns `SchedulerOutput` with `is_prefill=True` on the batch's first step (`num_batched_tokens` = sum of prompt lengths) and `False` afterwards (`num_batched_tokens` = number still running).

### Step 2: Read (8 min)

Read: [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) by Databricks (Megha Agarwal et al.) (article, checked 2026-11-29)

Sections "What batching techniques improve LLM inference throughput?" and "How does batch size affect MPT-7B throughput?".

Look for:

- The three batching styles: static, dynamic and continuous (in-flight).
- The throughput-vs-batch-size chart and where it flattens.
- Why static batching suits offline workloads but not interactive ones.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/engine/engine.py`

The engine now accepts a scheduler instead of always creating a FIFO one.

**1. Import the protocol** (lines 8–8)

```python
from folio.engine.scheduler import FIFOScheduler, Scheduler
```

- The `Scheduler` type for the new parameter.

**2. A scheduler parameter** (lines 23–32)

```python
    def __init__(
        self,
        runner: ModelRunner,
        detokenize: Callable[[list[int]], str] | None = None,
        *,
        scheduler: Scheduler | None = None,
    ) -> None:
        self.runner = runner
        self.detokenize = detokenize or placeholder_detokenize
        self.scheduler = scheduler or FIFOScheduler()
```

- The `*` makes everything after it keyword-only: you must write `scheduler=...`, which keeps calls readable.
- Without a scheduler, the engine still uses FIFO, so every existing test keeps working.

#### File 2 of 2 (edit this file): `folio/engine/scheduler.py`

You add a `Scheduler` protocol and the `StaticBatchScheduler`.

**1. New import** (lines 6–6)

```python
from typing import Protocol
```

- For the protocol below.

**2. What every scheduler provides** (lines 11–18)

```python
class Scheduler(Protocol):
    """What the engine needs from any scheduler."""

    def add(self, seq: Sequence) -> None: ...

    def schedule(self) -> SchedulerOutput | None: ...

    def finish(self, seq: Sequence) -> None: ...
```

- `add`, `schedule` and `finish`. The engine works with any class that has these three, so schedulers can be swapped.

**3. Settings, counters and `add`** (lines 50–64)

```python
class StaticBatchScheduler:
    """Run a group of up to max_batch_size requests until all of them finish, then the next group.

    Tracks how many batch slots did useful work, to show how much static batching wastes.
    """

    def __init__(self, max_batch_size: int = 4) -> None:
        self.max_batch_size = max_batch_size
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.capacity_slot_steps = 0  # max_batch_size slots offered in every step
        self.useful_slot_steps = 0  # slots that actually produced a token

    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)
```

- A **slot** is one place in the batch. Every step offers `max_batch_size` slots; `useful_slot_steps` counts the ones that produced a token.
- `add` queues a request, like FIFO.

**4. `schedule`: whole groups at a time** (lines 66–84)

```python
    def schedule(self) -> SchedulerOutput | None:
        if self.running:  # the group is still going: one decode step for everyone left
            out = SchedulerOutput(
                self.running[:], is_prefill=False, num_batched_tokens=len(self.running)
            )
        elif self.waiting:  # start the next group with one prefill step
            size = min(self.max_batch_size, len(self.waiting))
            group = [self.waiting.popleft() for _ in range(size)]
            for seq in group:
                seq.set_status(SequenceStatus.RUNNING)
            self.running = group
            out = SchedulerOutput(
                group[:], is_prefill=True, num_batched_tokens=sum(s.num_tokens for s in group)
            )
        else:
            return None
        self.capacity_slot_steps += self.max_batch_size
        self.useful_slot_steps += len(out.seqs)
        return out
```

- While any member of the group is running, everyone left gets a decode step. Finished members leave their slot empty.
- Only when the whole group is done does the next group start, with one prefill for all its prompts together.
- Every step adds `max_batch_size` to capacity and the number of sequences that ran to useful work.

**5. `finish` and utilization** (lines 86–97)

```python
    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)

    @property
    def utilization(self) -> float:
        """Useful slot-steps / offered slot-steps: 1.0 means no slot was ever idle."""
        return (
            self.useful_slot_steps / self.capacity_slot_steps if self.capacity_slot_steps else 0.0
        )
```

- `finish` removes a finished or aborted request from whichever queue holds it.
- Utilization = useful ÷ offered: 1.0 would mean no slot was ever idle.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_static.py`

The worked example from Step 1, plus the behaviours that make static batching wasteful.

**1. Helpers** (lines 1–17)

```python
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import StaticBatchScheduler
from folio.interfaces import SamplingParams


def make_engine(batch: int = 4):
    runner, sched = FakeModelRunner(), StaticBatchScheduler(max_batch_size=batch)
    return LLMEngine(runner, scheduler=sched), runner, sched


def run(engine) -> int:
    steps = 0
    while engine.has_unfinished():
        engine.step()
        steps += 1
    return steps
```

- `run` steps until done and counts the steps.

**2. The worked example** (lines 20–25)

```python
def test_static_example_utilization():
    engine, _, sched = make_engine()
    for i, m in enumerate([20, 50, 200, 30]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    assert run(engine) == 200  # the group lasts as long as its longest request
    assert sched.utilization == 300 / 800
```

- Requests needing 20, 50, 200 and 30 tokens take 200 steps together: 300 useful slot-steps of 800 offered, 37.5%.

**3. Latecomers wait** (lines 28–36)

```python
def test_late_arrival_waits():
    engine, runner, _ = make_engine()
    for i, m in enumerate([20, 50, 200, 30]):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=m))
    engine.step()
    engine.add_request("r4", [1], SamplingParams(max_tokens=1))
    run(engine)
    first_r4 = next(i for i, s in enumerate(runner.history) if s.seqs[0].request_id == "r4")
    assert first_r4 + 1 == 201  # r4 starts only after the whole first group
```

- A request arriving after step 1 can't join: its first token comes on step 201.

**4. Prefill and group order** (lines 39–54)

```python
def test_batch_prefill_tokens():
    engine, runner, _ = make_engine()
    for i, n in enumerate([3, 5, 7]):
        engine.add_request(f"r{i}", list(range(n)), SamplingParams(max_tokens=2))
    engine.step()
    first = runner.history[0]
    assert first.is_prefill and first.num_batched_tokens == 15 and len(first.seqs) == 3


def test_group_order():
    engine, runner, _ = make_engine()
    for i in range(8):
        engine.add_request(f"r{i}", [1], SamplingParams(max_tokens=2))
    run(engine)
    prefills = [[s.request_id for s in sched.seqs] for sched in runner.history if sched.is_prefill]
    assert prefills == [["r0", "r1", "r2", "r3"], ["r4", "r5", "r6", "r7"]]
```

- One prefill holds all three prompts (3 + 5 + 7 = 15 tokens); eight requests form groups r0–r3 and r4–r7.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_static.py -q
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

In `notes/b/W3D2.md`: the utilization of static batching on the worked example, and what causes the waste.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/engine.py
  modified:   folio/engine/scheduler.py
Untracked files:
  notes/b/W3D2.md
  tests/engine/test_static.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/scheduler.py notes/b/W3D2.md tests/engine/test_static.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add static batching with a slot-utilization metric"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w3d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add static batching with a slot-utilization metric (B-W3-D2)" --body "Adds a Scheduler protocol, StaticBatchScheduler with slot utilization, and LLMEngine(scheduler=...); the 20/50/200/30 example is 37.5% utilized."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: When does a static batch admit new requests?**

Only when every member of the current batch has finished.

**Q: Why is static batching especially bad for chat workloads?**

Chat output lengths vary enormously (a few tokens to hundreds). A batch lives as long as its longest member, so most slots sit idle and new users wait for the whole batch, giving high TTFT and low utilization.

**Q: What would break in the utilization metric if finished sequences stayed in `running` until the batch ended?**

They'd be scheduled for decode steps they don't need (producing extra tokens or errors), and each would be counted as a useful slot, overstating utilization.

**Q: Batch of 4 with max_tokens 10, 10, 10, 10. Utilization?**

40 useful / (4 × 10) = 100%. Static batching is only efficient when lengths are equal.

**Q: [Interview] What's wrong with static batching for LLM serving?**

A batch runs until its longest sequence finishes, so slots of early-finishing sequences sit idle and newly arrived requests wait for the entire batch. With highly variable output lengths this wastes most of the batch capacity and inflates time-to-first-token; continuous batching fixes both by re-forming the batch every step.

Needs: B-W3-D1 (why batch)

Unblocks: B-W3-D3 (prefill/decode SchedulerOutputs for batches), C-W5-D3 (static vs continuous benchmark)

## B-W3-D3: Packed inputs for a batch, and a token budget

Week 3, day 3 · Must · learn 20 min, build 38 min

**Today's goal:** Define exactly which token ids and positions a batched step sends to the model, and cap how many tokens one step may hold.

### Before you start

- Static batching is merged.
- Ask A to review today's input format: their runner must match it.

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
git switch -c b/w3d3-work
```

You should see:

```
Switched to a new branch 'b/w3d3-work'
```

### Step 1: Understand the idea (7 min)

**Two kinds of step.**
- **Prefill step:** each scheduled sequence contributes all of its not-yet-processed tokens (its whole prompt, or prompt + earlier output after a preemption). `num_batched_tokens` = the sum of those lengths.
- **Decode step:** each scheduled sequence contributes exactly one token, the last one it generated. `num_batched_tokens` = number of sequences.

**Why keep them separate.** Mixing a 500-token prefill with 30 one-token decodes in one forward pass is possible (Sarathi-Serve's chunked prefill does it) but complicates the runner and the attention masks. Folio, like nano-vllm, runs a step as *either* prefill *or* decode. nano-vllm's `schedule()` tries prefills first: if anything can be prefilled, that step is a prefill; otherwise everyone running decodes.

**What the runner derives from it.** Given `SchedulerOutput(seqs, is_prefill, num_batched_tokens)`, Track A's runner (Week 5) builds a packed batch:
- prefill: `input_ids` = concatenation of each sequence's prompt tokens; `positions` = 0…len−1 for each sequence;
- decode: `input_ids` = each sequence's last token; `positions` = its current length − 1.

Both are 1-D vectors of length `num_batched_tokens`, so the runner never pads. Today you write `make_inputs(sched)` in the engine package as the reference implementation, used by tests and by the fake runner. Track A's real runner must produce exactly the same tensors.

**A limit per step.** nano-vllm also caps the work per step with `max_num_batched_tokens` and `max_num_seqs`. Add both as scheduler parameters now; a static batch respects `max_num_seqs` (= its batch size) and refuses to start a group whose total prompt length exceeds `max_num_batched_tokens`. Week 5 makes the token budget central.

**Invariants to check every step:** `num_batched_tokens == len(input_ids) == len(positions)`; decode steps have exactly one token per sequence; a sequence never appears twice in one step.

### Step 2: Read (10 min)

Read: [nano-vllm: Scheduler.schedule](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L25-L73) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `scheduler.py` lines 25–73 (`schedule`): the prefill loop (lines 29–54) and the decode loop (lines 56–73).

Look for:

- The prefill loop: admit from `waiting` while under `max_num_seqs` and `max_num_batched_tokens`.
- The early return: if anything was prefilled, the whole step is a prefill step.
- The decode loop: one token per running sequence.

### Step 3: Write the code (20 min)

#### File 1 of 2 (new file): `folio/engine/inputs.py`

The contract with Track A for batched steps: all sequences' tokens back to back in one flat list.

**1. Imports** (lines 1–10)

```python
"""How a step's sequences become one flat batch of model inputs.

Track A's runner must build exactly these input ids and positions (as tensors).
"""

from __future__ import annotations

from dataclasses import dataclass

from folio.interfaces import SchedulerOutput
```

- A plain dataclass describes the four lists.

**2. `StepInputs`** (lines 13–18)

```python
@dataclass
class StepInputs:
    input_ids: list[int]  # every token processed this step, all sequences back to back
    positions: list[int]  # each token's position in its own sequence
    seq_lens: list[int]  # each sequence's length after this step
    query_lens: list[int]  # tokens each sequence contributes this step
```

- `input_ids` and `positions` have one entry per token processed this step.
- `seq_lens` and `query_lens` have one entry per sequence: how long it is now, and how many tokens it adds this step. Week 5's batched attention needs both.

**3. `make_inputs`** (lines 21–37)

```python
def make_inputs(sched: SchedulerOutput) -> StepInputs:
    ids, positions, seq_lens, query_lens = [], [], [], []
    for seq in sched.seqs:
        if sched.is_prefill:
            tokens = seq.all_token_ids  # the prompt (plus earlier output, after a preemption)
            ids += tokens
            positions += range(len(tokens))
            query_lens.append(len(tokens))
            seq_lens.append(len(tokens))
        else:  # decode: only the newest token goes in; the rest is (soon) in the KV cache
            ids.append(seq.all_token_ids[-1])
            positions.append(seq.num_tokens - 1)
            query_lens.append(1)
            seq_lens.append(seq.num_tokens)
    if len(ids) != sched.num_batched_tokens:
        raise ValueError(f"{len(ids)} tokens built, scheduler said {sched.num_batched_tokens}")
    return StepInputs(ids, positions, seq_lens, query_lens)
```

- Prefill: every token of every prompt, with positions restarting at 0 for each sequence.
- Decode: one token per sequence (its newest), at position length − 1. The earlier tokens are already in the KV cache.
- A mismatch with the scheduler's count is a bug, so it raises.

#### File 2 of 2 (edit this file): `folio/engine/scheduler.py`

The static scheduler gets a token budget.

**1. The budget setting** (lines 56–58)

```python
    def __init__(self, max_batch_size: int = 4, max_num_batched_tokens: int = 4096) -> None:
        self.max_batch_size = max_batch_size
        self.max_num_batched_tokens = max_num_batched_tokens  # the most tokens one step may hold
```

- `max_num_batched_tokens` caps the tokens in one step. Long prompts make prefill steps huge; the cap keeps any one step from taking too long.

**2. Group building moves into a method** (lines 73–73)

```python
            group = self._next_group()
```

- The rule got more complex, so it gets its own method.

**3. `_next_group`: seats and tokens** (lines 86–99)

```python
    def _next_group(self) -> list[Sequence]:
        """Take waiting requests in order while both the seat and the token budget allow.

        The first request is always taken, even if its prompt alone exceeds the budget,
        so a long prompt can never be stuck forever.
        """
        group, tokens = [], 0
        while self.waiting and len(group) < self.max_batch_size:
            n = self.waiting[0].num_tokens
            if group and tokens + n > self.max_num_batched_tokens:
                break
            group.append(self.waiting.popleft())
            tokens += n
        return group
```

- Take waiting requests in order while there's a seat **and** their prompts fit in the budget.
- The first request is always taken, even if its prompt alone is over budget, so a long prompt can never wait forever.

### Step 4: Test it (12 min)

#### File 1 of 2 (edit this file): `tests/engine/helpers.py`

You add `check_step`, rules every scheduled step must follow.

**1. Imports** (lines 8–9)

```python
from folio.engine.inputs import make_inputs
from folio.interfaces import RequestOutput, SchedulerOutput, SequenceStatus
```

- The inputs builder and the step type.

**2. `check_step`** (lines 40–49)

```python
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
```

- Builds the inputs the model would receive and checks them: the token count matches, prefill positions restart at 0 for every sequence, and every decode step adds exactly one token per sequence at its last position.

#### File 2 of 2 (new file): `tests/engine/test_inputs.py`

The input format, the budget, and the rules checked on every step of a full run.

**1. A helper** (lines 1–13)

```python
from helpers import check_step

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.inputs import make_inputs
from folio.engine.scheduler import StaticBatchScheduler
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams())
    seq.set_status(SequenceStatus.RUNNING)
    return seq
```

- `running` makes a sequence that's already RUNNING.

**2. Prefill and decode inputs** (lines 16–31)

```python
def test_prefill_inputs():
    a, b = running("a", [1, 2, 3]), running("b", [4, 5])
    inputs = make_inputs(SchedulerOutput([a, b], is_prefill=True, num_batched_tokens=5))
    assert inputs.input_ids == [1, 2, 3, 4, 5]
    assert inputs.positions == [0, 1, 2, 0, 1]
    assert inputs.query_lens == [3, 2] and inputs.seq_lens == [3, 2]


def test_decode_inputs():
    a, b = running("a", [1, 2, 3]), running("b", [4, 5])
    a.append_token(7)
    b.append_token(9)
    inputs = make_inputs(SchedulerOutput([a, b], is_prefill=False, num_batched_tokens=2))
    assert inputs.input_ids == [7, 9]
    assert inputs.positions == [3, 2]  # the newest token's position in its own sequence
    assert inputs.seq_lens == [4, 3] and inputs.query_lens == [1, 1]
```

- Two prompts packed back to back; then their two newest tokens at positions 3 and 2.

**3. The budget** (lines 34–42)

```python
def test_token_budget():
    runner = FakeModelRunner()
    engine = LLMEngine(runner, scheduler=StaticBatchScheduler(4, max_num_batched_tokens=6))
    for i, n in enumerate([4, 3, 2]):
        engine.add_request(f"r{i}", list(range(1, n + 1)), SamplingParams(max_tokens=1))
    engine.step()
    assert [s.request_id for s in runner.history[0].seqs] == ["r0"]  # 4 + 3 > 6
    engine.step()
    assert [s.request_id for s in runner.history[1].seqs] == ["r1", "r2"]  # 3 + 2 fits
```

- Prompts of 4, 3 and 2 tokens with a budget of 6: the first group holds only the 4-token prompt, the next holds 3 + 2.

**4. Checking every step** (lines 45–60)

```python
class CheckingRunner(FakeModelRunner):
    """Checks every step's inputs before producing tokens, exactly as the model would see them."""

    def execute(self, sched):
        check_step(sched)
        return super().execute(sched)


def test_step_invariants():
    runner = CheckingRunner()
    engine = LLMEngine(runner, scheduler=StaticBatchScheduler(4))
    for i, m in enumerate([3, 5, 2, 4, 6, 1]):
        engine.add_request(f"r{i}", list(range(1, i + 3)), SamplingParams(max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    assert len(runner.history) == 5 + 6  # group 1 lasts 5 steps, group 2 lasts 6
```

- A runner that runs `check_step` on each step **before** producing tokens, when the sequences are exactly as the model would see them.
- The last line checks the step count: the first group lasts 5 steps, the second 6.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_inputs.py -q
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

In `notes/b/W3D3.md`: write out `input_ids` and `positions` for a prefill of prompts [5, 6, 7] and [8, 9], then the next decode step.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/scheduler.py
  modified:   tests/engine/helpers.py
Untracked files:
  folio/engine/inputs.py
  notes/b/W3D3.md
  tests/engine/test_inputs.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/scheduler.py tests/engine/helpers.py folio/engine/inputs.py notes/b/W3D3.md tests/engine/test_inputs.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): build packed step inputs and cap tokens per step"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w3d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): build packed step inputs and cap tokens per step (B-W3-D3)" --body "Adds make_inputs/StepInputs (the packed batch format for Track A), a token budget for the static scheduler, and per-step invariant checks."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What are num_batched_tokens for a prefill of prompts of lengths 10, 20, 30, and for the following decode step?**

Prefill: 60. Decode: 3 (one per sequence).

**Q: Why does Folio run prefill and decode in separate steps?**

It keeps each step's inputs and attention pattern simple (whole prompts with causal masks, or one query token per sequence), which keeps the runner and the paged-attention code manageable. Mixing them (chunked prefill) improves latency under load; it's designed, not built (B-W8-D3).

**Q: What breaks if decode positions were taken as `num_output_tokens` instead of `num_tokens − 1`?**

Positions would ignore the prompt length, so RoPE rotates the new token as if it were near the start of the text. Outputs become wrong (and stop matching HF) as soon as the KV cache is used.

**Q: Sequence with a 12-token prompt has generated 5 tokens. In the next decode step, what position does it contribute?**

num_tokens − 1 = 17 − 1 = 16.

**Q: [Interview] How do serving engines batch sequences of different lengths without padding?**

They pack (concatenate) all tokens of all sequences into one 1-D batch, with per-token positions and per-sequence lengths (cumulative offsets) describing where each sequence starts. Attention uses those offsets to keep sequences separate. Prefill steps contribute each sequence's prompt; decode steps contribute one token per sequence.

Needs: B-W3-D2 (static scheduler)

Unblocks: A-W5-D1 (A's packed runner must reproduce make_inputs exactly)

## B-W3-D4: Streaming real text without broken characters

Week 3, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Turn generated tokens into text one token at a time, waiting when a character spans several tokens, and use it in the engine.

### Before you start

- Packed inputs are merged.
- The tokenizer files are downloaded (`bash scripts/download_data.sh`).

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
git switch -c b/w3d4-work
```

You should see:

```
Switched to a new branch 'b/w3d4-work'
```

### Step 1: Understand the idea (7 min)

**The problem, with real ids.** Qwen2.5's tokenizer is byte-level BPE: tokens are sequences of *bytes*, not characters. An emoji is 4 bytes in UTF-8, and BPE may split them across tokens. For `"Folio 🚀 serves 多用户"`:

| ids | decoded one at a time |
|---|---|
| 37, 72167 | `F`, `olio` |
| 11162, 248, 222 | &#xFFFD; &#xFFFD; &#xFFFD; (each shows the replacement character; the space + 🚀's 4 bytes, split over 3 tokens) |
| 17045 | ` serves` |
| 40666, 248 | &#xFFFD; &#xFFFD; (the space + 多 split over 2 tokens) |
| 20002 | `用户` |

Decoding token by token and concatenating would stream "F olio &#xFFFD;&#xFFFD;&#xFFFD;  serves &#xFFFD;&#xFFFD;用户": garbage. (&#xFFFD;, U+FFFD, is what the decoder emits for incomplete byte sequences.)

**The fix: decode windows, emit the new suffix.** Keep two offsets into the output ids:
- `prefix_offset`: start of a small window of already-emitted tokens (for context);
- `read_offset`: end of what's been emitted.

After appending a token:

```
prefix_text = decode(ids[prefix_offset:read_offset])
new_text    = decode(ids[prefix_offset:])
if new_text ends with "\ufffd":       # bytes still incomplete: wait for more tokens
    return ""
delta = new_text[len(prefix_text):]
prefix_offset, read_offset = read_offset, len(ids)
return delta
```

For the 🚀 tokens: after 11162 and 248 the window still ends in U+FFFD (&#xFFFD;), so nothing is emitted. After 222 the bytes complete and the delta is ` 🚀`. Decoding a small window instead of the whole output each time keeps the cost constant per token. vLLM's detokenizer uses this prefix/read-offset scheme.

**Invariant:** joining every delta must equal `decode(all output ids)`, and no delta may contain `\ufffd` unless the model really produced invalid bytes at the end.

**Where it plugs in.** `LLMEngine` gets an `IncrementalDetokenizer` per sequence. `RequestOutput.delta_text` is what it returns, and Track B's stop-string checker (W2-D4) consumes those deltas.

### Step 2: Read (6 min)

Read: [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) by Andrej Karpathy (YouTube) (video, checked 2026-11-29)

00:42:47–00:48:21: chapter "decoding tokens to strings". Stop at "encoding strings to tokens".

Look for:

- Why decoding arbitrary token sequences can produce invalid UTF-8.
- `errors="replace"` and where the replacement character &#xFFFD; comes from.
- That tokens are byte strings, not characters.

### Step 3: Write the code (20 min)

#### File 1 of 2 (new file): `folio/engine/detok.py`

One `IncrementalDetokenizer` per request.

**1. The replacement character** (lines 1–5)

```python
"""Stream text token by token without ever sending half a character."""

from __future__ import annotations

REPLACEMENT = "�"  # what decode() shows for bytes that aren't a complete character yet
```

- Decoding the first byte of a 4-byte emoji gives `\ufffd` (shown as �): "not a complete character yet".

**2. The setup** (lines 8–20)

```python
class IncrementalDetokenizer:
    """Turns one request's tokens into text deltas.

    Some characters (emoji, Chinese) span several tokens. Decoding a partial character gives
    the replacement mark, so we wait until the character is complete. Decoding a few tokens of
    context, not just the newest one, also keeps leading spaces right.
    """

    def __init__(self, tokenizer, prompt_ids: list[int] | None = None, window: int = 5) -> None:
        self.tok = tokenizer
        self.ids: list[int] = list(prompt_ids[-window:]) if prompt_ids else []  # some context
        self.prefix_offset = 0  # start of the context already turned into text
        self.read_offset = len(self.ids)  # end of the text already returned
```

- Keeps the last few prompt tokens as context: some tokenizers decode a token differently depending on what's before it (spaces especially).
- Two positions in the token list: `prefix_offset` (start of the text window) and `read_offset` (end of what's been returned).

**3. Decoding** (lines 22–23)

```python
    def _decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)
```

- `skip_special_tokens=True` drops markers like `<|im_end|>`, so they never reach the user.

**4. `add`: one token in, new text out** (lines 25–35)

```python
    def add(self, token_id: int) -> str:
        """Append one generated token; return the newly completed text (possibly empty)."""
        self.ids.append(token_id)
        prefix_text = self._decode(self.ids[self.prefix_offset : self.read_offset])
        new_text = self._decode(self.ids[self.prefix_offset :])
        if new_text.endswith(REPLACEMENT):
            return ""  # a character is still incomplete: wait for more tokens
        delta = new_text[len(prefix_text) :]
        self.prefix_offset = self.read_offset
        self.read_offset = len(self.ids)
        return delta
```

- Decode the window without and with the new token. If the result ends with �, a character is still incomplete: return nothing and wait.
- Otherwise the new text is everything after the old text, and both offsets move forward.
- For the rocket emoji (three tokens), the first two calls return "" and the third returns " 🚀".

#### File 2 of 2 (edit this file): `folio/engine/engine.py`

When given a tokenizer, the engine streams real text.

**1. Import** (lines 8–8)

```python
from folio.engine.detok import IncrementalDetokenizer
```

- The new class.

**2. A tokenizer parameter** (lines 30–30)

```python
        tokenizer=None,
```

- Optional: without one, the placeholder text from Week 2 is used, so the fake-model tests are unchanged.

**3. Remember it** (lines 34–34)

```python
        self.tokenizer = tokenizer  # if given, real text is streamed instead of placeholders
```

- Stored for creating detokenizers.

**4. One detokenizer per request** (lines 39–39)

```python
        self._detoks: dict[str, IncrementalDetokenizer] = {}
```

- Kept beside the stop checkers.

**5. Created with each request** (lines 53–54)

```python
        if self.tokenizer is not None:
            self._detoks[request_id] = IncrementalDetokenizer(self.tokenizer, seq.prompt_token_ids)
```

- Given the prompt ids, for context.

**6. Used in every step** (lines 71–72)

```python
            token_text = self._token_text(seq, token)
            text, finish = checker.update(token, token_text, seq.num_output_tokens)
```

- The stop checker now receives real text.

**7. `_token_text`** (lines 95–97)

```python
    def _token_text(self, seq: Sequence, token: int) -> str:
        detok = self._detoks.get(seq.request_id)
        return detok.add(token) if detok else self.detokenize([token])
```

- Real text if there's a detokenizer, the placeholder otherwise.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/engine/test_detok.py`

Emoji, Chinese, end tokens, context, and the engine end to end, with the real tokenizer.

**1. Setup** (lines 1–21)

```python
from pathlib import Path

import pytest

from folio.engine.detok import REPLACEMENT, IncrementalDetokenizer
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
pytestmark = pytest.mark.skipif(
    not (MODEL_DIR / "tokenizer.json").exists(), reason="tokenizer files not downloaded"
)
SENTENCE = [37, 72167, 11162, 248, 222, 17045, 40666, 248, 20002]  # "Folio 🚀 serves 多用户"


@pytest.fixture(scope="module")
def tok():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(MODEL_DIR)
```

- The whole file is skipped if the tokenizer files aren't downloaded (as on CI). `SENTENCE` is "Folio 🚀 serves 多用户" as Qwen's token ids.

**2. Multi-token characters** (lines 24–33)

```python
def test_emoji_waits_for_complete_bytes(tok):
    detok = IncrementalDetokenizer(tok)
    assert [detok.add(i) for i in [11162, 248, 222]] == ["", "", " 🚀"]


def test_join_equals_full_decode(tok):
    detok = IncrementalDetokenizer(tok)
    deltas = [detok.add(i) for i in SENTENCE]
    assert "".join(deltas) == "Folio 🚀 serves 多用户"
    assert not any(REPLACEMENT in d for d in deltas)
```

- The emoji arrives in three tokens; nothing is sent until it's complete, and no delta ever contains �.

**3. End tokens and context** (lines 36–43)

```python
def test_eos_emits_nothing(tok):
    detok = IncrementalDetokenizer(tok, prompt_ids=[9707])
    assert detok.add(151645) == ""


def test_prompt_context(tok):
    detok = IncrementalDetokenizer(tok, prompt_ids=[9707])  # "Hello"
    assert detok.add(1879) == " world"
```

- The end token produces no text; with "Hello" as context, token 1879 is " world" with its space.

**4. Through the engine** (lines 46–57)

```python
def test_engine_streams_real_text(tok):
    class ScriptedRunner(FakeModelRunner):
        def execute(self, sched):
            super().execute(sched)
            return [SENTENCE[seq.num_output_tokens] for seq in sched.seqs]

    engine = LLMEngine(ScriptedRunner(), tokenizer=tok)
    engine.add_request("r", [9707], SamplingParams(max_tokens=len(SENTENCE)))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    assert "".join(o.delta_text for o in outputs) == "Folio 🚀 serves 多用户"
```

- A scripted runner emits the sentence's tokens; the engine's deltas join to the exact sentence.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_detok.py -q
```

You should see:

```
5 passed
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

In `notes/b/W3D4.md`: why decoding tokens one at a time can produce broken characters, and how the offsets fix it.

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
  folio/engine/detok.py
  notes/b/W3D4.md
  tests/engine/test_detok.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/detok.py notes/b/W3D4.md tests/engine/test_detok.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): stream real text with an incremental detokenizer"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w3d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): stream real text with an incremental detokenizer (B-W3-D4)" --body "Adds IncrementalDetokenizer (waits for complete characters, keeps context for spaces) and LLMEngine(tokenizer=...) for real text streaming."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How many Qwen2.5 tokens does " 🚀" take in the explainer's sentence, and what do they decode to individually?**

Three (11162, 248, 222); each decodes to the replacement character "&#xFFFD;" on its own.

**Q: Why decode a small window instead of the whole output every time?**

Decoding the whole output each step costs time proportional to its length, so streaming gets slower as answers grow. A fixed window keeps per-token work constant while still giving the context needed for correct spacing and multi-token characters.

**Q: What breaks in the stop-string checker if deltas can contain partial-character garbage?**

Its text no longer equals the real output, so stop strings containing those characters aren't found, and garbage characters are streamed to the user.

**Q: Ids 40666, 248, 20002 arrive one at a time. What are the deltas?**

"" (incomplete bytes), " 多", "用户".

**Q: [Interview] How do you stream text from a byte-level BPE model without emitting broken characters?**

Keep a small window of recent token ids and two offsets. After each new token, decode the window with and without the new tokens and emit only the newly added suffix, but hold it back while the decoded text ends in the Unicode replacement character, which means a multi-byte character is incomplete. Concatenated deltas then equal the full decode.

Needs: B-W2-D4 (stop checker consumes deltas)

Unblocks: C-W3-D5 (the real-model server streams clean text)

## B-W3-D5: Shared test fixtures, and static batching's numbers

Week 3, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Move shared test setup into fixtures, pin static batching's numbers on an eight-request workload, and run every lifecycle test under both schedulers.

### Before you start

- The detokenizer is merged.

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
git switch -c b/w3d5-work
```

You should see:

```
Switched to a new branch 'b/w3d5-work'
```

### Step 1: Understand the idea (7 min)

**Fixtures: setup you request by name.** A fixture is a function marked `@pytest.fixture` that builds something tests need. A test receives it just by naming a parameter:

```python
@pytest.fixture
def fake_runner():
    return FakeModelRunner()

def test_something(fake_runner):     # pytest calls fake_runner() and passes the result
    ...
```

Fixtures can request other fixtures, run cleanup after a `yield`, and be shared across files from `conftest.py`. That's exactly what a growing engine test suite needs: one definition of "an engine with static batching and a fake runner", reused everywhere.

**The benchmark workload, fixed forever.** Define a fixture `workload_8` with 8 requests: max_tokens **[20, 50, 200, 30, 40, 10, 60, 25]**, all arriving at once, prompts of 4 tokens, batch size (max_num_seqs) 4. Every scheduler from now on is measured on it.

**Static batching's numbers on it** (computed with the rules from W3-D2):
- group 1 (20, 50, 200, 30) runs 200 steps; group 2 (40, 10, 60, 25) runs 60 steps → **260 steps in total**;
- completion steps: 20, 50, 200, 30, 240, 210, 260, 225 → **mean 154.4**;
- utilization: 435 useful slot-steps of 1,040 → **41.8%**.

(Useful slot-steps: 20 + 50 + 200 + 30 + 40 + 10 + 60 + 25 = 435; capacity 4 × 260 = 1,040.)

Pin these numbers in a test. When Week 4's continuous scheduler runs the same fixture, the comparison is automatic. (For reference, continuous batching with Folio's prefill-first rule finishes in 204 steps with a mean completion of 74.0.)

**Why the mean completion step matters.** It's a proxy for average latency that doesn't depend on hardware: one step ≈ one forward pass. Later, Track C turns steps into seconds with real timings.

**Parametrize across schedulers.** Write the core lifecycle tests once with `@pytest.fixture(params=["fifo", "static"])`, so every scheduler must pass every scenario. Continuous batching joins the list next week.

### Step 2: Read (10 min)

Read: [How to use fixtures](https://docs.pytest.org/en/stable/how-to/fixtures.html) by pytest documentation (docs, checked 2026-11-29)

Sections "“Requesting” fixtures" (with "Quick example"), "Fixtures can request other fixtures", "Fixtures are reusable" and "A test/fixture can request more than one fixture at a time".

Look for:

- How a test requests a fixture by naming it as a parameter.
- Fixtures requesting other fixtures (an engine fixture using a runner fixture).
- Each test gets a fresh fixture value (no shared state between tests).

### Step 3: Write the code (20 min)

#### File 1 of 1 (new file): `tests/engine/conftest.py`

pytest loads `conftest.py` automatically; its fixtures are available to every test in the folder without importing.

**1. Imports and the workload** (lines 1–10)

```python
"""Fixtures shared by every engine test. pytest finds this file automatically."""

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import FIFOScheduler, StaticBatchScheduler
from folio.interfaces import SamplingParams

MAX_TOKENS_8 = [20, 50, 200, 30, 40, 10, 60, 25]  # eight requests of very different lengths
```

- Eight requests with very different lengths: the situation where static batching wastes the most.

**2. The schedulers to compare** (lines 12–15)

```python
SCHEDULERS = {
    "fifo": FIFOScheduler,
    "static": lambda: StaticBatchScheduler(max_batch_size=4),
}
```

- Names mapped to functions that build a fresh scheduler.

**3. Fixtures** (lines 18–38)

```python
@pytest.fixture
def fake_runner() -> FakeModelRunner:
    return FakeModelRunner()


@pytest.fixture
def workload_8() -> list[tuple[str, list[int], SamplingParams]]:
    return [
        (f"r{i}", [1, 2, 3, 4], SamplingParams(max_tokens=m)) for i, m in enumerate(MAX_TOKENS_8)
    ]


@pytest.fixture(params=sorted(SCHEDULERS))
def make_scheduler(request):
    """Each test using this runs twice: once per scheduler."""
    return SCHEDULERS[request.param]


@pytest.fixture
def engine(fake_runner, make_scheduler) -> LLMEngine:
    return LLMEngine(fake_runner, scheduler=make_scheduler())
```

- `workload_8` builds the eight requests.
- `params=sorted(SCHEDULERS)` makes `make_scheduler` a **parametrized fixture**: any test that uses it runs once per scheduler, automatically.
- `engine` combines the two for tests that just need an engine.

### Step 4: Test it (14 min)

#### File 1 of 2 (edit this file): `tests/engine/test_lifecycle.py`

Every Week 2 lifecycle scenario now runs for both schedulers.

**1. Using the fixture** (lines 42–44)

```python
def test_lifecycle(sc: Scenario, make_scheduler):
    runner = FakeModelRunner(eos_after={"r": sc.eos_after} if sc.eos_after else None)
    engine = LLMEngine(runner, scheduler=make_scheduler())
```

- Asking for `make_scheduler` is all it takes: 7 scenarios × 2 schedulers = 14 test runs.

#### File 2 of 2 (new file): `tests/engine/test_workload8.py`

Pins the numbers you'll compare continuous batching against next week.

**1. Measuring a run** (lines 1–16)

```python
from folio.engine.engine import LLMEngine
from folio.engine.scheduler import FIFOScheduler, StaticBatchScheduler


def run_and_measure(engine: LLMEngine, workload) -> dict:
    """Run the workload; return total steps and the step on which each request finished."""
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    steps, done_at = 0, {}
    while engine.has_unfinished():
        steps += 1
        for out in engine.step():
            if out.finished:
                done_at[out.request_id] = steps
    completion = [done_at[rid] for rid, _, _ in workload]
    return {"steps": steps, "completion": completion, "mean": sum(completion) / len(completion)}
```

- Records the step on which each request finished; their average is the mean completion time, a stand-in for latency.

**2. Static batching** (lines 19–25)

```python
def test_static_workload8_numbers(fake_runner, workload_8):
    sched = StaticBatchScheduler(max_batch_size=4)
    result = run_and_measure(LLMEngine(fake_runner, scheduler=sched), workload_8)
    assert result["steps"] == 260  # 200 (first group's longest) + 60 (second group's)
    assert result["completion"] == [20, 50, 200, 30, 240, 210, 260, 225]
    assert result["mean"] == 154.375
    assert round(sched.utilization, 4) == 0.4183  # 435 useful of 1,040 slot-steps
```

- 260 steps: the first group lasts 200 (its longest request), the second 60.
- Mean completion 154.375 steps, and only 41.8% of slots did useful work.

**3. One at a time** (lines 28–31)

```python
def test_fifo_workload8_numbers(fake_runner, workload_8):
    result = run_and_measure(LLMEngine(fake_runner, scheduler=FIFOScheduler()), workload_8)
    assert result["steps"] == 435  # one at a time: the sum of all max_tokens
    assert result["mean"] == 274.375
```

- 435 steps (every token in sequence) and a mean completion of 274.375 steps: much worse.

**1. Run today's tests**

The whole engine test folder, including both schedulers.

```bash
pytest tests/engine -q
```

You should see:

```
62 passed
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

In `notes/b/W3D5.md`: static batching's numbers on workload_8, and what you expect continuous batching to improve.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   tests/engine/test_lifecycle.py
Untracked files:
  notes/b/W3D5.md
  tests/engine/conftest.py
  tests/engine/test_workload8.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add tests/engine/test_lifecycle.py notes/b/W3D5.md tests/engine/conftest.py tests/engine/test_workload8.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(engine): shared fixtures, workload_8 numbers, lifecycle for both schedulers"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w3d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(engine): shared fixtures, workload_8 numbers, lifecycle for both schedulers (B-W3-D5)" --body "Adds engine fixtures (workload_8, parametrized make_scheduler), pins static batching (260 steps, mean 154.375, 41.8% utilization) and runs lifecycle tests for FIFO and static."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How does a test receive a fixture's value?**

By naming the fixture as a parameter; pytest calls the fixture function and passes the result.

**Q: Why pin scheduler metrics on a fixed workload instead of only testing correctness?**

Correct schedulers can still be inefficient. A fixed workload with pinned numbers (steps, mean completion, utilization) turns performance into a regression test: any change that makes scheduling worse fails, and improvements are measured on equal terms.

**Q: What breaks if the workload fixture returned the same SamplingParams object list shared across tests and a test mutated it?**

Later tests would see modified requests, giving order-dependent, flaky results. Fixtures return fresh objects per test by default, which prevents this (and SamplingParams is frozen anyway).

**Q: Why is static batching's mean completion step (154.4) so much worse than continuous's (74.0) on workload_8?**

Requests r4–r7 can't start until the 200-token r2 finishes, so they all complete after step 200 even though they're short. Continuous batching starts each of them as soon as any slot frees up.

**Q: [Interview] How do you make performance claims about a scheduler reproducible?**

Fix a workload (lengths, arrival times, seed) and measure hardware-independent metrics, such as total steps, mean or percentile completion step and slot utilization, in tests. Then every scheduler variant is compared on identical input, and regressions show up in CI before any GPU benchmark.

Needs: B-W3-D3 (step inputs and limits)

Unblocks: B-W4-D4 (continuous batching is measured on workload_8)

## B-W3-D6: Integration: your own model through the API, tag v0.3

Week 3, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model.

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

Read: [Pro Git, 3.6 Git Branching: Rebasing](https://git-scm.com/book/en/v2/Git-Branching-Rebasing) by Scott Chacon and Ben Straub (git-scm.com) (docs, checked 2026-11-29)

Sections "The Basic Rebase", "The Perils of Rebasing" and "Rebase vs. Merge". Skip "More Interesting Rebases" and "Rebase When You Rebase".

Look for:

- What `git rebase main` does to your branch's commits.
- The one rule: don't rebase commits others have based work on.
- Why the team uses squash-merge and linear history on main.

### Step 2: Merge the week and test it together (20 min)

**Week 3 milestone:** A's model matches Hugging Face token for token; B's static batching works with pinned numbers; C's server streams the real model's answers through the OpenAI API.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's runner and B's detokenizer before C's real-model server.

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

- **A:** the full model, the layer-by-layer comparison with Hugging Face (show the table), and greedy generation matching token for token.
- **B:** why batching works (show your table), static batching's wasted slots, the packed input format, and the detokenizer.
- **C:** the async bridge (one owner, `to_thread`), the lifespan, the ShareGPT loader, and a live demo: your own model answering through the API.

### Step 4: Review a teammate's work (10 min)

A reviews C's real-model server PR, B reviews A's runner PR, C reviews B's detokenizer PR.

### Step 5: Check yourself

**Q: Which three tracks' code runs when a chat request hits the real-model server?**

C (API, bridge), B (engine, scheduler, detokenizer, stop checks) and A (Qwen2 model and NoCacheRunner).

**Q: Why is rebasing a shared branch dangerous, but rebasing your own feature branch fine?**

Rebasing rewrites commits. If others built on the old commits, their history no longer matches and they must untangle it. Your own unpublished (or solo) feature branch has no dependants, so rewriting it before merging is safe.

**Q: What would make this week's integration fail even though every track's own tests pass?**

Mismatched assumptions at the interfaces: e.g. the runner returning tokens in a different order than sched.seqs, the engine expecting a tokenizer method C's code doesn't pass, or C's code expecting RequestOutput fields B doesn't set. The integration run catches these.

**Q: Why is the real-model server so slow this week, and which day fixes it?**

No KV cache: every token recomputes the whole sequence. A-W4-D2 to D4 add the cache; Week 5 adds batching in the real runner.

Needs: A-W3-D5 (NoCacheRunner), B-W3-D5 (static batching), C-W3-D5 (real model via the API)

Unblocks: B-W4-D1 (Week 4 starts from v0.3)
