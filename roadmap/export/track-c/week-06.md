# Track C, week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Days: C-W6-D1 Benchmark methodology: active benchmarking and a written protocol, C-W6-D2 Measuring memory: CUDA, MPS and process RSS, C-W6-D3 Repeats, variance and confidence intervals, C-W6-D4 Official runs on Colab/Kaggle: the benchmark notebook, C-W6-D5 Goodput and SLO attainment, C-W6-D6 Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

## C-W6-D1: Benchmark methodology: active benchmarking and a written protocol

Week 6, day 1 · Must · learn 15 min, build 40 min

**Today's goal:** Write down the rules every official number follows, add repeats to the benchmark, and record the exact commit in every results file.

### Before you start

- Week 5 is merged and tagged v0.5.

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
git switch -c c/w6d1-work
```

You should see:

```
Switched to a new branch 'c/w6d1-work'
```

### Step 1: Understand the idea (7 min)

**Passive vs active benchmarking** (Brendan Gregg). A *passive* benchmark is fire-and-forget: run the tool, copy the number. The problem: you don't know what limited it. Maybe the client was the bottleneck, maybe the machine was swapping, maybe a background update ate the CPU. *Active* benchmarking means watching the system during the run (CPU and GPU utilization, memory, the engine's own stats) and explaining the result before you believe it.

**For Folio, active means:**
- watch `/v1/engine/stats` (batch size, waiting queue) and `nvidia-smi` or Activity Monitor during the run;
- check the load generator isn't the bottleneck (its CPU should be low; requests should go out on schedule);
- sanity-check results against expectations: tokens/s ≈ batch size ÷ step time; TTFT ≈ queueing + prefill time.

**The protocol (`docs/benchmarking.md`)**, every official run must follow it:
1. **Hardware fixed**: official numbers on one GPU type (Colab/Kaggle T4); laptop numbers are labelled as such.
2. **Software pinned**: commit hash, torch and transformers versions recorded (environment capture does this).
3. **Workload fixed**: dataset, sample size n, seed, max-tokens cap, arrival process and rate.
4. **Warm-up**: ≥ 3 requests (or 30 s) before measuring; not recorded.
5. **Idle machine**: no other heavy processes; server idle between runs (C-W5-D2's `wait_idle`).
6. **Sample size**: n ≥ 200 for any p99 claim; smaller runs report p50/p90 only.
7. **Repeats**: ≥ 3 repeats per configuration; report mean and spread (C-W6-D3).
8. **One change at a time**: every comparison changes exactly one variable.
9. **Everything recorded**: config, server config, environment, workload stats, raw records.
10. **Sanity checks**: zero failed requests (or explained); results consistent with the active observations.

**Today's code.** `bench.run` gains `--repeats` (run the same configuration N times, each with its own results file plus an aggregate, C-W6-D3 adds the statistics) and makes `--warmup 3` the default. Gregg's "Problem Checklist" becomes the protocol's checklist section.

### Step 2: Read (8 min)

Read: [Active Benchmarking](https://www.brendangregg.com/activebenchmarking.html) by Brendan Gregg (article, checked 2026-11-29)

Sections "Summary", "Passive Benchmarking", "Active Benchmarking" and "Problem Checklist".

Look for:

- The list of things that go wrong with passive benchmarks.
- What active benchmarking asks you to do during the run.
- The problem checklist: reuse it as Folio's protocol checklist.

### Step 3: Write the code (24 min)

#### File 1 of 3 (new file): `docs/benchmarking.md`

The protocol. A and B review it, so the whole team agrees on what counts as a result.

**1. Official vs informal** (lines 1–6)

```markdown
# Folio benchmark protocol

Official numbers (the ones in the README, the charts and the resume) follow every rule below.
Anything measured another way is labelled **informal**.

## Rules
```

- One sentence that decides what may appear in the README and on the resume.

**2. The 10 rules** (lines 8–29)

```markdown
1. **Hardware.** Official runs use one NVIDIA T4 (16 GB) on Colab or Kaggle. Laptop numbers are
   informal and labelled with the device ("Apple laptop GPU"). `environment.device_name` in every
   results file records which it was.
2. **Software.** Every results file records the exact commit (`config.git_commit`). A commit
   ending in `-dirty` had uncommitted changes and can't be official.
3. **Server settings.** The server is started with explicit flags and the run records them
   (`config.server`, from `GET /v1/engine/config`). Change one setting at a time between runs.
4. **Model and precision.** Qwen2.5-0.5B-Instruct, float16 on the GPU (float32 on CPU). Changing
   either is a different experiment, never a footnote.
5. **Workload.** ShareGPT prompts (or the BurstGPT trace) with a fixed `--seed`; output capped
   by `--max-tokens-cap`, recorded in the results file. Compared runs use the same workload.
6. **Arrivals.** Open-loop: requests are sent on a schedule (Poisson or the trace) whether or not
   earlier ones finished. Closed-loop runs hide queueing and are informal.
7. **Warm-up.** 3 requests are sent and discarded first (`--warmup 3`, the default): the first
   requests pay one-off costs such as GPU kernel compilation.
8. **Repeats.** Every official point is run 3 times (`--repeats 3`) and reported as a mean with
   a 95% confidence interval. A point whose repeats vary by more than 10% is re-run.
9. **Idle start.** Each run starts with the server idle (the sweep waits on
   `GET /v1/engine/stats`) and nothing else heavy running on the machine.
10. **Everything is kept.** Summary files are committed under `results/`; charts are rebuilt only
    from those files (`python -m folio.bench.plots`). A number that isn't in a results file
    isn't reported.
```

- Each rule names the flag or file that enforces it, so following the protocol is checkable, not a matter of memory.
- The ones people skip most: one change at a time (3), open-loop arrivals (6), warm-up (7) and repeats (8).

**3. The checklist** (lines 31–38)

```markdown
## Pre-run checklist

- [ ] On the commit you mean to measure, with no uncommitted changes (`git status` is clean)
- [ ] The machine is otherwise idle: no other GPU or CPU-heavy processes (`nvidia-smi`, `top`)
- [ ] The server is started with the intended flags; `curl localhost:8000/v1/engine/config` agrees
- [ ] `curl localhost:8000/v1/engine/stats` shows nothing running or waiting
- [ ] The results folder doesn't already hold a file with this name (or you mean to replace it)
- [ ] You know what result you expect, so a surprising one gets investigated, not published
```

- Six things to confirm before pressing enter. The last one (know what you expect) is what turns a surprising number into an investigation instead of a headline.

**4. Active benchmarking** (lines 40–55)

```markdown
## Watching a run (active benchmarking)

Don't start a run and walk away: watch it, so you know what the numbers actually measured.

- **Engine stats** (`watch -n1 curl -s localhost:8000/v1/engine/stats`): `running` should rise
  to `--max-num-seqs` under load. If `waiting` keeps growing, the server is past its capacity
  and latency will climb for the rest of the run.
- **GPU** (`nvidia-smi -l 1`, or Activity Monitor's GPU history on a Mac): utilization should be
  high during a heavy run. Low utilization with long queues means the bottleneck is elsewhere
  (CPU, Python overhead, the load generator).
- **The load generator's CPU** (`top`): if it's near 100%, it can't send on schedule and the
  run measures the client, not the server.
- **Server log**: errors or restarts make the run invalid.

Write down anything odd next to the result. Brendan Gregg's *active benchmarking* is the idea:
measure, and at the same time find out *why* the number is what it is.
```

- What to watch while a run is going and what each signal means. A benchmark you didn't watch is a number you can't explain.

#### File 2 of 3 (edit this file): `folio/bench/env.py`

Which code produced a number.

**1. Import** (lines 11–11)

```python
import subprocess
```

- To run `git`.

**2. `git_commit`** (lines 47–61)

```python
def git_commit() -> str | None:
    """The commit being benchmarked, with "-dirty" if files have uncommitted changes.

    None outside a git repository, so results can still be written (e.g. from a copied folder).
    """
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, timeout=5, check=True
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    return head + ("-dirty" if status.strip() else "")
```

- `git rev-parse HEAD` is the current commit; a non-empty `git status --porcelain` means uncommitted changes, marked `-dirty`.
- Any failure (no git, not a repository, a hang past 5 seconds) gives `None` rather than stopping the benchmark.

#### File 3 of 3 (edit this file): `folio/bench/run.py`

Repeats and the commit.

**1. Import** (lines 17–17)

```python
from folio.bench.env import git_commit
```

- The new function.

**2. `--repeats`** (lines 37–37)

```python
    ap.add_argument("--repeats", type=int, default=1, help="run N times: <name>-r1.json, ...")
```

- Default 1, so existing commands behave as before.

**3. The repeat loop** (lines 66–74)

```python
    config["git_commit"] = git_commit()  # the exact code that produced these numbers
    paths = []
    for r in range(1, args.repeats + 1):  # same workload and arrival times every repeat
        records, duration = asyncio.run(
            run_with_arrivals(args.base_url, payloads, times, transport=transport)
        )
        name = args.name if args.repeats == 1 else f"{args.name}-r{r}"
        paths.append(write_results(name, config, records, duration, workload, args.out_dir))
    return paths[-1]
```

- The commit goes into the config shared by every repeat.
- Each repeat sends the same payloads at the same times, so the only difference between them is noise. Files are named `<name>-r1.json`, `-r2`, …

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/bench/test_repeats.py`

Repeats and the commit, against the in-process fake server.

**1. A helper** (lines 1–18)

```python
import re

import httpx

from folio.bench.env import git_commit
from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def bench(tmp_path, *extra: str):
    args = parse_args(
        ["--name", "x", "--synthetic", "--n", "5", "--rate", "inf", "--out-dir", str(tmp_path)]
        + list(extra)
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    return run(args, transport=httpx.ASGITransport(app=app))
```

- Five synthetic requests at once against the fake app.

**2. Three files** (lines 21–24)

```python
def test_repeats_write_files(tmp_path):
    bench(tmp_path, "--repeats", "3")
    for r in (1, 2, 3):
        assert read_results(tmp_path / f"x-r{r}.json")["summary"]["completed"] == 5
```

- `--repeats 3` writes `x-r1`, `x-r2`, `x-r3`, each with 5 completed.

**3. The commit** (lines 27–30)

```python
def test_git_commit_recorded(tmp_path):
    commit = read_results(bench(tmp_path))["config"]["git_commit"]
    assert commit == git_commit()  # the tests run inside the repository
    assert re.fullmatch(r"[0-9a-f]{40}(-dirty)?", commit)
```

- 40 hex characters, optionally `-dirty`, and the same as `git_commit()` gives.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_repeats.py -q
```

You should see:

```
2 passed
```

**2. Watch one run**

While it runs, watch `curl -s localhost:8000/v1/engine/stats` and Activity Monitor (or `nvidia-smi` on Colab), as the protocol describes. Write what you saw in your notes; don't commit this result.

Mac:

```bash
python -m folio.server --device mps --runner batched
python -m folio.bench.run --name protocol-check --n 20 --rate 1
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner batched
python -m folio.bench.run --name protocol-check --n 20 --rate 1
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

In `notes/c/W6D1.md`: what you saw while watching a run, and one thing in it that surprised you.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/env.py
  modified:   folio/bench/run.py
Untracked files:
  docs/benchmarking.md
  notes/c/W6D1.md
  tests/bench/test_repeats.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/env.py folio/bench/run.py docs/benchmarking.md notes/c/W6D1.md tests/bench/test_repeats.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): a written benchmark protocol, --repeats, and the git commit in every result"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w6d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): a written benchmark protocol, --repeats, and the git commit in every result (C-W6-D1)" --body "Adds docs/benchmarking.md (10 rules, pre-run checklist, active benchmarking), bench.run --repeats, and config.git_commit in every results file."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Name four things the protocol fixes for every official run.**

Hardware (one GPU type), software versions (commit, torch, transformers), workload (dataset, n, seed, cap, arrivals, rate) and procedure (warm-up, idle machine, repeats).

**Q: Why watch the system during a benchmark instead of just reading the final numbers?**

The number alone doesn't say what limited it. Watching reveals whether the server, the GPU, the client or something unrelated was the bottleneck, so you can trust (or reject) the result and explain it.

**Q: What breaks if results don't record the git commit?**

Numbers can't be tied to the code that produced them; after later changes nobody knows whether a regression is real or from a different version.

**Q: A run reports 400 tokens/s, but engine stats showed batch size 1 and step time 25 ms. Plausible?**

No: batch 1 at 25 ms/step gives about 40 tokens/s. Something's wrong (token counting, the time window, or which server was measured); investigate before using the number.

**Q: [Interview] How do you make performance measurements trustworthy?**

Follow a written protocol: fixed hardware and pinned software, a fixed workload and seed, warm-up, an idle machine, enough samples for the percentiles you report, repeats with variance, one change at a time, and full configuration recorded with results. Benchmark actively: observe the system during runs and sanity-check numbers against expectations before believing them.

Needs: C-W5-D2 (sweeps and wait_idle)

Unblocks: C-W6-D3 (statistics across repeats)

## C-W6-D2: Measuring memory: CUDA, MPS and process RSS

Week 6, day 2 · Must · learn 10 min, build 42 min

**Today's goal:** Measure the server's memory while a benchmark runs (GPU memory where there is one, process memory everywhere) and save the peak with every result.

### Before you start

- The protocol is merged.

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
git switch -c c/w6d2-work
```

You should see:

```
Switched to a new branch 'c/w6d2-work'
```

### Step 1: Understand the idea (5 min)

**Three kinds of memory, three tools.**
- **CUDA GPU memory (Colab/Kaggle):** PyTorch's caching allocator tracks what it hands out. `torch.cuda.memory_allocated()` is memory held by live tensors; `torch.cuda.memory_reserved()` is what the allocator has taken from the GPU (allocated + cached free space); `torch.cuda.max_memory_allocated()` is the peak since the last `torch.cuda.reset_peak_memory_stats()`. `nvidia-smi` shows more than `reserved`: it includes the CUDA context (often a few hundred MB) that PyTorch doesn't count.
- **Apple MPS:** `torch.mps.current_allocated_memory()` and `torch.mps.driver_allocated_memory()`.
- **CPU:** the process's resident set size (RSS), from `psutil.Process().memory_info().rss`. It includes the Python interpreter, libraries and the model weights when running on CPU.

**Which number answers Folio's questions?** For "does the engine stay under the cap?", use what PyTorch allocates (`max_memory_allocated` on CUDA): that's what Folio's budget controls (weights + KV pool + activations). Report the CUDA context and `reserved` separately so readers see the full picture.

**Sampling peaks.** Peak counters exist on CUDA; elsewhere you sample. A small background thread samples every 50 ms and keeps the maximum. The server owns the monitor (it measures the *server's* memory, not the benchmark client's):

```
POST /v1/engine/memory/reset   → resets peaks (called by bench.run at the start)
GET  /v1/engine/memory         → {"device": "cuda", "allocated": …, "reserved": …,
                                   "peak_allocated": …, "rss": …, "peak_rss": …}
```

bench.run fetches it at the end of a run and stores it under `memory` in the results file.

**Known pitfalls.** `torch.cuda.memory_allocated()` only counts the current device; RSS can include memory the OS hasn't reclaimed; the first CUDA call creates the context, so measure after warm-up. psutil's README (today's reading) shows the basic process-memory calls.

### Step 2: Read (5 min)

Read: [psutil: README](https://github.com/giampaolo/psutil#example-usages) by Giampaolo Rodola (GitHub) (docs, checked 2026-11-29)

Section "Example usages" (the CPU, memory and process-management examples, including `Process.memory_info()`).

Look for:

- `psutil.virtual_memory()` for the whole machine.
- `Process().memory_info()` and the `rss` field for one process.
- Getting the current process with `psutil.Process()`.

### Step 3: Write the code (24 min)

#### File 1 of 5 (new file): `folio/bench/memory.py`

The monitor.

**1. Imports** (lines 1–11)

```python
"""Measure the server's memory: GPU memory on CUDA or MPS, and the process's RSS everywhere.

A background thread samples RSS every 50 ms and keeps the peak; CUDA keeps its own exact peak.
"""

from __future__ import annotations

import threading

import psutil
import torch
```

- `threading` for the background sampler, `psutil` for RSS, `torch` for GPU memory.

**2. `detect_device`** (lines 14–19)

```python
def detect_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

- CUDA, then Apple's MPS, then CPU.

**3. Setup** (lines 22–29)

```python
class MemoryMonitor:
    def __init__(self, interval_s: float = 0.05) -> None:
        self.interval_s = interval_s
        self.proc = psutil.Process()  # this process: the server, when started in its lifespan
        self.device = detect_device()
        self._peak_rss = self.proc.memory_info().rss
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
```

- RSS (resident set size) is the memory the process actually occupies in RAM.

**4. Sampling in the background** (lines 31–36)

```python
    def _sample(self) -> None:
        self._peak_rss = max(self._peak_rss, self.proc.memory_info().rss)

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):  # wait() returns True once stop() is called
            self._sample()
```

- `_run` loops in its own thread, sampling every 50 ms and keeping the maximum.
- `self._stop.wait(interval)` both sleeps and notices `stop()` at once, unlike `time.sleep`.

**5. `start` and `stop`** (lines 38–46)

```python
    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join()
```

- `daemon=True` means a forgotten thread can't keep the server process alive.

**6. `reset`** (lines 48–53)

```python
    def reset(self) -> None:
        """Start measuring peaks from now. RSS may not shrink after Python frees memory, so the
        peak restarts at the current RSS, not at zero."""
        self._peak_rss = self.proc.memory_info().rss
        if self.device == "cuda":
            torch.cuda.reset_peak_memory_stats()
```

- Python doesn't always give freed memory back to the system, so the peak restarts at the current RSS, not 0. CUDA keeps its own exact peak, reset here too.

**7. `snapshot`** (lines 55–74)

```python
    def snapshot(self) -> dict[str, int | str | None]:
        """Current and peak numbers, in bytes."""
        self._sample()
        out: dict[str, int | str | None] = {
            "device": self.device,
            "rss": self.proc.memory_info().rss,
            "peak_rss": self._peak_rss,
        }
        if self.device == "cuda":
            out.update(
                allocated=torch.cuda.memory_allocated(),  # tensors alive right now
                reserved=torch.cuda.memory_reserved(),  # what PyTorch holds from the driver
                peak_allocated=torch.cuda.max_memory_allocated(),
            )
        elif self.device == "mps":
            out.update(
                allocated=torch.mps.current_allocated_memory(),
                driver=torch.mps.driver_allocated_memory(),
            )
        return out
```

- Always the device, RSS and peak RSS.
- CUDA adds what tensors use now, what PyTorch has reserved from the driver, and the exact peak. MPS adds the two numbers Apple's backend reports.

#### File 2 of 5 (edit this file): `folio/bench/results.py`

Results files gain a `memory` section.

**1. The parameter** (lines 23–23)

```python
    memory: dict | None = None,
```

- Optional, so old callers still work.

**2. Saved** (lines 35–35)

```python
        "memory": memory or {},  # the server's memory during the run, if it reports it
```

- Empty if the server doesn't report memory.

#### File 3 of 5 (edit this file): `folio/bench/run.py`

Each repeat resets the peak first and records it after.

**1. Reset** (lines 69–69)

```python
        server_memory(args.base_url, transport, reset=True)  # peaks count from here
```

- So the peak belongs to this repeat only.

**2. Read** (lines 73–73)

```python
        memory = server_memory(args.base_url, transport)
```

- Right after the last request finishes.

**3. Saved** (lines 75–75)

```python
        paths.append(write_results(name, config, records, duration, workload, args.out_dir, memory))
```

- Passed to the results file.

**4. `server_memory`** (lines 90–111)

```python
def server_memory(base_url: str, transport=None, reset: bool = False) -> dict:
    """The server's memory snapshot (reset=True restarts its peaks first); {} if unsupported."""

    async def call() -> dict:
        async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
            if reset:
                r = await client.post("/v1/engine/memory/reset")
            else:
                r = await client.get("/v1/engine/memory")
            return r.json() if r.status_code == 200 else {}

    return asyncio.run(call())


def main(argv: list[str] | None = None) -> Path:
    path = run(parse_args(argv))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
```

- One GET or POST; `{}` from a server without the endpoints.

#### File 4 of 5 (edit this file): `folio/server/app.py`

The server runs a monitor and serves it.

**1. Import** (lines 12–12)

```python
from folio.bench.memory import MemoryMonitor
```

- The monitor.

**2. Started with the server** (lines 52–52)

```python
        app.state.memory.start()
```

- In the lifespan, before the engine starts…

**3. Stopped with the server** (lines 60–60)

```python
            app.state.memory.stop()
```

- …and stopped after it.

**4. Created with the app** (lines 64–64)

```python
    app.state.memory = MemoryMonitor()
```

- Stored on `app.state` like the engine.

**5. `GET /v1/engine/memory`** (lines 83–86)

```python
    @app.get("/v1/engine/memory")
    async def engine_memory() -> dict:
        """The server's memory now and at its peak since the last reset, in bytes."""
        return app.state.memory.snapshot()
```

- The snapshot as JSON.

**6. `POST /v1/engine/memory/reset`** (lines 88–92)

```python
    @app.post("/v1/engine/memory/reset")
    async def engine_memory_reset() -> dict:
        """Start a new peak measurement: a benchmark calls this before it starts."""
        app.state.memory.reset()
        return app.state.memory.snapshot()
```

- POST because it changes something: the start of the peak measurement.

#### File 5 of 5 (edit this file): `pyproject.toml`

A new dependency.

**1. `psutil`** (lines 21–21)

```toml
    "psutil",
```

- Reads a process's memory on Linux, macOS and Windows alike.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_memory.py`

The monitor really sees memory.

**1. 100 MB** (lines 1–28)

```python
import time

import httpx
import torch
from fastapi.testclient import TestClient

from folio.bench.memory import MemoryMonitor
from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

MB = 1024 * 1024


def test_peak_rss_rises_and_reset_lowers_it():
    monitor = MemoryMonitor(interval_s=0.01)
    monitor.start()
    before = monitor.snapshot()["peak_rss"]
    big = torch.ones(25_000_000)  # 100 MB of float32
    time.sleep(0.05)  # let the sampling thread see it
    peak = monitor.snapshot()["peak_rss"]
    del big
    monitor.reset()
    after = monitor.snapshot()["peak_rss"]
    monitor.stop()
    assert peak - before >= 90 * MB
    assert after < peak
```

- A 100 MB tensor raises the peak by at least 90 MB; after deleting it and resetting, the peak is lower.

**2. Endpoints** (lines 31–35)

```python
def test_memory_endpoints():
    with TestClient(create_app(fake=True)) as client:
        snap = client.get("/v1/engine/memory").json()
        assert snap["device"] in ("cpu", "mps", "cuda") and snap["peak_rss"] > 0
        assert client.post("/v1/engine/memory/reset").status_code == 200
```

- Both answer, with a known device and a peak.

**3. In the results** (lines 38–44)

```python
def test_results_have_memory(tmp_path):
    args = parse_args(
        ["--name", "m", "--synthetic", "--n", "3", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    path = run(args, transport=httpx.ASGITransport(app=app))
    assert read_results(path)["memory"]["peak_rss"] > 0
```

- A benchmark against the fake app saves a peak RSS.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_memory.py -q
```

You should see:

```
3 passed
```

**2. Reinstall**

Installs `psutil`. Do this before running the tests.

```bash
uv pip install -e ".[dev]"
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

In `notes/c/W6D2.md`: why RSS may stay high after a big tensor is freed.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/results.py
  modified:   folio/bench/run.py
  modified:   folio/server/app.py
  modified:   pyproject.toml
Untracked files:
  folio/bench/memory.py
  notes/c/W6D2.md
  tests/bench/test_memory.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/results.py folio/bench/run.py folio/server/app.py pyproject.toml folio/bench/memory.py notes/c/W6D2.md tests/bench/test_memory.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): measure server memory (CUDA, MPS, RSS) and record it with every result"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w6d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): measure server memory (CUDA, MPS, RSS) and record it with every result (C-W6-D2)" --body "Adds MemoryMonitor (RSS peak thread; CUDA and MPS numbers), GET /v1/engine/memory and POST /reset, and a memory section in every results file."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Difference between torch.cuda.memory_allocated and memory_reserved?**

allocated: memory held by live tensors; reserved: what PyTorch's caching allocator has taken from the GPU, including cached free blocks (≥ allocated).

**Q: Why must the server, not the benchmark client, measure memory?**

Folio's claims are about the engine's memory (weights, KV pool, activations) in the server process. The client's memory is unrelated and would measure the wrong process.

**Q: What breaks if peaks aren't reset between runs?**

The peak from an earlier, larger run carries over, so later runs report the wrong (too high) peak and memory comparisons become meaningless.

**Q: nvidia-smi shows 2.6 GB; torch reports 2.1 GB reserved. Where's the rest?**

Mostly the CUDA context (driver and kernels), which PyTorch's allocator doesn't track, plus other processes on the GPU if any.

**Q: [Interview] How do you measure GPU memory usage of a PyTorch service accurately?**

Use PyTorch's allocator stats: memory_allocated (live tensors), memory_reserved (allocator cache) and max_memory_allocated with reset_peak_memory_stats between runs; note that nvidia-smi also includes the CUDA context. Measure inside the serving process after warm-up, sample or use peak counters, and record results alongside performance numbers.

Needs: C-W3-D3 (lifespan)

Unblocks: C-W7-D1 (memory-cap experiment uses measured peaks), B-W7-D4 (cap invariant checked against measured memory), A-W7-D5 (memory measurement methods)

## C-W6-D3: Repeats, variance and confidence intervals

Week 6, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Turn repeated runs into a mean with a 95% confidence interval, flag noisy points, and draw error bars on the progression chart.

### Before you start

- Memory measurement is merged.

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
git switch -c c/w6d3-work
```

You should see:

```
Switched to a new branch 'c/w6d3-work'
```

### Step 1: Understand the idea (7 min)

**Run-to-run variation.** Even with identical settings, results vary: CPU frequency scaling, background processes, thermal throttling, Python's garbage collector, network jitter. A single run can't tell a real 5% improvement from noise.

**Summarize repeats.** For a metric measured in *n* repeats (e.g. TTFT p50 from each of 3 runs):
- **mean** x̄ = Σxᵢ / n (`statistics.fmean`);
- **sample standard deviation** s (`statistics.stdev`, which divides by n − 1);
- **coefficient of variation** CV = s / x̄: noise relative to size.

**A 95% confidence interval** for the mean: `x̄ ± t × s / √n`, where *t* comes from Student's t-distribution with n − 1 degrees of freedom. With few repeats, t is large:

| repeats n | t (95%) |
|---|---|
| 3 | 4.303 |
| 5 | 2.776 |
| 10 | 2.262 |

Example: TTFT p50 over 3 runs = 0.82, 0.88, 0.85 s → x̄ = 0.850, s = 0.030, CI = 0.850 ± 4.303 × 0.030 / √3 = 0.850 ± **0.075** s. With 3 repeats the interval is wide; that's honest. (Folio hard-codes the small t table instead of adding SciPy as a dependency.)

**Comparing two configurations.** If the 95% intervals don't overlap, the difference is very likely real. If they overlap, run more repeats before claiming anything. (Non-overlap is a conservative rule of thumb, not a formal test; it's what Folio's charts will use.)

**A noise gate.** The protocol (C-W6-D1) adds: if any headline metric's CV across repeats exceeds 10%, the configuration is flagged `noisy` in the aggregate and its numbers aren't used for claims until investigated (active benchmarking: what was the machine doing?).

**Aggregate file.** Alongside `<name>-r1.json … -rN.json`, write `<name>.json` with `schema: folio.results/v1`, `repeats: [paths]` and `aggregate: {metric: {mean, stdev, cv, ci95, n}}`. Charts read aggregates and draw error bars.

### Step 2: Read (8 min)

Read: [statistics: Mathematical statistics functions](https://docs.python.org/3/library/statistics.html) by Python documentation (docs, checked 2026-11-29)

Sections "Averages and measures of central location" and "Measures of spread" (the summary tables), then the Function details entries for `fmean`, `stdev` and `variance`.

Look for:

- The difference between `stdev` (sample) and `pstdev` (population).
- `fmean` vs `mean` (speed and float handling).
- Which function to use for a small number of repeats (sample statistics).

### Step 3: Write the code (22 min)

#### File 1 of 3 (edit this file): `folio/bench/plots.py`

Charts accept aggregates and draw error bars.

**1. Import** (lines 18–18)

```python
from folio.bench.stats import AGG_SCHEMA, metric  # noqa: E402
```

- The aggregate format and `metric`.

**2. `load` accepts both** (lines 22–26)

```python
    """A results file, or an aggregate of repeats (-agg.json)."""
    if not Path(path).exists():
        raise FileNotFoundError(f"results file not found: {path}")
    doc = json.loads(Path(path).read_text())
    return doc if doc.get("schema") == AGG_SCHEMA else read_results(path)
```

- Checks the `schema` field to tell them apart.

**3. `value`** (lines 29–58)

```python
def value(doc: dict, name: str) -> tuple[float, float]:
    """(value, error bar): an aggregate gives mean and ci95; a single run has no error bar."""
    if doc.get("schema") == AGG_SCHEMA:
        m = doc["metrics"][name]
        return m["mean"], m["ci95"] or 0.0
    return metric(doc["summary"], name), 0.0


def footnote(doc: dict) -> str:
    """Where the numbers came from: device, runner and request rate."""
    env, server = doc["environment"], doc["config"].get("server", {})
    parts = [env.get("device", "?"), f"{server['runner']} runner" if "runner" in server else None]
    parts.append(f"rate {doc['config'].get('rate')} req/s")
    return " · ".join(p for p in parts if p)


def save(fig, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out


def progression_chart(entries: list[tuple[str, str]], out: str | Path) -> Path:
    """One bar per stage of the project: throughput (left) and tail TTFT (right)."""
    docs = [(label, load(path)) for label, path in entries]
    labels = [label for label, _ in docs]
```

- A number and its error bar: mean ± ci95 from an aggregate, or the single value with no bar.

**4. Error bars** (lines 59–65)

```python
    throughput, tp_err = zip(*(value(d, "output_tokens_per_s") for _, d in docs), strict=True)
    ttft_p99, ttft_err = zip(*(value(d, "ttft_s.p99") for _, d in docs), strict=True)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar_label(left.bar(labels, throughput, yerr=tp_err, capsize=4), fmt="%.1f")
    left.set(title="Throughput (higher is better)", ylabel="output tokens / s")
    bars = right.bar(labels, ttft_p99, yerr=ttft_err, capsize=4, color="tab:orange")
    right.bar_label(bars, fmt="%.2f")
```

- `yerr` draws the bars, `capsize` the little caps. A single run gets a zero-height bar, i.e. none.

#### File 2 of 3 (edit this file): `folio/bench/run.py`

Repeats end with an aggregate.

**1. Import** (lines 20–20)

```python
from folio.bench.stats import aggregate_repeats
```

- The aggregator.

**2. Returning the aggregate** (lines 77–79)

```python
    if args.repeats == 1:
        return paths[0]
    return aggregate_repeats(paths, args.name, args.out_dir)  # mean and 95% CI of the repeats
```

- One run returns its results file, as before; several return the aggregate.

#### File 3 of 3 (new file): `folio/bench/stats.py`

The statistics.

**1. Constants** (lines 1–16)

```python
"""Summaries across repeated runs: mean, spread and a 95% confidence interval."""

from __future__ import annotations

import json
import math
import statistics
from pathlib import Path

from folio.bench.results import read_results

AGG_SCHEMA = "folio.aggregate/v1"
# Student's t for a 95% interval, by number of repeats (n - 1 degrees of freedom).
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}
HEADLINE = ["output_tokens_per_s", "ttft_s.p50", "ttft_s.p99", "tpot_s.p50"]
NOISY_CV = 0.10  # repeats that vary by more than 10% of the mean get re-run (docs/benchmarking.md)
```

- `T95`: Student's t values. With only 3 repeats, the interval must be 4.3 standard errors wide, not the 1.96 you may remember: few samples mean more uncertainty.
- The four headline metrics, and the 10% noise threshold from the protocol.

**2. `summarize_repeats`** (lines 19–35)

```python
def summarize_repeats(values: list[float]) -> dict[str, float | int | None]:
    """mean ± ci95 is the 95% confidence interval for the true mean."""
    n = len(values)
    if n == 0:
        return {"n": 0, "mean": None, "stdev": None, "cv": None, "ci95": None}
    mean = statistics.fmean(values)
    if n == 1:  # one run says nothing about spread
        return {"n": 1, "mean": mean, "stdev": None, "cv": None, "ci95": None}
    s = statistics.stdev(values)  # sample standard deviation (divides by n - 1)
    t = T95.get(n, 1.96)  # past 10 repeats t is close to the normal distribution's 1.96
    return {
        "n": n,
        "mean": mean,
        "stdev": s,
        "cv": s / mean if mean else None,  # coefficient of variation: spread relative to size
        "ci95": t * s / math.sqrt(n),
    }
```

- Standard error is `stdev / √n`; the 95% interval is t × that. Worked example: [0.82, 0.88, 0.85] → 0.85 ± 0.0745.
- One run has no spread, so no interval: `None`, never a misleading 0.
- `cv` (stdev ÷ mean) compares spread across metrics of different sizes.

**3. `metric`** (lines 38–43)

```python
def metric(summary: dict, name: str) -> float | None:
    """A summary value by dotted name: "ttft_s.p99" is summary["ttft_s"]["p99"]."""
    value = summary
    for part in name.split("."):
        value = value[part]
    return value
```

- "ttft_s.p99" means `summary["ttft_s"]["p99"]`.

**4. `aggregate_repeats`** (lines 46–64)

```python
def aggregate_repeats(paths: list[Path], name: str, out_dir: str | Path) -> Path:
    """Write <name>-agg.json: each headline metric summarized across the repeat files."""
    docs = [read_results(p) for p in paths]
    metrics = {}
    for m in HEADLINE:
        values = [v for d in docs if (v := metric(d["summary"], m)) is not None]
        metrics[m] = summarize_repeats(values)
    agg = {
        "schema": AGG_SCHEMA,
        "name": name,
        "files": [Path(p).name for p in paths],
        "config": docs[0]["config"],
        "environment": docs[0]["environment"],
        "metrics": metrics,
        "noisy": any((s["cv"] or 0) > NOISY_CV for s in metrics.values()),
    }
    out = Path(out_dir) / f"{name}-agg.json"
    out.write_text(json.dumps(agg, indent=2) + "\n")
    return out
```

- Writes `<name>-agg.json`: each headline metric's summary, the config and environment of the runs, and `noisy` if any metric varies by more than 10%.

**5. `intervals_overlap`** (lines 67–71)

```python
def intervals_overlap(a: dict, b: dict) -> bool:
    """Whether two mean ± ci95 intervals overlap. If they don't, the difference is real."""
    return a["mean"] - a["ci95"] <= b["mean"] + b["ci95"] and b["mean"] - b["ci95"] <= (
        a["mean"] + a["ci95"]
    )
```

- If two intervals don't overlap, the difference is real. If they do, you can't claim one setup is faster.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_bench_stats.py`

The worked example, the flag and the chart.

**1. Imports** (lines 1–12)

```python
import json

import httpx
import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.plots import progression_chart
from folio.bench.results import write_results
from folio.bench.run import parse_args, run
from folio.bench.stats import aggregate_repeats, intervals_overlap, summarize_repeats
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
```

- Results, plots, stats and the fake server.

**2. The example** (lines 15–18)

```python
def test_ci_example():
    s = summarize_repeats([0.82, 0.88, 0.85])
    assert s["mean"] == pytest.approx(0.85) and s["stdev"] == pytest.approx(0.03)
    assert s["ci95"] == pytest.approx(4.303 * 0.03 / 3**0.5, abs=1e-4)  # about 0.0745
```

- 0.85 ± 4.303 × 0.03 ÷ √3.

**3. One value** (lines 21–28)

```python
def test_single_value():
    assert summarize_repeats([1.0]) == {
        "n": 1,
        "mean": 1.0,
        "stdev": None,
        "cv": None,
        "ci95": None,
    }
```

- No interval.

**4. Overlap** (lines 31–33)

```python
def test_overlap():
    a, b, c = ({"mean": m, "ci95": 0.1} for m in (1.0, 1.15, 1.3))
    assert intervals_overlap(a, b) and not intervals_overlap(a, c)
```

- 1.0 ± 0.1 overlaps 1.15 ± 0.1 but not 1.3 ± 0.1.

**5. Fake runs** (lines 36–40)

```python
def fake_run(folder, name: str, scale: float):
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.2 * scale], output_tokens=2) for i in range(4)
    ]
    return write_results(name, {"rate": 1.0}, records, 1.0 * scale, out_dir=folder)
```

- Results files whose timings scale with `scale`.

**6. The noisy flag** (lines 43–47)

```python
def test_noisy_flag(tmp_path):
    steady = [fake_run(tmp_path, f"s{i}", 1.0 + i * 0.01) for i in range(3)]
    jumpy = [fake_run(tmp_path, f"j{i}", s) for i, s in enumerate([1.0, 1.5, 0.6])]
    assert not json.loads(aggregate_repeats(steady, "s", tmp_path).read_text())["noisy"]
    assert json.loads(aggregate_repeats(jumpy, "j", tmp_path).read_text())["noisy"]
```

- Runs within 2% of each other aren't noisy; 1.0, 1.5, 0.6 are.

**7. End to end** (lines 50–60)

```python
def test_repeats_write_aggregate_and_chart(tmp_path):
    args = parse_args(
        ["--name", "x", "--synthetic", "--n", "4", "--rate", "inf", "--repeats", "3"]
        + ["--out-dir", str(tmp_path)]
    )
    agg = run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True)))
    doc = json.loads(agg.read_text())
    assert agg.name == "x-agg.json" and doc["files"] == ["x-r1.json", "x-r2.json", "x-r3.json"]
    assert doc["metrics"]["output_tokens_per_s"]["n"] == 3
    out = progression_chart([("x", str(agg))], tmp_path / "chart")  # bars with error bars
    assert out.with_suffix(".png").exists()
```

- `--repeats 3` writes three files and an aggregate, and the chart draws from it with error bars.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_bench_stats.py -q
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

In `notes/c/W6D3.md`: why 3 repeats give a wide interval, and what you'd do if two setups' intervals overlap.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/plots.py
  modified:   folio/bench/run.py
Untracked files:
  folio/bench/stats.py
  notes/c/W6D3.md
  tests/bench/test_bench_stats.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/plots.py folio/bench/run.py folio/bench/stats.py notes/c/W6D3.md tests/bench/test_bench_stats.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): confidence intervals across repeats, aggregate files and error bars"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w6d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): confidence intervals across repeats, aggregate files and error bars (C-W6-D3)" --body "Adds folio/bench/stats.py (t-based 95% CI, cv, aggregate files with a noisy flag, overlap), aggregates after --repeats, and error bars in the progression chart."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which t value does Folio use for a 95% CI with 3 repeats?**

4.303 (2 degrees of freedom).

**Q: Why is the confidence interval with 3 repeats so wide?**

With few samples, both the mean and the spread are uncertain; Student's t accounts for that with a large multiplier (4.303 vs 1.96 for many samples). More repeats shrink both t and s/√n.

**Q: What breaks if you use population stdev (pstdev) for 3 repeats?**

It divides by n instead of n − 1, underestimating the spread, so confidence intervals are too narrow and noise looks like a real difference.

**Q: Config A: 120 ± 8 tokens/s; config B: 131 ± 6. Claim B is faster?**

Intervals [112, 128] and [125, 137] overlap, so not yet. Run more repeats (or reduce noise) before claiming it.

**Q: [Interview] How do you decide whether a benchmark difference is real?**

Repeat each configuration several times under a fixed protocol, compute the mean and sample standard deviation per metric, and form confidence intervals (mean ± t·s/√n). If intervals overlap or the coefficient of variation is high, gather more data or remove noise sources before claiming a difference; report error bars on charts.

Needs: C-W6-D1 (--repeats)

Unblocks: C-W6-D4 (Colab runs use repeats)

## C-W6-D4: Official runs on Colab/Kaggle: the benchmark notebook

Week 6, day 4 · Must · learn 10 min, build 45 min

**Today's goal:** Write the notebook that produces official numbers on a T4, make sweeps resumable after a disconnect, and document how to run it.

### Before you start

- Confidence intervals are merged.
- A Google account for Colab (or a Kaggle account).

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
git switch -c c/w6d4-work
```

You should see:

```
Switched to a new branch 'c/w6d4-work'
```

### Step 1: Understand the idea (5 min)

**Why Colab/Kaggle.** Free T4 GPUs (16 GB, ~320 GB/s) give every teammate identical hardware for official runs, the most important control in the protocol. The trade-offs, from Colab's FAQ: resources aren't guaranteed, usage limits fluctuate, GPU types can vary, and idle or long sessions get disconnected. Plan for interruptions.

**Design for disconnection.**
- Each configuration writes its results file as soon as it finishes; a sweep never holds results only in memory.
- Copy `results/` to Google Drive (or download a zip) after every configuration, not at the end.
- Make sweeps resumable: skip configurations whose results file already exists (`--skip-existing`).

**The notebook, cell by cell** (kept in the repo as a percent-format script, `notebooks/colab_benchmark.py`, convertible to `.ipynb` with jupytext):
1. Check the GPU: `!nvidia-smi`; assert the name contains "T4" (record it; abort if not, unless deliberately overridden).
2. Clone the repo at a given commit or tag; `pip install -e .`.
3. Download the model and data: `bash scripts/download_data.sh --model`, then `python scripts/preprocess_data.py`. On Colab, bandwidth is high, so this takes a minute or two.
4. Start the server in the background with the configuration under test; wait for `/health`.
5. Run the sweep or repeats with `--skip-existing`; copy results to Drive after each.
6. Capture `nvidia-smi` and `/v1/engine/memory` at the end.
7. Stop the server.

**GPU-specific settings.** On CUDA, run the model in FP16 (or BF16 where supported; the T4 lacks fast BF16, so FP16 is the right choice). Record the dtype in the server config. Remember `torch.cuda.synchronize()` (CUDA synchronize) is already handled inside the engine's timing (A-W1-D5's lesson).

**Finalize the protocol.** `docs/benchmarking.md` gets an "Official runs" section: the notebook, the exact commands, where results go, and how to label laptop (informal) vs T4 (official) results.

### Step 2: Read (7 min)

Read: [Colab FAQ](https://research.google.com/colaboratory/faq.html#resource-limits) by Google Research (Colaboratory) (docs, checked 2026-11-29)

Entries under the resource sections: "resource-limits", "usage-limits", "gpu-availability", "idle-timeouts" and "available-memory" (page anchors).

Look for:

- Why resources aren't guaranteed and limits fluctuate.
- Idle timeouts and maximum session lifetimes.
- Which GPU types may be assigned.

### Step 3: Write the code (22 min)

#### File 1 of 4 (edit this file): `docs/benchmarking.md`

How to make an official run.

**1. Official runs** (lines 57–69)

```markdown
## Official runs

Official numbers come from `notebooks/colab_benchmark.py` on a Colab (or Kaggle) T4:

1. Tag the commit to measure (`git tag v0.6 && git push origin v0.6`) and set `COMMIT` to it.
2. Convert and open: `jupytext --to ipynb notebooks/colab_benchmark.py`, upload to Colab, choose
   **Runtime → Change runtime type → T4 GPU**.
3. Edit the parameters cell only (server flags, rates, number of requests, repeats, tag) and run
   every cell. The notebook refuses to run on anything but a T4.
4. Results are copied to Drive after each repeat. If Colab disconnects, run the notebook again:
   `--skip-existing` reuses every rate whose results file already exists.
5. Copy the `results/` folder from Drive into the repository on a branch, check the files name
   `Tesla T4` in `environment.device_name` and a clean `config.git_commit`, and open a PR.
```

- Five steps, from tagging the commit to the PR with the results.

#### File 2 of 4 (edit this file): `folio/bench/sweep.py`

Resumable sweeps.

**1. `--skip-existing`** (lines 55–57)

```python
    ap.add_argument(
        "--skip-existing", action="store_true", help="reuse rates whose results file exists"
    )
```

- A flag, off by default.

**2. Skipping done rates** (lines 67–71)

```python
        existing = out / f"rate-{rate:g}.json"
        if args.skip_existing and existing.exists():  # resuming after a disconnect
            index["rates"].append(rate)
            index["files"].append(existing.name)
            continue
```

- A rate whose results file exists is listed in the index but not run again.

#### File 3 of 4 (new file): `notebooks/colab_benchmark.py`

The notebook, stored as a Python file so Git diffs stay readable. `# %%` lines start cells.

**1. Introduction** (lines 1–7)

```python
# %% [markdown]
# # Folio official benchmark run (Colab or Kaggle, one T4)
#
# Follows `docs/benchmarking.md`. Open this file in Colab as a notebook with
# `jupytext --to ipynb notebooks/colab_benchmark.py`, set a T4 runtime, and run every cell.
# Results are copied to Google Drive after each rate, so a disconnect loses at most one rate:
# rerun the notebook and `--skip-existing` picks up where it stopped.
```

- What it does and how to open it. jupytext converts between this file and a real notebook.

**2. Parameters** (lines 9–14)

```python
# %% Parameters: the only cell you edit
COMMIT = "main"  # the tag or commit to measure, e.g. "v0.6"
SERVER_FLAGS = "--device cuda --runner batched --scheduler continuous --max-num-seqs 16"
RATES = "0.5,1,2,4"
N, REPEATS, TAG = 200, 3, "continuous-t4"
DRIVE_DIR = "/content/drive/MyDrive/folio-results"
```

- The only cell you edit: which commit, how the server starts, the rates, how many requests and repeats.

**3. 1. The GPU** (lines 16–35)

```python
# %% 1. Check the GPU: official runs need a T4
import os
import shutil
import subprocess
import sys
import time
import urllib.request


def sh(cmd: str) -> str:
    """Run a shell command, fail loudly, return its output."""
    out = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    if out.returncode != 0:
        raise RuntimeError(f"{cmd}\n{out.stdout}\n{out.stderr}")
    return out.stdout


gpu = sh("nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader")
print(gpu)
assert "T4" in gpu, f"official runs need a T4, got: {gpu}"
```

- `sh` runs a shell command and stops on failure. The notebook refuses to continue on anything but a T4 (rule 1).

**4. 2. The code** (lines 37–43)

```python
# %% 2. Get the code at COMMIT and install it
if not os.path.exists("folio"):
    sh("git clone https://github.com/sdukea/folio")
os.chdir("folio")
sh(f"git fetch --tags && git checkout {COMMIT}")
sh(f"{sys.executable} -m pip install -q -e .")
print(sh("git log -1 --oneline"))
```

- Clones, checks out the exact commit, installs.

**5. 3. Data** (lines 45–47)

```python
# %% 3. Model weights and datasets
sh("bash scripts/download_data.sh --model")  # datasets, tokenizer and the weights
sh(f"{sys.executable} scripts/preprocess_data.py")
```

- Week 1's scripts: weights, datasets, preprocessing.

**6. 4. The server** (lines 49–62)

```python
# %% 4. Start the server in the background and wait until it answers
log = open("results/server.log", "w")  # copied with the results, for debugging
server = subprocess.Popen(
    [sys.executable, "-m", "folio.server", *SERVER_FLAGS.split()], stdout=log, stderr=log
)
for _ in range(180):
    try:
        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
        break
    except OSError:
        time.sleep(1)
else:
    raise RuntimeError("the server didn't start: see results/server.log")
print(urllib.request.urlopen("http://localhost:8000/v1/engine/config").read().decode())
```

- Started in the background with its log in `results/`, then polled until `/health` answers (up to 3 minutes).

**7. 5. The sweep** (lines 64–78)

```python
# %% 5. Mount Drive, then sweep (resumable) and copy the results after every repeat
try:
    from google.colab import drive

    drive.mount("/content/drive")
except ImportError:  # Kaggle: download the results folder from the output tab instead
    DRIVE_DIR = None

for r in range(1, REPEATS + 1):
    sh(
        f"{sys.executable} -m folio.bench.sweep --tag {TAG}-r{r} --rates {RATES} --n {N}"
        " --skip-existing"
    )
    if DRIVE_DIR:
        shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
```

- Colab can disconnect at any time, so results are copied to Google Drive after every repeat.
- `--skip-existing` makes a rerun continue where the last one stopped.

**8. 6. Context** (lines 80–84)

```python
# %% 6. Record the GPU state and the server's memory next to the results
with open(f"results/{TAG}-nvidia-smi.txt", "w") as f:
    f.write(sh("nvidia-smi"))
with open(f"results/{TAG}-memory.json", "w") as f:
    f.write(urllib.request.urlopen("http://localhost:8000/v1/engine/memory").read().decode())
```

- `nvidia-smi` output and the server's memory, saved next to the results.

**9. 7. Finish** (lines 86–92)

```python
# %% 7. Stop the server and copy everything one last time
server.terminate()
server.wait()
log.close()
if DRIVE_DIR:
    shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
print("done: commit results/ from Drive (or the Kaggle output) on a branch and open a PR")
```

- Stops the server and copies one last time.

#### File 4 of 4 (edit this file): `pyproject.toml`

Notebook cells import where they're used.

**1. A lint exception** (lines 39–40)

```toml
[tool.ruff.lint.per-file-ignores]
"notebooks/*.py" = ["E402"]  # notebook cells import where they are used
```

- Only for `notebooks/`: rule E402 (imports at the top) doesn't fit cells.

### Step 4: Test it (18 min)

#### File 1 of 1 (edit this file): `tests/bench/test_sweep.py`

Resuming works.

**1. `test_skip_existing`** (lines 47–54)

```python
def test_skip_existing(tmp_path):
    out = sweep(tmp_path)
    before = {f: (out / f).stat().st_mtime_ns for f in ("rate-1.json", "rate-2.json")}
    (out / "rate-4.json").unlink()  # as if the run had been cut off before the last rate
    sweep(tmp_path, "--skip-existing")
    assert {f: (out / f).stat().st_mtime_ns for f in before} == before  # not rewritten
    assert (out / "rate-4.json").exists()  # the missing rate was run
    assert json.loads((out / "index.json").read_text())["rates"] == [1.0, 2.0, 4.0]
```

- Delete the last rate's file as if Colab had disconnected; the rerun leaves the others untouched (same modification time) and runs only the missing one.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_sweep.py -q
```

You should see:

```
4 passed
```

**2. Try the notebook on Colab**

Upload the `.ipynb` to Colab, choose a T4 runtime, set `COMMIT` to your branch, `N = 20` and `RATES = "0.5,1"`, and run every cell. Check results appear in Drive. Don't commit these practice results; official runs start next week.

```bash
pip install jupytext
jupytext --to ipynb notebooks/colab_benchmark.py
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

### Step 5: Save and share your work (5 min)

**1. Write your notes**

In `notes/c/W6D4.md`: anything that went wrong on Colab and how you fixed it.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/benchmarking.md
  modified:   folio/bench/sweep.py
  modified:   pyproject.toml
  modified:   tests/bench/test_sweep.py
Untracked files:
  notebooks/
  notes/c/W6D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/benchmarking.md folio/bench/sweep.py pyproject.toml tests/bench/test_sweep.py notebooks notes/c/W6D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): a T4 benchmark notebook for official runs; resumable sweeps"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w6d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): a T4 benchmark notebook for official runs; resumable sweeps (C-W6-D4)" --body "Adds notebooks/colab_benchmark.py (T4 check, install, server, resumable sweep with Drive copies), sweep --skip-existing, and the Official runs section of the protocol."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why does the notebook assert the GPU is a T4?**

Official numbers must come from one fixed GPU type; Colab may assign different GPUs, and mixing them would make results incomparable.

**Q: Why copy results to Drive after every configuration rather than at the end?**

Colab sessions can disconnect at any time (idle timeouts, usage limits). Copying incrementally means a disconnect loses at most the configuration in progress.

**Q: What breaks if the model runs in BF16 on a T4?**

The T4 (Turing) has no fast BF16 support, so BF16 runs are much slower (or emulated), making results unrepresentative. FP16 is the right dtype there.

**Q: A sweep of 4 rates × 3 repeats disconnects after 7 files. What happens on rerun with --skip-existing?**

The 7 completed configurations are skipped; only the remaining 5 run.

**Q: [Interview] How did you get reproducible GPU benchmarks without dedicated hardware?**

We standardized on one free GPU type (T4 on Colab/Kaggle), asserted it in the notebook, pinned the commit and library versions, followed a written protocol with warm-up and repeats, and made runs resumable and incremental (results saved per configuration to Drive) because free sessions disconnect. Every results file records the environment.

Needs: C-W6-D3 (repeats and aggregates)

Unblocks: C-W7-D3 (memory-cap experiment runs on the T4)

## C-W6-D5: Goodput and SLO attainment

Week 6, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Measure what users care about: the share of requests meeting latency targets, and goodput, the highest request rate at which 90% still do.

### Before you start

- The notebook is merged.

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
git switch -c c/w6d5-work
```

You should see:

```
Switched to a new branch 'c/w6d5-work'
```

### Step 1: Understand the idea (7 min)

**Service-level objectives.** An SLO states what "fast enough" means, per request, e.g.:
- TTFT ≤ 2 s (the answer starts promptly), and
- TPOT ≤ 100 ms (it streams at ≥ 10 tokens/s, faster than reading speed).

A request **attains** its SLO if it meets both. **SLO attainment** of a run = attained requests ÷ all requests (failed requests count as not attained).

**Goodput, as DistServe defines it.** DistServe argues serving systems should maximize *goodput*, "defined as the maximum request rate that can be served adhering to the SLO attainment goal (say, 90%)". It's a property of a *sweep*, not one run: increase the rate until attainment drops below the goal; the highest rate that still meets it is the goodput. Throughput can keep rising past that point while users' experience collapses; goodput can't.

**Folio reports both:**
- per run: `slo_attainment` and `attained_rps` = attained requests ÷ duration (useful within one run);
- per sweep: `goodput_rps` = the highest tested rate whose attainment ≥ the goal (90% by default), interpolating between the two bracketing rates for a finer estimate.

**Why it matters for Folio's research question.** Memory caps, INT8 and scheduling policies all trade throughput against latency. A configuration that serves 30% more tokens/s but blows TTFT targets under bursts is worse for users. Goodput turns that judgement into one number per configuration, the fairest way to compare them (B-W8-D2 compares queue policies this way).

**SLO values are configuration, not code.** Pass them per run (`--ttft-slo 2 --tpot-slo 0.1`) and record them in the results, because the right targets depend on the use case (a chat UI vs a batch summarizer). DistServe's §2.3 shows why prefill-heavy and decode-heavy applications need different targets, and that prefill and decode phases interfere when they share a GPU: one reason Folio's token budget and policies exist.

### Step 2: Read (12 min)

Read: [DistServe: Disaggregating Prefill and Decoding for Goodput-optimized Large Language Model Serving (OSDI '24)](https://arxiv.org/abs/2401.09670) by Yinmin Zhong et al. (paper, checked 2026-11-29)

Section 1 "Introduction" (the goodput definition and motivation) and Section 2.3 "Problems and Opportunities".

Look for:

- The definition of goodput and why it tracks cost per query better than throughput.
- TTFT and TPOT as separate SLOs and how applications weight them.
- Prefill-decode interference when both phases share a GPU.

### Step 3: Write the code (20 min)

#### File 1 of 4 (edit this file): `folio/bench/results.py`

Summaries can include attainment.

**1. Import** (lines 12–12)

```python
from folio.bench.slo import slo_attainment
```

- The attainment function.

**2. The parameter** (lines 25–25)

```python
    slo: tuple[float, float] | None = None,
```

- (TTFT limit, TPOT limit) in seconds.

**3. Adding it to the summary** (lines 29–35)

```python
    summary = summarize(records, duration_s)
    if slo is not None:  # (TTFT limit, TPOT limit) in seconds
        summary["slo"] = {
            "ttft_s": slo[0],
            "tpot_s": slo[1],
            "attainment": slo_attainment(records, *slo),
        }
```

- Under `summary.slo`, with the limits used, so the number can't be separated from what it measured.

**4. Saving it** (lines 43–43)

```python
        "summary": summary,
```

- The extended summary goes into the file.

#### File 2 of 4 (edit this file): `folio/bench/run.py`

Two new options.

**1. `--ttft-slo` and `--tpot-slo`** (lines 38–39)

```python
    ap.add_argument("--ttft-slo", type=float, help="TTFT limit (s) for SLO attainment")
    ap.add_argument("--tpot-slo", type=float, help="TPOT limit (s) for SLO attainment")
```

- Both are needed for attainment.

**2. The pair** (lines 70–70)

```python
    slo = (args.ttft_slo, args.tpot_slo) if args.ttft_slo and args.tpot_slo else None
```

- `None` unless both are given.

**3. Passed on** (lines 79–81)

```python
        paths.append(
            write_results(name, config, records, duration, workload, args.out_dir, memory, slo)
        )
```

- To every results file.

#### File 3 of 4 (new file): `folio/bench/slo.py`

Attainment and goodput.

**1. The idea** (lines 1–10)

```python
"""SLO attainment and goodput: how much traffic the server handles while keeping its promises.

An SLO (service-level objective) here is a pair of limits a request must meet: time to first
token and time per output token. Goodput is the highest request rate at which a target share
of requests (90% by default) meets both, as in the DistServe paper.
"""

from __future__ import annotations

from folio.bench.metrics import RequestRecord, tpot, ttft
```

- An SLO here is a TTFT limit and a TPOT limit. Goodput (from the DistServe paper) is the highest rate where enough requests meet both.

**2. `attains`** (lines 13–17)

```python
def attains(r: RequestRecord, ttft_slo_s: float, tpot_slo_s: float) -> bool:
    t1, t2 = ttft(r), tpot(r)
    if not r.ok or t1 is None:  # failed, or never produced a token: always a miss
        return False
    return t1 <= ttft_slo_s and (t2 is None or t2 <= tpot_slo_s)  # 1-token replies have no TPOT
```

- Failed requests always miss. A one-token reply has no TPOT, so only its TTFT counts.

**3. `slo_attainment`** (lines 20–24)

```python
def slo_attainment(records: list[RequestRecord], ttft_slo_s: float, tpot_slo_s: float) -> float:
    """The share of requests that met both limits (0.0 to 1.0)."""
    if not records:
        return 0.0
    return sum(attains(r, ttft_slo_s, tpot_slo_s) for r in records) / len(records)
```

- The share of requests that met both limits.

**4. `goodput_from_sweep`** (lines 27–39)

```python
def goodput_from_sweep(points: list[tuple[float, float]], goal: float = 0.9) -> float | None:
    """points: (rate, attainment) sorted by rate. The highest rate meeting the goal.

    Between the last passing and the first failing rate, the crossing is linearly interpolated.
    If every rate passes, the highest one is returned: the true goodput is at least that.
    None if even the lowest rate misses the goal.
    """
    if not points or points[0][1] < goal:
        return None
    for (r1, a1), (r2, a2) in zip(points, points[1:], strict=False):
        if a2 < goal:  # the goal is crossed between r1 and r2
            return r1 + (a1 - goal) / (a1 - a2) * (r2 - r1)
    return points[-1][0]
```

- Finds where attainment drops below the goal and interpolates linearly between the last passing and first failing rate.
- Example: 95% at 1 req/s and 70% at 2 req/s cross 90% at 1 + 0.05 ÷ 0.25 = 1.2 req/s.
- If every rate passes, the highest rate is only a lower bound; if the lowest fails, `None`.

#### File 4 of 4 (edit this file): `folio/bench/sweep.py`

Sweeps report goodput.

**1. Import** (lines 18–18)

```python
from folio.bench.slo import goodput_from_sweep
```

- The goodput function.

**2. Options** (lines 56–58)

```python
    ap.add_argument("--ttft-slo", type=float, help="TTFT limit (s); with --tpot-slo: goodput")
    ap.add_argument("--tpot-slo", type=float, help="TPOT limit (s)")
    ap.add_argument("--slo-goal", type=float, default=0.9, help="share of requests that must pass")
```

- The limits, and the share of requests that must meet them (90%).

**3. SLOs on?** (lines 70–70)

```python
    slo = bool(args.ttft_slo and args.tpot_slo)
```

- Only when both limits are given.

**4. Passed to each run** (lines 90–90)

```python
            + (["--ttft-slo", str(args.ttft_slo), "--tpot-slo", str(args.tpot_slo)] if slo else [])
```

- So every rate's results file has its attainment.

**5. Goodput in the index** (lines 103–111)

```python
    if slo:
        points = [
            (rate, read_results(out / f)["summary"]["slo"]["attainment"])
            for rate, f in zip(index["rates"], index["files"], strict=True)
        ]
        index["attainment"] = [a for _, a in points]
        index["goodput"] = goodput_from_sweep(points, args.slo_goal)
        # Every rate passed: the real goodput is higher than anything tested.
        index["goodput_lower_bound"] = all(a >= args.slo_goal for _, a in points)
```

- Attainment per rate, goodput, and whether it's only a lower bound.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/bench/test_slo.py`

The rules and the worked example.

**1. A helper** (lines 1–15)

```python
import json

import httpx
import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.slo import attains, goodput_from_sweep, slo_attainment
from folio.bench.sweep import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def record(ttft: float, tpot: float, tokens: int = 3) -> RequestRecord:
    chunks = [ttft + i * tpot for i in range(tokens)]
    return RequestRecord("r", 0.0, chunks, output_tokens=tokens)
```

- A record with a given TTFT and TPOT.

**2. `attains`** (lines 18–23)

```python
def test_attains():
    assert attains(record(1.5, 0.08), ttft_slo_s=2, tpot_slo_s=0.1)
    assert not attains(record(2.5, 0.08), 2, 0.1)  # first token too late
    assert not attains(record(1.5, 0.2), 2, 0.1)  # tokens too slow
    assert not attains(RequestRecord("r", 0.0, ok=False, error="boom"), 2, 0.1)
    assert attains(record(1.5, 0.0, tokens=1), 2, 0.1)  # one token: judged on TTFT alone
```

- Pass; first token too late; tokens too slow; failed; one token judged on TTFT.

**3. A fraction** (lines 26–28)

```python
def test_attainment_fraction():
    records = [record(1, 0.05), record(1, 0.05), record(1, 0.05), record(3, 0.05)]
    assert slo_attainment(records, 2, 0.1) == 0.75
```

- 3 of 4 → 0.75.

**4. The example** (lines 31–33)

```python
def test_goodput_interpolated():
    points = [(0.5, 0.99), (1, 0.95), (2, 0.70)]
    assert goodput_from_sweep(points, 0.9) == pytest.approx(1.2)  # 1 + 0.05 / 0.25 * 1
```

- 1.2 req/s.

**5. Never passes** (lines 36–37)

```python
def test_goodput_none():
    assert goodput_from_sweep([(0.5, 0.8), (1, 0.6)], 0.9) is None
```

- `None`.

**6. Always passes** (lines 40–41)

```python
def test_goodput_all_pass():
    assert goodput_from_sweep([(0.5, 0.99), (1, 0.97)], 0.9) == 1
```

- The highest rate.

**7. In a sweep** (lines 44–52)

```python
def test_sweep_index_has_goodput(tmp_path):
    args = parse_args(
        ["--tag", "t", "--rates", "1,2,4", "--n", "5", "--synthetic", "--idle-fallback", "0"]
        + ["--out-root", str(tmp_path), "--ttft-slo", "10", "--tpot-slo", "10"]
    )  # the fake server answers instantly, so every request meets these limits
    out = run(args, transport=httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True)))
    index = json.loads((out / "index.json").read_text())
    assert index["attainment"] == [1.0, 1.0, 1.0]
    assert index["goodput"] == 4.0 and index["goodput_lower_bound"] is True
```

- The fake server meets generous limits at every rate: goodput 4, marked as a lower bound.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_slo.py -q
```

You should see:

```
6 passed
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

In `notes/c/W6D5.md`: why goodput is a better headline number than raw throughput.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/results.py
  modified:   folio/bench/run.py
  modified:   folio/bench/sweep.py
Untracked files:
  folio/bench/slo.py
  notes/c/W6D5.md
  tests/bench/test_slo.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/results.py folio/bench/run.py folio/bench/sweep.py folio/bench/slo.py notes/c/W6D5.md tests/bench/test_slo.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): SLO attainment in results and goodput from sweeps"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w6d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): SLO attainment in results and goodput from sweeps (C-W6-D5)" --body "Adds folio/bench/slo.py (attainment, interpolated goodput), --ttft-slo/--tpot-slo in bench.run and the sweep, attainment in summaries and goodput in sweep indexes."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How does DistServe define goodput?**

The maximum request rate that can be served while meeting the SLO attainment goal (e.g. 90% of requests within their TTFT and TPOT targets).

**Q: Why is goodput a better comparison metric than throughput for Folio's experiments?**

Throughput keeps rising past the point where requests miss their latency targets, rewarding configurations that serve many tokens too slowly. Goodput only counts load that users experience as acceptable, which is what memory caps, INT8 and scheduling are ultimately for.

**Q: What breaks if failed requests are excluded from the attainment denominator?**

A configuration that fails many requests under load would look better (only its successes are counted), hiding the worst outcome of all.

**Q: Points (1, 0.97), (2, 0.91), (3, 0.60), goal 0.9. Goodput?**

Crossing between 2 and 3: 2 + (0.91 − 0.9)/(0.91 − 0.60) × 1 ≈ 2.03 req/s.

**Q: [Interview] What is goodput in LLM serving, and why use it?**

Goodput (as defined by DistServe) is the highest request rate a system can sustain while a target fraction of requests (e.g. 90%) meets both TTFT and TPOT SLOs. Unlike throughput, it ignores work delivered too slowly to be useful, so it reflects user-perceived capacity and cost per acceptable query. It's measured by sweeping request rate and finding where SLO attainment drops below the goal.

Needs: C-W5-D2 (sweeps)

Unblocks: B-W8-D5 (goodput)

## C-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

Week 6, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team. Then tag v0.6.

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

### Step 1: Read (7 min)

Read: [How to re-run failed tests and maintain state between test runs](https://docs.pytest.org/en/stable/how-to/cache.html) by pytest documentation (docs, checked 2026-11-29)

Sections "Usage", "Rerunning only failures or failures first" and "Stepwise".

Look for:

- `--lf` (last failed) and `--ff` (failed first).
- `--sw` (stepwise): stop at the first failure and resume from it next time.
- Where the cache lives (.pytest_cache) and why it's gitignored.

### Step 2: Merge the week and test it together (20 min)

**Week 6 milestone:** paged attention gives exactly the contiguous cache's outputs; the allocator and block manager are tested under random load; the benchmark protocol is written and agreed.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge B's block arithmetic, allocator and block table before A's PagedRunner, and C's PRs in day order (they all touch folio/bench/run.py).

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

- **A:** the pool's shape, the slot formula on the 37 → 149 example, and the paged = contiguous evidence (including block reuse).
- **B:** the OS comparison, the allocator's all-or-nothing rule, the decode growth rule (48 vs 49 tokens) and memory-gated admission.
- **C:** the 10 protocol rules, the confidence-interval example, and goodput on the 0.95 → 0.70 example.

### Step 4: Review a teammate's work (10 min)

A reviews B's block manager, B reviews C's goodput code, C reviews A's PagedRunner.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.6` marks the end of Week 6, so anyone can come back to it with `git switch --detach v0.6`.

```bash
git tag -a v0.6 -m "Week 6 milestone"
git push origin v0.6
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.6 --title "Week 6" --generate-notes
```

### Step 6: Check yourself

**Q: What's the contract between Track B's block manager and Track A's paged runner?**

Every scheduled sequence's block_table lists physical blocks in logical order and covers all positions written this step; A computes slots and gathers from it and never allocates or frees.

**Q: Why does `pytest --lf` matter during integration weeks?**

After merging several PRs, a few tests may fail. --lf reruns only those, giving a fast loop while fixing, before the full suite confirms everything is green.

**Q: If B's tables lag one token behind A's writes, which test catches it first?**

FakeModelRunner(check_tables=True) in B's tests, and in Week 7 the paged runner's slot computation (IndexError on a position beyond the table).

**Q: Which Week 7 day first runs A's paged runner with B's real block tables?**

A-W7-D1 (with B-W6-D5's memory-aware scheduler), followed by the end-to-end token-match test on A-W7-D2.

Needs: A-W6-D5 (paged edge cases), B-W6-D5 (memory-aware scheduler), C-W6-D5 (goodput)

Unblocks: C-W7-D1 (Week 7 starts from v0.6)
