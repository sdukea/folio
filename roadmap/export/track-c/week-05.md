# Track C, week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Days: C-W5-D1 BurstGPT replay: real arrival patterns with time scaling, C-W5-D2 Request-rate sweeps: finding where latency breaks, C-W5-D3 Static vs continuous batching on the real model, C-W5-D4 Charts with matplotlib: the progression chart, C-W5-D5 A bench-smoke CI job that uploads results, C-W5-D6 Integration: real continuous batching end to end, progression chart, tag v0.5

## C-W5-D1: BurstGPT replay: real arrival patterns with time scaling

Week 5, day 1 · Must · learn 20 min, build 36 min

**Today's goal:** Replay real request times and lengths from the BurstGPT trace, sped up or slowed down to any average rate while keeping its bursts.

### Before you start

- Week 4 is merged and tagged v0.4.
- `data/processed/burstgpt.parquet` exists (from Week 1's data script).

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
git switch -c c/w5d1-work
```

You should see:

```
Switched to a new branch 'c/w5d1-work'
```

### Step 1: Understand the idea (8 min)

**What BurstGPT contains.** Each row is one real request to a production service: `Timestamp` (seconds), `Model`, `Request tokens`, `Response tokens`, `Total tokens`, `Log Type`. Folio uses the v1.1 file without failed requests; `scripts/preprocess_data.py` writes `data/processed/burstgpt.parquet` with `t` (seconds since the first request) and the token counts.

**Why replay a trace.** Real arrivals have bursts and lulls that Poisson doesn't capture. The BurstGPT paper's point is exactly that LLM traffic is bursty. Track C's preprocessing already showed the Azure code trace has an inter-arrival coefficient of variation near 13 (Poisson is 1).

**Picking a window.** The trace spans weeks; Folio needs minutes. Choose a window (e.g. the first N requests after an offset, or the densest 10 minutes), and shift times so the window starts at 0.

**Time scaling.** The original rate is far above what a laptop serves. Multiply all times by a factor s so the replay's mean rate hits your target: `s = original_rate / target_rate`. Scaling stretches the gaps uniformly, so the *shape* of bursts (relative timing) is preserved while the average load fits your hardware.

**Turning rows into requests.** Folio doesn't have the original prompts, only their lengths. Two options:
1. **synthetic prompts of the right length**: repeat a word whose spacing makes one token each. In Qwen's tokenizer `" hello"` is a single token (id 23811), so `"hello" + " hello" × (n − 1)` is exactly n tokens. Response tokens → `max_tokens` (capped, e.g. 256).
2. ShareGPT prompts matched by length (more realistic text, approximate lengths).

Use option 1 by default: exact lengths matter more than prompt content for memory and latency experiments.

**Output.** `folio/bench/traces.py` returns `(payloads, arrival_times)`, which plug straight into `run_with_arrivals` from Week 4.

### Step 2: Read (8 min)

Read: [BurstGPT: README](https://github.com/HPMLL/BurstGPT#readme) by HPMLL (GitHub) (docs, checked 2026-11-29)

Sections "Main characteristics", "Data", "Schema" and "Usage".

Look for:

- The difference between BurstGPT_1/2 and the without-fails files.
- Each schema column and its unit.
- The burstiness characteristics the authors highlight.

### Step 3: Write the code (18 min)

#### File 1 of 2 (edit this file): `folio/bench/run.py`

`--trace burstgpt` picks the new workload.

**1. Import** (lines 17–17)

```python
from folio.bench.traces import burstgpt_workload
```

- The workload builder.

**2. The option** (lines 32–32)

```python
    ap.add_argument("--trace", choices=["poisson", "burstgpt"], default="poisson")
```

- `poisson` (the default, from Week 4) or `burstgpt`.

**3. Choosing the workload** (lines 52–57)

```python
    if args.trace == "burstgpt":  # real arrival times and lengths, scaled to --rate
        payloads, times = burstgpt_workload(args.n, args.rate, max_tokens_cap=args.max_tokens_cap)
        workload = {"dataset": "burstgpt", "n": args.n}
    else:
        payloads, workload = build_payloads(args)
        times = arrival_times(len(payloads), args.rate, seed=args.seed, burstiness=args.burstiness)
```

- BurstGPT supplies both the payloads and the times; otherwise it's Week 4's ShareGPT prompts with Poisson arrivals.

#### File 2 of 2 (new file): `folio/bench/traces.py`

Turns the trace into payloads and send times for the load generator.

**1. Imports** (lines 1–9)

```python
"""Replay real arrival traces: BurstGPT's recorded request times and lengths."""

from __future__ import annotations

from pathlib import Path

import pyarrow.parquet as pq

BURSTGPT = "data/processed/burstgpt.parquet"
```

- `pyarrow.parquet` reads the processed trace from Week 1.

**2. `synthetic_prompt`** (lines 12–16)

```python
def synthetic_prompt(n_tokens: int) -> str:
    """Text that Qwen's tokenizer turns into exactly n_tokens tokens: "hello hello hello ..."."""
    if n_tokens < 1:
        raise ValueError("a prompt needs at least one token")
    return "hello" + " hello" * (n_tokens - 1)  # "hello" and " hello" are one token each
```

- The trace has lengths, not text. `"hello" + " hello" * (n − 1)` is exactly n tokens for Qwen's tokenizer: "hello" and " hello" (with the space) are one token each.
- Repeated words are fine for timing: the model's speed doesn't depend on what the words mean.

**3. `load_burstgpt`** (lines 19–26)

```python
def load_burstgpt(path: str | Path = BURSTGPT, start: int = 0, n: int = 200) -> list[tuple]:
    """n consecutive requests from the trace as (time, request tokens, response tokens).

    Times are shifted so the first request is at 0.
    """
    rows = pq.read_table(path).slice(start, n).to_pylist()
    t0 = rows[0]["t"]
    return [(r["t"] - t0, r["request_tokens"], r["response_tokens"]) for r in rows]
```

- Reads n consecutive rows from `start` and shifts times so the first request is at 0.

**4. `scale_times`** (lines 29–34)

```python
def scale_times(times: list[float], target_rate: float) -> list[float]:
    """Stretch or squeeze the times so the average rate becomes target_rate, keeping the bursts."""
    span = times[-1] - times[0]
    original_rate = (len(times) - 1) / span if span > 0 else float("inf")
    factor = original_rate / target_rate
    return [t * factor for t in times]
```

- The trace's rate is (requests − 1) ÷ time span. Multiplying every time by original ÷ target changes the average rate but keeps the shape: a burst stays a burst, just faster or slower.

**5. `burstgpt_workload`** (lines 37–55)

```python
def burstgpt_workload(
    n: int,
    target_rate: float,
    start: int = 0,
    max_tokens_cap: int = 256,
    prompt_cap: int = 1024,
    path: str | Path = BURSTGPT,
) -> tuple[list[dict], list[float]]:
    """Payloads with the trace's lengths (capped) and its arrival times scaled to target_rate."""
    rows = load_burstgpt(path, start, n)
    payloads = [
        {
            "model": "folio",
            "prompt": synthetic_prompt(max(1, min(req, prompt_cap))),
            "max_tokens": max(1, min(resp, max_tokens_cap)),
        }
        for _, req, resp in rows
    ]
    return payloads, scale_times([t for t, _, _ in rows], target_rate)
```

- One payload per row: a prompt of the recorded request length and `max_tokens` of the recorded response length.
- Both are capped (prompts at 1,024, replies at `max_tokens_cap`) so one huge request can't dominate a laptop run. A zero-length response still asks for 1 token.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_traces.py`

Scaling, shifting, capping and the prompt length.

**1. A tiny trace** (lines 1–25)

```python
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from folio.bench.traces import burstgpt_workload, load_burstgpt, scale_times, synthetic_prompt

TOKENIZER = Path("models/Qwen2.5-0.5B-Instruct/tokenizer.json")


@pytest.fixture
def trace(tmp_path) -> Path:
    """A three-row trace in the processed BurstGPT format."""
    path = tmp_path / "burstgpt.parquet"
    table = pa.table(
        {
            "t": [100.0, 101.0, 105.0],
            "request_tokens": [20, 5_000, 7],
            "response_tokens": [30, 400, 0],
            "model": ["ChatGPT"] * 3,
        }
    )
    pq.write_table(table, path)
    return path
```

- Three rows written to a temporary Parquet file in the processed format.

**2. Exact prompt lengths** (lines 28–34)

```python
@pytest.mark.skipif(not TOKENIZER.exists(), reason="tokenizer files not downloaded")
@pytest.mark.parametrize("n", [1, 7, 300])
def test_synthetic_prompt_length(n):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER.parent)
    assert len(tok.encode(synthetic_prompt(n))) == n
```

- 1, 7 and 300 tokens with the real tokenizer. Skipped if the tokenizer isn't downloaded.

**3. Scaling** (lines 37–38)

```python
def test_scale_times():
    assert scale_times([0, 1, 3, 6], target_rate=0.25) == [0, 2, 6, 12]  # 0.5 req/s -> 0.25
```

- Times [0, 1, 3, 6] are 0.5 requests per second; at 0.25 they double.

**4. Shifting** (lines 41–42)

```python
def test_window_shift(trace):
    assert [t for t, _, _ in load_burstgpt(trace)] == [0.0, 1.0, 5.0]
```

- The first request moves to time 0.

**5. Caps** (lines 45–52)

```python
def test_caps(trace):
    payloads, times = burstgpt_workload(
        3, target_rate=1.0, max_tokens_cap=64, prompt_cap=100, path=trace
    )
    assert payloads[1]["prompt"].count("hello") == 100  # 5,000 request tokens capped at 100
    assert payloads[1]["max_tokens"] == 64  # 400 response tokens capped at 64
    assert payloads[2]["max_tokens"] == 1  # a zero-length response still asks for one token
    assert times[-1] == pytest.approx(2.0)  # 2 gaps at 1 req/s
```

- A 5,000-token prompt becomes 100 tokens, a 400-token reply 64, and a 0-token reply 1.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_traces.py -q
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

In `notes/c/W5D1.md`: plot or describe the gaps between the first 50 BurstGPT requests: how bursty is it compared with Poisson?

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/run.py
Untracked files:
  folio/bench/traces.py
  notes/c/W5D1.md
  tests/bench/test_traces.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/run.py folio/bench/traces.py notes/c/W5D1.md tests/bench/test_traces.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): replay BurstGPT arrivals scaled to a target rate"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w5d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): replay BurstGPT arrivals scaled to a target rate (C-W5-D1)" --body "Adds folio/bench/traces.py (BurstGPT loading, time scaling, exact-length synthetic prompts, caps) and bench.run --trace burstgpt."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which BurstGPT columns does Folio use?**

Timestamp (for arrival times), Request tokens (prompt length) and Response tokens (max_tokens).

**Q: Why scale time uniformly instead of resampling arrivals at a lower rate?**

Uniform scaling keeps the trace's burst structure (relative gaps, clusters) while lowering the mean rate. Resampling at random would destroy exactly the burstiness the trace is meant to test.

**Q: What breaks if prompts are generated as 'hello ' * n (trailing space each)?**

The token count no longer equals n (the space may tokenize differently), so prompt lengths, memory use and the replay's realism are off.

**Q: A window has 201 requests over 50 s. Scale factor for a target of 0.4 req/s?**

Original rate = 200 / 50 = 4 req/s; s = 4 / 0.4 = 10, so the replay spans 500 s.

**Q: [Interview] How would you benchmark an LLM server under realistic traffic?**

Replay production-like traces (e.g. BurstGPT or Azure LLM traces) that include bursty arrival times and real prompt/response length distributions, time-scaled to the target average rate so burst shapes are preserved; generate prompts with matching token lengths; run open-loop and report tail latencies, since bursts drive p99 and memory pressure.

Needs: C-W4-D3 (open-loop runner)

Unblocks: B-W7-D4 (the memory cap must survive a BurstGPT burst)

## C-W5-D2: Request-rate sweeps: finding where latency breaks

Week 5, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Run the same workload at increasing rates, waiting for the server to go idle between rates and stopping once latency is clearly broken.

### Before you start

- BurstGPT replay is merged.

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
git switch -c c/w5d2-work
```

You should see:

```
Switched to a new branch 'c/w5d2-work'
```

### Step 1: Understand the idea (7 min)

**Why sweep.** Throughput rises with request rate until the server saturates; after that, throughput flattens and queues grow without bound, so TTFT shoots up. The knee of that curve is a system's real capacity. Comparing systems at one rate can mislead: below both knees they look the same, above one knee the difference looks infinite.

**The sweep.** For rates r₁ < r₂ < … (e.g. 0.25, 0.5, 1, 2, 4 req/s), run the same workload (same seed, same requests, same cap) with Poisson arrivals at each rate and write one results file per rate:

```
results/sweep-<tag>/rate-0.25.json, rate-0.5.json, …
results/sweep-<tag>/index.json   # {tag, rates: [...], files: [...], server config}
```

**Stopping early.** Past the knee, runs get slow and uninformative. Stop the sweep when p99 TTFT exceeds a limit (e.g. 30 s), or the failure rate exceeds 5%, and record why in the index.

**Warm-up and cool-down.** Warm the server up once before the sweep. Between rates, wait until the server is idle (poll `/v1/engine/stats` until running == waiting == 0), so one rate's backlog doesn't leak into the next.

**What the Anyscale post shows** (today's reading): throughput vs latency curves for several engines on the same workload, the standard way to compare serving systems. You'll produce the same kind of curve for Folio's own variants: naive, KV cache, static, continuous.

**Hardware realism.** On a laptop CPU with the real model, the knee may be well below 1 req/s. That's fine: the *shape* is what matters, and the same sweep runs unchanged on Colab's T4 in Week 6.

### Step 2: Read (7 min)

Read: [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) by Cade Daniel et al. (Anyscale blog) (article, checked 2026-11-29)

Section "Benchmarking results: Throughput".

Look for:

- How throughput is compared across engines on one workload.
- Where each engine's throughput saturates.
- How results are presented (axes, units).

### Step 3: Write the code (22 min)

#### File 1 of 1 (new file): `folio/bench/sweep.py`

One command for a whole sweep.

**1. Imports** (lines 1–17)

```python
"""Run the same workload at increasing request rates, to find where latency breaks.

Run: python -m folio.bench.sweep --tag kv-cache --rates 0.25,0.5,1,2 --n 20
Writes results/sweep-<tag>/rate-<rate>.json for each rate and an index.json.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from folio.bench import run as bench_run
from folio.bench.results import read_results
```

- It reuses `bench.run` for each rate instead of copying it.

**2. `wait_idle`** (lines 20–39)

```python
async def wait_idle(
    base_url: str, transport=None, timeout_s: float = 600, fallback_s: float = 5.0
) -> None:
    """Wait until the server has nothing running or waiting, so runs don't overlap.

    Servers without GET /v1/engine/stats get a fixed pause instead.
    """
    async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while loop.time() < deadline:
            r = await client.get("/v1/engine/stats")
            if r.status_code == 404:
                await asyncio.sleep(fallback_s)
                return
            stats = r.json()
            if stats["running"] == 0 and stats["waiting"] == 0:
                return
            await asyncio.sleep(0.5)
    raise TimeoutError(f"server still busy after {timeout_s} s")
```

- Polls `GET /v1/engine/stats` every half second until nothing is running or waiting, so one rate's leftovers don't slow the next.
- B adds that endpoint on Thursday; until then the server answers 404 and the sweep just pauses 5 seconds.
- Gives up with a clear error after 10 minutes rather than hanging forever.

**3. Options** (lines 42–57)

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--tag", required=True, help="names the folder: results/sweep-<tag>/")
    ap.add_argument("--rates", required=True, help="comma-separated requests/s, e.g. 0.5,1,2")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-tokens-cap", type=int, default=64)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument(
        "--ttft-p99-limit", type=float, default=30.0, help="stop once p99 TTFT (s) passes this"
    )
    ap.add_argument("--max-fail-rate", type=float, default=0.05, help="stop once this share fails")
    ap.add_argument("--idle-fallback", type=float, default=5.0, help=argparse.SUPPRESS)
    ap.add_argument("--out-root", default="results", help=argparse.SUPPRESS)
    return ap.parse_args(argv)
```

- `--rates 0.5,1,2` lists the rates; `--tag` names the folder.
- Two stopping rules: p99 TTFT above `--ttft-p99-limit`, or more than 5% of requests failing. Past that point higher rates only take longer and teach nothing.
- `argparse.SUPPRESS` hides the options that exist only for tests.

**4. `run`** (lines 60–91)

```python
def run(args: argparse.Namespace, transport=None) -> Path:
    out = Path(args.out_root) / f"sweep-{args.tag}"
    index = {"tag": args.tag, "rates": [], "files": [], "stopped": None}
    for rate in [float(r) for r in args.rates.split(",")]:
        asyncio.run(wait_idle(args.base_url, transport, fallback_s=args.idle_fallback))
        run_args = bench_run.parse_args(
            [
                "--base-url", args.base_url,
                "--name", f"rate-{rate:g}",
                "--n", str(args.n),
                "--rate", str(rate),
                "--seed", str(args.seed),
                "--max-tokens-cap", str(args.max_tokens_cap),
                "--warmup", "0",
                "--out-dir", str(out),
            ]
            + (["--synthetic"] if args.synthetic else [])
        )  # fmt: skip
        summary = read_results(bench_run.run(run_args, transport))["summary"]
        index["rates"].append(rate)
        index["files"].append(f"rate-{rate:g}.json")
        total = summary["completed"] + summary["failed"]
        p99 = summary["ttft_s"]["p99"]
        if total and summary["failed"] / total > args.max_fail_rate:
            index["stopped"] = {"rate": rate, "reason": "fail_rate"}
            break
        if p99 is not None and p99 > args.ttft_p99_limit:
            index["stopped"] = {"rate": rate, "reason": "ttft_p99"}
            break
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return out
```

- For each rate: wait until idle, run one benchmark into `results/sweep-<tag>/rate-<rate>.json`, read its summary, and check the stopping rules.
- `--warmup 0` because the server is already warm after the first rate.
- `index.json` lists the rates and files and why it stopped, so the charts (Thursday) know what to draw.

**5. `main`** (lines 94–101)

```python
def main(argv: list[str] | None = None) -> Path:
    out = run(parse_args(argv))
    print(f"wrote {out}/index.json")
    return out


if __name__ == "__main__":
    main()
```

- Prints where the index went.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_sweep.py`

The sweep against the in-process fake server.

**1. A helper** (lines 1–17)

```python
import json

import httpx
from fastapi import FastAPI

from folio.bench.sweep import parse_args, run, wait_idle
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def sweep(tmp_path, *extra: str):
    args = parse_args(
        ["--tag", "t", "--rates", "1,2,4", "--n", "5", "--synthetic", "--idle-fallback", "0"]
        + ["--out-root", str(tmp_path), *extra]
    )
    app = create_app(FakeEngine(delay_s=0), fake=True)
    return run(args, transport=httpx.ASGITransport(app=app))
```

- Three rates of 5 synthetic requests each, with no idle pause.

**2. The index** (lines 20–25)

```python
def test_sweep_writes_index(tmp_path):
    out = sweep(tmp_path)
    index = json.loads((out / "index.json").read_text())
    assert index["files"] == ["rate-1.json", "rate-2.json", "rate-4.json"]
    assert all((out / f).exists() for f in index["files"])
    assert index["stopped"] is None
```

- One file per rate, all present, and no early stop.

**3. Early stopping** (lines 28–31)

```python
def test_sweep_stops_early(tmp_path):
    out = sweep(tmp_path, "--ttft-p99-limit", "0")
    index = json.loads((out / "index.json").read_text())
    assert index["rates"] == [1.0] and index["stopped"]["reason"] == "ttft_p99"
```

- With a p99 limit of 0, the first rate already breaks it, so only one rate runs.

**4. Waiting** (lines 34–44)

```python
async def test_wait_idle():
    calls = {"n": 0}
    app = FastAPI()

    @app.get("/v1/engine/stats")
    async def stats():
        calls["n"] += 1
        return {"running": 2 if calls["n"] == 1 else 0, "waiting": 0}

    await wait_idle("http://test", transport=httpx.ASGITransport(app=app))
    assert calls["n"] == 2
```

- A stand-in server that is busy on the first poll and idle on the second: `wait_idle` asks exactly twice.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_sweep.py -q
```

You should see:

```
3 passed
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

In `notes/c/W5D2.md`: what "the knee" of a latency-vs-rate curve means and why the sweep stops after it.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/bench/sweep.py
  notes/c/W5D2.md
  tests/bench/test_sweep.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/sweep.py notes/c/W5D2.md tests/bench/test_sweep.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): sweep request rates with idle waits and early stopping"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w5d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): sweep request rates with idle waits and early stopping (C-W5-D2)" --body "Adds python -m folio.bench.sweep: rates in order, idle waits via /v1/engine/stats (5 s fallback), early stop on p99 TTFT or failure rate, index.json."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What happens to TTFT once the request rate exceeds the server's capacity?**

Queues grow without bound, so TTFT rises sharply (in theory without limit) while throughput stops increasing.

**Q: Why wait for the server to be idle between rates?**

Leftover queued or running requests from the previous rate would add load to the next run, inflating its latencies and mixing two rates' effects.

**Q: What breaks if each rate uses a different random sample of ShareGPT?**

Differences between rates would mix load effects with workload differences (longer or shorter prompts), so the curve no longer isolates the effect of rate.

**Q: Throughput is 0.48 req/s at rate 0.5 and 0.52 req/s at rate 1.0, with TTFT p99 jumping from 3 s to 40 s. Where's the knee?**

Around 0.5 req/s: beyond it throughput barely rises while latency explodes, so the server's capacity is roughly 0.5 req/s for this workload.

**Q: [Interview] How do you determine the capacity of a serving system?**

Sweep the offered load (request rate) with a fixed workload, measure throughput and tail latency at each point, and find the knee where throughput saturates and latency explodes; capacity is the highest rate that still meets latency SLOs (goodput). Report the whole curve, not one point.

Needs: C-W4-D5 (bench.run), B-W5-D1 (ITL percentiles in rate sweeps), B-W5-D4 (stats endpoint for wait_idle (lands Thursday; wait_idle sleeps 5 s between rates until then))

Unblocks: C-W5-D3 (static vs continuous sweeps), C-W8-D1 (latency chart)

## C-W5-D3: Static vs continuous batching on the real model

Week 5, day 3 · Must · learn 10 min, build 45 min

**Today's goal:** Let the server choose its scheduler from the command line, record the server's settings in every results file, and sweep static against continuous batching on the real model.

### Before you start

- The sweep is merged.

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
git switch -c c/w5d3-work
```

You should see:

```
Switched to a new branch 'c/w5d3-work'
```

### Step 1: Understand the idea (5 min)

**The experiment.** Same workload, same arrival process, same hardware; only the scheduler changes:
- `--scheduler static --max-num-seqs 8`
- `--scheduler continuous --max-num-seqs 8`

Both with `--runner batched` (A-W5-D5), so a step really is one forward pass for the whole batch. A's BatchedRunner lands Friday: until it merges, run both with `--runner cached` (the scheduler comparison still holds; only absolute throughput changes) and rerun with `batched` before Saturday's integration. Run a short rate sweep for each (yesterday's tool) on the same rates.

**What to expect, and why.** At very low rates, requests rarely overlap, so both behave like one-at-a-time serving. As the rate rises:
- **static** batches wait for their longest member, so short requests finish late and newcomers wait for the whole batch. TTFT rises early; throughput is capped by idle slots.
- **continuous** refills slots every step, so throughput keeps rising until the batch is full, and TTFT stays low for longer.

The Databricks post's section on batch size and the latency-throughput trade-off (today's reading) shows the same tension: bigger batches raise throughput but each step gets slower. Continuous batching gets the throughput without making requests wait for others to finish.

**Report.** For each scheduler and rate: output tokens/s, TTFT p50/p99, TPOT p50. In `results/README.md`, add a table and one paragraph: at which rate does static's TTFT p99 exceed, say, 10 s, and where does continuous's? That rate ratio is a concrete, defensible number for the README and resume.

**Keep it reproducible.** Record the server command line in each results file's config (`--scheduler`, `--runner`, `--max-num-seqs`, model path, dtype). Without it, a results file can't be interpreted later.

### Step 2: Read (5 min)

Read: [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) by Databricks (Megha Agarwal et al.) (article, checked 2026-11-29)

Section "How does batch size affect the trade-off between latency and throughput?".

Look for:

- The throughput-vs-latency curve as batch size grows.
- Why larger batches increase per-request latency.
- How to pick an operating point given a latency target.

### Step 3: Write the code (16 min)

#### File 1 of 4 (edit this file): `folio/bench/run.py`

Results record the server's settings.

**1. Import** (lines 13–13)

```python
import httpx
```

- For one GET request.

**2. Recording it** (lines 66–66)

```python
    config["server"] = fetch_server_config(args.base_url, transport)
```

- Stored under `config.server` in the results file.

**3. `fetch_server_config`** (lines 70–88)

```python
def fetch_server_config(base_url: str, transport=None) -> dict:
    """Ask the server how it was started (GET /v1/engine/config); {} if it can't say."""

    async def get() -> dict:
        async with httpx.AsyncClient(base_url=base_url, transport=transport) as client:
            r = await client.get("/v1/engine/config")
            return r.json() if r.status_code == 200 else {}

    return asyncio.run(get())


def main(argv: list[str] | None = None) -> Path:
    path = run(parse_args(argv))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
```

- Asks the server; an older server without the endpoint gives `{}` instead of an error.

#### File 2 of 4 (edit this file): `folio/server/__main__.py`

Scheduler options, and the settings as a dictionary.

**1. Import** (lines 13–18)

```python
from folio.engine.scheduler import (
    ContinuousScheduler,
    FIFOScheduler,
    Scheduler,
    StaticBatchScheduler,
)
```

- All three schedulers and their shared type.

**2. `parse_args`** (lines 28–29)

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Folio's OpenAI-compatible server")
```

- Parsing moves into its own function so tests can call it with a list of flags.

**3. Three new options** (lines 33–35)

```python
    ap.add_argument("--scheduler", default="continuous", choices=["fifo", "static", "continuous"])
    ap.add_argument("--max-num-seqs", type=int, default=8, help="requests running at once")
    ap.add_argument("--max-num-batched-tokens", type=int, default=4096, help="tokens per step")
```

- Continuous with 8 sequences and 4,096 tokens per step by default, the values B has used all along.

**4. Returning the options** (lines 38–38)

```python
    return ap.parse_args(argv)
```

- `argv=None` means "read the real command line".

**5. `make_scheduler`** (lines 41–46)

```python
def make_scheduler(args: argparse.Namespace) -> Scheduler:
    if args.scheduler == "fifo":
        return FIFOScheduler()
    if args.scheduler == "static":
        return StaticBatchScheduler(args.max_num_seqs, args.max_num_batched_tokens)
    return ContinuousScheduler(args.max_num_seqs, args.max_num_batched_tokens)
```

- Turns the options into a scheduler object.

**6. `server_config`** (lines 49–59)

```python
def server_config(args: argparse.Namespace) -> dict:
    """How the server was started: shown at GET /v1/engine/config and saved with every result."""
    return {
        "model": args.model,
        "device": args.device,
        "dtype": "float32" if args.device == "cpu" else "float16",
        "runner": args.runner,
        "scheduler": args.scheduler,
        "max_num_seqs": args.max_num_seqs,
        "max_num_batched_tokens": args.max_num_batched_tokens,
    }
```

- Everything that affects performance, as plain values. The server shows it and every result saves it, so no number is ever separated from how it was measured.

**7. `build_real_app`** (lines 62–73)

```python
def build_real_app(args: argparse.Namespace) -> FastAPI:
    """Tokenizer + our Qwen2 + a model runner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    runner = RUNNERS[args.runner](model)
    engine = LLMEngine(runner, scheduler=make_scheduler(args), tokenizer=tokenizer)
    return create_app(
        AsyncEngine(engine, tokenizer),
        renderer=ChatRenderer(args.model),
        server_config=server_config(args),
    )
```

- Takes the parsed options, builds the chosen scheduler and passes `server_config` to the app.

**8. `main`** (lines 76–82)

```python
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    uvicorn.run(build_real_app(args), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
```

- Parse, build, serve.

#### File 3 of 4 (edit this file): `folio/server/app.py`

The config endpoint.

**1. A new parameter** (lines 39–39)

```python
    server_config: dict | None = None,
```

- Optional, so tests and the fake server still work.

**2. `GET /v1/engine/config`** (lines 72–75)

```python
    @app.get("/v1/engine/config")
    async def engine_config() -> dict:
        """How this server was started, so every benchmark result can record it."""
        return server_config or {"engine": type(app.state.engine).__name__}
```

- Without a config it at least names the engine class.

#### File 4 of 4 (edit this file): `results/README.md`

You record the comparison.

**1. The table and what it means** (lines 22–40)

```markdown
## Week 5: static vs continuous batching on the real model

`python -m folio.server --device mps --runner cached --scheduler {static,continuous} --max-num-seqs 4`,
then `python -m folio.bench.sweep --tag <scheduler> --rates 0.5,1,2 --n 12`. Apple laptop GPU:

| Rate (req/s) | Scheduler | TTFT p50 | TTFT p99 | TPOT p50 | Output tokens/s |
|---|---|---|---|---|---|
| 0.5 | static | 0.57 s | 3.24 s | 31 ms | 16.8 |
| 0.5 | continuous | 0.11 s | 0.42 s | 64 ms | 16.7 |
| 1 | static | 1.16 s | 4.76 s | 90 ms | 31.2 |
| 1 | continuous | 0.16 s | 4.55 s | 96 ms | 31.2 |
| 2 | static | 5.02 s | 7.72 s | 89 ms | 32.8 |
| 2 | continuous | 4.49 s | 7.60 s | 119 ms | 32.4 |

Continuous batching cuts waiting: a newcomer starts at the next step instead of waiting for a
whole group, so median TTFT drops five- to sevenfold at the lower rates. Throughput doesn't
change, because the cached runner still computes the sequences in a step **one after another**:
more sequences per step means longer steps (higher TPOT), not more tokens per second. Folding
the whole step into one forward pass (the batched runner, A-W5-D5) is what raises throughput.
```

- Use your own numbers. Continuous batching cuts median TTFT five- to sevenfold at low rates: newcomers start at the next step instead of waiting for a whole group.
- Throughput doesn't move, because the cached runner still runs a step's sequences one after another. A's batched runner (Friday) is what raises it.

### Step 4: Test it (26 min)

#### File 1 of 2 (new file): `tests/server/test_cli.py`

Options, endpoint and results file, in-process.

**1. Options build the scheduler** (lines 1–16)

```python
import httpx
from fastapi.testclient import TestClient

from folio.bench.results import read_results
from folio.bench.run import parse_args as bench_args
from folio.bench.run import run as bench_run
from folio.engine.scheduler import ContinuousScheduler, StaticBatchScheduler
from folio.server.__main__ import make_scheduler, parse_args, server_config
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def test_flags_build_the_scheduler():
    static = make_scheduler(parse_args(["--scheduler", "static", "--max-num-seqs", "4"]))
    assert isinstance(static, StaticBatchScheduler) and static.max_batch_size == 4
    assert isinstance(make_scheduler(parse_args([])), ContinuousScheduler)  # the default
```

- `--scheduler static --max-num-seqs 4` gives a static scheduler of size 4; no options give continuous.

**2. The endpoint** (lines 19–28)

```python
def config_app(*flags: str):
    return create_app(
        FakeEngine(delay_s=0), fake=True, server_config=server_config(parse_args(list(flags)))
    )


def test_config_endpoint():
    with TestClient(config_app("--scheduler", "static", "--max-num-seqs", "4")) as client:
        config = client.get("/v1/engine/config").json()
    assert config["scheduler"] == "static" and config["max_num_seqs"] == 4
```

- The fake app with a config from options reports those options.

**3. Saved with the results** (lines 31–37)

```python
def test_results_embed_server_config(tmp_path):
    args = bench_args(
        ["--name", "x", "--synthetic", "--n", "2", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    transport = httpx.ASGITransport(app=config_app("--scheduler", "static"))
    doc = read_results(bench_run(args, transport=transport))
    assert doc["config"]["server"]["scheduler"] == "static"
```

- A benchmark against that app writes `config.server.scheduler = "static"`.

#### File 2 of 2 (edit this file): `tests/server/test_disconnect.py`

Week 3's test uses the new signature.

**1. Import** (lines 55–55)

```python
    from folio.server.__main__ import build_real_app, parse_args
```

- Also `parse_args`.

**2. The call** (lines 63–63)

```python
    with TestClient(build_real_app(parse_args(["--model", str(MODEL_DIR)]))) as http:
```

- `build_real_app` now takes parsed options.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_cli.py -q
```

You should see:

```
3 passed
```

**2. Start the server with static batching**

Use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere. Leave it running.

Mac:

```bash
python -m folio.server --device mps --runner cached --scheduler static --max-num-seqs 4
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner cached --scheduler static --max-num-seqs 4
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Sweep it**

In a second terminal. About 5 minutes.

```bash
python -m folio.bench.sweep --tag static --rates 0.5,1,2 --n 12
```

You should see:

```
wrote results/sweep-static/index.json
```

**4. Repeat with continuous batching**

Stop the first server (Ctrl-C), start this one, then sweep. Same workload, only the scheduler differs.

Mac:

```bash
python -m folio.server --device mps --runner cached --scheduler continuous --max-num-seqs 4
python -m folio.bench.sweep --tag continuous --rates 0.5,1,2 --n 12
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner cached --scheduler continuous --max-num-seqs 4
python -m folio.bench.sweep --tag continuous --rates 0.5,1,2 --n 12
```

You should see:

```
wrote results/sweep-continuous/index.json
```

**5. Read the numbers**

TTFT percentiles at 1 request per second for both. Copy your numbers into the table in `results/README.md`.

```bash
python -c "import json; [print(f, json.load(open(f))['summary']['ttft_s']) for f in ['results/sweep-static/rate-1.json','results/sweep-continuous/rate-1.json']]"
```

**6. Run every check CI runs**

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

In `notes/c/W5D3.md`: why continuous batching lowers TTFT but not throughput with the cached runner.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/run.py
  modified:   folio/server/__main__.py
  modified:   folio/server/app.py
  modified:   results/README.md
  modified:   tests/server/test_disconnect.py
Untracked files:
  notes/c/W5D3.md
  results/sweep-continuous/
  results/sweep-static/
  tests/server/test_cli.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/run.py folio/server/__main__.py folio/server/app.py results/README.md tests/server/test_disconnect.py notes/c/W5D3.md results/sweep-continuous results/sweep-static tests/server/test_cli.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): scheduler flags and /v1/engine/config; results record the server config"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w5d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): scheduler flags and /v1/engine/config; results record the server config (C-W5-D3)" --body "Adds --scheduler/--max-num-seqs/--max-num-batched-tokens, GET /v1/engine/config, server config in every results file, and the static vs continuous sweep in results/README.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which single server flag differs between the two runs?**

--scheduler (static vs continuous); runner, max-num-seqs, model and workload are identical.

**Q: Why must both runs use the batched runner?**

With a per-sequence runner, steps cost N forward passes regardless of scheduler, hiding batching's benefit. With the batched runner, a step costs about one pass for the whole batch, so scheduling quality shows up in throughput and latency.

**Q: What breaks if results files don't record the server's command line?**

Weeks later nobody can tell which scheduler, runner or limits produced a number, so charts can be built from mismatched runs and results can't be reproduced.

**Q: Static TTFT p99 crosses 10 s at 0.3 req/s, continuous at 0.75 req/s. What do you claim?**

Under that latency target, continuous batching sustains about 2.5× the request rate of static batching on this workload and hardware.

**Q: [Interview] How did you show your scheduler improvement was real?**

Same model, hardware, workload sample and Poisson arrivals, varying only the scheduler, with the server configuration embedded in every results file. We swept request rates and compared throughput and tail TTFT, quoting the rate at which each crossed a latency threshold, and backed it with step-level simulations of the same policies.

Needs: B-W3-D2 (static vs continuous benchmark), B-W4-D2 (continuous scheduler), C-W5-D2 (sweeps), A-W5-D5 (BatchedRunner (lands Friday; run with --runner cached until it merges))

Unblocks: B-W5-D4 (the --scheduler and --runner server flags), C-W5-D4 (progression chart points)

## C-W5-D4: Charts with matplotlib: the progression chart

Week 5, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Draw the project's charts only from results files, listed in one spec file, so a single command rebuilds every chart.

### Before you start

- The static vs continuous sweeps are merged.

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
git switch -c c/w5d4-work
```

You should see:

```
Switched to a new branch 'c/w5d4-work'
```

### Step 1: Understand the idea (7 min)

**matplotlib's model.** A **Figure** is the whole image; it contains one or more **Axes** (a plot area with x and y axes); you draw into an Axes with methods like `ax.bar`, `ax.plot`, `ax.set_xlabel`. Use the *explicit* interface (`fig, ax = plt.subplots()`, then `ax.…`), not `plt.plot` on a hidden current figure: explicit code is clearer when a module makes several charts, which is what matplotlib's quick-start guide recommends for anything beyond quick experiments.

**The progression chart.** One bar per system variant, measured on the same workload at the same rate:

```
x: naive | kv-cache | static (batched) | continuous (batched) | (paged, Week 7)
y: output tokens/s        (second panel: TTFT p99, log scale)
```

Two panels side by side (`fig, (ax1, ax2) = plt.subplots(1, 2)`), because throughput (higher is better) and tail latency (lower is better) tell different halves of the story. Label every bar with its value; state the hardware, model, rate and n in the title or a footnote.

**Read from files, never hand-typed numbers.** `plots.py` takes a list of results paths (or a small YAML/JSON chart spec) and reads summaries with `read_results`. If a number changes, rerunning the script updates the chart; nothing is copied by hand.

**The latency-vs-rate chart** (also today, from a sweep): x = request rate, y = TTFT p99 (log scale), one line per system. The knee from C-W5-D2 becomes visible.

**Output.** PNG (for the README) and SVG (crisp in docs), written to `results/charts/`. Use matplotlib's non-interactive `Agg` backend so the script runs on CI and Colab without a display.

### Step 2: Read (12 min)

Read: [Quick start guide](https://matplotlib.org/stable/users/explain/quick_start.html) by Matplotlib documentation (docs, checked 2026-11-29)

Sections "A simple example", "Parts of a Figure", "Coding styles" (The explicit and the implicit interfaces) and "Labelling plots".

Look for:

- Figure vs Axes vs Axis.
- Why the explicit (object-oriented) interface is preferred in modules.
- Axis labels, titles and text annotations.

### Step 3: Write the code (20 min)

#### File 1 of 4 (new file): `folio/bench/plots.py`

Every chart in the project comes from here.

**1. Imports** (lines 1–17)

```python
"""Charts built only from folio.results/v1 files, so every chart can be regenerated.

Run: python -m folio.bench.plots results/charts/spec.json
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files: no screen needed (CI, Colab)
import matplotlib.pyplot as plt  # noqa: E402

from folio.bench.results import read_results  # noqa: E402
```

- `matplotlib.use("Agg")` draws to files instead of a window, so it works in CI and on Colab. It must run before `pyplot` is imported, hence the `noqa: E402` lines.

**2. `load`** (lines 20–23)

```python
def load(path: str | Path) -> dict:
    if not Path(path).exists():
        raise FileNotFoundError(f"results file not found: {path}")
    return read_results(path)
```

- A clear error naming the missing file, instead of a confusing one from deep inside JSON parsing.

**3. `footnote`** (lines 26–31)

```python
def footnote(doc: dict) -> str:
    """Where the numbers came from: device, runner and request rate."""
    env, server = doc["environment"], doc["config"].get("server", {})
    parts = [env.get("device", "?"), f"{server['runner']} runner" if "runner" in server else None]
    parts.append(f"rate {doc['config'].get('rate')} req/s")
    return " · ".join(p for p in parts if p)
```

- Device, runner and rate in small grey text: a chart without them can't be interpreted.

**4. `save`** (lines 34–41)

```python
def save(fig, out: str | Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out.with_suffix(".png"), dpi=150)
    fig.savefig(out.with_suffix(".svg"))
    plt.close(fig)
    return out
```

- PNG for the README and SVG for slides (sharp at any size). `plt.close` frees the figure's memory.

**5. `progression_chart`** (lines 44–56)

```python
def progression_chart(entries: list[tuple[str, str]], out: str | Path) -> Path:
    """One bar per stage of the project: throughput (left) and tail TTFT (right)."""
    docs = [(label, load(path)) for label, path in entries]
    labels = [label for label, _ in docs]
    throughput = [d["summary"]["output_tokens_per_s"] for _, d in docs]
    ttft_p99 = [d["summary"]["ttft_s"]["p99"] for _, d in docs]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.bar_label(left.bar(labels, throughput), fmt="%.1f")
    left.set(title="Throughput (higher is better)", ylabel="output tokens / s")
    right.bar_label(right.bar(labels, ttft_p99, color="tab:orange"), fmt="%.2f")
    right.set(title="Tail latency (lower is better)", ylabel="TTFT p99 (s)")
    fig.text(0.01, 0.01, footnote(docs[0][1]), fontsize=8, color="gray")
    return save(fig, out)
```

- One bar per stage of the project: throughput on the left (higher is better) and p99 TTFT on the right (lower is better).
- `bar_label` prints each value on its bar. Linear axes: a log scale would hide how large the gains are.

**6. `latency_vs_rate_chart`** (lines 59–68)

```python
def latency_vs_rate_chart(sweeps: list[tuple[str, str]], out: str | Path) -> Path:
    """TTFT p99 against request rate, one line per sweep: where each setup breaks."""
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, folder in sweeps:
        index = json.loads((Path(folder) / "index.json").read_text())
        summaries = [load(Path(folder) / f)["summary"] for f in index["files"]]
        ax.plot(index["rates"], [s["ttft_s"]["p99"] for s in summaries], marker="o", label=label)
    ax.set(xlabel="request rate (req/s)", ylabel="TTFT p99 (s)", title="Tail TTFT vs load")
    ax.legend()
    return save(fig, out)
```

- Reads each sweep's `index.json` and draws p99 TTFT against rate, one line per sweep. Where a line shoots up is that setup's limit.

**7. `build_from_spec`** (lines 71–82)

```python
def build_from_spec(spec_path: str | Path) -> list[Path]:
    """Every chart listed in a JSON spec, so one command rebuilds them all."""
    spec = json.loads(Path(spec_path).read_text())
    made = []
    for chart in spec["charts"]:
        if chart["kind"] == "progression":
            made.append(progression_chart([tuple(e) for e in chart["entries"]], chart["out"]))
        elif chart["kind"] == "latency_vs_rate":
            made.append(latency_vs_rate_chart([tuple(e) for e in chart["sweeps"]], chart["out"]))
        else:
            raise ValueError(f"unknown chart kind {chart['kind']!r}")
    return made
```

- Draws every chart listed in the spec. An unknown kind is an error, not silently skipped.

**8. The command** (lines 85–87)

```python
if __name__ == "__main__":
    for path in build_from_spec(sys.argv[1] if len(sys.argv) > 1 else "results/charts/spec.json"):
        print(f"wrote {path}.png and .svg")
```

- `python -m folio.bench.plots` rebuilds all charts.

#### File 2 of 4 (edit this file): `pyproject.toml`

A new dependency.

**1. matplotlib** (lines 21–21)

```toml
    "matplotlib",  # charts (folio/bench/plots.py)
```

- Charts need it, so it's a real dependency: CI's `pip install -e ".[dev]"` must install it too, or the chart tests can't even be imported.

#### File 3 of 4 (new file): `results/charts/README.md`

How to rebuild and add charts.

**1. The whole file** (lines 1–9)

```markdown
# Charts

Every chart is drawn from results files only: `python -m folio.bench.plots results/charts/spec.json`
rebuilds all of them. To add a chart, add an entry to `spec.json` and rerun.

- **progression**: throughput and TTFT p99 for each stage of the project, one bar each.
- **latency_vs_rate**: TTFT p99 against request rate, one line per sweep folder.

Each chart is saved as PNG (for the README) and SVG (sharp at any size).
```

- Charts are never edited by hand: change the spec and rerun.

#### File 4 of 4 (new file): `results/charts/spec.json`

The list of charts. Each week adds entries.

**1. The whole file** (lines 1–20)

```json
{
  "charts": [
    {
      "kind": "progression",
      "out": "results/charts/progression",
      "entries": [
        ["no cache", "results/baseline-nocache-rate0.5.json"],
        ["kv cache", "results/baseline-cached-rate0.5.json"]
      ]
    },
    {
      "kind": "latency_vs_rate",
      "out": "results/charts/static-vs-continuous",
      "sweeps": [
        ["static", "results/sweep-static"],
        ["continuous", "results/sweep-continuous"]
      ]
    }
  ]
}
```

- The progression so far (no cache → KV cache) and the static vs continuous sweeps from yesterday.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/bench/test_plots.py`

Charts are written, from spec, with clear errors.

**1. Fake results** (lines 1–22)

```python
import json

import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.plots import build_from_spec, latency_vs_rate_chart, progression_chart
from folio.bench.results import write_results


def fake_results(folder, name: str, scale: float) -> str:
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.5 * scale], output_tokens=20) for i in range(4)
    ]
    return str(
        write_results(
            name,
            {"rate": 1.0, "server": {"runner": "cached"}},
            records,
            2.0 * scale,
            out_dir=folder,
        )
    )
```

- Four requests whose timings scale with `scale`, written as a real results file.

**2. Both files** (lines 25–32)

```python
def test_progression_chart_files(tmp_path):
    entries = [
        ("slow", fake_results(tmp_path, "a", 2.0)),
        ("fast", fake_results(tmp_path, "b", 1.0)),
    ]
    out = progression_chart(entries, tmp_path / "charts" / "progression")
    for suffix in (".png", ".svg"):
        assert out.with_suffix(suffix).stat().st_size > 1000
```

- PNG and SVG exist and aren't empty.

**3. From a sweep folder** (lines 35–42)

```python
def test_latency_chart_from_index(tmp_path):
    sweep = tmp_path / "sweep-x"
    for rate in (1, 2, 4):
        fake_results(sweep, f"rate-{rate}", float(rate))
    index = {"rates": [1, 2, 4], "files": ["rate-1.json", "rate-2.json", "rate-4.json"]}
    (sweep / "index.json").write_text(json.dumps(index))
    out = latency_vs_rate_chart([("x", str(sweep))], tmp_path / "latency")
    assert out.with_suffix(".png").exists()
```

- Three rates and an index give a chart.

**4. From a spec** (lines 45–56)

```python
def test_spec_builds_every_chart(tmp_path):
    spec = {
        "charts": [
            {
                "kind": "progression",
                "out": str(tmp_path / "p"),
                "entries": [["a", fake_results(tmp_path, "a", 1.0)]],
            }
        ]
    }
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert len(build_from_spec(tmp_path / "spec.json")) == 1
```

- One entry gives one chart.

**5. A missing file** (lines 59–61)

```python
def test_missing_file_errors(tmp_path):
    with pytest.raises(FileNotFoundError, match="nope.json"):
        progression_chart([("x", str(tmp_path / "nope.json"))], tmp_path / "out")
```

- The error message names the file.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_plots.py -q
```

You should see:

```
4 passed
```

**2. Build the charts**

Then open the PNGs and check the bars and lines match your tables.

```bash
python -m folio.bench.plots results/charts/spec.json
```

You should see:

```
wrote results/charts/progression.png and .svg
wrote results/charts/static-vs-continuous.png and .svg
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

In `notes/c/W5D4.md`: what a reader should conclude from each chart in one sentence each.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   pyproject.toml
Untracked files:
  folio/bench/plots.py
  notes/c/W5D4.md
  results/charts/
  tests/bench/test_plots.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add pyproject.toml folio/bench/plots.py notes/c/W5D4.md results/charts tests/bench/test_plots.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): progression and latency-vs-rate charts rebuilt from a spec"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w5d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): progression and latency-vs-rate charts rebuilt from a spec (C-W5-D4)" --body "Adds folio/bench/plots.py (progression and latency-vs-rate charts, PNG+SVG, footnotes) driven by results/charts/spec.json."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What's the difference between a Figure and an Axes in matplotlib?**

The Figure is the whole image; an Axes is one plotting area inside it, with its own x/y axes, where data is drawn.

**Q: Why plot TTFT p99 on a log scale?**

Tail latencies across variants and rates span orders of magnitude (hundreds of ms to tens of seconds). A linear scale squashes the small values into the baseline; a log scale shows relative differences everywhere.

**Q: What breaks if chart values are typed into the script by hand?**

Charts silently go stale or disagree with the results files after a rerun, and nobody can trace a bar back to the run that produced it.

**Q: Why two panels instead of one bar chart?**

Throughput (higher is better) and tail latency (lower is better) have different units and directions; one combined axis can't show both honestly.

**Q: [Interview] How do you make benchmark charts trustworthy?**

Generate them by script from raw results files that embed the full configuration and environment; never type numbers. Show complementary metrics (throughput and tail latency) on appropriate scales, label values, and state hardware, model, workload and rate on the chart. One command should rebuild every chart.

Needs: C-W4-D5 (naive and kv-cache results), C-W5-D3 (static and continuous results)

Unblocks: C-W7-D5 (paged point on the progression chart)

## C-W5-D5: A bench-smoke CI job that uploads results

Week 5, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Add a CI job that starts the whole server with a tiny random model, sends 8 requests through the real benchmark, fails if any don't complete, and uploads the results.

### Before you start

- A's BatchedRunner (A-W5-D5) is merged: the tiny server uses it.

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
git switch -c c/w5d5-work
```

You should see:

```
Switched to a new branch 'c/w5d5-work'
```

### Step 1: Understand the idea (7 min)

**What the smoke benchmark is, and isn't.** It runs Folio's full serving path (server, bridge, engine, a runner) with 8 synthetic requests sent all at once, on a CI machine. It answers one question: *does the whole stack still work under concurrency?* It does **not** measure performance: CI runners are shared, noisy and CPU-only, so their timings mean little.

**Fast enough for every PR.** The real model is too big for this. Use the tiny random-weight model (A's `tiny_config`) behind the batched runner, or the fake model runner, plus a tiny tokenizer. Add a server flag `--tiny` that builds exactly that. The run takes seconds.

**Only when relevant.** GitHub Actions can filter by changed paths:

```yaml
on:
  pull_request:
    paths: ["folio/engine/**", "folio/bench/**", "folio/server/**", "folio/model/runner.py"]
```

So docs-only PRs don't pay for it.

**Artifacts.** `actions/upload-artifact@v4` saves files from a workflow run (here the results JSON and the server log) for download from the run's page. If a PR starts failing, the logs and results are attached to that run.

**The job:**
1. checkout, setup Python with pip cache, install with CPU torch;
2. start `python -m folio.server --tiny --port 8000 &` and wait until `/health` answers;
3. `python -m folio.bench.run --base-url http://localhost:8000 --synthetic --n 8 --rate inf --max-tokens-cap 16 --name smoke`;
4. assert the summary has `completed == 8` and `failed == 0` (a small script, so the job fails loudly);
5. upload `results/smoke.json`, `results/raw/smoke.json` and the server log as an artifact (`if: always()` so they're kept on failure too).

### Step 2: Read (8 min)

Read: [Store and share data with workflow artifacts](https://docs.github.com/en/actions/tutorials/store-and-share-data) by GitHub Docs (docs, checked 2026-11-29)

Sections "Uploading build and test artifacts" (with its "Example") and "Configuring a custom artifact retention period".

Look for:

- The upload-artifact step's `name` and `path` inputs.
- Where artifacts appear in the Actions UI.
- Retention: how long artifacts are kept and how to change it.

### Step 3: Write the code (22 min)

#### File 1 of 3 (new file): `.github/workflows/bench-smoke.yml`

The CI job.

**1. When it runs** (lines 1–9)

```yaml
name: bench-smoke

on:
  pull_request:
    paths:
      - "folio/engine/**"
      - "folio/bench/**"
      - "folio/server/**"
      - "folio/model/runner.py"
```

- Only on pull requests that touch the engine, the benchmark, the server or the runners, so documentation PRs stay fast.

**2. Setup** (lines 11–23)

```yaml
jobs:
  smoke:
    name: bench smoke (tiny model, 8 requests)
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
```

- The same Python and install as the main CI job (CPU-only PyTorch).

**3. Start the server** (lines 24–27)

```yaml
      - name: Start the server
        run: |
          python -m folio.server --tiny --port 8000 > server.log 2>&1 &
          for i in $(seq 1 60); do curl -sf localhost:8000/health && break; sleep 1; done
```

- `&` runs it in the background; the loop waits up to 60 seconds for `/health` to answer.

**4. Benchmark and check** (lines 28–32)

```yaml
      - name: Run the smoke benchmark
        run: >
          python -m folio.bench.run --base-url http://localhost:8000 --synthetic
          --n 8 --rate inf --max-tokens-cap 16 --name smoke
      - run: python scripts/check_smoke.py results/smoke.json 8
```

- 8 requests all at once, up to 16 tokens each, through the real load generator; then the check script.

**5. Upload** (lines 33–41)

```yaml
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: bench-smoke-results
          path: |
            results/smoke.json
            results/raw/smoke.json
            server.log
          retention-days: 14
```

- `if: always()` uploads even when the job fails: the server log is most useful exactly then. Kept 14 days.

#### File 2 of 3 (edit this file): `folio/server/__main__.py`

A `--tiny` option that needs no downloads.

**1. Imports** (lines 19–20)

```python
from folio.model.config import tiny_config
from folio.model.loader import random_weights
```

- The tiny config and seeded random weights from Week 2.

**2. Import** (lines 25–25)

```python
from folio.server.chat import ChatRenderer, PlainRenderer
```

- `PlainRenderer` joins chat messages without Qwen's template files.

**3. The option** (lines 38–38)

```python
    ap.add_argument("--tiny", action="store_true", help="tiny random model: for CI smoke tests")
```

- A flag: present means True.

**4. `CharTokenizer`** (lines 79–86)

```python
class CharTokenizer:
    """A stand-in tokenizer for the tiny model: one token per character, no files needed."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(97 + i % 26) for i in ids)
```

- Stands in for Qwen's tokenizer: one token per character on the way in, letters on the way out. Enough for the server to work end to end.

**5. `build_tiny_app`** (lines 89–99)

```python
def build_tiny_app(args: argparse.Namespace) -> FastAPI:
    """The whole real stack with a tiny random model: fast enough for CI, no downloads."""
    model = Qwen2ForCausalLM(tiny_config(), max_positions=4096)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    tokenizer = CharTokenizer()
    runner = BatchedRunner(model.eval())
    engine = LLMEngine(runner, scheduler=make_scheduler(args), tokenizer=tokenizer)
    config = {**server_config(args), "model": "tiny-random", "runner": "batched"}
    return create_app(
        AsyncEngine(engine, tokenizer), renderer=PlainRenderer(), server_config=config
    )
```

- The real engine, the real scheduler, A's batched runner, the real bridge and app. Only the model weights and tokenizer are stand-ins.
- So the smoke test exercises every line a real request goes through, in seconds, on a CI machine without a GPU.

**6. `main`** (lines 102–109)

```python
def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    app = build_tiny_app(args) if args.tiny else build_real_app(args)
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
```

- `--tiny` picks the tiny app.

#### File 3 of 3 (new file): `scripts/check_smoke.py`

Turns the results file into a pass or fail for CI.

**1. Imports** (lines 1–10)

```python
"""Fail the CI job unless every smoke-test request completed.

Run: python scripts/check_smoke.py results/smoke.json [expected count]
"""

from __future__ import annotations

import sys

from folio.bench.results import read_results
```

- Reads Week 4's results format.

**2. `main`** (lines 13–18)

```python
def main(path: str = "results/smoke.json", expected: int = 8) -> int:
    summary = read_results(path)["summary"]
    ok = summary["completed"] == expected and summary["failed"] == 0
    done, failed = summary["completed"], summary["failed"]
    print(f"completed {done}/{expected}, failed {failed}: {'OK' if ok else 'FAIL'}")
    return 0 if ok else 1
```

- Passes only if exactly the expected number completed and none failed. Returning 1 makes the CI step fail.

**3. Arguments** (lines 21–22)

```python
if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:2], *[int(a) for a in sys.argv[2:3]]))
```

- Optional path and count from the command line; `sys.exit` passes the result to the shell.

### Step 4: Test it (12 min)

#### File 1 of 2 (new file): `tests/bench/test_check_smoke.py`

The check script on good and bad results.

**1. Fake results** (lines 1–14)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from check_smoke import main  # noqa: E402

from folio.bench.metrics import RequestRecord  # noqa: E402
from folio.bench.results import write_results  # noqa: E402


def results(tmp_path, failed: int) -> str:
    records = [RequestRecord(f"r{i}", 0.0, [0.1], output_tokens=1) for i in range(8 - failed)]
    records += [RequestRecord(f"bad{i}", 0.0, ok=False, error="boom") for i in range(failed)]
    return str(write_results("smoke", {}, records, 1.0, out_dir=tmp_path))
```

- Eight records, some of them failed.

**2. Pass and fail** (lines 17–22)

```python
def test_all_ok_passes(tmp_path):
    assert main(results(tmp_path, failed=0), 8) == 0


def test_one_failure_fails(tmp_path):
    assert main(results(tmp_path, failed=1), 8) == 1
```

- All completed gives 0; one failure gives 1.

#### File 2 of 2 (new file): `tests/server/test_tiny.py`

The tiny server works, without starting a process.

**1. The whole file** (lines 1–11)

```python
from fastapi.testclient import TestClient

from folio.server.__main__ import build_tiny_app, parse_args


def test_tiny_server_answers_a_completion():
    with TestClient(build_tiny_app(parse_args(["--tiny"]))) as client:
        assert client.get("/v1/engine/config").json()["model"] == "tiny-random"
        r = client.post("/v1/completions", json={"model": "tiny", "prompt": "hi", "max_tokens": 4})
    assert r.status_code == 200
    assert r.json()["usage"]["completion_tokens"] == 4
```

- One completion of 4 tokens through the tiny app, and the config names the tiny model.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_check_smoke.py tests/server/test_tiny.py -q
```

You should see:

```
3 passed
```

**2. Run the smoke test yourself**

Start the tiny server in one terminal; run the other two lines in a second. This is exactly what CI does. Afterwards delete `results/smoke.json`: it's only a check, not a result to commit.

```bash
python -m folio.server --tiny --port 8001
python -m folio.bench.run --base-url http://localhost:8001 --synthetic --n 8 --rate inf --max-tokens-cap 16 --name smoke
python scripts/check_smoke.py results/smoke.json 8
```

You should see:

```
completed 8/8, failed 0: OK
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

In `notes/c/W5D5.md`: what the smoke job would catch that unit tests don't.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/__main__.py
Untracked files:
  .github/workflows/bench-smoke.yml
  notes/c/W5D5.md
  scripts/check_smoke.py
  tests/bench/test_check_smoke.py
  tests/server/test_tiny.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/__main__.py .github/workflows/bench-smoke.yml notes/c/W5D5.md scripts/check_smoke.py tests/bench/test_check_smoke.py tests/server/test_tiny.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "ci: bench-smoke job runs 8 requests against a tiny server on engine PRs"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w5d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "ci: bench-smoke job runs 8 requests against a tiny server on engine PRs (C-W5-D5)" --body "Adds the bench-smoke workflow (tiny server, 8 requests, check_smoke.py, artifact upload) and python -m folio.server --tiny."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which paths trigger bench-smoke?**

folio/engine, folio/bench, folio/server and folio/model/runner.py.

**Q: Why doesn't bench-smoke measure performance?**

CI runners are shared, CPU-only and noisy, so timings vary run to run for reasons unrelated to the code. The job only checks that the full stack completes requests correctly under concurrency; performance is measured on fixed hardware with the benchmark protocol.

**Q: What breaks if the upload step lacks `if: always()`?**

When the benchmark step fails, later steps are skipped, so the results and server log (exactly what you need to debug the failure) are never uploaded.

**Q: A PR changes only README.md. Does bench-smoke run?**

No: none of the filtered paths changed.

**Q: [Interview] How do you guard a serving system's concurrency behaviour in CI?**

Run a small end-to-end smoke benchmark on relevant PRs: start the real server with a tiny model, send a burst of concurrent streaming requests, assert all complete without errors, and upload results and logs as artifacts. Keep it fast with path filters and tiny models; measure performance separately on fixed hardware.

Needs: C-W4-D5 (bench.run), A-W5-D5 (batched runner for --tiny)

Unblocks: C-W8-D3 (charts and results tooling in CI)

## C-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5

Week 5, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart. Then tag v0.5.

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

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.5` marks the end of Week 5, so anyone can come back to it with `git switch --detach v0.5`.

```bash
git tag -a v0.5 -m "Week 5 milestone"
git push origin v0.5
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.5 --title "Week 5" --generate-notes
```

### Step 6: Check yourself

**Q: Which four variants appear on the progression chart so far?**

naive (no cache), KV cache, static batching (batched runner), continuous batching (batched runner).

**Q: Why is git bisect especially useful in a three-track project?**

Many small PRs from three people land each week; when an integration test breaks, bisect finds the exact commit automatically (with `bisect run` and the failing test), without anyone needing to guess whose change caused it.

**Q: Which test would fail first if a change made BatchedRunner return tokens in the wrong order?**

The conformance suite (tokens per sequence) and the e2e batched == sequential test (outputs mixed between requests).

**Q: What does Week 6 add to the system, and which chart does it eventually change?**

Paged KV memory (A's tensor side, B's block allocator) and a reproducible benchmark protocol (C); it feeds the memory chart (paged vs contiguous) and the paged point on the progression chart in Week 7.

Needs: C-W5-D4 (progression chart), A-W5-D5 (BatchedRunner), B-W5-D5 (e2e equality)

Unblocks: C-W6-D1 (Week 6 starts from v0.5)
