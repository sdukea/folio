# Track C, week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Days: C-W7-D1 Designing the memory-cap experiment, C-W7-D2 A reserved (contiguous) mode to compare against, C-W7-D3 Running the memory-cap experiment on the T4, C-W7-D4 The memory chart, C-W7-D5 The progression on the T4, and a README table nobody types, C-W7-D6 Integration: the memory cap, preemption, the experiment, tag v0.7

## C-W7-D1: Designing the memory-cap experiment

Week 7, day 1 · Must · learn 15 min, build 40 min

**Today's goal:** Write the experiment's spec with predictions before measuring anything, add `ignore_eos` so every request has an exact length, and build the probe that sends one burst and reports what happened.

### Before you start

- Week 6 is merged and tagged v0.6.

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
git switch -c c/w7d1-work
```

You should see:

```
Switched to a new branch 'c/w7d1-work'
```

### Step 1: Understand the idea (7 min)

**The question.** Under a fixed memory cap, how many requests can Folio serve *simultaneously*, with paged KV memory vs contiguous (reserved) KV memory?

**Defining "simultaneous users".** Send a burst of N identical requests at once (prompt P tokens, exactly O output tokens), with `max_num_seqs` set far above N so the slot limit never binds. Folio can serve N simultaneously if, during the run, **all N run at the same time** (peak `running == N` in engine stats) **with zero preemptions**. The *maximum simultaneous users* is the largest N for which that holds, found by sweeping N.

**Fixed output length.** Real models stop at EOS unpredictably, which would make lengths (and memory use) random. Benchmarks commonly force exact lengths: add `ignore_eos: bool = False` to `SamplingParams` (an `interfaces.py` change all three approve) so the engine keeps generating until `max_tokens`. vLLM's benchmarks use the same option.

**Predictions from the formula** (so the experiment can confirm or refute them). With P = 512, O = 512, each request ends with 1,024 tokens = 64 blocks:
- **paged** (blocks allocated on demand): 4,531 blocks at a 2 GiB cap ÷ 64 ≈ **70 users** (minus the watermark);
- **reserved** (each request reserves `max_model_len` = 2,048 tokens up front, emulating per-request contiguous buffers): 4,531 ÷ 128 = **35 users**.

Paging's win here comes from not reserving for tokens that never exist. If requests used their whole 2,048-token budget, the two would tie, which is why the realistic workload matters.

**Variables.**
- Independent: cap (1.5, 2, 3 GiB), KV mode (paged, reserved), later precision (FP16, INT8, INT4: Week 8).
- Dependent: max simultaneous users; for a fixed N above the limit, preemptions, throughput and TTFT p99.
- Controls: T4 GPU, FP16, P = 512, O = 512 (`ignore_eos`), max_model_len 2,048, watermark 0, same commit.

**An optional, realistic variant.** ShareGPT prompts with their real output lengths (`ignore_eos`, capped at 1,024) instead of fixed P/O. Here paged's advantage reflects real length variance.

**Write it down.** `docs/experiments/memory-cap.md`: question, definition, predictions, variables, procedure, what would count as surprising. This document *is* the experiment's spec.

### Step 2: Read (8 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 6.2 "Basic Sampling" (results and the figure on the average number of batched requests).

Look for:

- How the paper relates memory efficiency to the number of requests batched together.
- The workloads (ShareGPT vs Alpaca) and why length distribution matters.
- How results are presented.

### Step 3: Write the code (22 min)

#### File 1 of 5 (new file): `docs/experiments/memory-cap.md`

The experiment's spec, written first.

**1. Question** (lines 1–6)

```markdown
# Experiment: how many users fit under a memory cap?

## Question

With the whole server limited to a fixed amount of memory, how many requests can run at the
same time with paged KV memory, compared with reserving each request's maximum length up front?
```

- One sentence a reader can answer with a number.

**2. Definition** (lines 8–15)

```markdown
## Definition

**Max simultaneous users** for a configuration is the largest burst size `n` such that, when `n`
identical requests arrive at once:

1. all `n` run at the same time (`peak_running == n`, polled from `/v1/engine/stats`),
2. nobody is preempted (`preemptions == 0`), and
3. all `n` complete with exactly `output_tokens` tokens (`ignore_eos: true`).
```

- Three conditions, each measurable from the server's own stats. Without a definition, "how many users fit" means whatever the experimenter wants.

**3. Predictions** (lines 17–29)

```markdown
## Predictions

From block arithmetic (`folio.bench.memcap.predict_max_users`), Qwen2.5-0.5B in FP16
(196,608 B per 16-token block), activation reserve 256 MiB, requests of 512 prompt + 512 output
tokens (64 blocks each), `max_model_len` 2,048 (128 blocks):

| `--memory` | KV blocks | paged | reserved |
|---|---|---|---|
| 1.5 GiB | 1,801 | 28 | 14 |
| 2 GiB | 4,531 | 70 | 35 |
| 3 GiB | 9,993 | 156 | 78 |

`max_num_seqs` is raised above the prediction for every run, so memory is the only limit.
```

- Computed before any run, from block arithmetic: 64 blocks per request when paged, 128 when reserved.
- `max_num_seqs` far above the prediction, so the slot limit never binds.

**4. Variables** (lines 31–36)

```markdown
## Variables

- **Independent:** memory cap (1.5, 2, 3 GiB) and KV mode (`paged`, `reserved`).
- **Dependent:** max simultaneous users; peak memory from `/v1/engine/memory`.
- **Controlled:** model, FP16, the GPU (T4), prompt and output lengths, `temperature 0`,
  watermark 0, `max_num_batched_tokens`, the commit.
```

- What changes, what's measured, and everything held fixed.

**5. Procedure** (lines 38–45)

```markdown
## Procedure

1. Start the server for one (cap, mode) pair: `python -m folio.server --runner paged
   --memory 2GiB --kv-mode paged --max-num-seqs 256 --watermark 0`.
2. Probe burst sizes around the prediction, then bisect to the largest passing `n`
   (`find_max_users`, C-W7-D3). One results file per burst.
3. Restart the server for the next pair, so no state carries over.
4. Compare measured with predicted. Any deviation over 10% gets an explanation.
```

- A fresh server per configuration, and a rule for deviations: more than 10% needs an explanation.

**6. Threats to validity** (lines 47–51)

```markdown
## Threats to validity

- The synthetic prompt is about, not exactly, 512 tokens; the server reports real counts.
- Polling every 100 ms can miss a short peak; bursts are long enough (512 decode steps) that it
  doesn't matter here.
```

- What could make the numbers wrong, and why it doesn't matter here.

#### File 2 of 5 (new file): `folio/bench/memcap.py`

Predict, then probe.

**1. Imports** (lines 1–9)

```python
"""The memory-cap experiment: how many requests fit at the same time under a memory cap?"""

from __future__ import annotations

import asyncio

import httpx

from folio.engine.blocks import num_blocks_for
```

- `httpx` for HTTP, Week 6's block arithmetic for predictions.

**2. `predict_max_users`** (lines 12–29)

```python
def predict_max_users(
    num_blocks: int,
    tokens_per_request: int,
    mode: str,
    max_model_len: int = 2048,
    watermark_blocks: int = 0,
) -> int:
    """How many requests fit at once, from block arithmetic alone.

    paged: a request holds blocks only for the tokens it really has (prompt + output).
    reserved: every request holds blocks for max_model_len tokens from the moment it starts,
    as a contiguous cache must (it can't know in advance how long the answer will be).
    """
    if mode not in ("paged", "reserved"):
        raise ValueError(f"mode must be 'paged' or 'reserved', got {mode!r}")
    usable = num_blocks - watermark_blocks
    per_request = num_blocks_for(tokens_per_request if mode == "paged" else max_model_len)
    return usable // per_request
```

- Paged: blocks for the tokens a request really has. Reserved: blocks for `max_model_len` from the start.
- Usable blocks ÷ blocks per request, rounded down.

**3. `synthetic_prompt`** (lines 32–34)

```python
def synthetic_prompt(prompt_tokens: int) -> str:
    """About prompt_tokens tokens for Qwen's tokenizer: ' hi' is one token."""
    return "hi" + " hi" * (prompt_tokens - 1)
```

- `" hi"` is one token for Qwen, so the prompt's length is easy to control.

**4. `burst_once`: the request** (lines 37–56)

```python
async def burst_once(
    base_url: str,
    n: int,
    prompt_tokens: int,
    output_tokens: int,
    transport: httpx.AsyncBaseTransport | None = None,
    poll_s: float = 0.1,
) -> dict:
    """Send n identical requests at once; report how many ran together and what it cost.

    peak_running comes from polling GET /v1/engine/stats while the burst runs; preemptions
    is the stats' counter after minus before (0 on engines that never preempt).
    """
    payload = {
        "model": "folio",
        "prompt": synthetic_prompt(prompt_tokens),
        "max_tokens": output_tokens,
        "temperature": 0.0,
        "ignore_eos": True,  # every request generates exactly output_tokens
    }
```

- Greedy, with `ignore_eos`: every request generates exactly `output_tokens`.

**5. Sending the burst** (lines 57–77)

```python
    async with httpx.AsyncClient(base_url=base_url, transport=transport, timeout=None) as client:
        await client.post("/v1/engine/memory/reset")
        before = (await client.get("/v1/engine/stats")).json()
        peak_running = 0
        done = asyncio.Event()

        async def poll() -> None:
            nonlocal peak_running
            while not done.is_set():
                stats = (await client.get("/v1/engine/stats")).json()
                peak_running = max(peak_running, stats["running"])
                await asyncio.sleep(poll_s)

        poller = asyncio.create_task(poll())
        responses = await asyncio.gather(
            *(client.post("/v1/completions", json=payload) for _ in range(n))
        )
        done.set()
        await poller
        after = (await client.get("/v1/engine/stats")).json()
        memory = (await client.get("/v1/engine/memory")).json()
```

- Resets the memory peak and reads the stats before, so the numbers belong to this burst only.
- A background task polls `/v1/engine/stats` every 100 ms for the largest `running` count.
- `asyncio.gather` sends all `n` requests at once and waits for every answer.

**6. The report** (lines 78–91)

```python
    completed = sum(
        1
        for r in responses
        if r.status_code == 200 and r.json()["usage"]["completion_tokens"] == output_tokens
    )
    return {
        "n": n,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "peak_running": peak_running,
        "preemptions": after.get("preemptions", 0) - before.get("preemptions", 0),
        "completed": completed,
        "memory": memory,
    }
```

- Completed means status 200 *and* the exact number of tokens. Preemptions are the counter's change during the burst.

#### File 3 of 5 (edit this file): `folio/engine/stop.py`

Respect it.

**1. ** (lines 28–28)

```python
        if token_id in self.eos_ids and not self.params.ignore_eos:
```

- EOS stops the sequence only when `ignore_eos` is off. `max_tokens` still stops it.

#### File 4 of 5 (edit this file): `folio/interfaces.py`

A new sampling option (all three tracks approve `interfaces.py` changes).

**1. `ignore_eos`** (lines 27–27)

```python
    ignore_eos: bool = False  # keep going past EOS until max_tokens (benchmarks need exact lengths)
```

- Off by default: normal requests still stop at EOS.

#### File 5 of 5 (edit this file): `folio/server/schemas.py`

Accept it over HTTP.

**1. Completions** (lines 39–39)

```python
    ignore_eos: bool = False  # not in OpenAI's API; vLLM accepts the same extra field
```

- Not part of OpenAI's API; vLLM accepts the same field, so benchmark clients work with both.

**2. ** (lines 48–48)

```python
            ignore_eos=self.ignore_eos,
```

- Passed into `SamplingParams`.

**3. Chat** (lines 91–91)

```python
    ignore_eos: bool = False
```

- The same for chat requests.

**4. ** (lines 100–100)

```python
            ignore_eos=self.ignore_eos,
```

- And passed on.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_memcap.py`

Predictions, `ignore_eos` and a burst against the fake server.

**1. Imports** (lines 1–14)

```python
import asyncio

import httpx
import pytest

from folio.bench.memcap import burst_once, predict_max_users
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stop import StopChecker
from folio.interfaces import SamplingParams, SequenceStatus
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer
```

- The app, the bridge and the fake runner: a real server without a model.

**2. Predictions** (lines 17–22)

```python
def test_predictions():
    assert predict_max_users(4_531, 1_024, "paged") == 70  # 4,531 // 64 blocks
    assert predict_max_users(4_531, 1_024, "reserved", max_model_len=2_048) == 35  # // 128
    assert predict_max_users(4_531, 1_024, "paged", watermark_blocks=46) == 70
    with pytest.raises(ValueError):
        predict_max_users(4_531, 1_024, "contiguous")
```

- 70 paged and 35 reserved at 2 GiB, as in the spec. A misspelled mode is refused.

**3. `ignore_eos` in the stop checker** (lines 25–28)

```python
def test_ignore_eos():
    checker = StopChecker(SamplingParams(max_tokens=5, ignore_eos=True), eos_ids=frozenset({0}))
    finishes = [checker.update(0, "", i)[1] for i in range(1, 6)]  # EOS every time
    assert finishes == [None] * 4 + [SequenceStatus.FINISHED_LENGTH]
```

- EOS five times in a row: it stops only at `max_tokens`.

**4. ...and in the engine** (lines 31–37)

```python
def test_ignore_eos_through_engine():
    runner = FakeModelRunner(eos_after={"r": 2})  # EOS as the 2nd output token
    engine = LLMEngine(runner)
    engine.add_request("r", [1, 2], SamplingParams(max_tokens=5, ignore_eos=True))
    while engine.has_unfinished():
        engine.step()
    assert engine.seqs["r"].num_output_tokens == 5
```

- The fake runner emits EOS at token 2; the request still gets all 5.

**5. A tiny tokenizer** (lines 40–45)

```python
class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "x" * len(ids)
```

- One token per character.

**6. A burst** (lines 48–61)

```python
def test_burst_once_fake():
    runner = FakeModelRunner(vocab_size=256, decode_s=0.005)
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=8))
    app = create_app(AsyncEngine(engine, CharTokenizer()), renderer=PlainRenderer())

    async def go():
        async with app.router.lifespan_context(app):  # starts the engine loop, as a server does
            transport = httpx.ASGITransport(app=app)
            return await burst_once("http://t", 4, 10, 20, transport=transport, poll_s=0.01)

    result = asyncio.run(go())
    assert result["peak_running"] == 4
    assert result["preemptions"] == 0
    assert result["completed"] == 4
```

- `lifespan_context` starts the app's engine loop as a real server does; `ASGITransport` sends HTTP requests to the app in-process.
- 4 requests ran together, none preempted, all complete.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_memcap.py -q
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

In `notes/c/W7D1.md`: your own predictions table for the three caps, computed by hand.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/stop.py
  modified:   folio/interfaces.py
  modified:   folio/server/schemas.py
Untracked files:
  docs/experiments/
  folio/bench/memcap.py
  notes/c/W7D1.md
  tests/bench/test_memcap.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/stop.py folio/interfaces.py folio/server/schemas.py docs/experiments folio/bench/memcap.py notes/c/W7D1.md tests/bench/test_memcap.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): the memory-cap experiment: spec, predictions, ignore_eos and a burst probe"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w7d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): the memory-cap experiment: spec, predictions, ignore_eos and a burst probe (C-W7-D1)" --body "Adds docs/experiments/memory-cap.md (definition, predictions, procedure), SamplingParams.ignore_eos through the API, and folio/bench/memcap.py (predict_max_users, burst_once)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How does Folio define 'maximum simultaneous users' under a cap?**

The largest number N of identical requests sent at once that all run at the same time (peak running = N) with zero preemptions, with the slot limit set high enough not to bind.

**Q: Why does the experiment need ignore_eos?**

Without it, outputs stop at unpredictable EOS tokens, so memory use per request varies run to run and between configurations, making 'how many fit' noisy and unfair. Fixed output lengths make memory demand deterministic.

**Q: What breaks if max_num_seqs is left at 8 during the sweep?**

Peak running can never exceed 8, so every configuration appears to max out at 8 users: you'd be measuring the slot limit, not memory.

**Q: Cap with 9,993 blocks, P = O = 512. Predicted paged and reserved (2,048) users?**

Paged: 9,993 // 64 = 156; reserved: 9,993 // 128 = 78.

**Q: [Interview] How did you measure the effect of paged KV memory?**

We fixed a memory cap and hardware, sent bursts of N identical fixed-length requests (ignore_eos), and found the largest N that all ran concurrently without preemption, for paged allocation vs per-request reservation of the max context. We compared measurements with formula predictions from bytes per token and block counts, and repeated with realistic ShareGPT length distributions.

Needs: A-W1-D4 (the memory-cap experiment uses them), C-W6-D2 (memory endpoint), B-W7-D1 (--memory)

Unblocks: C-W7-D2 (reserved mode), C-W7-D3 (the runs)

## C-W7-D2: A reserved (contiguous) mode to compare against

Week 7, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Add a KV mode that reserves `max_model_len` tokens for every request up front, as a contiguous cache must, so the experiment can measure exactly what paging buys.

### Before you start

- B-W7-D2's admission control is merged (it adds `max_model_len`).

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
git switch -c c/w7d2-work
```

You should see:

```
Switched to a new branch 'c/w7d2-work'
```

### Step 1: Understand the idea (7 min)

**What the old way does.** Before PagedAttention, serving systems (Orca, FasterTransformer, as described in the Anyscale post and vLLM §3) allocated each request a contiguous KV buffer sized for the maximum possible sequence length when it started. That reservation is held until the request finishes, even if it ends after 50 tokens.

**Emulating it with blocks.** Folio doesn't need a second cache implementation to model that memory behaviour. In **reserved mode**, the BlockManager allocates `num_blocks_for(max_model_len)` blocks for a request **at admission**, all at once, and never allocates more. Admission therefore asks "are 128 blocks free?" (for 2,048 tokens) instead of "are the prompt's blocks free?". Same engine, same paged runner, same kernels; only the allocation *policy* differs, which is exactly the variable the experiment isolates.

This captures the main source of waste the vLLM paper identifies (reserved but unused slots). It doesn't capture *external* fragmentation of a real contiguous allocator, so reserved mode is, if anything, slightly generous to the old approach: a conservative baseline.

**What the Anyscale post adds** (today's reading): its "PagedAttention and vLLM" section explains how paged memory lets vLLM batch far more sequences than systems with reserved buffers, which shows up directly as higher throughput. Folio's experiment measures the memory side of that claim on edge hardware.

**Flags.** `--kv-mode paged|reserved` and `--max-model-len 2048` (B-W7-D2 added max_model_len). In reserved mode:
- requests with `prompt + max_tokens > max_model_len` are rejected (they'd overflow their reservation);
- `may_append` never allocates (the reservation already covers every position);
- preemption still works (it frees the whole reservation).

**Report it everywhere.** `GET /v1/engine/config` shows `kv_mode`; every results file records it via the server config. A memory chart with an unlabelled baseline is useless.

### Step 2: Read (5 min)

Read: [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) by Cade Daniel et al. (Anyscale blog) (article, checked 2026-11-29)

Section "PagedAttention and vLLM".

Look for:

- How reserved per-request memory limits batch size.
- How paged memory raises the number of sequences batched together.
- The link between memory efficiency and throughput.

### Step 3: Write the code (22 min)

#### File 1 of 4 (edit this file): `folio/engine/block_manager.py`

One policy switch in B's block manager (B reviews).

**1. The docstring** (lines 14–18)

```python
    """mode="paged": blocks for the tokens a sequence has now, one more every block_size tokens.
    mode="reserved": blocks for max_model_len tokens at admission, never more. This is what a
    contiguous cache must do (it can't know the answer's length), kept as a baseline to measure
    what paging buys.
    """
```

- What each mode does, and why reserved exists.

**2. Two parameters** (lines 26–27)

```python
        mode: str = "paged",
        max_model_len: int | None = None,
```

- Paged by default: nothing changes for anyone else.

**3. Checks** (lines 29–33)

```python
        if mode not in ("paged", "reserved"):
            raise ValueError(f"mode must be 'paged' or 'reserved', got {mode!r}")
        if mode == "reserved" and max_model_len is None:
            raise ValueError("reserved mode needs max_model_len: how much to reserve per request")
        self.mode, self.max_model_len = mode, max_model_len
```

- A typo is refused, and reserved mode can't run without knowing how much to reserve.

**4. `tokens_to_admit`** (lines 40–42)

```python
    def tokens_to_admit(self, num_tokens: int) -> int:
        """How many tokens' worth of blocks a sequence with num_tokens tokens needs to start."""
        return self.max_model_len if self.mode == "reserved" else num_tokens
```

- The one difference: reserved asks for `max_model_len` tokens of blocks, paged for the tokens the sequence has.

**5. `can_allocate`** (lines 45–46)

```python
        """Would the sequence's blocks fit and still leave the watermark free?"""
        needed = BlockTable(self.block_size).blocks_needed(self.tokens_to_admit(seq.num_tokens))
```

- Uses `tokens_to_admit`.

**6. `allocate`** (lines 50–54)

```python
        """Blocks to start: the prompt (paged) or max_model_len (reserved). seq.block_table
        mirrors them for the runner."""
        table = BlockTable(self.block_size)
        # raises OutOfBlocks if it can't
        table.ensure_capacity(self.tokens_to_admit(seq.num_tokens), self.allocator)
```

- So does the allocation itself.

**7. `can_append`** (lines 60–61)

```python
        if self.mode == "reserved":
            return True  # its reservation already covers every position up to max_model_len
```

- A reserved sequence never needs another block: its reservation covers every position.

#### File 2 of 4 (edit this file): `folio/engine/engine.py`

Admission checks the same rule.

**1. ** (lines 88–89)

```python
        admit = num_blocks_for(bm.tokens_to_admit(prompt_len), bs)
        if admit > admit_limit or num_blocks_for(total, bs) > num_blocks:
```

- A reserved request needs its whole reservation to fit, not just its prompt.

#### File 3 of 4 (edit this file): `folio/engine/factory.py`

Passed through.

**1. ** (lines 32–32)

```python
    kv_mode: str = "paged",
```

- The option.

**2. ** (lines 43–45)

```python
    block_manager = BlockManager(
        num_blocks, block_size, watermark=watermark, mode=kv_mode, max_model_len=max_model_len
    )
```

- `max_model_len` is the reservation's size.

#### File 4 of 4 (edit this file): `folio/server/__main__.py`

`--kv-mode`.

**1. The flag** (lines 51–53)

```python
    ap.add_argument(
        "--kv-mode", default="paged", choices=["paged", "reserved"], help="see BlockManager"
    )
```

- `choices` makes argparse refuse anything else.

**2. ** (lines 79–79)

```python
        "kv_mode": args.kv_mode,
```

- In the config, so every result is labelled.

**3. ** (lines 109–109)

```python
            kv_mode=args.kv_mode,
```

- To the factory.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_reserved_mode.py`

Reserved holds more and fits fewer, with the same outputs.

**1. Imports** (lines 1–12)

```python
import pytest

from folio.bench.memcap import predict_max_users
from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, RequestTooLarge
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
```

- The block manager, the factory and the prediction function.

**2. `fake_engine`** (lines 15–18)

```python
def fake_engine(mode: str, num_blocks: int = 16, max_model_len: int = 64) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0, mode=mode, max_model_len=max_model_len)
    scheduler = ContinuousScheduler(max_num_seqs=32, block_manager=bm)
    return LLMEngine(FakeModelRunner(vocab_size=256, check_tables=True), scheduler=scheduler)
```

- 16 blocks, 32 slots: memory is the only limit.

**3. `peak_running`** (lines 21–26)

```python
def peak_running(engine: LLMEngine) -> int:
    peak = 0
    while engine.has_unfinished():
        engine.step()
        peak = max(peak, len(engine.scheduler.running))
    return peak
```

- Runs to the end and returns the most requests that ever ran together.

**4. Allocated once** (lines 29–39)

```python
def test_reserved_allocates_once():
    engine = fake_engine("reserved", max_model_len=64)
    engine.add_request("r", list(range(10)), SamplingParams(max_tokens=40))
    engine.step()  # prefill: 4 blocks for 64 tokens, though the prompt needs only 1
    bm = engine.scheduler.block_manager
    assert bm.allocator.num_allocated == 4
    while engine.has_unfinished():
        engine.step()
        if engine.has_unfinished():
            assert bm.allocator.num_allocated == 4  # never grows during 40 decode steps
    assert bm.allocator.num_allocated == 0
```

- 4 blocks for 64 tokens at admission, though the prompt needs 1, and never more during 40 decode steps.

**5. 4 vs 8** (lines 42–51)

```python
def test_reserved_concurrency():
    # 16 blocks; each request ends at 32 tokens (16 prompt + 16 output) = 2 blocks.
    # 8 requests: paged runs all of them together; reserved only 4 at a time.
    # (More than 8 in paged mode would run out of blocks mid-decode: B-W7-D3's preemption.)
    for mode, expected in [("reserved", 4), ("paged", 8)]:
        engine = fake_engine(mode)
        for i in range(8):
            engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))
        assert peak_running(engine) == expected
        assert expected == predict_max_users(16, 32, mode, max_model_len=64)
```

- The same 8 requests: reserved runs 4 at a time, paged all 8. Both match `predict_max_users`.

**6. Overflow** (lines 54–59)

```python
def test_reserved_rejects_overflow():
    engine = build_paged_engine(
        tiny_model(), kv_budget_bytes=10**6, kv_mode="reserved", max_model_len=64
    )
    with pytest.raises(RequestTooLarge, match="max_model_len"):
        engine.add_request("r", list(range(40)), SamplingParams(max_tokens=30))  # 70 > 64
```

- 70 tokens can't fit a 64-token reservation.

**7. Needs a size** (lines 62–64)

```python
def test_reserved_needs_max_model_len():
    with pytest.raises(ValueError, match="max_model_len"):
        BlockManager(16, mode="reserved")
```

- No `max_model_len`, no reserved mode.

**8. The tiny model** (lines 67–70)

```python
def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- As usual.

**9. Same outputs** (lines 73–84)

```python
def test_modes_same_outputs():
    model = tiny_model()
    budget = 48 * 16 * kv_bytes_per_token(model)
    outputs = {}
    for mode in ("paged", "reserved"):
        engine = build_paged_engine(model, kv_budget_bytes=budget, kv_mode=mode, max_model_len=64)
        for i, (n, m) in enumerate([(3, 20), (17, 15), (30, 30)]):
            engine.add_request(f"r{i}", list(range(1, n + 1)), SamplingParams(0, max_tokens=m))
        while engine.has_unfinished():
            engine.step()
        outputs[mode] = {rid: s.output_token_ids for rid, s in engine.seqs.items()}
    assert outputs["paged"] == outputs["reserved"]
```

- Only the allocation policy differs, so the tokens are identical.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_reserved_mode.py -q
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

In `notes/c/W7D2.md`: why reserved mode is a conservative baseline.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/block_manager.py
  modified:   folio/engine/engine.py
  modified:   folio/engine/factory.py
  modified:   folio/server/__main__.py
Untracked files:
  notes/c/W7D2.md
  tests/engine/test_reserved_mode.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/block_manager.py folio/engine/engine.py folio/engine/factory.py folio/server/__main__.py notes/c/W7D2.md tests/engine/test_reserved_mode.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): a reserved KV mode (max length up front) to compare paging against"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w7d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): a reserved KV mode (max length up front) to compare paging against (C-W7-D2)" --body "Adds BlockManager(mode="reserved") that reserves max_model_len tokens of blocks at admission and never grows, --kv-mode in the server, and tests (4 vs 8 concurrent requests, identical outputs). Reviewer: B."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How many blocks does reserved mode allocate per request with max_model_len 2,048?**

128 (2,048 / 16), all at admission.

**Q: Why emulate the contiguous baseline with block policy instead of using the old contiguous runner?**

It changes only the allocation policy: same runner, kernels, scheduler and code paths. Any difference in users served is then due to memory management alone, not to unrelated implementation differences.

**Q: Why is reserved mode a conservative (generous) baseline?**

A real contiguous allocator also suffers external fragmentation (gaps between buffers), which reserved blocks don't, so the old approach would do slightly worse in reality than this emulation; paging's measured advantage is a lower bound.

**Q: Pool 4,531 blocks, max_model_len 2,048: reserved users?**

4,531 // 128 = 35.

**Q: [Interview] What was your baseline for showing the value of paged KV memory?**

The same engine with a reservation policy: each request reserves KV blocks for the maximum context length at admission (like per-request contiguous buffers in pre-vLLM systems), versus on-demand block allocation. Only the policy changes, so differences in concurrent users and latency isolate memory management; the emulation ignores external fragmentation, making it a conservative baseline.

Needs: C-W7-D1 (experiment spec), B-W7-D2 (max_model_len (same day; work from B's branch until it merges))

Unblocks: C-W7-D3 (paged vs reserved runs)

## C-W7-D3: Running the memory-cap experiment on the T4

Week 7, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Find the largest burst that fits for each (cap, mode) by probing around the prediction and bisecting, and add the experiment to the T4 notebook.

### Before you start

- The reserved mode is merged.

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
git switch -c c/w7d3-work
```

You should see:

```
Switched to a new branch 'c/w7d3-work'
```

### Step 1: Understand the idea (7 min)

**The grid.**
- caps: 1.5 GiB, 2 GiB, 3 GiB;
- modes: paged, reserved;
- N (burst size): start from the prediction and search around it (e.g. predicted ± 20%, then bisect) to find the largest N with all-running-and-no-preemption;
- fixed: P = 512, O = 512 (`ignore_eos`), max_model_len 2,048, watermark 0, FP16, max_num_seqs 256, same commit.

**How many runs.** For each (cap, mode), a bisection over N takes ~5–7 bursts. Each burst of N requests generates N × 512 tokens; on a T4 with the batched paged runner that's minutes for large N. Total: a couple of hours across 6 configurations, run with the Colab notebook (C-W6-D4) copying results to Google Drive after each configuration, so a disconnection loses at most one.

**How the vLLM paper set up its experiments** (today's reading, §6.1): fixed model and hardware, synthetic request traces built from datasets' length distributions with Poisson arrivals, and clearly stated metrics. Folio's memory-cap experiment differs (bursts rather than arrivals, to isolate memory), but the discipline is the same: every setting stated, every result attributable.

**What to record per burst** (one results file each, protocol-compliant): N, cap, mode, peak running, preemptions, completed, peak memory (`/v1/engine/memory`), plus the server's config and the environment. The memcap tool writes an index per (cap, mode) with the found maximum.

**Compare with predictions.** For each configuration, table: predicted vs measured max users. Small shortfalls are expected (the watermark, activation memory). Large deviations need an explanation before the chart is drawn: active benchmarking again. Typical culprits: the slot limit binding by accident, preemptions caused by activation memory pushing the real budget lower, a wrong `max_model_len`.

**Optional: the realistic variant** at 2 GiB: ShareGPT prompts with `ignore_eos` and their real output lengths (capped at 1,024). There, "users that fit" depends on the mix, which is the honest version of the claim.

### Step 2: Read (8 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 6.1 "Experimental Setup".

Look for:

- How models, hardware and workloads are specified.
- How synthetic traces are derived from real datasets' length distributions.
- Which baselines are compared and how they're configured.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/bench/memcap.py`

The search.

**1. Imports** (lines 5–5)

```python
import argparse
```

- For the command line.

**2. ** (lines 7–9)

```python
import json
from collections.abc import Awaitable, Callable
from pathlib import Path
```

- Files, and a type for the burst function.

**3. ** (lines 13–13)

```python
from folio.bench.env import environment
```

- Week 6's environment record (GPU, versions, commit).

**4. Schema and type** (lines 99–100)

```python
MEMCAP_SCHEMA = "folio.memcap/v1"
Burst = Callable[..., Awaitable[dict]]
```

- `Burst` is any async function that returns a burst report: the real one, or a fake in tests.

**5. `passed`** (lines 103–106)

```python
def passed(result: dict) -> bool:
    """All n ran together, nobody was preempted, and every request finished in full."""
    n = result["n"]
    return result["peak_running"] == n and result["preemptions"] == 0 and result["completed"] == n
```

- The spec's three conditions, in one line.

**6. `find_max_users`: probing** (lines 109–138)

```python
async def find_max_users(
    base_url: str,
    predicted: int,
    prompt_tokens: int,
    output_tokens: int,
    out_dir: str | Path,
    *,
    config: dict | None = None,
    burst: Burst = burst_once,
    transport: httpx.AsyncBaseTransport | None = None,
) -> int:
    """The largest burst that passes, found by probing around the prediction and bisecting.

    Writes one file per burst (n-<n>.json) and index.json with the answer and every probe.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[int, dict] = {}

    async def probe(n: int) -> bool:
        if n not in results:
            results[n] = await burst(base_url, n, prompt_tokens, output_tokens, transport=transport)
            doc = {
                "schema": MEMCAP_SCHEMA,
                "config": config or {},
                "environment": environment(),
                "burst": results[n],
            }
            (out_dir / f"n-{n}.json").write_text(json.dumps(doc, indent=2) + "\n")
        return passed(results[n])
```

- Everything after `*` must be named. `burst=burst_once` by default; tests pass a fake.
- `probe(n)` runs a burst once (results are remembered, so no burst is ever sent twice) and saves it as `n-<n>.json`.

**7. The search** (lines 140–164)

```python
    lo, hi = max(1, int(predicted * 0.8)), int(predicted * 1.2) + 1
    while not await probe(lo):  # the prediction was too high: walk down until something passes
        if lo == 1:
            lo = 0
            break
        hi, lo = lo, max(1, lo // 2)
    while lo and await probe(hi):  # too low: walk up until something fails
        lo, hi = hi, hi * 2
    while hi - lo > 1:  # now lo passes and hi fails: halve the gap until they touch
        mid = (lo + hi) // 2
        if await probe(mid):
            lo = mid
        else:
            hi = mid
    index = {
        "schema": MEMCAP_SCHEMA,
        "max_users": lo,
        "predicted": predicted,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "config": config or {},
        "probes": {str(n): passed(r) for n, r in sorted(results.items())},
    }
    (out_dir / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    return lo
```

- Start at 80% and 120% of the prediction.
- If 80% fails, halve until something passes; if 120% passes, double until something fails.
- Then bisect: `lo` always passes and `hi` always fails, and the gap halves each time.
- `index.json` records the answer, the prediction and every probe.

**8. Command line** (lines 167–187)

```python
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Find the max simultaneous users of a server")
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--predicted", type=int, required=True, help="from predict_max_users")
    ap.add_argument("--prompt-tokens", type=int, default=512)
    ap.add_argument("--output-tokens", type=int, default=512)
    ap.add_argument("--out-dir", required=True, help="e.g. results/memcap/2GiB-paged")
    args = ap.parse_args(argv)
    config = httpx.get(f"{args.base_url}/v1/engine/config").json()
    found = asyncio.run(
        find_max_users(
            args.base_url, args.predicted, args.prompt_tokens, args.output_tokens,
            args.out_dir, config=config,
        )
    )  # fmt: skip
    print(f"max simultaneous users: {found} (predicted {args.predicted})")
    return found


if __name__ == "__main__":
    main()
```

- Reads the server's config to save with the results.

#### File 2 of 2 (edit this file): `notebooks/colab_benchmark.py`

The experiment, as a notebook cell.

**1. Parameters** (lines 15–16)

```python
MEMCAP = False  # True: also run the memory-cap experiment (cell 8), about 1 hour on a T4
MEMCAP_CAPS, MEMCAP_TOKENS = ["1.5GiB", "2GiB", "3GiB"], (512, 512)  # (prompt, output)
```

- Off by default: the experiment takes about an hour.

**2. ** (lines 88–88)

```python
# %% 7. Stop the server
```

- Cell 7 only stops the main server now.

**3. Cell 8: one server per configuration** (lines 93–117)

```python
# %% 8. Memory-cap experiment: a fresh server per (cap, mode), so no state carries over
if MEMCAP:
    import json

    from folio.bench.memcap import predict_max_users

    for cap in MEMCAP_CAPS:
        for mode in ("paged", "reserved"):
            flags = (
                f"--device cuda --runner paged --memory {cap} --kv-mode {mode}"
                " --max-model-len 2048 --watermark 0 --max-num-seqs 256"
            )
            with open(f"results/server-{cap}-{mode}.log", "w") as mlog:
                srv = subprocess.Popen(
                    [sys.executable, "-m", "folio.server", *flags.split()],
                    stdout=mlog,
                    stderr=mlog,
                )
                for _ in range(180):  # wait until it answers, as in cell 4
                    try:
                        urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                        break
                    except OSError:
                        time.sleep(1)
                config = json.load(urllib.request.urlopen("http://localhost:8000/v1/engine/config"))
```

- Six servers in turn (3 caps × 2 modes), each fresh, waiting for `/health` as cell 4 does.

**4. Probing** (lines 118–129)

```python
                blocks = config["memory"]["num_blocks"]
                predicted = predict_max_users(blocks, sum(MEMCAP_TOKENS), mode, 2048)
                p, o = MEMCAP_TOKENS
                out = f"results/memcap/{cap}-{mode}"
                print(sh(
                    f"{sys.executable} -m folio.bench.memcap --predicted {predicted}"
                    f" --prompt-tokens {p} --output-tokens {o} --out-dir {out}"
                ))  # fmt: skip
                srv.terminate()
                srv.wait()
            if DRIVE_DIR:
                shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
```

- The prediction uses the block count the server really has.
- Results are copied to Drive after each configuration.

**5. ** (lines 131–131)

```python
# %% 9. Copy everything one last time
```

- The final copy moves to cell 9.

### Step 4: Test it (12 min)

#### File 1 of 1 (edit this file): `tests/bench/test_memcap.py`

The search, on fake servers.

**1. ** (lines 2–2)

```python
import json
```

- To read the index.

**2. ** (lines 7–7)

```python
from folio.bench.memcap import burst_once, find_max_users, predict_max_users
```

- The new function.

**3. Finds 37** (lines 65–79)

```python
def test_find_max_users_fake(tmp_path):
    calls = []

    async def fake_burst(base_url, n, prompt_tokens, output_tokens, transport=None):
        calls.append(n)
        ok = n <= 37  # this "server" fits 37 at once
        return {"n": n, "peak_running": n if ok else 37, "preemptions": 0 if ok else 3,
                "completed": n}  # fmt: skip

    found = asyncio.run(find_max_users("http://t", 35, 512, 512, tmp_path, burst=fake_burst))
    assert found == 37
    assert len(calls) <= 8 and len(calls) == len(set(calls))  # no burst is sent twice
    index = json.loads((tmp_path / "index.json").read_text())
    assert index["max_users"] == 37 and index["probes"]["38"] is False
    assert (tmp_path / "n-37.json").exists()
```

- A fake server that fits 37: found in at most 8 bursts, none repeated, with 38 recorded as failing.

**4. A bad prediction** (lines 82–87)

```python
def test_find_max_users_far_off(tmp_path):
    async def fake_burst(base_url, n, prompt_tokens, output_tokens, transport=None):
        ok = n <= 5
        return {"n": n, "peak_running": n, "preemptions": 0 if ok else 1, "completed": n}

    assert asyncio.run(find_max_users("http://t", 70, 1, 1, tmp_path, burst=fake_burst)) == 5
```

- Predicted 70, really 5: the search walks down and still finds it.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_memcap.py -q
```

You should see:

```
6 passed
```

**2. Run the experiment on the T4**

About an hour. Each configuration's folder (`results/memcap/2GiB-paged/` and so on) holds one file per burst and an `index.json`. Compare each `max_users` with its prediction; explain any gap over 10% in the experiment doc.

```bash
# In the Colab notebook: set MEMCAP = True, then Runtime → Run all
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

In `notes/c/W7D3.md`: predicted vs measured for each of the six configurations.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/memcap.py
  modified:   notebooks/colab_benchmark.py
  modified:   tests/bench/test_memcap.py
Untracked files:
  notes/c/W7D3.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/memcap.py notebooks/colab_benchmark.py tests/bench/test_memcap.py notes/c/W7D3.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): find the max simultaneous users by bisection; memory-cap cells in the T4 notebook"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w7d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): find the max simultaneous users by bisection; memory-cap cells in the T4 notebook (C-W7-D3)" --body "Adds find_max_users (probe around the prediction, then bisect; one file per burst plus index.json), a CLI, and the memory-cap cell in the T4 notebook."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which three conditions define a passing burst?**

Peak running equals N, zero preemptions, and all N requests completed.

**Q: Why bisect around the prediction instead of sweeping N from 1 upward?**

Each burst is expensive (N × 512 tokens). Starting near the formula's prediction and bisecting finds the maximum in a handful of bursts instead of dozens.

**Q: Measured paged max at 2 GiB is 52, predicted 70. What do you check first?**

Whether activation memory or the watermark is larger than assumed (real KV budget lower), whether the slot limit or token budget bound concurrency, and whether preemptions started from block-boundary growth earlier than expected. Read engine stats and memory for the failing burst.

**Q: Why can't the reserved mode ever beat paged in this experiment?**

Reserved allocates at least as many blocks per request as paged ever needs (max_model_len ≥ actual length), so for the same pool it fits at most as many requests.

**Q: [Interview] What did your memory experiments show?**

Under the same cap on a T4, on-demand paged allocation served N simultaneous fixed-length requests versus M with max-length reservation (quote measured numbers), close to formula predictions from 12,288 bytes per token and 16-token blocks; deviations were explained by the watermark and activation memory. With realistic ShareGPT lengths, the gain came from not reserving memory for tokens that were never generated.

Needs: A-W7-D2 (verified paged engine), C-W7-D2 (reserved mode), B-W7-D3 (preemption)

Unblocks: C-W7-D4 (memory chart)

## C-W7-D4: The memory chart

Week 7, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Draw max simultaneous users per memory cap as grouped bars, paged next to reserved, with each prediction marked on its bar.

### Before you start

- The memory-cap experiment code is merged.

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
git switch -c c/w7d4-work
```

You should see:

```
Switched to a new branch 'c/w7d4-work'
```

### Step 1: Understand the idea (7 min)

**Chart type.** You're comparing *amounts* (users) across two categorical variables (cap × mode). Claus Wilke's chapter on visualizing amounts recommends **grouped bars**: x = cap (1.5, 2, 3 GiB), two bars per cap (paged, reserved), y = max simultaneous users. Grouping by cap puts the comparison you care about (paged vs reserved at the same cap) side by side.

**Bar charts must start at zero.** Bar length encodes the value; a truncated axis makes a 10% difference look like 3×. If you need to emphasize small differences, use dots, not bars.

**Show the prediction.** Draw the formula's prediction for each bar as a short horizontal tick or an outlined marker on the bar. Readers see immediately that measurement and theory agree (or where they don't). It also signals that the result isn't luck.

**Label values on the bars** (`ax.bar_label`) so readers don't estimate from gridlines. Use the same two colours for paged and reserved in every Folio chart from now on (pick them once in `plots.py`), and a legend that names them in plain words: "paged (on-demand blocks)" and "reserved (max length up front)".

**Annotate the context.** A subtitle or footnote: "Qwen2.5-0.5B, FP16 KV cache, T4, 512-token prompts + 512 output tokens, max_model_len 2,048, block size 16". Without it the numbers can't be interpreted.

**A second panel (optional but strong):** paged/reserved ratio per cap, a single line around 2×, which states the headline claim directly.

**Where it goes.** `results/charts/memory.png` and `.svg`, generated by the same `python -m folio.bench.plots results/charts/spec.json` command as every other chart (add a `memory` entry to the spec). In Week 8 an INT8 bar joins each group.

### Step 2: Read (10 min)

Read: [Fundamentals of Data Visualization, Chapter 6 "Visualizing amounts"](https://clauswilke.com/dataviz/visualizing-amounts.html) by Claus O. Wilke (article, checked 2026-11-29)

Sections 6.1 "Bar plots" and 6.2 "Grouped and stacked bars".

Look for:

- Why bars must start at zero.
- Ordering bars meaningfully.
- Grouped vs stacked bars: which comparison each makes easy.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/bench/plots.py`

A memory chart.

**1. Colours** (lines 83–86)

```python
MODE_STYLE = {  # one colour and label per KV mode, used by every memory chart
    "paged": ("#3152cc", "paged (blocks on demand)"),
    "reserved": ("#b2531c", "reserved (max length up front)"),
}
```

- One colour and plain-words label per mode, used by every memory chart from now on.

**2. `draw_memory`** (lines 89–112)

```python
def draw_memory(ax, entries: list[tuple[str, str, str]]) -> None:
    """Grouped bars: measured max simultaneous users per cap, paged next to reserved.

    entries: (cap label, mode, memcap folder). Each folder's index.json holds the measured
    max_users and the predicted value, drawn as a dashed tick across the bar.
    """
    caps = list(dict.fromkeys(cap for cap, _, _ in entries))  # in the order given
    width = 0.38
    for j, mode in enumerate(MODE_STYLE):
        color, label = MODE_STYLE[mode]
        rows = [(caps.index(c), f) for c, m, f in entries if m == mode]
        if not rows:
            continue
        xs = [i + (j - 0.5) * width for i, _ in rows]
        index = [json.loads((Path(f) / "index.json").read_text()) for _, f in rows]
        bars = ax.bar(xs, [d["max_users"] for d in index], width, color=color, label=label)
        ax.bar_label(bars, label_type="center", color="white")  # clear of the dashed ticks
        for x, d in zip(xs, index, strict=True):
            ax.hlines(d["predicted"], x - width / 2, x + width / 2, colors="black", linestyles="--")
    ax.set_xticks(range(len(caps)), caps)
    ax.set_ylim(bottom=0)  # bars must start at zero, or their heights mislead
    ax.set(xlabel="memory cap (--memory)", ylabel="max simultaneous users")
    ax.set_title("Users that fit under a memory cap (dashed: predicted)")
    ax.legend()
```

- `dict.fromkeys` removes repeated caps but keeps their order.
- Each mode's bars are shifted half a bar left or right of the cap's position, so they sit side by side.
- Values are written inside the bars, clear of the dashed prediction ticks.
- `set_ylim(bottom=0)`: bars must start at zero.

**3. `memory_chart`** (lines 115–120)

```python
def memory_chart(entries: list[tuple[str, str, str]], out: str | Path, note: str = "") -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    draw_memory(ax, entries)
    if note:  # model, dtype, GPU and request lengths: what the numbers depend on
        fig.text(0.01, 0.01, note, fontsize=8, color="gray")
    return save(fig, out)
```

- Adds the note (model, dtype, GPU, request lengths) at the bottom and saves PNG and SVG.

**4. In the spec** (lines 130–132)

```python
        elif chart["kind"] == "memory":
            entries = [tuple(e) for e in chart["entries"]]
            made.append(memory_chart(entries, chart["out"], chart.get("note", "")))
```

- `python -m folio.bench.plots` now builds memory charts too.

#### File 2 of 2 (edit this file): `results/charts/spec.json`

The chart's entry.

**1. Reformatted** (lines 6–30)

```json
      "entries": [
        [
          "no cache",
          "results/baseline-nocache-rate0.5.json"
        ],
        [
          "kv cache",
          "results/baseline-cached-rate0.5.json"
        ]
      ]
    },
    {
      "kind": "latency_vs_rate",
      "out": "results/charts/static-vs-continuous",
      "sweeps": [
        [
          "static",
          "results/sweep-static"
        ],
        [
          "continuous",
          "results/sweep-continuous"
        ]
      ]
    },
```

- Saved with one value per line by the script that edited it: the same data.

**2. The memory chart** (lines 31–69)

```json
    {
      "kind": "memory",
      "out": "results/charts/memory",
      "note": "Qwen2.5-0.5B-Instruct, FP16, T4. Requests: 512 prompt + 512 output tokens. Reserved: max_model_len 2,048.",
      "entries": [
        [
          "1.5GiB",
          "paged",
          "results/memcap/1.5GiB-paged"
        ],
        [
          "1.5GiB",
          "reserved",
          "results/memcap/1.5GiB-reserved"
        ],
        [
          "2GiB",
          "paged",
          "results/memcap/2GiB-paged"
        ],
        [
          "2GiB",
          "reserved",
          "results/memcap/2GiB-reserved"
        ],
        [
          "3GiB",
          "paged",
          "results/memcap/3GiB-paged"
        ],
        [
          "3GiB",
          "reserved",
          "results/memcap/3GiB-reserved"
        ]
      ]
    }
  ]
}
```

- Six folders: three caps × two modes, with the note.

### Step 4: Test it (12 min)

#### File 1 of 1 (edit this file): `tests/bench/test_plots.py`

Files, and the rules.

**1. ** (lines 3–3)

```python
import matplotlib.pyplot as plt
```

- To inspect the axes.

**2. ** (lines 7–13)

```python
from folio.bench.plots import (
    build_from_spec,
    draw_memory,
    latency_vs_rate_chart,
    memory_chart,
    progression_chart,
)
```

- The new functions.

**3. Fake results** (lines 71–74)

```python
def fake_memcap(folder, max_users: int, predicted: int) -> str:
    folder.mkdir(parents=True)
    (folder / "index.json").write_text(json.dumps({"max_users": max_users, "predicted": predicted}))
    return str(folder)
```

- An `index.json` with just the two numbers the chart reads.

**4. Four entries** (lines 77–83)

```python
def memcap_entries(tmp_path) -> list[tuple[str, str, str]]:
    return [
        ("2GiB", "paged", fake_memcap(tmp_path / "2p", 68, 70)),
        ("2GiB", "reserved", fake_memcap(tmp_path / "2r", 35, 35)),
        ("3GiB", "paged", fake_memcap(tmp_path / "3p", 150, 156)),
        ("3GiB", "reserved", fake_memcap(tmp_path / "3r", 77, 78)),
    ]
```

- Two caps × two modes.

**5. Files** (lines 86–89)

```python
def test_memory_chart_files(tmp_path):
    out = memory_chart(memcap_entries(tmp_path), tmp_path / "memory", note="test")
    for suffix in (".png", ".svg"):
        assert out.with_suffix(suffix).stat().st_size > 1000
```

- PNG and SVG exist and aren't empty.

**6. The rules** (lines 92–98)

```python
def test_memory_chart_zero_baseline(tmp_path):
    fig, ax = plt.subplots()
    draw_memory(ax, memcap_entries(tmp_path))
    assert ax.get_ylim()[0] == 0
    assert [t.get_text() for t in ax.get_xticklabels()] == ["2GiB", "3GiB"]
    assert len(ax.containers) == 2  # one group of bars per mode
    plt.close(fig)
```

- Starts at zero, caps in order, one group of bars per mode.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_plots.py -q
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

In `notes/c/W7D4.md`: sketch the chart by hand with your predicted numbers before you see the real one.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/plots.py
  modified:   results/charts/spec.json
  modified:   tests/bench/test_plots.py
Untracked files:
  notes/c/W7D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/plots.py results/charts/spec.json tests/bench/test_plots.py notes/c/W7D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): the memory chart: max users per cap, paged vs reserved, with predictions"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w7d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): the memory chart: max users per cap, paged vs reserved, with predictions (C-W7-D4)" --body "Adds the memory chart (grouped bars per cap, paged vs reserved, dashed predictions, zero baseline) and its spec entry."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why group bars by cap rather than by mode?**

The comparison that matters is paged vs reserved at the same cap; grouping by cap puts those two bars side by side.

**Q: Why must a bar chart's y-axis start at zero?**

Readers judge bars by length. A truncated axis exaggerates differences (a 10% gap can look like several times), which misleads.

**Q: What's lost if the chart omits the predictions?**

Readers can't tell whether measurements match theory, so a surprising number (or a bug) goes unnoticed, and the chart can't support the claim that the result follows from the memory formula.

**Q: Paged 68, reserved 35 at 2 GiB. What ratio goes in the ratio panel?**

68 / 35 ≈ 1.94×.

**Q: [Interview] How do you present a memory-efficiency result convincingly?**

A grouped bar chart of the quantity that matters (max concurrent requests) per memory cap, comparing the new and baseline policies side by side, with a zero baseline, labelled values, formula predictions overlaid, consistent colours and a footnote stating model, precision, hardware and workload; generated by script from results files.

Needs: C-W7-D3 (memcap results)

Unblocks: C-W8-D5 (INT8 bars join the chart)

## C-W7-D5: The progression on the T4, and a README table nobody types

Week 7, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Run all five stages of the project on the T4 under one protocol, and generate the README's results table from those runs.

### Before you start

- The memory chart is merged.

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
git switch -c c/w7d5-work
```

You should see:

```
Switched to a new branch 'c/w7d5-work'
```

### Step 1: Understand the idea (8 min)

**Two jobs today:** run every stage of the project on the T4 under the same conditions, and make the README's results table come straight from those runs.

**The progression, measured fairly.** Five variants, each a server started with different flags (notebook cell 10, `PROGRESSION = True`):

| Variant | Server flags |
|---|---|
| no cache | `--runner nocache --scheduler fifo` |
| KV cache | `--runner cached --scheduler fifo` |
| static batching | `--runner batched --scheduler static --max-num-seqs 16` |
| continuous batching | `--runner batched --scheduler continuous --max-num-seqs 16` |
| paged | `--runner paged --memory 2GiB --max-num-seqs 16` |

Same GPU (T4), dtype (FP16), workload (ShareGPT, Poisson arrivals at 1 request/s, 200 requests) and protocol (3 repeats, C-W6-D1) for all five. If earlier points came from a laptop, they're rerun: mixing hardware in one chart is the most common way benchmark charts mislead, since the "improvement" could be mostly the faster machine.

**What to expect from the paged bar.** At a load where memory isn't the limit, paged should be about as fast as continuous batching, maybe slightly slower (it gathers keys and values through block tables). Its advantage is capacity under a memory cap, which the memory chart (C-W7-D4) shows. The progression chart should show that honestly.

**Error bars, properly** (today's reading). A point estimate without its uncertainty invites over-interpretation. Each bar shows the 95% confidence interval across the 3 repeats (from the aggregate files, C-W6-D3), and the caption says so. If two bars' intervals overlap, the chart doesn't support a difference between them: say that in the README rather than claiming one.

**A table nobody types.** Hand-copied numbers drift from the results they came from. `python -m folio.bench.table --readme README.md`:
1. reads the progression entries from `results/charts/spec.json` (the same list the chart uses);
2. formats each metric as `mean ± CI` with its unit (TPOT in ms, TTFT in s);
3. replaces whatever sits between `<!-- results-table:start -->` and `<!-- results-table:end -->` in the README.

HTML comments don't show on GitHub, so the markers are invisible to readers. Rerunning after new measurements rewrites the table in place; the rest of the README is untouched.

**The README's Results section** now says where official numbers come from, holds the generated table and the progression chart, and lists every chart with the week it lands. Until the T4 runs are done, the table holds a placeholder: nothing is reported before it's measured.

### Step 2: Read (10 min)

Read: [Fundamentals of Data Visualization, Chapter 16 "Visualizing uncertainty"](https://clauswilke.com/dataviz/visualizing-uncertainty.html) by Claus O. Wilke (article, checked 2026-11-29)

Section 16.2 "Visualizing the uncertainty of point estimates".

Look for:

- Standard deviation vs standard error vs confidence intervals: what each error bar means.
- Why the caption must state which one is shown.
- Graded error bars and alternatives.

### Step 3: Write the code (20 min)

#### File 1 of 4 (edit this file): `README.md`

The Results section.

**1. Where numbers come from** (lines 80–83)

```markdown
Official numbers come from one GPU type (an NVIDIA T4 on Colab or Kaggle), ShareGPT prompts,
≥ 200 requests per run and 3 repeats, following [docs/benchmarking.md](docs/benchmarking.md).
Laptop numbers in [results/README.md](results/README.md) are informal. Nothing is reported
before it is measured.
```

- The T4 and the protocol for official numbers; laptop numbers are informal.

**2. The progression** (lines 85–95)

```markdown
### Progression: what each stage buys

Same workload for every variant (ShareGPT, Poisson arrivals at 1 request/s, 200 requests).
Mean ± 95% confidence interval over 3 repeats. Generated by
`python -m folio.bench.table --readme README.md` from `results/progression-t4/`:

<!-- results-table:start -->
*Filled in from the T4 runs (notebook cell 10).*
<!-- results-table:end -->

![Progression chart](results/charts/progression.png)
```

- The workload in one line, how the table is made, and the markers (invisible on GitHub).

**3. Charts** (lines 97–107)

```markdown
### Charts

| Chart | Question it answers | When |
|---|---|---|
| Progression | No cache → KV cache → static → continuous batching → paged: what does each step buy? | Week 7 |
| Memory | Max simultaneous users under a memory cap: reserved vs paged | Week 7 |
| Quality | WikiText-2 perplexity per KV precision (FP16, INT8, INT4) | Week 8 |
| Scheduling | TTFT-SLO attainment: FCFS vs shortest-prompt-first | Week 8 |
| Energy | Tokens per joule: FP16 vs INT8 KV, and vs number of users | Week 8 |

Rebuild every chart from the results files with `python -m folio.bench.plots`.
```

- Every chart with the question it answers and the week it lands.

#### File 2 of 4 (new file): `folio/bench/table.py`

The README's table, from results files.

**1. Usage** (lines 1–14)

```python
"""The README's results table, generated from results files so numbers are never typed by hand.

python -m folio.bench.table                 # print the table
python -m folio.bench.table --readme README.md   # rewrite it between the README's markers
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from folio.bench.plots import load, value
```

- Print the table, or rewrite it in the README.

**2. Columns** (lines 16–23)

```python
# (column title, metric name, multiplier, decimals, unit): TPOT reads better in ms
COLUMNS = [
    ("Output tokens/s", "output_tokens_per_s", 1, 1, ""),
    ("TTFT p50", "ttft_s.p50", 1, 2, " s"),
    ("TTFT p99", "ttft_s.p99", 1, 2, " s"),
    ("TPOT p50", "tpot_s.p50", 1000, 0, " ms"),
]
START, END = "<!-- results-table:start -->", "<!-- results-table:end -->"
```

- Each column: its title, the metric's name in the results file, a multiplier (seconds → ms), decimals and a unit.

**3. `cell`** (lines 26–32)

```python
def cell(doc: dict, name: str, multiplier: float, decimals: int, unit: str) -> str:
    """'12.3 ± 0.4 s' for an aggregate of repeats (mean ± 95% CI); '12.3 s' for one run."""
    mean, ci = value(doc, name)
    text = f"{mean * multiplier:.{decimals}f}"
    if ci:
        text += f" ± {ci * multiplier:.{decimals}f}"
    return text + unit
```

- `12.3 ± 0.4 s` for an aggregate of repeats, `12.3 s` for a single run (no interval).

**4. `results_table`** (lines 35–45)

```python
def results_table(entries: list[tuple[str, str]]) -> str:
    """One row per (label, results or aggregate file), in the order given."""
    lines = [
        "| Variant | " + " | ".join(column[0] for column in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]
    for label, path in entries:
        doc = load(path)
        cells = [cell(doc, *column[1:]) for column in COLUMNS]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
```

- A header row, the `|---|` row, then one row per variant, in the order given.

**5. `update_readme`** (lines 48–60)

```python
def update_readme(readme: str | Path, table: str) -> None:
    """Replace whatever is between the two markers with the new table."""
    path = Path(readme)
    text = path.read_text()
    if START not in text or END not in text:
        raise ValueError(f"{readme} has no {START} ... {END} markers")
    new = re.sub(
        re.escape(START) + ".*?" + re.escape(END),
        lambda _: f"{START}\n{table}\n{END}",
        text,
        flags=re.DOTALL,
    )
    path.write_text(new)
```

- Refuses a README without both markers.
- `re.DOTALL` lets `.*?` cross line breaks; `?` makes it stop at the first end marker.
- A `lambda` as the replacement means the table is inserted as-is (a `\\` in it isn't treated specially).

**6. Command line** (lines 63–78)

```python
def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--spec", default="results/charts/spec.json")
    ap.add_argument("--readme", help="rewrite this file's table in place")
    args = ap.parse_args(argv)
    spec = json.loads(Path(args.spec).read_text())
    chart = next(c for c in spec["charts"] if c["kind"] == "progression")
    table = results_table([tuple(e) for e in chart["entries"]])
    if args.readme:
        update_readme(args.readme, table)
    print(table)
    return table


if __name__ == "__main__":
    main()
```

- Takes the progression entries from the chart spec: the table and the chart always show the same runs.

#### File 3 of 4 (edit this file): `notebooks/colab_benchmark.py`

The progression, as a notebook cell.

**1. Parameter** (lines 15–15)

```python
PROGRESSION = False  # True: the five-variant progression (cell 10), about 1.5 hours on a T4
```

- Off by default: about 1.5 hours.

**2. The five variants** (lines 132–140)

```python
# %% 10. Progression: each stage of the project, same workload, 3 repeats each
PROGRESSION_FLAGS = {  # variant -> server flags; the results land in results/progression-t4/
    "nocache": "--runner nocache --scheduler fifo",
    "cached": "--runner cached --scheduler fifo",
    "static": "--runner batched --scheduler static --max-num-seqs 16",
    "continuous": "--runner batched --scheduler continuous --max-num-seqs 16",
    "paged": "--runner paged --memory 2GiB --max-num-seqs 16",
}
if PROGRESSION:
```

- Each one's server flags, from the table in today's reading.

**3. Running them** (lines 141–162)

```python
    for variant, flags in PROGRESSION_FLAGS.items():
        with open(f"results/server-{variant}.log", "w") as plog:
            srv = subprocess.Popen(
                [sys.executable, "-m", "folio.server", "--device", "cuda", *flags.split()],
                stdout=plog,
                stderr=plog,
            )
            for _ in range(180):
                try:
                    urllib.request.urlopen("http://localhost:8000/health", timeout=2)
                    break
                except OSError:
                    time.sleep(1)
            print(sh(
                f"{sys.executable} -m folio.bench.run --name {variant} --n {N} --rate 1"
                " --repeats 3 --out-dir results/progression-t4"
            ))  # fmt: skip
            srv.terminate()
            srv.wait()
        if DRIVE_DIR:
            shutil.copytree("results", DRIVE_DIR, dirs_exist_ok=True)
    print(sh(f"{sys.executable} -m folio.bench.table --readme README.md"))
```

- A fresh server per variant, the same run command for each (3 repeats), results copied to Drive after each.
- Last, the README table is regenerated.

**4. ** (lines 164–164)

```python
# %% 11. Copy everything one last time
```

- The final copy is now cell 11.

#### File 4 of 4 (edit this file): `results/charts/spec.json`

The progression points at the T4 runs.

**1. Five variants** (lines 9–25)

```json
          "results/progression-t4/nocache-agg.json"
        ],
        [
          "kv cache",
          "results/progression-t4/cached-agg.json"
        ],
        [
          "static batching",
          "results/progression-t4/static-agg.json"
        ],
        [
          "continuous batching",
          "results/progression-t4/continuous-agg.json"
        ],
        [
          "paged",
          "results/progression-t4/paged-agg.json"
```

- Aggregate files (mean and CI over 3 repeats) from the T4.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_table.py`

The table and the README update.

**1. Imports** (lines 1–9)

```python
import json
from pathlib import Path

import pytest

from folio.bench.metrics import RequestRecord
from folio.bench.results import write_results
from folio.bench.stats import aggregate_repeats
from folio.bench.table import END, START, main, results_table, update_readme
```

- Results writing and aggregation from earlier weeks.

**2. `fake_run`** (lines 12–16)

```python
def fake_run(folder, name: str, scale: float) -> str:
    records = [
        RequestRecord(f"r{i}", 0.0, [0.1 * scale, 0.13 * scale], output_tokens=2) for i in range(4)
    ]
    return str(write_results(name, {"rate": 1.0}, records, 2.0 * scale, out_dir=folder))
```

- Four requests with known timings, scaled per repeat.

**3. One run** (lines 19–24)

```python
def test_single_runs_have_no_interval(tmp_path):
    table = results_table([("paged", fake_run(tmp_path, "a", 1.0))])
    lines = table.splitlines()
    assert lines[0].startswith("| Variant | Output tokens/s")
    assert lines[2].startswith("| paged | 4.0 | 0.10 s |")
    assert "±" not in table
```

- Values without `±`.

**4. Three repeats** (lines 27–31)

```python
def test_aggregates_show_mean_and_ci(tmp_path):
    paths = [fake_run(tmp_path, f"p-r{r}", s) for r, s in enumerate([1.0, 1.1, 0.9])]
    agg = aggregate_repeats([Path(p) for p in paths], "p", tmp_path)
    row = results_table([("paged", str(agg))]).splitlines()[2]
    assert "±" in row and row.count("|") == 6
```

- Mean ± CI, and the right number of columns.

**5. Rewriting** (lines 34–38)

```python
def test_update_readme(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(f"# X\n{START}\nold\n{END}\nafter\n")
    update_readme(readme, "| new |")
    assert readme.read_text() == f"# X\n{START}\n| new |\n{END}\nafter\n"
```

- Only the part between the markers changes.

**6. No markers** (lines 41–45)

```python
def test_readme_without_markers(tmp_path):
    plain = tmp_path / "plain.md"
    plain.write_text("# nothing here\n")
    with pytest.raises(ValueError, match="markers"):
        update_readme(plain, "| new |")
```

- A clear error.

**7. From the spec** (lines 48–52)

```python
def test_cli_reads_the_spec(tmp_path):
    spec = {"charts": [{"kind": "progression", "out": "x", "entries": [
        ["kv cache", fake_run(tmp_path, "b", 1.0)]]}]}  # fmt: skip
    (tmp_path / "spec.json").write_text(json.dumps(spec))
    assert "| kv cache |" in main(["--spec", str(tmp_path / "spec.json")])
```

- The command reads the progression entries.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_table.py -q
```

You should see:

```
5 passed
```

**2. Run the progression on the T4**

About 1.5 hours. The last step rewrites the README's table; download `results/progression-t4/`, the new `README.md` and the chart, and commit them in the integration PR.

```bash
# In the Colab notebook: set PROGRESSION = True, then Runtime → Run all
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

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W7D5.md`: what the progression shows, in two sentences you'd say in an interview.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   README.md
  modified:   notebooks/colab_benchmark.py
  modified:   results/charts/spec.json
Untracked files:
  folio/bench/table.py
  notes/c/W7D5.md
  tests/bench/test_table.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add README.md notebooks/colab_benchmark.py results/charts/spec.json folio/bench/table.py notes/c/W7D5.md tests/bench/test_table.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): the README results table is generated from results files; T4 progression cells"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w7d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): the README results table is generated from results files; T4 progression cells (C-W7-D5)" --body "Adds folio/bench/table.py (README results table generated between markers, mean ± CI), points the progression spec at T4 aggregates, adds the progression cell to the notebook and rewrites the README's Results section. Week 7 milestone (C)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What do Folio's error bars represent?**

95% confidence intervals of the mean across repeats (3 runs), stated in the caption.

**Q: Why might the paged bar not beat continuous batching on throughput?**

At a load where memory isn't the bottleneck, paging adds gather work without letting more requests run; its benefit appears when memory limits concurrency, which the memory chart shows.

**Q: Why generate the README table instead of typing it?**

Typed numbers drift from the results files (a rerun, a typo, a copied old value). Generated from the same files as the charts, the table can always be rebuilt and checked.

**Q: What does update_readme do if the markers are missing?**

It raises a ValueError naming the markers, instead of silently leaving the README unchanged.

**Q: Continuous: 410 ± 30 tokens/s; paged: 395 ± 25. What do you write?**

The intervals overlap, so at this load paged and contiguous continuous batching perform the same within measurement uncertainty; paging's benefit is capacity under a memory cap (see the memory chart).

**Q: [Interview] How do you show an optimization progression without overclaiming?**

Measure every variant on the same hardware, precision, workload and protocol, repeat runs and plot means with 95% confidence intervals (stated in the caption), order bars as the story, generate tables from the results files, and only claim differences whose intervals don't overlap. Pair throughput with the metric where the optimization actually matters (e.g. capacity under a memory cap for paging).

Needs: C-W6-D3 (aggregates), C-W7-D3 (T4 setup)

Unblocks: C-W8-D3 (all charts regenerate from one command)

## C-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7

Week 7, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built. Then tag v0.7.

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

Read: [Logging HOWTO: Basic Logging Tutorial](https://docs.python.org/3/howto/logging.html#basic-logging-tutorial) by Python documentation (docs, checked 2026-11-29)

Section "Basic Logging Tutorial": "When to use logging", "A simple example", "Logging to a file", "Logging variable data" and "Changing the format of displayed messages".

Look for:

- When to use logging vs print vs warnings.
- Log levels and which to use for preemption warnings.
- Formatting messages with timestamps for server logs.

### Step 2: Merge the week and test it together (20 min)

**Week 7 milestone:** the server runs under a memory cap with admission control and preemption; the paged engine matches Hugging Face token for token; the memory-cap experiment and the progression are ready to run on the T4.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's factory before B's budget (B uses kv_bytes_per_token), B's admission before C's reserved mode, and each track's PRs in day order (several touch folio/server/__main__.py).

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

- **A:** the factory's one block count, the token-match evidence (tiny, real, HTTP), the profile and the 37% batched-decode speedup, and INT8's 6,336 bytes per token.
- **B:** from `--memory` to 4,531 blocks, the three ways to get a 400 (and when 429), preemption by recompute and why newest first, and what preemption cost in the measured example.
- **C:** the experiment's definition and predictions, reserved vs paged (4 vs 8 in the test), the bisection, and the memory chart's rules.

### Step 4: Review a teammate's work (10 min)

A reviews B's preemption code, B reviews C's reserved mode, C reviews A's INT8 pool.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.7` marks the end of Week 7, so anyone can come back to it with `git switch --detach v0.7`.

```bash
git tag -a v0.7 -m "Week 7 milestone"
git push origin v0.7
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.7 --title "Week 7" --generate-notes
```

### Step 6: Check yourself

**Q: What three pieces of evidence support 'Folio never exceeds its memory cap'?**

The construction (budget → fixed pre-allocated pool, allocator can't over-allocate), randomized invariant tests every step, and the measured peak memory during a BurstGPT burst on the T4 staying under the cap.

**Q: Why should preemption warnings go through logging rather than print?**

Logging has levels, timestamps and configurable destinations: operators can filter warnings, send them to files or monitoring, and correlate them with other events. print output is unstructured and can't be filtered or silenced selectively.

**Q: If the paged default broke one model test, how would you find the responsible commit quickly?**

`git bisect run pytest -m model tests/e2e/test_paged_token_match.py -x` between the last good tag (v0.6) and main.

**Q: Which Week 8 day adds a third bar to each group of the memory chart?**

C-W8-D5 (memory cap with the INT8 KV cache), after A-W8-D4's INT8 read path.

Needs: A-W7-D2 (paged token match), B-W7-D4 (cap under bursts), C-W7-D4 (memory chart)

Unblocks: C-W8-D1 (Week 8 starts from v0.7)
