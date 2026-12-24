# Track B, week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Days: B-W7-D1 The memory budget: from --memory to a number of blocks, B-W7-D2 Admission control: who may start, and who can never fit, B-W7-D3 Preemption by recompute, B-W7-D4 Never exceed the cap: invariants under random load and a burst, B-W7-D5 Swapping vs recompute, and measuring what preemption costs, B-W7-D6 Integration: the memory cap, preemption, the experiment, tag v0.7

## B-W7-D1: The memory budget: from --memory to a number of blocks

Week 7, day 1 · Must · learn 15 min, build 40 min

**Today's goal:** Turn one flag, `--memory 2GiB`, into an exact number of KV blocks: cap minus measured weights minus an activation reserve, and refuse to start when it doesn't fit.

### Before you start

- Week 6 is merged and tagged v0.6.
- A-W7-D1's factory is merged (it takes the KV budget in bytes).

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
git switch -c b/w7d1-work
```

You should see:

```
Switched to a new branch 'b/w7d1-work'
```

### Step 1: Understand the idea (7 min)

**From cap to blocks:**

```
kv_budget = cap − weight_bytes − activation_reserve
num_blocks = kv_budget // block_bytes          (block_bytes = 16 × 12,288 = 196,608 at FP16)
```

For `--memory 2GiB` with BF16/FP16 weights and a 256 MiB reserve:

```
2,147,483,648 − 988,065,536 − 268,435,456 = 890,982,656 B   →   4,531 blocks (72,496 tokens)
```

**Where each term comes from.**
- **cap**: parsed from the flag: accept `2GiB`, `1.5GiB`, `2048MiB`, `2000000000` (bytes). Be strict about units: `GB` means 10⁹ bytes and `GiB` means 2³⁰; mixing them silently is a 7% error.
- **weight_bytes**: *measured*, not assumed: `sum(p.numel() * p.element_size() for p in model.parameters())`, counting tied weights once. 988,065,536 for Qwen2.5-0.5B in 16-bit; double that in float32.
- **activation_reserve**: memory a step needs beyond weights and KV (hidden states, MLP intermediates, attention scratch, logits). Folio's default is 256 MiB (`--activation-reserve`). On the T4, compare it with the peak memory C's benchmark records (C-W6-D2) for the largest allowed step (`max_num_batched_tokens`), and raise it if the peak comes close.

**vLLM's equivalent** (today's reading) is `gpu_memory_utilization`: the fraction of total GPU memory the engine may use (default 0.9); whatever's left after weights and a profiled activation peak becomes KV cache. Folio's `--memory` is an absolute cap instead of a fraction, because on edge devices the GPU (or unified memory) is shared with other software.

**Failing fast.** If the cap is too small (less than one block of KV, or negative), refuse to start with a message that states each term: "cap 1.0 GiB − weights 0.92 GiB − reserve 0.25 GiB < 0". A server that starts and then can't admit anyone is worse than one that refuses to start.

**Where it plugs in.** `--memory` feeds `build_paged_engine` (A-W7-D1) through a `MemoryBudget` object; `GET /v1/engine/config` reports cap, weight bytes, reserve, KV bytes and number of blocks.

### Step 2: Read (6 min)

Read: [Optimization and Tuning: GPU Memory Utilization](https://docs.vllm.ai/en/latest/configuration/optimization.html#gpu-memory-utilization) by vLLM documentation (docs, checked 2026-11-29)

Section "GPU Memory Utilization".

Look for:

- What gpu_memory_utilization controls and its default.
- How vLLM decides how much memory becomes KV cache.
- The consequences of setting it too high or too low.

### Step 3: Write the code (22 min)

#### File 1 of 2 (new file): `folio/engine/budget.py`

Where the bytes of a memory cap go.

**1. The formula, in the docstring** (lines 1–16)

```python
"""Turn a memory cap into a number of KV blocks.

    cap = weights + activation reserve + KV pool
    KV pool = cap - weights - reserve, rounded down to whole blocks

Example (Qwen2.5-0.5B, FP16, --memory 2GiB, reserve 256MiB):
    2,147,483,648 - 988,065,536 - 268,435,456 = 890,982,656 B of KV
    890,982,656 // 196,608 B per block = 4,531 blocks = 72,496 tokens
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch
```

- The worked example from today's reading, so anyone opening the file sees the numbers.

**2. Units** (lines 18–28)

```python
# KB, MB and GB are powers of 10 (what disks and cloud prices use);
# KiB, MiB and GiB are powers of 2 (what memory chips and PyTorch report).
_UNITS = {
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
}
```

- Two families: powers of 10 (disks, cloud prices) and powers of 2 (memory, PyTorch). 2 GB is 7% less than 2 GiB.

**3. `parse_size`** (lines 31–41)

```python
def parse_size(s: str) -> int:
    """'2GiB' -> 2,147,483,648; '2GB' -> 2,000,000,000; '123' -> 123 bytes."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*", s)
    if not m:
        raise ValueError(f"can't parse size {s!r}")
    value, unit = float(m.group(1)), (m.group(2).lower() or "b")
    if unit not in _UNITS:
        raise ValueError(
            f"unknown unit {m.group(2)!r} in {s!r}; use B, KB, MB, GB, KiB, MiB or GiB"
        )
    return int(value * _UNITS[unit])
```

- The regular expression takes a number (`1.5`, `.5`, `2048`) and an optional unit, with spaces allowed around them.
- No unit means bytes. An unknown unit (`tb`) or text (`two GiB`) is refused with a message listing the allowed units.

**4. `MemoryBudget`** (lines 44–57)

```python
@dataclass(frozen=True)
class MemoryBudget:
    """Where the bytes of a memory cap go. Only what is left after weights and reserve is KV."""

    cap_bytes: int
    weight_bytes: int
    activation_reserve_bytes: int  # room for one step's temporary tensors (largest prefill)

    @property
    def kv_bytes(self) -> int:
        return self.cap_bytes - self.weight_bytes - self.activation_reserve_bytes

    def num_blocks(self, block_bytes: int) -> int:
        return max(0, self.kv_bytes // block_bytes)
```

- `frozen=True`: once built, the numbers can't change by accident.
- `kv_bytes` is what's left after weights and the reserve; `num_blocks` rounds it down to whole blocks, and never below 0.

**5. `report`** (lines 59–67)

```python
    def report(self, block_bytes: int) -> dict[str, int]:
        """Every term, for GET /v1/engine/config and the results files."""
        return {
            "cap_bytes": self.cap_bytes,
            "weight_bytes": self.weight_bytes,
            "activation_reserve_bytes": self.activation_reserve_bytes,
            "kv_bytes": self.kv_bytes,
            "num_blocks": self.num_blocks(block_bytes),
        }
```

- Every term as a dict: the server config shows exactly where the cap went.

**6. `check`** (lines 69–82)

```python
    def check(self, min_blocks: int, block_bytes: int) -> None:
        """Refuse to start if fewer than min_blocks of KV fit, naming every term of the cap."""
        have = self.num_blocks(block_bytes)
        if have >= min_blocks:
            return
        mib = 2**20
        short = (min_blocks - have) * block_bytes / mib
        raise ValueError(
            f"memory cap too small: cap {self.cap_bytes / mib:,.0f} MiB"
            f" - weights {self.weight_bytes / mib:,.0f} MiB"
            f" - reserve {self.activation_reserve_bytes / mib:,.0f} MiB"
            f" leaves {self.kv_bytes / mib:,.0f} MiB of KV = {have} blocks;"
            f" at least {min_blocks} needed ({short:,.1f} MiB short)"
        )
```

- Returns quietly when enough blocks fit.
- Otherwise one error naming every term in MiB and how much is missing: the person reading it knows which number to change.

**7. `weight_bytes`** (lines 85–87)

```python
def weight_bytes(model: torch.nn.Module) -> int:
    """Bytes of every parameter. parameters() yields a tied tensor once, so it is counted once."""
    return sum(p.numel() * p.element_size() for p in model.parameters())
```

- Measured from the model, not assumed: float32 doubles it. `parameters()` yields the tied embedding once, so it's counted once.

#### File 2 of 2 (edit this file): `folio/server/__main__.py`

`--memory` replaces `--kv-budget-bytes`.

**1. Imports** (lines 12–12)

```python
from folio.engine.budget import MemoryBudget, parse_size, weight_bytes
```

- The budget, and the size parser.

**2. ** (lines 14–14)

```python
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
```

- `kv_bytes_per_token` too, to size one block.

**3. Two flags** (lines 45–48)

```python
    ap.add_argument("--memory", default="2GiB", help="memory cap for --runner paged, e.g. 2GiB")
    ap.add_argument(
        "--activation-reserve", default="256MiB", help="part of the cap kept for activations"
    )
```

- `--memory 2GiB` is the cap for the whole server; `--activation-reserve 256MiB` is the part kept for a step's temporary tensors.

**4. ** (lines 63–63)

```python
def server_config(args: argparse.Namespace, memory: dict | None = None) -> dict:
```

- The config takes the budget's breakdown.

**5. ** (lines 73–73)

```python
        "memory": memory,  # the budget breakdown, for --runner paged only
```

- Shown at `GET /v1/engine/config` and saved with every result.

**6. At startup** (lines 82–89)

```python
    memory = None
    if args.runner == "paged":  # the block manager owns KV memory, so the factory wires it
        budget = MemoryBudget(
            parse_size(args.memory), weight_bytes(model), parse_size(args.activation_reserve)
        )
        block_bytes = 16 * kv_bytes_per_token(model)
        budget.check(1, block_bytes)  # fail at startup, not on the first request
        memory = budget.report(block_bytes)
```

- Weights are measured after loading, so the budget is exact for this dtype and device.
- `budget.check(1, ...)` refuses to start if not even one block fits: better than a server that starts and can never admit anyone.

**7. ** (lines 93–93)

```python
            kv_budget_bytes=budget.kv_bytes,
```

- The factory gets what's left for KV.

**8. ** (lines 103–103)

```python
        server_config=server_config(args, memory),
```

- Passed to the app.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_budget.py`

Units, the worked example and failing fast.

**1. Constants** (lines 1–8)

```python
import pytest

from folio.engine.budget import MemoryBudget, parse_size, weight_bytes
from folio.model.config import tiny_config
from folio.model.qwen2 import Qwen2ForCausalLM

GIB, MIB = 2**30, 2**20
QWEN_WEIGHTS = 988_065_536  # 494,032,768 parameters x 2 bytes (FP16)
```

- Qwen's FP16 weights: 494,032,768 parameters × 2 bytes.

**2. Six sizes** (lines 11–23)

```python
@pytest.mark.parametrize(
    "text, expected",
    [
        ("2GiB", 2_147_483_648),
        ("2GB", 2_000_000_000),
        ("1.5GiB", 1_610_612_736),
        ("2048MiB", 2_147_483_648),
        ("256 mib", 268_435_456),
        ("123", 123),
    ],
)
def test_parse_size(text, expected):
    assert parse_size(text) == expected
```

- Both unit families, decimals, spaces and plain bytes.

**3. Three refusals** (lines 26–29)

```python
@pytest.mark.parametrize("text", ["2 tb", "two GiB", ""])
def test_parse_size_rejects(text):
    with pytest.raises(ValueError):
        parse_size(text)
```

- Unknown unit, words, empty.

**4. The example** (lines 32–35)

```python
def test_budget_example():
    budget = MemoryBudget(2 * GIB, QWEN_WEIGHTS, 256 * MIB)
    assert budget.kv_bytes == 890_982_656
    assert budget.num_blocks(196_608) == 4_531
```

- 890,982,656 bytes of KV → 4,531 blocks.

**5. The report** (lines 38–40)

```python
def test_report():
    report = MemoryBudget(2 * GIB, QWEN_WEIGHTS, 256 * MIB).report(196_608)
    assert report["kv_bytes"] == 890_982_656 and report["num_blocks"] == 4_531
```

- The same numbers in the dict.

**6. Too small** (lines 43–47)

```python
def test_fail_fast():
    budget = MemoryBudget(1 * GIB, QWEN_WEIGHTS, 256 * MIB)  # weights + reserve > cap
    assert budget.num_blocks(196_608) == 0
    with pytest.raises(ValueError, match="weights.*reserve"):
        budget.check(1, 196_608)
```

- 1 GiB can't hold 988 MB of weights plus 256 MiB: 0 blocks and an error naming both.

**7. Tied weights** (lines 50–54)

```python
def test_weight_bytes_tied_once():
    model = Qwen2ForCausalLM(tiny_config(), max_positions=64)
    state = model.state_dict()  # every weight once; the output layer reuses embed_tokens
    expected = sum(t.numel() * t.element_size() for t in state.values())
    assert weight_bytes(model) == expected
```

- Equals the sum over `state_dict`, which lists every weight once.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_budget.py -q
```

You should see:

```
13 passed
```

**2. See the startup check**

Needs the downloaded weights. The server refuses to start and names each term. Try `--memory 3GiB` (on a CPU the float32 weights alone take 1,885 MiB) and open `http://localhost:8000/v1/engine/config` to see the breakdown (Ctrl+C to stop).

```bash
python -m folio.server --runner paged --memory 1GiB
```

You should see:

```
ValueError: memory cap too small: cap 1,024 MiB - weights ...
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

In `notes/b/W7D1.md`: the 2 GiB worked example by hand, and what you'd change if the server refused to start.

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
  folio/engine/budget.py
  notes/b/W7D1.md
  tests/engine/test_budget.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/__main__.py folio/engine/budget.py notes/b/W7D1.md tests/engine/test_budget.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): a memory budget turns --memory into a number of KV blocks"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w7d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): a memory budget turns --memory into a number of KV blocks (B-W7-D1)" --body "Adds folio/engine/budget.py (parse_size with KB/KiB units, MemoryBudget, measured weight_bytes) and --memory/--activation-reserve for --runner paged, with a startup check and the breakdown in the server config."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the formula from --memory to the number of blocks.**

num_blocks = (cap − weight bytes − activation reserve) // block bytes, with block bytes = 16 × 12,288 = 196,608 at FP16.

**Q: Why measure the weight bytes instead of using 494 M × 2?**

The dtype may differ (float32 doubles it), tied weights must be counted once, and future changes (quantized weights, extra modules) would silently break a hard-coded number. Measuring keeps the budget honest.

**Q: What breaks if '2GB' is parsed as 2 GiB?**

The engine believes it has 147 MB more than the cap allows (7.4%), sizes the KV pool accordingly, and can exceed the real cap under load: the guarantee Folio is built on fails.

**Q: Cap 3 GiB, same weights and reserve. How many FP16 blocks?**

3,221,225,472 − 988,065,536 − 268,435,456 = 1,964,724,480 B → // 196,608 = 9,993 blocks.

**Q: [Interview] How does your engine guarantee it stays under a memory cap?**

The cap is turned into a fixed KV block count at start-up: cap minus measured weight bytes minus a profiled activation reserve, divided by bytes per block. The KV pool is pre-allocated to exactly that size, and the scheduler's allocator can never hand out more blocks than exist, using admission control and preemption to stay within them. If the cap can't fit one maximal request, the server refuses to start.

Needs: A-W1-D4 (the memory budget converts bytes to blocks with these functions), A-W7-D1 (paged engine factory (same day; work from A's branch until it merges)), A-W7-D5 (measured activation peak (lands Friday; keep the 256 MiB default reserve until then))

Unblocks: C-W7-D1 (memory-cap experiment varies --memory), B-W7-D2 (admission control against the budget)

## B-W7-D2: Admission control: who may start, and who can never fit

Week 7, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Reject requests that could never finish with HTTP 400, answer 429 when the queue is full, and let everything else wait its turn.

### Before you start

- The memory budget is merged.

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
git switch -c b/w7d2-work
```

You should see:

```
Switched to a new branch 'b/w7d2-work'
```

### Step 1: Understand the idea (7 min)

**Three outcomes when a request arrives:**
1. **Admit now**: enough free blocks for its prompt (keeping the watermark free) and a free slot.
2. **Wait**: it would fit in an empty pool, but not right now. It stays in the waiting queue (FIFO) until finished sequences free blocks.
3. **Reject**: it can *never* finish here. Waiting would block everyone behind it (FIFO), so `add_request` raises `RequestTooLarge`, and the server answers **HTTP 400** with a message naming the numbers ("... don't fit the KV capacity of 4,531 blocks = 72,496 tokens").

**What "never fits" means precisely.** A request is rejected if any of these holds:
- its prompt needs more blocks than admission may ever use: `num_blocks_for(prompt) > num_blocks − watermark_blocks`;
- prompt + `max_tokens` needs more blocks than the whole pool: `num_blocks_for(prompt + max_tokens) > num_blocks` (it would run out of room even alone);
- prompt + `max_tokens` exceeds `--max-model-len`, as vLLM does.

Worked through on a pool of 4 blocks (64 tokens): 60 prompt + 5 max_tokens = 65 tokens → 5 blocks → rejected; 60 + 4 = 64 → exactly 4 blocks → admitted.

**A fourth outcome: the queue is full.** With `--max-waiting N`, a request that arrives when N requests already wait gets **HTTP 429** with a `Retry-After: 1` header. 400 means "this request is wrong, don't retry it"; 429 means "the server is busy, retry soon". The OpenAI SDK understands both: it raises `BadRequestError` for 400 and retries 429 by itself.

**Reject before streaming starts.** A streaming response sends its `200` header with the first byte. After that, a 400 is impossible. So the HTTP handler checks the request (`bridge.check`) *before* it starts the response. The bridge's engine loop checks again in `add_request` and, if a request is rejected there, fails only that request's stream instead of crashing the loop.

**The watermark, revisited.** `--watermark 0.01` (default) keeps 1% of blocks free at admission so running sequences can grow without immediately triggering preemption. Bigger watermark: fewer preemptions, lower concurrency. Smaller: more concurrency, more preemptions.

**What vLLM recommends when memory is tight** (today's reading): reduce the maximum context length and the batch size so the KV cache needed per step shrinks, or adjust the cache size directly. Folio exposes the same levers: `--max-num-seqs`, `--max-num-batched-tokens`, `--max-model-len` and `--memory`.

**FIFO and head-of-line blocking.** With FIFO admission, a large request at the head that's waiting for memory blocks smaller requests behind it, even ones that would fit. That's deliberate for fairness today (no starvation of large requests); Week 8's policies (SJF with aging) revisit it with measurements.

### Step 2: Read (6 min)

Read: [Conserving Memory](https://docs.vllm.ai/en/latest/configuration/conserving_memory.html) by vLLM documentation (docs, checked 2026-11-29)

Sections "Context length and batch size" and "Adjust cache size".

Look for:

- How max context length and max batch size bound KV memory.
- Which knobs vLLM exposes for the cache size.
- The trade-off each knob makes.

### Step 3: Write the code (22 min)

#### File 1 of 5 (edit this file): `folio/engine/engine.py`

The engine checks every request.

**1. Import** (lines 8–8)

```python
from folio.engine.blocks import num_blocks_for
```

- Week 6's block arithmetic.

**2. Two errors** (lines 18–23)

```python
class RequestTooLarge(ValueError):
    """This request can never run here, however long it waits. The server answers HTTP 400."""


class QueueFull(RuntimeError):
    """Too many requests are already waiting. The server answers HTTP 429: try again soon."""
```

- `RequestTooLarge` is a `ValueError`: the request's values are wrong.
- `QueueFull` is a `RuntimeError`: the request is fine, the server is busy right now.

**3. Two limits** (lines 42–43)

```python
        max_model_len: int | None = None,
        max_waiting: int | None = None,
```

- `None` means no limit, so every existing caller works unchanged.

**4. ** (lines 46–47)

```python
        self.max_model_len = max_model_len  # most tokens (prompt + output) one request may have
        self.max_waiting = max_waiting  # longest waiting queue before new requests get 429
```

- Stored on the engine.

**5. Checked on the way in** (lines 66–66)

```python
        self.check_request(len(prompt_token_ids), params)
```

- Before a `Sequence` exists, so a rejected request leaves no trace.

**6. `check_request` and `check_queue`** (lines 75–98)

```python
    def check_request(self, prompt_len: int, params: SamplingParams) -> None:
        """Raise RequestTooLarge if this request could never finish, even with the server idle."""
        total = prompt_len + params.max_tokens
        if self.max_model_len is not None and total > self.max_model_len:
            raise RequestTooLarge(
                f"{prompt_len} prompt + {params.max_tokens} max_tokens = {total} tokens; "
                f"this server allows at most {self.max_model_len} (max_model_len)"
            )
        bm = getattr(self.scheduler, "block_manager", None)
        if bm is None:
            return  # memory is not limited
        num_blocks, bs = bm.allocator.num_blocks, bm.block_size
        admit_limit = num_blocks - bm.watermark_blocks  # admission keeps the watermark free
        if num_blocks_for(prompt_len, bs) > admit_limit or num_blocks_for(total, bs) > num_blocks:
            raise RequestTooLarge(
                f"{total} tokens (prompt {prompt_len} + max_tokens {params.max_tokens}) don't fit "
                f"the KV capacity of {num_blocks} blocks = {num_blocks * bs} tokens"
            )

    def check_queue(self, queued: int = 0) -> None:
        """Raise QueueFull if max_waiting requests already wait (queued: added, not yet seen)."""
        waiting = len(self.scheduler.waiting) + queued
        if self.max_waiting is not None and waiting >= self.max_waiting:
            raise QueueFull(f"{waiting} requests are already waiting (max_waiting)")
```

- `max_model_len` first: the cheapest check.
- No block manager (Week 5's engines) means memory isn't limited: nothing more to check.
- The two memory rules from today's reading, with a message naming the pool in blocks and tokens.
- `check_queue` counts the waiting queue plus `queued`: requests the bridge has accepted but the engine hasn't seen yet.

#### File 2 of 5 (edit this file): `folio/engine/factory.py`

Passed through.

**1. Two options** (lines 30–31)

```python
    max_model_len: int | None = None,
    max_waiting: int | None = None,
```

- The same two limits.

**2. ** (lines 47–53)

```python
    return LLMEngine(
        runner,
        scheduler=scheduler,
        tokenizer=tokenizer,
        max_model_len=max_model_len,
        max_waiting=max_waiting,
    )
```

- Given to the engine.

#### File 3 of 5 (edit this file): `folio/server/__main__.py`

Three flags.

**1. The flags** (lines 49–51)

```python
    ap.add_argument("--watermark", type=float, default=0.01, help="share of blocks kept free")
    ap.add_argument("--max-model-len", type=int, default=None, help="prompt + output limit")
    ap.add_argument("--max-waiting", type=int, default=None, help="queue length before 429")
```

- The watermark was fixed at 1%; now it's a flag. Both limits are off by default.

**2. In the config** (lines 76–78)

```python
        "watermark": args.watermark,
        "max_model_len": args.max_model_len,
        "max_waiting": args.max_waiting,
```

- Every result records them.

**3. To the factory** (lines 102–104)

```python
            watermark=args.watermark,
            max_model_len=args.max_model_len,
            max_waiting=args.max_waiting,
```

- For `--runner paged`.

**4. Other runners** (lines 107–113)

```python
        engine = LLMEngine(
            RUNNERS[args.runner](model),
            scheduler=make_scheduler(args),
            tokenizer=tokenizer,
            max_model_len=args.max_model_len,
            max_waiting=args.max_waiting,
        )
```

- `max_model_len` and the queue limit work without a block manager too.

#### File 4 of 5 (edit this file): `folio/server/app.py`

400 and 429, in OpenAI's format.

**1. Imports** (lines 9–10)

```python
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
```

- `Request` and `JSONResponse` for the handlers.

**2. ** (lines 13–13)

```python
from folio.engine.engine import QueueFull, RequestTooLarge
```

- The two errors.

**3. Error handlers** (lines 66–84)

```python
    def openai_error(status: int, message: str, kind: str, headers=None) -> JSONResponse:
        """The error body OpenAI's API uses, so SDKs raise their usual exceptions."""
        body = {"error": {"message": message, "type": kind, "param": None, "code": None}}
        return JSONResponse(body, status_code=status, headers=headers)

    @app.exception_handler(RequestTooLarge)
    async def too_large(request: Request, exc: RequestTooLarge) -> JSONResponse:
        return openai_error(400, str(exc), "invalid_request_error")

    @app.exception_handler(QueueFull)
    async def queue_full(request: Request, exc: QueueFull) -> JSONResponse:
        # Retry-After tells well-behaved clients (and the OpenAI SDK) when to try again.
        return openai_error(429, str(exc), "rate_limit_error", headers={"Retry-After": "1"})

    def check(prompt: str, params) -> None:
        """Reject before streaming starts: once a 200 header is sent, no 400 is possible."""
        check_engine = getattr(app.state.engine, "check", None)
        if check_engine is not None:
            check_engine(prompt, params)
```

- `openai_error` builds OpenAI's error body, so SDKs raise their usual exceptions.
- `@app.exception_handler`: whenever a route raises this exception, FastAPI calls this function for the response.
- 429 adds `Retry-After: 1`.
- `check` asks the engine (the bridge, in the real server) before streaming starts. The fake engine has no `check`, so nothing changes there.

**4. Completions** (lines 125–125)

```python
        check(req.prompt, params)
```

- Checked first, then the stream starts.

**5. Chat** (lines 156–156)

```python
        check(prompt, params)
```

- The same, after rendering the messages.

#### File 5 of 5 (edit this file): `folio/server/bridge.py`

The bridge checks too.

**1. In the engine loop** (lines 42–47)

```python
                try:
                    self.engine.add_request(request_id, prompt_ids, params)
                except ValueError as exc:  # rejected: fail this request, keep serving the rest
                    stream = self.streams.pop(request_id, None)
                    if stream is not None:
                        stream.fail(exc)
```

- A request rejected here fails only its own stream. Before, the exception would have stopped the loop for everyone.

**2. `check`** (lines 78–88)

```python
    def check(self, prompt: str, params: SamplingParams) -> None:
        """Raise RequestTooLarge or QueueFull now, before the HTTP response starts.

        Safe from a handler: it only reads the engine's settings and its queue length.
        """
        check_request = getattr(self.engine, "check_request", None)
        if check_request is not None:
            check_request(len(self.tokenizer.encode(prompt)), params)
        check_queue = getattr(self.engine, "check_queue", None)
        if check_queue is not None:
            check_queue(queued=sum(1 for cmd in self.pending if cmd[0] == "add"))
```

- Tokenizes the prompt to count its tokens, then asks the engine.
- It only *reads* the engine's settings and its queue length, so calling it from an HTTP handler while the engine thread runs is safe.

### Step 4: Test it (12 min)

#### File 1 of 2 (new file): `tests/engine/test_admission.py`

Every outcome, in the engine and over HTTP.

**1. Helpers** (lines 1–26)

```python
import openai
import pytest
from fastapi.testclient import TestClient

from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, QueueFull, RequestTooLarge
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer


def engine_with_blocks(n: int, watermark: float = 0.0, **kwargs) -> LLMEngine:
    bm = BlockManager(n, 16, watermark=watermark)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    return LLMEngine(runner, scheduler=ContinuousScheduler(block_manager=bm), **kwargs)


def run_all(engine: LLMEngine) -> list[str]:
    """Step to the end; return request ids in the order they finished."""
    order = []
    while engine.has_unfinished():
        order += [o.request_id for o in engine.step() if o.finished]
    return order
```

- An engine over a pool of `n` blocks, and a loop that returns the order requests finished in.

**2. 65 vs 64 tokens** (lines 29–34)

```python
def test_reject_never_fits():
    engine = engine_with_blocks(4)  # 64 tokens of KV in total
    with pytest.raises(RequestTooLarge, match="64 tokens"):
        engine.add_request("big", list(range(60)), SamplingParams(max_tokens=5))  # 65 tokens
    engine.add_request("ok", list(range(60)), SamplingParams(max_tokens=4))  # exactly 64
    assert run_all(engine) == ["ok"]
```

- The worked example: one token over is rejected, exactly full is served.

**3. The watermark** (lines 37–41)

```python
def test_watermark_counts_for_the_prompt():
    engine = engine_with_blocks(10, watermark=0.2)  # 2 blocks kept free at admission
    with pytest.raises(RequestTooLarge):
        engine.add_request("r", list(range(16 * 9)), SamplingParams(max_tokens=1))  # 9 blocks
    engine.add_request("r", list(range(16 * 8)), SamplingParams(max_tokens=1))  # 8: fits
```

- 9 blocks rejected, 8 admitted, with 2 of 10 kept free.

**4. Wait, then start** (lines 44–50)

```python
def test_wait_then_admit():
    engine = engine_with_blocks(4)
    engine.add_request("r1", list(range(40)), SamplingParams(max_tokens=8))  # 3 blocks
    engine.add_request("r2", list(range(20)), SamplingParams(max_tokens=4))  # 2 blocks
    engine.step()
    assert [s.request_id for s in engine.scheduler.running] == ["r1"]  # r2 waits for memory
    assert run_all(engine) == ["r1", "r2"]  # and starts once r1 gives its blocks back
```

- r2 fits the pool but not right now: it waits, and starts after r1 finishes.

**5. `max_model_len`** (lines 53–57)

```python
def test_max_model_len():
    engine = engine_with_blocks(100, max_model_len=100)
    with pytest.raises(RequestTooLarge, match="max_model_len"):
        engine.add_request("r", list(range(60)), SamplingParams(max_tokens=50))
    engine.add_request("r", list(range(60)), SamplingParams(max_tokens=40))
```

- 110 rejected, 100 allowed.

**6. Queue full** (lines 60–67)

```python
def test_queue_full():
    engine = engine_with_blocks(100, max_waiting=2)
    engine.add_request("a", [1], SamplingParams(max_tokens=2))
    engine.add_request("b", [1], SamplingParams(max_tokens=2))
    with pytest.raises(QueueFull):
        engine.check_queue()
    engine.step()  # both start running, so the queue is empty again
    engine.check_queue()
```

- Two waiting with a limit of 2: full. After a step both run, so it's empty again.

**7. Over HTTP** (lines 70–77)

```python
class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 256 for c in text]


def tiny_app(**kwargs):
    engine = engine_with_blocks(4, **kwargs)
    return create_app(AsyncEngine(engine, CharTokenizer()), renderer=PlainRenderer())
```

- One token per character, so prompt lengths are easy to control. The app runs on the fake runner with 4 blocks.

**8. 400** (lines 80–86)

```python
def test_http_400():
    with TestClient(tiny_app()) as client:
        r = client.post("/v1/completions", json={"model": "f", "prompt": "x" * 80, "stream": True})
        ok = client.post("/v1/completions", json={"model": "f", "prompt": "x" * 8})
    assert r.status_code == 400
    assert "KV capacity" in r.json()["error"]["message"]
    assert ok.status_code == 200
```

- 80 characters can't fit 64 tokens: 400 before the stream starts. A short prompt still gets 200.

**9. The SDK** (lines 89–93)

```python
def test_openai_sdk_sees_bad_request():
    with TestClient(tiny_app()) as http:
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=http)
        with pytest.raises(openai.BadRequestError):
            sdk.completions.create(model="f", prompt="x" * 80)
```

- The OpenAI client raises its own `BadRequestError`.

**10. 429** (lines 96–104)

```python
def test_http_429():
    app = tiny_app(max_waiting=1)
    bridge = app.state.engine
    with TestClient(app) as client:
        bridge.pending.append(("add", "queued", [1], SamplingParams()))  # one already queued
        r = client.post("/v1/completions", json={"model": "f", "prompt": "hi"})
        bridge.pending.clear()
    assert r.status_code == 429
    assert r.headers["retry-after"] == "1"
```

- One request already queued with a limit of 1: 429 with `Retry-After: 1`.

#### File 2 of 2 (edit this file): `tests/engine/test_memory_aware.py`

Week 6's tests, updated.

**1. ** (lines 4–4)

```python
from folio.engine.engine import LLMEngine, RequestTooLarge
```

- The new error.

**2. ** (lines 49–49)

```python
        engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))
```

- `max_tokens=40` would now be rejected (it can't fit 2 blocks); 16 still runs out of blocks at token 17.

**3. ** (lines 58–59)

```python
    with pytest.raises(RequestTooLarge):  # since Week 7, rejected before it is ever queued
        engine.add_request("huge", list(range(100)), SamplingParams(max_tokens=1))
```

- A 100-token prompt in 2 blocks used to fail at its first step; now it's refused before it's queued.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_admission.py tests/engine/test_memory_aware.py -q
```

You should see:

```
12 passed
```

**2. Start the real server**

Leave it running in this terminal. On a laptop CPU the weights are float32 and take 1,885 MiB, so the cap is 3 GiB here.

```bash
python -m folio.server --runner paged --memory 3GiB --max-model-len 2048
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. See a 400 from it**

In a second terminal. The request asks for 4,000 tokens with a limit of 2,048. Afterwards, press Ctrl+C in the first terminal to stop the server.

```bash
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{"model":"q","prompt":"hi","max_tokens":4000}'
```

You should see:

```
{"error":{"message":"... this server allows at most 2048 (max_model_len)","type":"invalid_request_error",...}}
```

**4. Run every check CI runs**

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

In `notes/b/W7D2.md`: the 400 vs 429 difference in your own words, with one example of each.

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
  modified:   folio/server/__main__.py
  modified:   folio/server/app.py
  modified:   folio/server/bridge.py
  modified:   tests/engine/test_memory_aware.py
Untracked files:
  notes/b/W7D2.md
  tests/engine/test_admission.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/factory.py folio/server/__main__.py folio/server/app.py folio/server/bridge.py tests/engine/test_memory_aware.py notes/b/W7D2.md tests/engine/test_admission.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): admission control: HTTP 400 for requests that can never fit, 429 when the queue is full"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w7d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): admission control: HTTP 400 for requests that can never fit, 429 when the queue is full (B-W7-D2)" --body "Admission control: RequestTooLarge (HTTP 400) for requests that can never fit the KV pool or max_model_len, QueueFull (HTTP 429, Retry-After) with --max-waiting, checks before streaming starts, and --watermark/--max-model-len/--max-waiting flags."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Name the three ways a request is rejected with HTTP 400.**

Its prompt needs more blocks than num_blocks − watermark; prompt + max_tokens needs more blocks than the whole pool; or prompt + max_tokens exceeds --max-model-len.

**Q: Why reject impossible requests at add_request instead of letting them wait?**

With FIFO admission, an impossible request at the head waits forever and blocks everyone behind it. Rejecting immediately frees the queue and gives the client a clear, actionable error.

**Q: 400 or 429: which should a client retry, and why?**

429. It means the server is busy (the queue is full) and Retry-After says when to try again. 400 means the request itself can never run here; retrying it changes nothing.

**Q: Why must the HTTP handler check the request before starting a streaming response?**

The 200 status is sent with the first byte of the stream. After that, the server can't change it to 400; it could only end the stream with an error the client may not understand.

**Q: Pool of 10 blocks of 16 tokens, watermark 0.2. Is a 144-token prompt with max_tokens 1 admitted?**

No. 144 tokens need 9 blocks, but admission may use only 10 − 2 = 8. A 128-token prompt (8 blocks) is admitted.

**Q: [Interview] What does admission control do in an LLM server with a fixed KV memory budget?**

It decides whether a new request can start: admit if its prompt's KV blocks fit with a safety margin for running sequences' growth, queue it if it would fit later, reject it outright (400) if it can never fit or exceeds the max context length so it doesn't block the queue, and return 429 when the queue is full so clients back off. Knobs like max batch size, max context length and the watermark trade concurrency against preemption frequency.

Needs: B-W7-D1 (memory budget)

Unblocks: C-W7-D2 (max_model_len), B-W7-D3 (preemption handles growth after admission), C-W8-D2 (error responses)

## B-W7-D3: Preemption by recompute

Week 7, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** When a running sequence needs a block and none is free, take the newest sequence's blocks, send it to the front of the queue, and rebuild its KV later, without changing a single output token.

### Before you start

- Admission control is merged.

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
git switch -c b/w7d3-work
```

You should see:

```
Switched to a new branch 'b/w7d3-work'
```

### Step 1: Understand the idea (7 min)

**vLLM's rules (§4.5).** When KV memory runs out, vLLM preempts sequences instead of failing. Two design choices from the paper, both adopted by Folio:
- **All-or-nothing eviction**: a sequence's blocks are freed together, because all of a sequence's blocks are needed together.
- **Victim choice**: preempt the most recently arrived/admitted sequences first (the reverse of FCFS order), since they've had the least time invested and keeps the oldest requests progressing.

**Two ways to bring a victim back.** *Swapping* copies its blocks to CPU memory and back later; *recomputation* frees them and recomputes the KV cache when the sequence resumes, by running a prefill over its prompt **and** the tokens it already generated. Folio implements recompute only (B-W7-D5 explains why).

**In the decode step:**

```
for seq in running (oldest first):
    while not block_manager.can_append(seq):
        victim = running[-1]                      # most recently admitted
        if victim is seq: preempt(seq); break     # nobody left to take from: preempt itself
        preempt(victim)
    else:
        block_manager.may_append(seq)
```

**`preempt(seq)`:** `block_manager.free(seq)`; `seq.set_status(PREEMPTED)`; `seq.num_preemptions += 1`; remove it from `running`; put it at the **front** of `waiting` (so it resumes before newcomers). If several are preempted in one step, keep their relative order. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream.

**Resuming.** A PREEMPTED sequence is admitted like a new one, but its "prompt" for the prefill is `all_token_ids` (prompt + output so far). B's `make_inputs` already uses `all_token_ids` for prefill steps, and the PREEMPTED → RUNNING transition is in the table from Week 2. Its output so far is kept: the user already received those tokens, and the next token continues seamlessly.

**Correctness test.** Greedy decoding with preemption must produce *exactly* the same tokens as without, because recomputing a prefix gives the same K/V. Use a pool so small that preemption happens repeatedly, and compare against a run with a big pool. That's the strongest possible test: preemption must be invisible in the output.

### Step 2: Read (10 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 4.5 "Scheduling and Preemption".

Look for:

- FCFS scheduling and which requests are preempted first.
- All-or-nothing eviction of a sequence's blocks.
- The two recovery methods: swapping and recomputation, and their trade-offs.

### Step 3: Write the code (22 min)

#### File 1 of 5 (edit this file): `folio/engine/engine.py`

The engine tells the runner and records it.

**1. Tell the runner** (lines 108–111)

```python
        for seq in sched.preempted:  # their KV is gone; the runner may hold some of it too
            preempt = getattr(self.runner, "preempt", None)
            if preempt is not None:
                preempt(seq)
```

- Before the step runs. Runners without `preempt` (the fake one) are skipped.

**2. In the timeline** (lines 138–138)

```python
                preempted=tuple(s.request_id for s in sched.preempted),
```

- Each step records who was preempted.

**3. In the stats** (lines 165–165)

```python
            "preemptions": sum(s.num_preemptions for s in self.seqs.values()),
```

- `GET /v1/engine/stats` now counts preemptions.

#### File 2 of 5 (edit this file): `folio/engine/scheduler.py`

Preempt instead of failing.

**1. In `schedule`** (lines 158–160)

```python
            preempted = self._reserve_decode_blocks()
            if not self.running:  # every running sequence was preempted: admit from the queue
                return self.schedule()
```

- The decode path now gets back the list of sequences it preempted.
- If every running sequence was preempted, there is nothing to decode: schedule again, which admits from the queue (the victims are at its front).

**2. ** (lines 162–165)

```python
                self.running[:],
                is_prefill=False,
                num_batched_tokens=len(self.running),
                preempted=preempted,
```

- The step's output says who was preempted, for the engine and the timeline.

**3. `_reserve_decode_blocks`** (lines 205–227)

```python
    def _reserve_decode_blocks(self) -> list[Sequence]:
        """Give every running sequence room for this step's token, preempting if memory is short.

        Oldest first. When a sequence needs a block and none is free, the newest running
        sequence is preempted to free its blocks (it may be the sequence itself). Returns the
        sequences preempted this step.
        """
        bm = self.block_manager
        if bm is None:
            return []
        preempted: list[Sequence] = []
        for seq in list(self.running):  # a copy: the loop removes victims from self.running
            if seq not in self.running:
                continue  # already preempted for an older sequence in this loop
            while not bm.can_append(seq):
                victim = self.running[-1]  # the newest: it has done the least work
                self._preempt(victim)
                preempted.append(victim)
                if victim is seq:
                    break
            else:  # the while loop ended because there is room now (no break)
                bm.may_append(seq)
        return preempted
```

- `list(self.running)` copies the list: the loop removes victims from the real one while walking it.
- Oldest first. While a sequence can't grow, preempt the newest running sequence, which may be the sequence itself (then stop: it has nothing to grow into).
- `while ... else`: the `else` runs only when the `while` ended normally (there's room now), not after `break`. Only then is the block added.

**4. `_preempt`** (lines 229–239)

```python
    def _preempt(self, seq: Sequence) -> None:
        """Preemption by recompute: drop the sequence's KV now, rebuild it by prefill later.

        It goes to the FRONT of the waiting queue, so it resumes before any newcomer. Victims
        of one step are taken newest first, so appendleft keeps them in admission order.
        """
        self.running.remove(seq)
        self.block_manager.free(seq)
        seq.set_status(SequenceStatus.PREEMPTED)
        seq.num_preemptions += 1
        self.waiting.appendleft(seq)
```

- Free all its blocks at once and mark it PREEMPTED.
- `appendleft` puts it at the front of the queue. Victims are taken newest first, so putting each at the front leaves them in admission order.

#### File 3 of 5 (edit this file): `folio/engine/timeline.py`

Shown in the timeline.

**1. The field** (lines 14–14)

```python
    preempted: tuple[str, ...] = ()  # sent back to the waiting queue before this step ran
```

- Empty by default.

**2. Printed** (lines 22–23)

```python
        if r.preempted:
            done += f"   <- {' '.join(r.preempted)} preempted"
```

- `<- r2 preempted` at the end of the step's line.

#### File 4 of 5 (edit this file): `folio/model/runner.py`

The runner forgets its blocks, not its sampler.

**1. `preempt`** (lines 179–187)

```python
    def preempt(self, seq: Sequence) -> None:
        """The scheduler dropped this sequence's KV; it will be prefilled again later.

        Sampler state stays (a seeded request must continue the same random stream).
        With allocate=False the block manager already took the blocks back: nothing to do.
        """
        table = self.tables.pop(seq.request_id, None)
        if table is not None:
            table.release(self.allocator)
```

- Different from `free`, which runs when a request ends and drops the sampler too.
- With `allocate=False` the runner has no tables: nothing to do.

#### File 5 of 5 (edit this file): `folio/server/fake_engine.py`

The fake server's stats.

**1. ** (lines 48–48)

```python
            "preemptions": 0,
```

- The same keys as the real engine.

### Step 4: Test it (12 min)

#### File 1 of 3 (edit this file): `tests/engine/test_memory_aware.py`

Out of blocks now preempts.

**1. ** (lines 3–3)

```python
from folio.engine.block_manager import BlockManager
```

- `OutOfBlocks` is no longer raised here.

**2. ** (lines 46–54)

```python
def test_out_of_blocks_preempts():
    engine, bm, sched = make_engine(num_blocks=2)
    for i in range(2):
        engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))
    run(engine, sched)  # both need a second block at token 17, and none is free
    assert [engine.seqs[f"r{i}"].num_preemptions for i in range(2)] == [0, 1]  # r1 is newer
    assert all(s.num_output_tokens == 16 for s in engine.seqs.values())
    bm.allocator.check()
    assert bm.num_free_blocks == 2
```

- Both requests need a second block at token 17: r1 (older) keeps going, r2 is preempted once, and both still produce all 16 tokens.

#### File 2 of 3 (new file): `tests/engine/test_preemption.py`

Preemption must be invisible.

**1. Imports** (lines 1–9)

```python
from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams, SequenceStatus
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
```

- The fake runner, the tiny model and the factory.

**2. `fake_engine`** (lines 12–15)

```python
def fake_engine(num_blocks: int, max_num_seqs: int = 8) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    scheduler = ContinuousScheduler(max_num_seqs=max_num_seqs, block_manager=bm)
    return LLMEngine(FakeModelRunner(vocab_size=256, check_tables=True), scheduler=scheduler)
```

- The fake runner checks every block table: a sequence without room fails loudly.

**3. `serve`** (lines 18–27)

```python
def serve(engine: LLMEngine, workload) -> tuple[dict, dict]:
    """Run a workload to the end; return each request's tokens and its streamed text."""
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    text = {rid: "" for rid, _, _ in workload}
    while engine.has_unfinished():
        for out in engine.step():
            text[out.request_id] += out.delta_text
        engine.scheduler.block_manager.allocator.check()  # no block lost or doubled, ever
    return {r: s.output_token_ids for r, s in engine.seqs.items()}, text
```

- Runs a workload to the end, checks the allocator after every step, and returns each request's tokens and streamed text.

**4. Invisible (fake runner)** (lines 30–36)

```python
def test_preemption_invisible_fake(workload_8):
    small = fake_engine(13)  # exactly what the longest request (204 tokens) needs alone
    tokens, text = serve(small, workload_8)
    big_tokens, big_text = serve(fake_engine(1_000), workload_8)
    assert small.stats()["preemptions"] > 0
    assert tokens == big_tokens
    assert text == big_text  # nothing streamed twice after a resume
```

- 13 blocks: exactly what the longest request needs alone, so preemption happens a lot.
- Same tokens and same streamed text as with 1,000 blocks: nothing is sent twice after a resume.

**5. Invisible (tiny model)** (lines 39–52)

```python
def test_preemption_invisible_tiny_model():
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    model.eval()
    block = 16 * kv_bytes_per_token(model)
    workload = [
        (f"r{i}", [i + 1] * (10 + 7 * i), SamplingParams(temperature=0, max_tokens=40))
        for i in range(4)
    ]
    small = build_paged_engine(model, kv_budget_bytes=6 * block, watermark=0.0)
    big = build_paged_engine(model, kv_budget_bytes=64 * block)
    tokens, _ = serve(small, workload)
    assert small.stats()["preemptions"] > 0
    assert tokens == serve(big, workload)[0]
```

- Real attention over the paged pool: recomputing a prefix gives the same keys and values, so the same tokens.

**6. The newest goes first** (lines 55–65)

```python
def test_victim_is_newest():
    engine = fake_engine(3)
    for rid in ("r1", "r2", "r3"):
        engine.add_request(rid, list(range(16)), SamplingParams(max_tokens=10))
    engine.step()  # prefill: one full block each, so all three need a block for token 17
    sched = engine.scheduler.schedule()
    assert [s.request_id for s in sched.preempted] == ["r3", "r2"]
    assert [s.request_id for s in sched.seqs] == ["r1"]
    assert [s.request_id for s in engine.scheduler.waiting] == ["r2", "r3"]  # admission order
    assert engine.seqs["r3"].status == SequenceStatus.PREEMPTED
    assert engine.seqs["r3"].num_preemptions == 1
```

- Three sequences each need a new block and none is free: r3 then r2 are preempted, and wait in the order r2, r3.

**7. Victims resume first** (lines 68–80)

```python
def test_resume_before_newcomers():
    engine = fake_engine(2)
    engine.add_request("r1", list(range(16)), SamplingParams(max_tokens=10))
    engine.add_request("r2", list(range(16)), SamplingParams(max_tokens=10))
    engine.step()  # both prefilled, both blocks used
    engine.add_request("r3", [1, 2], SamplingParams(max_tokens=2))  # a newcomer
    engine.step()  # r2 is preempted so r1 can grow
    assert [s.request_id for s in engine.scheduler.waiting] == ["r2", "r3"]
    admitted = []
    while engine.has_unfinished():
        engine.step()
        admitted += [r for r in engine.timeline[-1].request_ids if r not in admitted]
    assert admitted.index("r2") < admitted.index("r3")
```

- r2 (preempted) is admitted again before r3, which arrived earlier than r2's preemption but later than r2 itself.

**8. In the timeline** (lines 83–89)

```python
def test_preemptions_in_timeline():
    engine = fake_engine(2)
    for rid in ("r1", "r2"):
        engine.add_request(rid, list(range(16)), SamplingParams(max_tokens=4))
    while engine.has_unfinished():
        engine.step()
    assert ("r2",) in [r.preempted for r in engine.timeline]
```

- r2's preemption is recorded.

#### File 3 of 3 (edit this file): `tests/engine/test_stats.py`

The stats keys.

**1. ** (lines 25–25)

```python
    "preemptions",
```

- Real and fake engines must report the same keys.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_preemption.py tests/engine/test_memory_aware.py tests/engine/test_stats.py -q
```

You should see:

```
12 passed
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

In `notes/b/W7D3.md`: draw the queue before and after a step in which r3 and r2 are preempted.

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
  modified:   folio/engine/timeline.py
  modified:   folio/model/runner.py
  modified:   folio/server/fake_engine.py
  modified:   tests/engine/test_memory_aware.py
  modified:   tests/engine/test_stats.py
Untracked files:
  notes/b/W7D3.md
  tests/engine/test_preemption.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/scheduler.py folio/engine/timeline.py folio/model/runner.py folio/server/fake_engine.py tests/engine/test_memory_aware.py tests/engine/test_stats.py notes/b/W7D3.md tests/engine/test_preemption.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): preemption by recompute: the newest sequence gives its blocks back and resumes first"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w7d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): preemption by recompute: the newest sequence gives its blocks back and resumes first (B-W7-D3)" --body "Preemption by recompute: when a running sequence can't grow, the newest running sequence is preempted (blocks freed, front of the queue) and re-prefilled later. Recorded in the timeline and stats; outputs unchanged (fake runner and tiny model)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which sequence does Folio preempt first, and where does it go?**

The most recently admitted running sequence; it goes to the front of the waiting queue as PREEMPTED.

**Q: Why must greedy outputs with preemption equal outputs without it?**

Recompute rebuilds exactly the same KV cache from the same tokens (prompt + generated output), so the next token's logits are identical. Any difference means a bug in freeing, readmission or prefill.

**Q: What breaks if a resumed sequence is re-prefilled with only its prompt?**

Its KV cache lacks the tokens it already generated, so the next token is computed as if the earlier output never happened: the continuation becomes incoherent and diverges from the non-preempted run.

**Q: A sequence had a 500-token prompt and 300 generated tokens when preempted. What does its resume prefill process?**

800 tokens (prompt + output so far), recomputing all of its KV cache.

**Q: [Interview] What happens when a paged-attention engine runs out of KV blocks mid-generation?**

The scheduler preempts running sequences, typically the most recently admitted, evicting all of a victim's blocks at once. With recompute, the victim returns to the front of the queue and is later re-prefilled over its prompt plus already-generated tokens, then continues; with swapping, its blocks are copied to CPU and back. Outputs must be unaffected, only delayed.

Needs: B-W7-D2 (admission control)

Unblocks: C-W7-D3 (memory-cap experiment), B-W7-D4 (cap invariant under bursts)

## B-W7-D4: Never exceed the cap: invariants under random load and a burst

Week 7, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Check the block manager's promises after every step of 100 random workloads, warn when preemptions pile up, and write the burst check that proves the server stays under its cap.

### Before you start

- Preemption is merged.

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
git switch -c b/w7d4-work
```

You should see:

```
Switched to a new branch 'b/w7d4-work'
```

### Step 1: Understand the idea (7 min)

**Why invariants, not just examples.** Preemption, admission and block growth interact in ways hand-written tests rarely cover. A *randomized* test generates many workloads (random prompt lengths, max_tokens, arrival steps, tiny pools) and checks properties that must hold for every step of every workload:

1. **Conservation**: `num_free + num_allocated == num_blocks`, and every allocated block belongs to exactly one sequence's table.
2. **Coverage**: every scheduled sequence's table covers the positions written this step.
3. **Cap**: `num_allocated ≤ num_blocks` (trivial by construction), and at the system level, measured KV + weights + activations ≤ cap (checked on the T4).
4. **Progress**: the engine eventually finishes every admitted request; no step is idle while requests are waiting and memory is free.
5. **Equality**: greedy outputs equal those of an unlimited run (preemption is invisible).

**Thrashing.** With a pool barely bigger than one request, sequences can preempt each other repeatedly: each resume costs a full re-prefill, and progress slows to a crawl. vLLM's tuning guide (today's reading) says frequent preemption is a sign to give the cache more memory or reduce the batch, and that vLLM logs a warning when it happens. Folio does the same: count preemptions per step, and log a warning when the recent preemption rate is high. The progress invariant uses a generous step limit (e.g. 50× the total tokens) so a thrashing-but-progressing run passes while a livelock fails.

**The burst.** Track C's BurstGPT replay (C-W5-D1) at a rate that overwhelms the server for a few seconds, against `--runner paged --memory 1.5GiB` on the T4 (on a laptop: the real model on the CPU with a smaller cap; the memory check itself needs CUDA). During the run:
- read the server's preemption count before and after, and the peak memory C's results file records (C-W6-D2);
- assert peak allocated memory ≤ cap (CUDA) and report how many preemptions it took (zero means the burst never pressed on memory);
- assert every request completed or was rejected with a 400 (none lost).

That's the evidence behind "Folio never exceeds its memory cap".

### Step 2: Read (5 min)

Read: [Optimization and Tuning: Preemption](https://docs.vllm.ai/en/latest/configuration/optimization.html#preemption) by vLLM documentation (docs, checked 2026-11-29)

Section "Preemption".

Look for:

- When vLLM preempts and what warning it logs.
- Recompute vs swap modes in vLLM V1.
- The tuning advice when preemption is frequent.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/engine/scheduler.py`

A warning when preemptions pile up.

**1. ** (lines 5–5)

```python
import logging
```

- Python's standard logging.

**2. The threshold** (lines 12–14)

```python
log = logging.getLogger("folio.scheduler")
PREEMPTION_WINDOW = 50  # steps
PREEMPTION_WARN = 10  # more preemptions than this in the window means the pool is too small
```

- More than 10 preemptions in the last 50 steps.

**3. State** (lines 153–154)

```python
        self._recent_preemptions: deque[int] = deque(maxlen=PREEMPTION_WINDOW)  # per step
        self._warned = False
```

- A `deque` with `maxlen` drops the oldest step automatically: a sliding window.

**4. `_watch_preemptions`** (lines 159–172)

```python
    def _watch_preemptions(self, count: int) -> None:
        """Warn once when preemptions pile up: the server is recomputing instead of serving."""
        self._recent_preemptions.append(count)
        recent = sum(self._recent_preemptions)
        if recent > PREEMPTION_WARN and not self._warned:
            log.warning(
                "%d preemptions in the last %d steps: KV memory is too small for this load "
                "(raise --memory or lower --max-num-seqs)",
                recent,
                len(self._recent_preemptions),
            )
            self._warned = True
        elif recent <= PREEMPTION_WARN:
            self._warned = False  # calm again: warn next time it happens
```

- Warns once when the window's total crosses the threshold, with the two flags that fix it.
- Resets when things calm down, so a second bad stretch warns again.

**5. Called every decode step** (lines 181–181)

```python
            self._watch_preemptions(len(preempted))
```

- With this step's count (often 0).

#### File 2 of 2 (new file): `scripts/burst_cap_test.py`

The burst check, against a running server.

**1. What it checks** (lines 1–22)

```python
"""Replay a BurstGPT burst against a running server and check it stayed under its memory cap.

    python -m folio.server --device cuda --runner paged --memory 2GiB &
    python scripts/burst_cap_test.py --n 300 --rate 8

Passes if: peak GPU memory <= the cap (CUDA only: elsewhere the process's memory includes
far more than Folio's tensors), every request either completed or was rejected cleanly,
and the report says how many preemptions it took.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import httpx

from folio.bench.results import read_results
from folio.bench.run import fetch_server_config, run
from folio.bench.run import parse_args as run_args
```

- How to run it, and the three conditions for passing.

**2. `check_burst`** (lines 25–40)

```python
def check_burst(cap_bytes: int, memory: dict, preemptions: int, summary: dict, sent: int) -> dict:
    """The verdict on one burst, as a dict that is saved next to the results."""
    peak = memory.get("peak_allocated")  # only CUDA reports what tensors really used
    under_cap = None if peak is None else peak <= cap_bytes
    accounted = summary["completed"] + summary["failed"] == sent
    return {
        "cap_bytes": cap_bytes,
        "peak_allocated": peak,
        "under_cap": under_cap,  # None: not measurable on this device
        "preemptions": preemptions,
        "completed": summary["completed"],
        "failed": summary["failed"],
        "sent": sent,
        "no_lost_requests": accounted,
        "passed": accounted and under_cap is not False,
    }
```

- `peak_allocated` exists only on CUDA; elsewhere `under_cap` is `None` (not measurable) rather than a guess.
- No request lost: completed + failed = sent.
- Passes if nothing was lost and the cap wasn't broken.

**3. `main`** (lines 43–73)

```python
def main(argv: list[str] | None = None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--n", type=int, default=300, help="requests in the burst")
    ap.add_argument("--rate", type=float, default=8.0, help="BurstGPT's times, scaled to this")
    ap.add_argument("--max-tokens-cap", type=int, default=512)
    ap.add_argument("--out-dir", default="results/burst")
    args = ap.parse_args(argv)
    config = fetch_server_config(args.base_url)
    if not config.get("memory"):
        sys.exit("the server has no memory cap: start it with --runner paged --memory ...")
    before = httpx.get(f"{args.base_url}/v1/engine/stats").json()["preemptions"]
    path = run(
        run_args([
            "--base-url", args.base_url, "--name", "burst", "--trace", "burstgpt",
            "--n", str(args.n), "--rate", str(args.rate), "--warmup", "0",
            "--max-tokens-cap", str(args.max_tokens_cap), "--out-dir", args.out_dir,
        ])
    )  # fmt: skip
    after = httpx.get(f"{args.base_url}/v1/engine/stats").json()["preemptions"]
    doc = read_results(path)
    verdict = check_burst(
        config["memory"]["cap_bytes"], doc["memory"], after - before, doc["summary"], args.n
    )
    Path(args.out_dir, "burst-verdict.json").write_text(json.dumps(verdict, indent=2) + "\n")
    print(json.dumps(verdict, indent=2))
    return verdict


if __name__ == "__main__":
    main()
```

- Refuses to run against a server without a memory cap.
- Reads the preemption count before and after, replays BurstGPT through C's benchmark runner, and saves the verdict next to the results.

### Step 4: Test it (12 min)

#### File 1 of 2 (new file): `tests/bench/test_burst_cap.py`

The verdict's rules.

**1. Importing a script** (lines 1–8)

```python
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from burst_cap_test import check_burst  # noqa: E402

GIB = 2**30
SUMMARY = {"completed": 290, "failed": 10}
```

- `scripts/` isn't a package, so its folder is added to the import path.

**2. Under the cap** (lines 11–14)

```python
def test_under_cap_passes():
    v = check_burst(2 * GIB, {"peak_allocated": int(1.9 * GIB)}, 41, SUMMARY, 300)
    assert v["under_cap"] and v["no_lost_requests"] and v["passed"]
    assert v["preemptions"] == 41
```

- Passes, with 41 preemptions reported.

**3. Over** (lines 17–19)

```python
def test_over_cap_fails():
    v = check_burst(2 * GIB, {"peak_allocated": int(2.1 * GIB)}, 0, SUMMARY, 300)
    assert v["under_cap"] is False and not v["passed"]
```

- 2.1 GiB with a 2 GiB cap fails.

**4. A lost request** (lines 22–24)

```python
def test_lost_request_fails():
    v = check_burst(2 * GIB, {"peak_allocated": GIB}, 0, SUMMARY, 301)  # one never answered
    assert not v["no_lost_requests"] and not v["passed"]
```

- 301 sent, 300 accounted for: fails.

**5. No CUDA** (lines 27–29)

```python
def test_cpu_cannot_measure():
    v = check_burst(2 * GIB, {"peak_rss": 3 * GIB}, 0, SUMMARY, 300)  # no CUDA numbers
    assert v["under_cap"] is None and v["passed"]
```

- Not measurable, so it's judged on lost requests only.

#### File 2 of 2 (new file): `tests/engine/test_cap_invariants.py`

Promises that hold after every step.

**1. Imports** (lines 1–13)

```python
"""Random workloads on tiny pools: the block manager's promises must hold after every step."""

import logging
import random

import pytest

from folio.engine import scheduler
from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine, RequestTooLarge
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
```

- The scheduler module itself, so a test can lower its threshold.

**2. The invariants** (lines 16–24)

```python
def check_all_invariants(engine: LLMEngine) -> None:
    bm = engine.scheduler.block_manager
    bm.allocator.check()  # conservation: free + allocated == all blocks, none twice
    owned = [b for table in bm.tables.values() for b in table.blocks]
    assert len(owned) == len(set(owned)) == bm.allocator.num_allocated  # one owner per block
    for seq in engine.scheduler.running:  # coverage: the last step's tokens all had a slot
        assert len(seq.block_table) * bm.block_size >= seq.num_tokens - 1
    for seq in engine.scheduler.waiting:
        assert seq.request_id not in bm.tables  # waiting (or preempted) sequences hold nothing
```

- Conservation: the allocator's own check (free + allocated = all, none twice).
- One owner per block: no block appears in two tables.
- Coverage: every running sequence's table had room for the last step's tokens.
- Waiting and preempted sequences hold no blocks.

**3. `random_workload`** (lines 27–35)

```python
def random_workload(seed: int) -> tuple[list[tuple[list[int], int, int]], int]:
    """(prompt, max_tokens, arrival step) for 3-10 requests, and a pool of 6-20 blocks."""
    rng = random.Random(seed)
    requests = [
        ([rng.randrange(256) for _ in range(rng.randint(1, 40))], rng.randint(1, 60),
         rng.randint(0, 30))
        for _ in range(rng.randint(3, 10))
    ]  # fmt: skip
    return requests, rng.randint(6, 20)
```

- A seeded generator: 3–10 requests with random prompts, lengths and arrival steps, on 6–20 blocks. The same seed always gives the same workload.

**4. `serve`** (lines 38–56)

```python
def serve(requests, num_blocks: int, check: bool) -> dict[str, list[int]]:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(block_manager=bm))
    total = sum(len(p) + m for p, m, _ in requests)
    step = 0
    while engine.has_unfinished() or step <= max(a for _, _, a in requests):
        for i, (prompt, max_tokens, arrival) in enumerate(requests):
            if arrival == step:
                try:
                    engine.add_request(f"r{i}", prompt, SamplingParams(max_tokens=max_tokens))
                except RequestTooLarge:
                    pass  # can never fit this pool; the big-pool run skips it too
        engine.step()
        if check:
            check_all_invariants(engine)
        step += 1
        assert step <= 50 * total, "no progress: the engine is stuck (livelock?)"
    return {rid: s.output_token_ids for rid, s in engine.seqs.items()}
```

- Adds requests at their arrival step; requests that can never fit are rejected in both runs.
- Progress: more than 50 steps per token means the engine is stuck (livelock), and the test fails.

**5. 100 workloads** (lines 59–64)

```python
@pytest.mark.parametrize("seed", range(100))
def test_random_workloads_hold_invariants(seed):
    requests, num_blocks = random_workload(seed)
    small = serve(requests, num_blocks, check=True)
    big = serve(requests, 10_000, check=False)
    assert small == {rid: big[rid] for rid in small}  # same tokens, however often preempted
```

- Every invariant after every step, and the same tokens as an unlimited pool.

**6. The warning fires** (lines 67–72)

```python
def test_preemption_warning(caplog, monkeypatch):
    monkeypatch.setattr(scheduler, "PREEMPTION_WARN", 3)  # a lower bar keeps the test short
    requests = [(list(range(10)), 80, 0) for _ in range(8)]  # 8 growing requests, 6 blocks
    with caplog.at_level(logging.WARNING, logger="folio.scheduler"):
        serve(requests, 6, check=True)
    assert "preemptions in the last" in caplog.text
```

- 8 growing requests in 6 blocks thrash; the threshold is lowered to 3 so the test stays short.

**7. ...and only then** (lines 75–79)

```python
def test_no_warning_when_memory_is_enough(caplog):
    requests = [(list(range(10)), 80, 0) for _ in range(8)]
    with caplog.at_level(logging.WARNING, logger="folio.scheduler"):
        serve(requests, 100, check=True)
    assert caplog.text == ""
```

- With 100 blocks there's nothing to warn about.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_cap_invariants.py tests/bench/test_burst_cap.py -q
```

You should see:

```
106 passed
```

**2. Run the burst on the T4**

In the Colab notebook (Week 6). On a laptop, use `--device cpu --memory 3GiB --n 40 --rate 2`: `under_cap` will be `null`, but lost requests and preemptions are still checked. Don't commit the results.

```bash
python -m folio.server --device cuda --runner paged --memory 1.5GiB &
sleep 30
python scripts/burst_cap_test.py --n 300 --rate 8
kill %1
```

You should see:

```
"passed": true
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

In `notes/b/W7D4.md`: one sentence per invariant: what bug would break it?

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/scheduler.py
Untracked files:
  notes/b/W7D4.md
  scripts/burst_cap_test.py
  tests/bench/test_burst_cap.py
  tests/engine/test_cap_invariants.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/scheduler.py notes/b/W7D4.md scripts/burst_cap_test.py tests/bench/test_burst_cap.py tests/engine/test_cap_invariants.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(engine): block invariants under 100 random workloads; a preemption-rate warning; a burst cap check"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w7d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(engine): block invariants under 100 random workloads; a preemption-rate warning; a burst cap check (B-W7-D4)" --body "Adds randomized block invariants (100 seeded workloads, checked every step, outputs equal to an unlimited pool), a preemption-rate warning in the scheduler, and scripts/burst_cap_test.py with its verdict tests."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: List the five invariants checked under random load.**

Conservation of blocks, single ownership/coverage of tables, the cap, progress (every request finishes within a bound) and output equality with an unlimited run.

**Q: Why is a randomized test better than more hand-written cases here?**

Admission, growth and preemption interact in combinations nobody thinks to write down. Hundreds of random workloads with invariants checked every step explore those combinations automatically and catch rare interleavings.

**Q: What is thrashing, and how does the progress check distinguish it from livelock?**

Thrashing is repeated preemption where sequences keep evicting each other, wasting work on re-prefills but still advancing; livelock makes no progress at all. A generous step bound passes slow-but-advancing runs and fails stuck ones.

**Q: During the burst, peak allocated = 2.08 GB with --memory 2GiB (2.147 GB). Pass?**

Yes: 2.08 GB < 2.147 GB. (Check the units: 2 GiB = 2,147,483,648 bytes.)

**Q: [Interview] How did you verify the engine never exceeds its memory budget?**

By construction (a fixed pre-allocated KV pool sized from the budget, and an allocator that can't over-allocate) plus testing: hundreds of randomized workloads with invariants checked every step (block conservation and ownership, table coverage, progress, and greedy output equality with an unlimited pool), and a bursty production-trace replay on the target GPU measuring peak allocated memory against the cap.

Needs: C-W5-D1 (BurstGPT replay), C-W6-D2 (memory endpoint), B-W7-D3 (preemption)

Unblocks: B-W7-D6 (Week 7 milestone)

## B-W7-D5: Swapping vs recompute, and measuring what preemption costs

Week 7, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Count the tokens preemption makes the model compute twice, report the cost per run, and write the memory-management design with a measured example.

### Before you start

- The invariants and burst check are merged.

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
git switch -c b/w7d5-work
```

You should see:

```
Switched to a new branch 'b/w7d5-work'
```

### Step 1: Understand the idea (7 min)

**Two recovery strategies (vLLM §7.3).**
- **Swapping**: copy a victim's KV blocks to CPU memory over PCIe, and copy them back when it resumes. Cost grows with the number of blocks moved, and needs CPU memory as a second pool.
- **Recomputation**: drop the blocks; when the victim resumes, run one prefill over its prompt + output so far. Cost is a prefill, which is compute-bound and efficient on GPUs.

vLLM's measurements show recompute's overhead stays roughly constant across block sizes while swapping suffers with small blocks (many small transfers), and the two are comparable for medium block sizes. Neither dominates everywhere.

**Why Folio implements recompute only:**
- **Edge hardware often has unified memory** (Apple silicon, many embedded SoCs): CPU and GPU share one physical pool, so "swapping to CPU" frees no real memory.
- **Simplicity and correctness**: recompute needs no second pool, no copy scheduling, no consistency between copies. Preemption stays invisible in outputs, which the tests already prove.
- **Qwen2.5-0.5B prefills fast**: a few hundred tokens is cheap compared with the bytes of a large model's KV cache.

**What preemption costs, measured.** Add two counters per request and in `stats()`:
- `num_preemptions`;
- `recomputed_tokens`: tokens re-prefilled on resume (prompt + output at preemption time, summed over preemptions).

And per run: preemptions per 1,000 generated tokens, and the fraction of all processed tokens that were recomputation. Today's design doc measures them on a small laptop workload; on the T4, record them for yesterday's burst too. They explain TTFT/ITL spikes in Track C's charts: a resumed request's next token waits for its re-prefill.

**The design doc.** `docs/design.md` → "Memory management": the budget formula, admission (admit/wait/reject), preemption policy (newest first, all-or-nothing, recompute), why not swapping (the three reasons above, citing §7.3), and the measured preemption cost. Rejected alternatives belong in the doc as much as chosen ones.

### Step 2: Read (8 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 7.3 "Comparing Recomputation and Swapping" (with Figure 19).

Look for:

- How swap overhead depends on block size.
- Why recompute overhead is roughly constant across block sizes.
- The paper's conclusion about when each method wins.

### Step 3: Write the code (18 min)

#### File 1 of 6 (edit this file): `docs/design.md`

Memory management, written down.

**1. From a cap to blocks, and who may start** (lines 146–162)

```markdown
## Memory management

### From a cap to blocks

`--memory` is the whole budget. Weights (988 MB for Qwen in FP16) and an activation reserve
(256 MiB by default) come off the top; what is left becomes the paged pool, rounded down to
whole 16-token blocks (`folio/engine/budget.py`). At `--memory 2GiB` that is 4,531 blocks,
72,496 tokens. The pool is allocated once at startup and never grows, so the server can't
exceed its cap however many requests arrive.

### Who may start

- **Never fits** (prompt + max_tokens needs more blocks than the pool has, or exceeds
  `--max-model-len`): rejected at once with HTTP 400. Waiting would never help.
- **Fits, but not now:** waits in FIFO order. Nobody overtakes the head of the queue.
- **Queue full** (`--max-waiting`): HTTP 429 with `Retry-After`, so clients back off.
- A **watermark** (1% of blocks) stays free at admission, so running requests can still grow.
```

- The budget formula with its example, and the four admission outcomes.

**2. Preemption** (lines 164–179)

```markdown
### When memory runs out mid-decode: preemption by recompute

Every decode step, each running sequence (oldest first) needs room for its next token. If no
block is free, the **newest** running sequence is preempted: its blocks are freed and it goes
to the **front** of the waiting queue. When it is readmitted, its prompt and every token it
already generated are prefilled again, rebuilding its KV in one step. Its output so far is
kept, so the client never sees a repeated token.

**Why the newest:** it has done the least work, so recomputing it is cheapest, and the oldest
requests (closest to finishing) keep going.

**Why recompute and not swap:** swapping copies a victim's KV to CPU memory and back. For
Qwen that is 12 KiB per token each way; a 1,000-token sequence is 12 MB. Recompute redoes a
prefill, which is fast on a GPU because it processes all tokens in parallel. vLLM made the
same choice by default for the same reason. Swap would also need a second, CPU-side memory
budget, and on an edge device the CPU memory *is* the cap.
```

- The policy (newest first, front of the queue, recompute) and the reason for each choice.
- Swap is a rejected alternative, with numbers: 12 KiB per token each way.

**3. Measured cost** (lines 181–191)

```markdown
**Measured cost** (Apple laptop CPU, float32, informal: 8 requests of 200 prompt + 150 output
tokens, needing 176 blocks in total):

| KV pool | preemptions | recomputed tokens | share of processed tokens | wall time |
|---|---|---|---|---|
| 400 blocks (fits) | 0 | 0 | 0% | 12.8 s |
| 120 blocks | 3 | 835 | 23% | 20.0 s |

Preemption keeps the server inside its cap and every request correct, but it is not free:
here a quarter of the model's work was recomputation. The scheduler logs a warning when
preemptions pile up (more than 10 in 50 steps), which means the cap is too small for the load.
```

- Informal laptop numbers, labelled as such: with 120 blocks for a load that needs 176, 23% of the work was recomputation and the run took 56% longer.

#### File 2 of 6 (edit this file): `folio/engine/engine.py`

In the stats.

**1. ** (lines 166–166)

```python
            "recomputed_tokens": sum(s.recomputed_tokens for s in self.seqs.values()),
```

- Summed over every request.

#### File 3 of 6 (edit this file): `folio/engine/scheduler.py`

Counted at preemption.

**1. ** (lines 262–262)

```python
        seq.recomputed_tokens += seq.num_tokens  # all of them are prefilled again on resume
```

- Every token it has (prompt and output) is prefilled again when it resumes.

#### File 4 of 6 (edit this file): `folio/engine/stats.py`

What preemption cost a run.

**1. `preemption_metrics`** (lines 16–32)

```python
def preemption_metrics(engine: LLMEngine) -> dict[str, float]:
    """What preemption cost: how often it happened and how much work it threw away.

    recompute_fraction: of all tokens the model processed (prompts, outputs and the
    recomputation), the share that was recomputation. 0 means preemption cost nothing.
    """
    seqs = list(engine.seqs.values())
    preemptions = sum(s.num_preemptions for s in seqs)
    recomputed = sum(s.recomputed_tokens for s in seqs)
    generated = sum(s.num_output_tokens for s in seqs)
    processed = sum(s.num_prompt_tokens for s in seqs) + generated + recomputed
    return {
        "total_preemptions": preemptions,
        "recomputed_tokens": recomputed,
        "preemptions_per_1k_tokens": 1000 * preemptions / generated if generated else 0.0,
        "recompute_fraction": recomputed / processed if processed else 0.0,
    }
```

- `processed` counts every token the model handled: prompts, outputs and the recomputation.
- `recompute_fraction` is the share of that work that was thrown away and redone. 0 means preemption cost nothing.
- `if generated else 0.0` avoids dividing by zero on an empty run.

#### File 5 of 6 (edit this file): `folio/interfaces.py`

A counter on each sequence.

**1. ** (lines 92–92)

```python
    recomputed_tokens: int = 0  # tokens prefilled again because a preemption dropped their KV
```

- Starts at 0; grows at every preemption.

#### File 6 of 6 (edit this file): `folio/server/fake_engine.py`

Same keys.

**1. ** (lines 49–49)

```python
            "recomputed_tokens": 0,
```

- As always, the fake engine matches.

### Step 4: Test it (12 min)

#### File 1 of 2 (new file): `tests/engine/test_preemption_cost.py`

Exact counts.

**1. Imports** (lines 1–8)

```python
import pytest

from folio.engine.block_manager import BlockManager
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.engine.stats import preemption_metrics
from folio.interfaces import SamplingParams, Sequence
```

- The scheduler, the metrics and the fake runner.

**2. By hand** (lines 11–25)

```python
def test_recomputed_tokens_exact():
    sched = ContinuousScheduler(block_manager=BlockManager(100, 16, watermark=0.0))
    seq = Sequence("r", prompt_token_ids=list(range(20)), sampling_params=SamplingParams())
    sched.add(seq)
    sched.schedule()  # admitted
    for _ in range(10):
        seq.append_token(1)
    sched._preempt(seq)  # 20 prompt + 10 output tokens must be prefilled again
    assert seq.recomputed_tokens == 30
    sched.schedule()  # resumed
    for _ in range(15):
        seq.append_token(1)
    sched._preempt(seq)  # now 20 + 25
    assert seq.recomputed_tokens == 30 + 45
    assert seq.num_preemptions == 2
```

- Preempted at 30 tokens, then at 45: 75 recomputed, 2 preemptions.

**3. `serve`** (lines 28–37)

```python
def serve(num_blocks: int, workload) -> LLMEngine:
    bm = BlockManager(num_blocks, 16, watermark=0.0)
    engine = LLMEngine(
        FakeModelRunner(vocab_size=256), scheduler=ContinuousScheduler(block_manager=bm)
    )
    for rid, prompt, params in workload:
        engine.add_request(rid, prompt, params)
    while engine.has_unfinished():
        engine.step()
    return engine
```

- A workload on a pool of the given size.

**4. The formulas** (lines 40–52)

```python
def test_metrics_fraction(workload_8):
    engine = serve(13, workload_8)
    m = preemption_metrics(engine)
    seqs = engine.seqs.values()
    prompt = sum(s.num_prompt_tokens for s in seqs)
    generated = sum(s.num_output_tokens for s in seqs)
    assert m["total_preemptions"] == engine.stats()["preemptions"] > 0
    assert m["recomputed_tokens"] == engine.stats()["recomputed_tokens"] > 0
    expected = m["recomputed_tokens"] / (prompt + generated + m["recomputed_tokens"])
    assert m["recompute_fraction"] == pytest.approx(expected)
    assert m["preemptions_per_1k_tokens"] == pytest.approx(
        1000 * m["total_preemptions"] / generated
    )
```

- On 13 blocks: the metrics match the stats and the formulas.

**5. No preemption** (lines 55–62)

```python
def test_no_preemption_zero(workload_8):
    m = preemption_metrics(serve(1_000, workload_8))
    assert m == {
        "total_preemptions": 0,
        "recomputed_tokens": 0,
        "preemptions_per_1k_tokens": 0.0,
        "recompute_fraction": 0.0,
    }
```

- With 1,000 blocks every metric is 0.

#### File 2 of 2 (edit this file): `tests/engine/test_stats.py`

The stats keys.

**1. ** (lines 26–26)

```python
    "recomputed_tokens",
```

- One more key.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_preemption_cost.py tests/engine/test_stats.py -q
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

### Step 5: Save and share your work (10 min)

**1. Write your notes**

In `notes/b/W7D5.md`: the three reasons Folio doesn't swap, and the measured cost table.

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
  modified:   folio/engine/scheduler.py
  modified:   folio/engine/stats.py
  modified:   folio/interfaces.py
  modified:   folio/server/fake_engine.py
  modified:   tests/engine/test_stats.py
Untracked files:
  notes/b/W7D5.md
  tests/engine/test_preemption_cost.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/engine/engine.py folio/engine/scheduler.py folio/engine/stats.py folio/interfaces.py folio/server/fake_engine.py tests/engine/test_stats.py notes/b/W7D5.md tests/engine/test_preemption_cost.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): count recomputed tokens and report what preemption costs; the memory management design"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w7d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): count recomputed tokens and report what preemption costs; the memory management design (B-W7-D5)" --body "Counts recomputed tokens per sequence and in stats, adds preemption_metrics (preemptions per 1k tokens, recompute fraction), and the Memory management section of docs/design.md with a measured cost table. Week 7 milestone (B)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Name the two ways to recover a preempted sequence's KV cache.**

Swapping (copy blocks to CPU and back) and recomputation (re-prefill prompt + generated output).

**Q: Why is swapping less attractive on edge devices with unified memory?**

CPU and GPU share the same physical memory, so moving blocks 'to CPU' doesn't free memory for other sequences; you pay the copy cost without gaining capacity.

**Q: What would a high recompute_fraction tell you in a benchmark?**

A large share of compute is spent rebuilding evicted KV caches (thrashing): the cap is too tight for the load, the watermark too small or admission too aggressive. Latency spikes and throughput loss follow.

**Q: A run generated 50,000 tokens with 120 preemptions. Preemptions per 1,000 tokens?**

120 / 50 = 2.4.

**Q: [Interview] Swapping or recomputation for preempted sequences: how would you choose?**

Swapping copies KV blocks to host memory and back, so cost scales with blocks moved and needs host capacity and bandwidth; recomputation re-runs a prefill over prompt + generated tokens, which is compute-efficient. vLLM measured them as comparable for typical block sizes, with swapping hurt by small blocks. On edge hardware with unified memory, swapping frees nothing, so recompute is the natural choice; measure recomputed tokens to keep its cost visible.

Needs: B-W7-D4 (burst results)

## B-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7

Week 7, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built.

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

### Step 5: Check yourself

**Q: What three pieces of evidence support 'Folio never exceeds its memory cap'?**

The construction (budget → fixed pre-allocated pool, allocator can't over-allocate), randomized invariant tests every step, and the measured peak memory during a BurstGPT burst on the T4 staying under the cap.

**Q: Why should preemption warnings go through logging rather than print?**

Logging has levels, timestamps and configurable destinations: operators can filter warnings, send them to files or monitoring, and correlate them with other events. print output is unstructured and can't be filtered or silenced selectively.

**Q: If the paged default broke one model test, how would you find the responsible commit quickly?**

`git bisect run pytest -m model tests/e2e/test_paged_token_match.py -x` between the last good tag (v0.6) and main.

**Q: Which Week 8 day adds a third bar to each group of the memory chart?**

C-W8-D5 (memory cap with the INT8 KV cache), after A-W8-D4's INT8 read path.

Needs: A-W7-D2 (paged token match), B-W7-D4 (cap under bursts), C-W7-D4 (memory chart)

Unblocks: B-W8-D1 (Week 8 starts from v0.7)
