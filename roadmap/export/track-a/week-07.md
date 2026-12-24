# Track A, week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Days: A-W7-D1 Wire the paged runner to Track B's block manager, A-W7-D2 End-to-end token match through the paged engine, A-W7-D3 Profiling a decode step with torch.profiler, A-W7-D4 Fixing the top hotspot: batched decode attention, A-W7-D5 An INT8 KV cache: quantize on write, dequantize on read, A-W7-D6 Integration: the memory cap, preemption, the experiment, tag v0.7

## A-W7-D1: Wire the paged runner to Track B's block manager

Week 7, day 1 · Must · learn 15 min, build 40 min

**Today's goal:** Build the paged engine in one place, so the KV pool and B's block manager always agree on the number of blocks, and let the runner read block tables instead of allocating.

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
git switch -c a/w7d1-work
```

You should see:

```
Switched to a new branch 'a/w7d1-work'
```

### Step 1: Understand the idea (7 min)

**One number, two consumers.** The KV pool (A) and the block allocator inside Track B's BlockManager must agree on how many blocks exist. If the pool has 4,000 blocks and the allocator thinks there are 4,531, the scheduler hands out block ids past the end of the pool. So one factory computes `num_blocks` once and builds both:

```
num_blocks    = blocks_for_budget(kv_budget_bytes, kv_bytes_per_token(model))   # A-W1-D4
runner        = PagedRunner(model, num_blocks, allocate=False)                 # owns the pool
block_manager = BlockManager(num_blocks)                                       # owns the bookkeeping
scheduler     = ContinuousScheduler(block_manager=block_manager, ...)
engine        = LLMEngine(runner, scheduler=scheduler, tokenizer=tok)
```

**How nano-vllm does it** (today's reading). `allocate_kv_cache` measures free GPU memory after loading the model and a warm-up, computes `block_bytes = 2 × layers × block_size × kv_heads × head_dim × itemsize`, divides the usable memory by it and allocates one tensor. Same formula as Folio's (196,608 bytes per block for Qwen2.5-0.5B in FP16); a different source for the budget: nano-vllm uses whatever memory is left, Folio uses an explicit cap (Track B's `--memory`, B-W7-D1).

**Division of labour, now enforced.**
- B allocates and frees blocks, and keeps `seq.block_table` covering every token before each step.
- A's runner only reads `seq.block_table` to build slot mappings and block tables. With `allocate=False` it has no allocator at all, and raises a clear error if a table is too short instead of writing out of bounds.
- `runner.free(seq)` releases only runner-side state (the sampler's random generator); block release is B's `block_manager.free`, which the engine already calls.

**Why keep `allocate=True` at all?** Week 6's tests and scripts use the runner on its own, without a scheduler. Keeping that mode (the default) means those tests still run unchanged, while the engine path uses B's block manager only.

**Server flag.** `--runner paged` now builds the whole stack above through the factory, with a KV budget in bytes. Tomorrow B replaces that flag with a real memory cap.

### Step 2: Read (8 min)

Read: [nano-vllm: ModelRunner.allocate_kv_cache](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L103-L122) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `engine/model_runner.py` lines 103–122 (`allocate_kv_cache`).

Look for:

- The block_bytes formula: 2 × layers × block_size × kv_heads × head_dim × itemsize.
- How the usable memory is computed from free/used/peak memory after warm-up.
- How each attention layer receives its slice of the single KV tensor.

### Step 3: Write the code (22 min)

#### File 1 of 3 (new file): `folio/engine/factory.py`

The one place that builds the paged engine.

**1. Imports** (lines 1–11)

```python
"""Build a paged engine whose KV pool and block manager agree on one block count."""

from __future__ import annotations

from folio.engine.block_manager import BlockManager
from folio.engine.blocks import BLOCK_SIZE
from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
from folio.utils.memory import blocks_for_budget
```

- B's BlockManager and scheduler, A's PagedRunner, and Week 1's `blocks_for_budget`.

**2. `kv_bytes_per_token`** (lines 14–18)

```python
def kv_bytes_per_token(model: Qwen2ForCausalLM) -> int:
    """K and V, every layer, every KV head, in the model's own dtype: 12,288 B for Qwen FP16."""
    c = model.cfg
    elem = model.model.embed_tokens.weight.element_size()
    return 2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim * elem
```

- K and V (×2), every layer, every KV head, 64 numbers each, at the model's own element size.
- Read from the model's weights, so a float32 model on a laptop CPU gets 24,576 bytes and an FP16 model on a GPU 12,288.

**3. `build_paged_engine`** (lines 21–45)

```python
def build_paged_engine(
    model: Qwen2ForCausalLM,
    tokenizer=None,
    *,
    kv_budget_bytes: int,
    block_size: int = BLOCK_SIZE,
    max_num_seqs: int = 8,
    max_num_batched_tokens: int = 4096,
    watermark: float = 0.01,
) -> LLMEngine:
    """The paged runner, Track B's block manager and the continuous scheduler, wired together.

    The block count is computed once here, so the pool can never be smaller than what the
    block manager hands out (a block id past the pool's end would write out of bounds).
    """
    num_blocks = blocks_for_budget(kv_budget_bytes, kv_bytes_per_token(model), block_size)
    if num_blocks < 1:
        raise ValueError(f"a KV budget of {kv_budget_bytes:,} bytes holds no KV block")
    runner = PagedRunner(model, num_blocks, block_size, allocate=False)
    block_manager = BlockManager(num_blocks, block_size, watermark=watermark)
    assert runner.pool.num_blocks == block_manager.allocator.num_blocks
    scheduler = ContinuousScheduler(
        max_num_seqs, max_num_batched_tokens, block_manager=block_manager
    )
    return LLMEngine(runner, scheduler=scheduler, tokenizer=tokenizer)
```

- The `*` makes everything after the tokenizer keyword-only: `kv_budget_bytes=` must be named at every call, so nobody passes a block count by mistake.
- `num_blocks` is computed once and given to both the runner (which allocates the pool) and the BlockManager.
- The `assert` states the invariant the whole design rests on. A budget too small for even one block is refused with a clear message.
- `allocate=False`: the runner never hands out blocks; B's block manager does.

#### File 2 of 3 (edit this file): `folio/model/runner.py`

PagedRunner learns to follow B's block tables.

**1. The docstring** (lines 112–115)

```python
    allocate=True: the runner hands out blocks itself from a BlockAllocator (tests, scripts).
    allocate=False: Track B's block manager owns the blocks; the runner only reads each
    sequence's block_table, which the scheduler fills in before every step (Week 7).
    seed shuffles the free list so tests use scattered blocks.
```

- The two modes, and who owns the blocks in each.

**2. The parameter** (lines 125–125)

```python
        allocate: bool = True,
```

- `True` by default, so Week 6's tests run unchanged.

**3. No allocator in engine mode** (lines 137–137)

```python
        self.allocator = BlockAllocator(num_blocks, seed=seed) if allocate else None
```

- `None` when B owns the blocks: there is nothing in the runner that could allocate by mistake.

**4. Before each step** (lines 143–152)

```python
        for seq in sched.seqs:
            if self.allocator is not None:  # make room for this step: a new block every 16 tokens
                table = self.tables.setdefault(seq.request_id, BlockTable(self.block_size))
                table.ensure_capacity(seq.num_tokens, self.allocator)
                seq.block_table = list(table.blocks)
            elif len(seq.block_table) * self.block_size < seq.num_tokens:
                raise RuntimeError(
                    f"{seq.request_id} has {seq.num_tokens} tokens but its block table covers "
                    f"{len(seq.block_table) * self.block_size}: the block manager must allocate"
                )
```

- With its own allocator: grow each table as in Week 6.
- Without: only check that B's table covers every token. If not, raise with the numbers, instead of computing slots past the table's end.

**5. `free`** (lines 170–174)

```python
        """A request ended. Its blocks go back by whoever owns them; sampler state goes here."""
        table = self.tables.pop(seq.request_id, None)
        if table is not None:  # only in allocate=True mode
            table.release(self.allocator)
            seq.block_table = []
```

- Only clears tables the runner made itself; B's tables are freed by the block manager.

#### File 3 of 3 (edit this file): `folio/server/__main__.py`

`--runner paged` uses the factory.

**1. Import** (lines 13–13)

```python
from folio.engine.factory import build_paged_engine
```

- The factory.

**2. `--kv-budget-bytes`** (lines 44–46)

```python
    ap.add_argument(
        "--kv-budget-bytes", type=int, default=512 * 2**20, help="KV pool size (--runner paged)"
    )
```

- A temporary flag (512 MiB by default). B-W7-D1 replaces it with `--memory`, a cap for the whole server.

**3. In the config** (lines 71–71)

```python
        "kv_budget_bytes": args.kv_budget_bytes if args.runner == "paged" else None,
```

- `GET /v1/engine/config` and every results file show the budget.

**4. Building the engine** (lines 80–90)

```python
    if args.runner == "paged":  # the block manager owns KV memory, so the factory wires it
        engine = build_paged_engine(
            model,
            tokenizer,
            kv_budget_bytes=args.kv_budget_bytes,
            max_num_seqs=args.max_num_seqs,
            max_num_batched_tokens=args.max_num_batched_tokens,
        )
    else:
        runner = RUNNERS[args.runner](model)
        engine = LLMEngine(runner, scheduler=make_scheduler(args), tokenizer=tokenizer)
```

- Paged: the factory builds runner, block manager and scheduler together.
- Every other runner: exactly as before.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_factory.py`

The factory's promise, on the tiny model.

**1. The tiny model** (lines 1–14)

```python
import pytest

from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- Random weights, 2 layers: every test runs in well under a second.

**2. Counts agree** (lines 17–22)

```python
def test_block_counts_agree():
    model = tiny_model()
    block_bytes = 16 * kv_bytes_per_token(model)  # 16 tokens x 512 B (float32 tiny model)
    engine = build_paged_engine(model, kv_budget_bytes=10 * block_bytes + 100)
    bm = engine.scheduler.block_manager
    assert engine.runner.pool.num_blocks == bm.allocator.num_blocks == 10
```

- A budget of 10 blocks plus 100 spare bytes gives exactly 10 blocks on both sides.

**3. Too small** (lines 25–27)

```python
def test_budget_too_small():
    with pytest.raises(ValueError, match="no KV block"):
        build_paged_engine(tiny_model(), kv_budget_bytes=100)
```

- 100 bytes can't hold a block: a clear error.

**4. A staggered workload** (lines 30–46)

```python
def test_paged_engine_drains():
    model = tiny_model()
    engine = build_paged_engine(model, kv_budget_bytes=64 * 16 * kv_bytes_per_token(model))
    lengths = [5, 12, 3, 20, 8]
    for i, n in enumerate(lengths[:3]):
        engine.add_request(f"r{i}", list(range(1, 4 + 6 * i)), SamplingParams(0, max_tokens=n))
    step = 0
    while engine.has_unfinished() or step < 3:
        if step == 2:  # two requests arrive while the others are decoding
            for i in (3, 4):
                engine.add_request(
                    f"r{i}", [7] * (10 + i), SamplingParams(0, max_tokens=lengths[i])
                )
        engine.step()
        step += 1
    assert [engine.seqs[f"r{i}"].num_output_tokens for i in range(5)] == lengths
    assert engine.scheduler.block_manager.num_free_blocks == 64
```

- Three requests start, two more arrive at step 2: all five finish with their exact lengths.
- Afterwards all 64 blocks are free: nothing leaked.

**5. The runner never allocates** (lines 49–54)

```python
def test_runner_never_allocates():
    runner = PagedRunner(tiny_model(), num_blocks=8, allocate=False)
    assert runner.allocator is None
    seq = Sequence("r0", prompt_token_ids=[1, 2, 3], sampling_params=SamplingParams(0))
    with pytest.raises(RuntimeError, match="block manager must allocate"):
        runner.execute(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=3))
```

- No allocator, and a sequence with an empty block table is refused with the message the code promises.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_factory.py -q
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

In `notes/a/W7D1.md`: draw the factory: which object owns the pool, which owns the block tables, and where num_blocks comes from.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/runner.py
  modified:   folio/server/__main__.py
Untracked files:
  folio/engine/factory.py
  notes/a/W7D1.md
  tests/engine/test_factory.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/runner.py folio/server/__main__.py folio/engine/factory.py notes/a/W7D1.md tests/engine/test_factory.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): build_paged_engine wires the paged runner to the block manager"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w7d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): build_paged_engine wires the paged runner to the block manager (A-W7-D1)" --body "Adds build_paged_engine (one block count for the pool and B's BlockManager), PagedRunner(allocate=False) that only reads block tables, and --runner paged through the factory."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which component allocates KV blocks, and which only reads block tables?**

Track B's BlockManager allocates and frees; Track A's PagedRunner only reads seq.block_table to compute slots and gathers.

**Q: Why must one factory compute num_blocks for both the pool and the allocator?**

If they disagree, the allocator can hand out block ids beyond the pool's end (crash or corruption) or leave pool memory unused. Computing it once guarantees agreement.

**Q: What breaks if PagedRunner.free also freed blocks?**

Blocks would be freed twice (by the runner and by the block manager): the allocator's double-free check raises, or without the check the same block could be handed to two sequences.

**Q: KV budget 890,982,656 B at FP16. How many blocks does the factory create?**

890,982,656 // (16 × 12,288) = 4,531.

**Q: [Interview] How do the scheduler and the model runner cooperate in a paged-attention engine?**

The scheduler's block manager owns the KV block pool's bookkeeping: it allocates blocks at admission and on block boundaries and frees them on finish or preemption, recording each sequence's block table. The runner owns the KV tensors and, every step, turns block tables and positions into slot mappings (writes) and gather indices (reads). Both are sized from one block count computed from the memory budget.

Needs: A-W6-D4 (PagedRunner), B-W6-D5 (memory-aware scheduler)

Unblocks: B-W7-D1 (the budget feeds this factory), A-W7-D2 (end-to-end paged token match)

## A-W7-D2: End-to-end token match through the paged engine

Week 7, day 2 · Must · learn 10 min, build 45 min

**Today's goal:** Prove the whole paged engine computes exactly what the model should: against the contiguous engine on the tiny model, and against Hugging Face on real Qwen, in-process and over HTTP.

### Before you start

- The factory is merged.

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
git switch -c a/w7d2-work
```

You should see:

```
Switched to a new branch 'a/w7d2-work'
```

### Step 1: Understand the idea (4 min)

**The end-to-end test, three layers deep:**
1. **Tiny model, in-process engine** (CI, every PR): 6 staggered greedy requests through `build_paged_engine` vs the same requests through the contiguous `BatchedRunner`: identical tokens.
2. **Real model, in-process engine** (`@pytest.mark.model`): 3 chat prompts × 64 tokens through the paged engine vs HF `generate(do_sample=False, repetition_penalty=1.0)` in float32: identical tokens, with first-divergence reporting (A-W4-D4).
3. **Real model through HTTP** (`@pytest.mark.model`): the same prompts sent concurrently to the server built with `--runner paged`: identical tokens to layer 2.

Together they prove that paging changes where K/V live, never what the model computes.

**Markers, properly.** pytest markers like `model` and `slow` select or deselect tests (`pytest -m "not model"`). Today's reading covers two details that matter for CI:
- **Registering markers** in `pyproject.toml` (done in Week 1) documents them in `pytest --markers`.
- **`--strict-markers`** makes an *unregistered* marker an error. Without it, `@pytest.mark.modle` (a typo) is silently accepted, and since the CI command deselects only `model`, the misspelled test runs in the fast job, downloads 988 MB and times out. Or worse, the nightly job (`-m model`) never selects it, and the test you rely on never runs. Add `--strict-markers` to `addopts`.

**A nightly job for `model` tests.** The `model-tests.yml` workflow from the master plan runs on a schedule and on demand: cache the Hugging Face model directory with `actions/cache` keyed by the model name, then `pytest -m model`. CPU-only, slow, and that's fine once a night. (Track C owns `.github/`, so open the workflow PR with C as reviewer.)

**When it fails.** A divergence at token 0 means prefill is wrong (slot mapping or gather for prompts); a divergence later with a large logit gap means decode growth (block-boundary writes); a late divergence with a gap below ~1e-4 is a numerical tie (document it, don't chase it).

### Step 2: Read (6 min)

Read: [How to mark test functions with attributes](https://docs.pytest.org/en/stable/how-to/mark.html) by pytest documentation (docs, checked 2026-11-29)

The introduction and sections "Registering marks" and "Raising errors on unknown marks".

Look for:

- Built-in marks vs custom marks.
- Registering custom marks in configuration.
- `--strict-markers` and why it's recommended.

### Step 3: Write the code (8 min)

#### File 1 of 2 (new file): `.github/workflows/model-tests.yml`

The nightly job for the slow tests. Track C owns `.github/`, so C reviews this PR.

**1. When it runs** (lines 1–8)

```yaml
name: model-tests

# The tests marked `model` load the real Qwen2.5-0.5B weights (~1 GB) and take minutes on a
# CPU, so they run nightly and on demand instead of on every pull request.
on:
  schedule:
    - cron: "0 3 * * *"  # every night at 03:00 UTC
  workflow_dispatch:  # adds a "Run workflow" button on the Actions tab
```

- `schedule` with a cron expression: every night at 03:00 UTC.
- `workflow_dispatch` adds a **Run workflow** button, for checking a fix without waiting a night.

**2. The job** (lines 10–28)

```yaml
jobs:
  model:
    name: model tests (real Qwen2.5-0.5B, CPU)
    runs-on: ubuntu-latest
    timeout-minutes: 90
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - uses: actions/cache@v4  # download the weights once, then reuse them every night
        with:
          path: models/Qwen2.5-0.5B-Instruct
          key: qwen2.5-0.5b-instruct-v1
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - run: bash scripts/download_data.sh --model
      - run: pytest -m model -q
```

- `actions/cache` keeps the ~1 GB of weights between nights, keyed by the model name; the download script skips files that are already there.
- CPU-only PyTorch, as in the PR workflow, then only the tests marked `model`. 90 minutes is a generous limit.

#### File 2 of 2 (edit this file): `pyproject.toml`

Strict markers.

**1. `--strict-markers`** (lines 44–44)

```toml
addopts = "-ra --strict-markers"  # a misspelled marker is an error, not a silent no-op
```

- A marker that isn't registered (a typo like `@pytest.mark.modle`) is now an error at collection, not a silent no-op.

### Step 4: Test it (31 min)

#### File 1 of 1 (new file): `tests/e2e/test_paged_token_match.py`

Three layers of evidence.

**1. The workload** (lines 1–26)

```python
"""The whole paged engine (factory, block manager, paged runner) against known-good outputs."""

import asyncio
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, first_divergence
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5] * 9, [6], [7, 8, 9] * 6, [10, 11], [12] * 33]  # 1 to 33 tokens
MAX_TOKENS = [20, 15, 30, 12, 40, 18]
ARRIVALS = [0, 0, 2, 3, 3, 7]  # the engine step at which each request arrives
```

- Six greedy requests of 1 to 33 tokens arriving at steps 0, 0, 2, 3, 3 and 7: prompts cross block boundaries, and requests join while others decode.

**2. The tiny model** (lines 29–32)

```python
def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- As in every tiny test.

**3. `serve`** (lines 35–47)

```python
def serve(engine: LLMEngine, prompts, max_tokens, arrivals) -> dict[str, list[int]]:
    """Add each request at its arrival step, run to the end, return every output's tokens."""
    step = 0
    while engine.has_unfinished() or step <= max(arrivals):
        for i, arrival in enumerate(arrivals):
            if arrival == step:
                params = SamplingParams(temperature=0, max_tokens=max_tokens[i])
                engine.add_request(f"r{i}", prompts[i], params)
        engine.step()
        step += 1
    return {
        rid: [t for t in s.output_token_ids if t not in EOS_IDS] for rid, s in engine.seqs.items()
    }
```

- Adds each request at its arrival step and runs to the end. EOS tokens are dropped from the outputs, so they compare like Hugging Face's.

**4. Layer 1: tiny, in-process (every PR)** (lines 50–57)

```python
def test_tiny_paged_e2e():
    model = tiny_model()
    budget = 64 * 16 * kv_bytes_per_token(model)  # 64 blocks: plenty, so nobody waits
    paged = build_paged_engine(model, kv_budget_bytes=budget)
    contiguous = LLMEngine(BatchedRunner(model), scheduler=ContinuousScheduler())
    expected = serve(contiguous, PROMPTS, MAX_TOKENS, ARRIVALS)
    assert serve(paged, PROMPTS, MAX_TOKENS, ARRIVALS) == expected
    assert paged.scheduler.block_manager.num_free_blocks == 64  # every block came back
```

- The paged engine and the contiguous `BatchedRunner` engine give identical tokens, and all 64 blocks come back.

**5. Real prompts** (lines 60–71)

```python
def chat_prompts():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    questions = ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."]
    texts = [
        tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        )
        for q in questions
    ]
    return tok, texts, [tok.encode(t) for t in texts]
```

- Three questions in Qwen's chat template, as the server would format them.

**6. The reference** (lines 74–86)

```python
def hf_greedy(prompts: list[list[int]], max_new_tokens: int) -> list[list[int]]:
    from transformers import AutoModelForCausalLM

    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    out = []
    with torch.no_grad():
        for p in prompts:
            ids = ref.generate(
                torch.tensor([p]), max_new_tokens=max_new_tokens, do_sample=False,
                repetition_penalty=1.0,
            )  # fmt: skip
            out.append([t for t in ids[0, len(p) :].tolist() if t not in EOS_IDS])
    return out
```

- Hugging Face's `generate` with sampling off and no repetition penalty, in float32: Week 4's ground truth.

**7. The real paged engine** (lines 89–91)

```python
def real_paged_engine(tokenizer=None) -> LLMEngine:
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)  # float32 on the CPU, like HF
    return build_paged_engine(model, tokenizer, kv_budget_bytes=64 * 2**20)
```

- float32 on the CPU, like the reference, with a 64 MiB KV budget.

**8. Layer 2: real model, in-process** (lines 94–103)

```python
@pytest.mark.model
def test_real_paged_vs_hf():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    _, _, prompts = chat_prompts()
    expected = hf_greedy(prompts, 64)
    ours = serve(real_paged_engine(), prompts, [64] * 3, [0, 0, 0])  # all three batched
    for i, want in enumerate(expected):
        got = ours[f"r{i}"]
        assert got == want, f"r{i}: first difference at token {first_divergence(got, want)}"
```

- All three prompts batched together through the paged engine: token for token the same as Hugging Face, with the first difference reported if not.

**9. Layer 3: over HTTP** (lines 106–122)

```python
@pytest.mark.model
def test_real_paged_http():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    tok, texts, prompts = chat_prompts()
    expected = [tok.decode(t, skip_special_tokens=True) for t in hf_greedy(prompts, 64)]
    app = create_app(AsyncEngine(real_paged_engine(tok), tok), renderer=PlainRenderer())

    async def ask_all(client) -> list[str]:  # the three requests at once, as real users would
        def ask(text: str) -> str:
            body = {"model": "folio", "prompt": text, "max_tokens": 64, "temperature": 0}
            return client.post("/v1/completions", json=body).json()["choices"][0]["text"]

        return await asyncio.gather(*(asyncio.to_thread(ask, t) for t in texts))

    with TestClient(app) as client:
        assert asyncio.run(ask_all(client)) == expected
```

- The same prompts sent at the same time through the real app (tokenizer, bridge, engine), from three threads.
- The returned text must equal Hugging Face's tokens decoded: the server adds nothing and loses nothing.

**1. Run today's tests**

The tiny layer, as CI runs it.

```bash
pytest tests/e2e/test_paged_token_match.py -m 'not model' -q
```

You should see:

```
1 passed, 2 deselected
```

**2. Run the real-model layers**

About 20 seconds on a laptop CPU. Needs the weights from Week 1 (`bash scripts/download_data.sh --model`).

```bash
pytest -q tests/e2e/test_paged_token_match.py -m model
```

You should see:

```
2 passed, 1 deselected
```

**3. See strict markers fail**

A misspelled marker now stops collection with `'modle' not found in markers`. The `rm` deletes the throwaway file.

```bash
echo 'import pytest
@pytest.mark.modle
def test_x(): pass' > tests/test_typo.py
pytest -q tests/test_typo.py; rm tests/test_typo.py
```

You should see:

```
ERROR ... 'modle' not found in `markers` configuration option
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

In `notes/a/W7D2.md`: where you'd look first if layer 1 passed but layer 3 failed.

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
  .github/workflows/model-tests.yml
  notes/a/W7D2.md
  tests/e2e/test_paged_token_match.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add pyproject.toml .github/workflows/model-tests.yml notes/a/W7D2.md tests/e2e/test_paged_token_match.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(e2e): the paged engine matches HF token for token, in-process and over HTTP; nightly model tests"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w7d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(e2e): the paged engine matches HF token for token, in-process and over HTTP; nightly model tests (A-W7-D2)" --body "Adds the paged token-match tests (tiny vs contiguous; real Qwen vs HF in-process and over HTTP), --strict-markers, and a nightly model-tests workflow (reviewer: C). Week 7 milestone (A)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does --strict-markers do?**

It makes pytest raise an error for any marker not registered in the configuration, instead of silently accepting it.

**Q: Why test paged equivalence at three layers instead of just the HTTP one?**

Each layer narrows where a failure comes from: tiny in-process isolates engine/paging logic (fast, every PR), real in-process adds the real model, HTTP adds the server and bridge. A failure only at the HTTP layer points at serving code, not paging.

**Q: What breaks without --strict-markers if someone writes @pytest.mark.modle?**

The test isn't deselected by `-m "not model"`, so CI tries to load the real model and times out; and the nightly `-m model` job never runs it, so the check silently disappears.

**Q: Divergence at token 0 in the paged run but not the contiguous one. Where do you look?**

The prefill path of paging: slot mapping for prompt tokens and the gather of the prompt's blocks (the first token depends only on the prompt).

**Q: [Interview] How do you keep slow, model-dependent tests from slowing down every PR?**

Mark them (e.g. `@pytest.mark.model`), register markers with --strict-markers so typos fail loudly, deselect them in the PR workflow, and run them in a scheduled or manually dispatched workflow with the model cached. Fast tests use tiny random-weight models that exercise the same code paths.

Needs: A-W7-D1 (paged engine factory)

Unblocks: C-W7-D3 (memory-cap experiment runs on the verified paged engine), C-W8-D1 (paged engine)

## A-W7-D3: Profiling a decode step with torch.profiler

Week 7, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Measure where a steady decode step spends its time, with Folio's phases labelled, and write down the top hotspots with numbers.

### Before you start

- The token-match tests are merged.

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
git switch -c a/w7d3-work
```

You should see:

```
Switched to a new branch 'a/w7d3-work'
```

### Step 1: Understand the idea (5 min)

**What a profiler tells you.** `torch.profiler` records every PyTorch operator (matmul, softmax, indexing…) with its CPU time, its GPU time on CUDA, the shapes it ran on and how much memory it allocated. Wrapping a region of code:

```python
from torch.profiler import profile, record_function, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU], record_shapes=True, profile_memory=True) as prof:
    with record_function("decode_step"):
        engine.step()
print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
```

`record_function` adds your own labels, so you can mark Folio's phases: `make_inputs`, `embed`, `attention.write`, `attention.gather`, `attention.compute`, `mlp`, `lm_head`, `sample`. On CUDA add `ProfilerActivity.CUDA` and sort by `cuda_time_total`.

**Reading the table.**
- **Self time** is time spent in the operator itself; **total time** includes everything it called. Sort by self time to find the operators that actually burn time.
- **Number of calls** matters: an operator taking 0.05 ms but called 24 × 16 times per step (layers × sequences) adds up.
- `profile_memory=True` shows allocations: operators that allocate on every step (like the gather's copies) appear with large positive memory.

**What to profile.** A realistic decode step: the paged engine with 8–16 running sequences of a few hundred tokens each, after warm-up (the first steps include one-time costs). Profile 5 consecutive decode steps and average.

**What you'll likely see in Folio** (to confirm or refute, not assume):
- the per-sequence Python loop in decode attention (many small ops instead of a few big ones);
- the paged gather's copies (`index` / `index_select` with large memory);
- `repeat_interleave` copying K/V 7× per layer;
- building small tensors from Python lists every step;
- the MLP and projection matmuls (the irreducible part).

Today: collect and save the profile. Tomorrow: identify the top 3 hotspots, document them, and fix one.

### Step 2: Read (12 min)

Read: [PyTorch Profiler (recipe)](https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/recipes_source/recipes/profiler_recipe.py#L68-L319) by PyTorch tutorials (notebook, checked 2026-11-29)

At commit 5277794: the recipe's "Introduction", "Steps", and steps "3. Using profiler to analyze execution time" and "4. Using profiler to analyze memory consumption" (source lines 1–319).

Look for:

- The profile() context manager and record_function labels.
- key_averages().table(): self vs total time, sorting and grouping by input shape.
- profile_memory=True and how to read self memory usage.

### Step 3: Write the code (22 min)

#### File 1 of 4 (edit this file): `docs/design.md`

The findings.

**1. Profiling findings** (lines 146–161)

```markdown
## Profiling findings

**Setup:** Apple laptop CPU, float32, paged engine, 12 sequences decoding together, 300-token
prompts, after 10 warm-up decode steps; 5 steps profiled with `scripts/profile_decode.py`.
One decode step took about 136 ms. These are informal laptop numbers; the official
ones come from the T4.

| # | Hotspot | Share of the step | Why | Essential? |
|---|---|---|---|---|
| 1 | `aten::mm` / `addmm` (the linear layers) | ~44% self | Every weight is read once per step: this is the real work of decoding | Yes |
| 2 | `folio.repeat_kv` (`repeat_interleave` → `copy_`) | ~20% total | Copies each sequence's 2 KV heads 7 times so 14 query heads can use them | No: SDPA can broadcast KV heads itself |
| 3 | `folio.kv_read` (`index` + `copy_`) | ~15% total | Gathers one sequence's blocks at a time: 24 layers × 12 sequences = 288 small gathers per step | Partly: one batched gather would do |

`folio.decode_sdpa` adds another ~12%: 288 tiny attention calls per step instead of 24.
Together, the per-sequence decode loop (2 + 3 + SDPA) is about 47% of the step, more than the
weights. **The fix (A-W7-D4):** one batched decode attention per layer.
```

- Setup first: numbers mean nothing without hardware, dtype and workload.
- Each hotspot gets its share, why it's slow and whether it's essential. The matmuls are the real work; the per-sequence attention loop (about 47% together) is overhead.

#### File 2 of 4 (edit this file): `folio/model/attention.py`

Labels for attention's phases.

**1. Import** (lines 8–8)

```python
from torch.profiler import record_function
```

- `record_function` names a region; when no profiler runs it costs almost nothing.

**2. Writing K and V** (lines 115–116)

```python
            with record_function("folio.kv_write"):
                store.write(layer_idx, k, v, meta, request_ids)
```

- Every layer's write to the cache.

**3. The decode loop** (lines 138–145)

```python
            with record_function("folio.kv_read"):
                k, v = store.read(layer_idx, rid, length)  # every key so far, with the new one
            with record_function("folio.repeat_kv"):
                k = repeat_kv(k, self.hq // self.hkv)
                v = repeat_kv(v, self.hq // self.hkv)
            see_all = torch.zeros(1, length, dtype=torch.bool, device=q.device)  # nothing blocked
            with record_function("folio.decode_sdpa"):
                outs.append(self._sdpa(q[i : i + 1], k, v, see_all))
```

- Three labels per sequence per layer: reading its cache, repeating its KV heads for the query heads, and the attention call.

#### File 3 of 4 (edit this file): `folio/model/runner.py`

Labels for the runner's phases.

**1. Import** (lines 6–6)

```python
from torch.profiler import record_function
```

- The same function.

**2. Three phases** (lines 154–164)

```python
        with record_function("folio.prepare_inputs"):
            batch = self._prepare(sched)
        request_ids = [s.request_id for s in sched.seqs]
        with record_function("folio.forward"):
            logits = self.model.forward_packed(batch, self.store, request_ids)
        with record_function("folio.sample"):
            params = [s.sampling_params for s in sched.seqs]
            return self.sampler.sample(logits, params, request_ids)

    def _prepare(self, sched: SchedulerOutput):
        """The packed batch, plus the slot mapping and block tables the paged store needs."""
```

- Building inputs, the forward pass and sampling, each in its own labelled block.
- Input building moved into `_prepare` so it fits in one `with`.

**3. `_prepare` returns the batch** (lines 177–177)

```python
        return batch
```

- The same code as before, now in its own method.

#### File 4 of 4 (new file): `scripts/profile_decode.py`

The profiling script.

**1. What it does** (lines 1–19)

```python
"""Profile steady-state decode steps of the paged engine with torch.profiler.

    python scripts/profile_decode.py --device cpu --requests 12 --steps 5

Prints the top operators by self time and saves the table (and a Chrome trace you can open
at https://ui.perfetto.dev) under results/profiles/.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.profiler import ProfilerActivity, profile, record_function

from folio.engine.factory import build_paged_engine
from folio.interfaces import SamplingParams
from folio.model.qwen2 import Qwen2ForCausalLM
```

- Prints the top operators and saves the table and a Chrome trace under `results/profiles/`.

**2. Options** (lines 22–31)

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--requests", type=int, default=12, help="sequences decoding together")
    ap.add_argument("--prompt-tokens", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10, help="decode steps before profiling")
    ap.add_argument("--steps", type=int, default=5, help="decode steps to profile")
    ap.add_argument("--out-dir", default="results/profiles")
    return ap.parse_args(argv)
```

- 12 sequences with 300-token prompts, 10 warm-up steps, 5 profiled steps by default.

**3. Getting to steady state** (lines 34–44)

```python
def steady_decode_engine(model, requests: int, prompt_tokens: int, warmup: int):
    """An engine with `requests` sequences all decoding, after `warmup` decode steps."""
    engine = build_paged_engine(model, kv_budget_bytes=512 * 2**20, max_num_seqs=requests)
    params = SamplingParams(temperature=0, max_tokens=10_000, ignore_eos=True)
    for i in range(requests):
        engine.add_request(f"r{i}", [(i + t) % 1000 + 1 for t in range(prompt_tokens)], params)
    while engine.scheduler.waiting:  # prefill steps, until everyone is running
        engine.step()
    for _ in range(warmup):  # the first steps are slower (allocator, caches): skip them
        engine.step()
    return engine
```

- `ignore_eos` and a huge `max_tokens` keep every sequence decoding for as long as needed.
- Steps run until nobody waits (all prefilled), then the warm-up steps: the first steps pay one-time costs a server doesn't pay again.

**4. Profiling** (lines 47–55)

```python
def profile_decode(engine, steps: int, device: str) -> profile:
    activities = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if device == "cuda" else [])
    with profile(activities=activities, record_shapes=True) as prof:
        for _ in range(steps):
            with record_function("folio.step"):
                engine.step()
            if device == "cuda":
                torch.cuda.synchronize()  # GPU work is asynchronous: wait so it is counted
    return prof
```

- CPU activity always; CUDA activity on a GPU, with a `synchronize` so GPU work is finished before the step counts as done.

**5. Running it** (lines 58–77)

```python
def main(argv: list[str] | None = None) -> Path:
    args = parse_args(argv)
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    engine = steady_decode_engine(model, args.requests, args.prompt_tokens, args.warmup)
    prof = profile_decode(engine, args.steps, args.device)
    key = "self_cuda_time_total" if args.device == "cuda" else "self_cpu_time_total"
    table = prof.key_averages().table(sort_by=key, row_limit=25)
    print(table)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"decode-{args.device}.txt"
    path.write_text(table)
    prof.export_chrome_trace(str(out / f"decode-{args.device}.trace.json"))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
```

- Sorted by **self** time: the time an operator itself took, not counting what it called. That's where time is really spent.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_profile_labels.py`

Labels change nothing, and show up.

**1. The tiny model** (lines 1–13)

```python
from torch.profiler import ProfilerActivity, profile

from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- As usual.

**2. `run`** (lines 16–29)

```python
def run(model, profiled: bool) -> tuple[dict, set[str]]:
    engine = build_paged_engine(model, kv_budget_bytes=32 * 16 * kv_bytes_per_token(model))
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * (5 + i), SamplingParams(0, max_tokens=8))
    names: set[str] = set()
    if profiled:
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            while engine.has_unfinished():
                engine.step()
        names = {e.key for e in prof.key_averages()}
    else:
        while engine.has_unfinished():
            engine.step()
    return {r: s.output_token_ids for r, s in engine.seqs.items()}, names
```

- Three requests through the paged engine, with or without a profiler; returns the outputs and the names the profiler saw.

**3. The test** (lines 32–38)

```python
def test_labels_do_not_change_outputs():
    model = tiny_model()
    plain, _ = run(model, profiled=False)
    traced, names = run(model, profiled=True)
    assert plain == traced
    for label in ("folio.forward", "folio.kv_write", "folio.kv_read", "folio.sample"):
        assert label in names
```

- Same tokens either way, and four of the labels appear in the profile.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_profile_labels.py -q
```

You should see:

```
1 passed
```

**2. Profile your machine**

Use `--device mps` on an Apple GPU or `cuda` on Colab. Takes about a minute. Compare your top rows with the table in `docs/design.md`: the order should be similar even if the times differ. Don't commit the results.

```bash
python scripts/profile_decode.py --device cpu
```

You should see:

```
Self CPU time total: ...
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

In `notes/a/W7D3.md`: your top 8 rows by self time, one sentence each on what they are.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/model/attention.py
  modified:   folio/model/runner.py
Untracked files:
  notes/a/W7D3.md
  scripts/profile_decode.py
  tests/model/test_profile_labels.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/model/attention.py folio/model/runner.py notes/a/W7D3.md scripts/profile_decode.py tests/model/test_profile_labels.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "perf(model): profile steady decode with torch.profiler; label Folio's phases; write up the hotspots"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w7d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "perf(model): profile steady decode with torch.profiler; label Folio's phases; write up the hotspots (A-W7-D3)" --body "Adds record_function labels for Folio's phases, scripts/profile_decode.py (steady decode, tables and a Chrome trace) and the Profiling findings in docs/design.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Difference between self time and total time in the profiler table?**

Self time is spent in the operator's own code; total time also includes the operators it called.

**Q: Why profile after warm-up rather than from the first step?**

The first steps include one-time costs (memory allocation, kernel selection, lazy initialization) that don't recur; profiling them would point you at problems steady-state serving doesn't have.

**Q: What would mislead you if you sorted by total time only?**

High-level wrappers (e.g. engine.step, the whole attention module) dominate total time because they include everything beneath them, hiding which leaf operators actually burn time.

**Q: An op takes 0.04 ms but runs once per layer per sequence. With 24 layers and 12 sequences, cost per step?**

0.04 × 24 × 12 = 11.5 ms per step: easily a hotspot.

**Q: [Interview] How did you find performance bottlenecks in your inference engine?**

With torch.profiler on steady-state decode steps (after warm-up), using record_function labels for each phase. Sorting operators by self time and checking call counts and per-step allocations showed where time went (e.g. per-sequence Python loops and KV gathers vs the irreducible matmuls), which guided targeted fixes measured before and after.

Needs: A-W4-D5 (MBU baseline), A-W7-D2 (verified paged engine)

Unblocks: A-W7-D4 (hotspot analysis and a fix)

## A-W7-D4: Fixing the top hotspot: batched decode attention

Week 7, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Replace the per-sequence decode loop with one gather and one attention call per layer, measure the speedup properly, and prove the outputs didn't change.

### Before you start

- The profiling findings are merged.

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
git switch -c a/w7d4-work
```

You should see:

```
Switched to a new branch 'a/w7d4-work'
```

### Step 1: Understand the idea (5 min)

**From table to hotspots.** For each candidate, write down: what operator(s), how much of the step it takes (percent of self time), why it's slow (many tiny calls? large copies? Python overhead?), and whether it's essential (the MLP matmuls are; a redundant copy isn't).

**Two more profiler views** (today's reading):
- **Tracing**: `prof.export_chrome_trace("trace.json")` writes a timeline you can open in Perfetto (ui.perfetto.dev) or `chrome://tracing`. You see operators laid out in time, so gaps (Python overhead between kernels) and serial chains become visible.
- **Stack traces**: `with_stack=True` plus `group_by_stack_n` attributes time to the Python line that launched it, which is how you find *which* Folio function causes a hotspot.

**Typical cheap fixes in Folio's reference implementation:**
- **repeat_kv without copying** (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix) (part of today's fix): use `expand` (a view) instead of `repeat_interleave` (a copy) where the following op accepts broadcast shapes, or let SDPA handle GQA directly where your PyTorch version supports `enable_gqa=True`.
- **vectorized decode attention** (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix) (today's fix): replace the per-sequence Python loop with one padded batched computation for the batch (pad gathered K/V to the max length with a mask), trading some wasted FLOPs for far fewer kernel launches.
- **avoid host-device syncs**: `.item()`, `.tolist()` and Python `int(tensor)` inside the step force waits on GPU; build metadata on CPU first, transfer once.
- **precompute** what doesn't change per step (RoPE tables already are; position tensors can be built with one `torch.tensor` call per step).

**Measure the fix properly.** Use C's protocol in miniature: same workload, warm-up, 3 repeats, before and after; report TPOT p50 with confidence intervals (C-W6-D3's tool). Keep the change only if the intervals don't overlap. Then rerun the paged token-match tests: a speedup that changes outputs isn't a speedup.

**The design doc.** `docs/design.md` gets a "Profiling findings" section: the hardware, the workload, the top 3 hotspots with percentages, what you changed and the measured before/after. This is interview gold: specific, measured, honest about what remains slow and why.

### Step 2: Read (10 min)

Read: [PyTorch Profiler (recipe)](https://github.com/pytorch/tutorials/blob/5277794075fd393cf24f139ac978f96bc06b5aa3/recipes_source/recipes/profiler_recipe.py#L320-L483) by PyTorch tutorials (notebook, checked 2026-11-29)

At commit 5277794: steps "5. Using tracing functionality", "6. Examining stack traces" and "7. Using profiler to analyze long-running jobs" (source lines 320–483).

Look for:

- export_chrome_trace and opening it in a trace viewer.
- with_stack=True and grouping by stack to find the responsible source line.
- The schedule (wait/warmup/active) for profiling a few steps of a long-running loop.

### Step 3: Write the code (20 min)

#### File 1 of 5 (edit this file): `docs/design.md`

The fix and its measurement.

**1. The result** (lines 163–174)

```markdown
### The fix: batched decode attention

Each layer now gathers every sequence's blocks with one indexing operation (block tables
padded to the longest, padding hidden by the attention mask) and calls SDPA once with
`enable_gqa=True`, which shares each KV head with its 7 query heads without copying.

**Measured** (same setup, median decode step over 30 steps, 3 repeats, mean ± 95% CI):
114.8 ± 2.7 ms → **72.7 ± 2.6 ms, 37% faster**. The intervals don't overlap. The paged
token-match tests (tiny model, and real Qwen against Hugging Face) still pass.

**Left as is:** the linear layers (essential work) and the Python that builds each step's
inputs (`folio.prepare_inputs`, not in the top 25 rows).
```

- Median step time over 30 decode steps, 3 repeats: 114.8 ± 2.7 ms → 72.7 ± 2.6 ms (95% CIs, which don't overlap).
- And the line that makes it a real speedup: the token-match tests still pass.

#### File 2 of 5 (edit this file): `folio/cache/paged_store.py`

Reading every sequence at once.

**1. Padded tables** (lines 15–15)

```python
        self.batch_tables: torch.Tensor | None = None  # [N, max blocks], padded with block 0
```

- One `[N, max blocks]` tensor, set by the runner for decode steps.

**2. `read_batch`** (lines 31–41)

```python
    def read_batch(self, layer: int, max_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Every scheduled sequence's keys and values at once: [N, max_len, Hkv, d] each.

        One indexing operation per layer instead of one per sequence. Shorter sequences are
        padded with whatever block 0 holds; the attention mask must hide those positions.
        """
        _, _, _, heads, head_dim = self.pool.k.shape
        n = self.batch_tables.shape[0]
        k = self.pool.k[layer][self.batch_tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        v = self.pool.v[layer][self.batch_tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        return k, v
```

- `pool.k[layer][batch_tables]` picks every sequence's blocks in one indexing operation: `[N, max blocks, 16, heads, 64]`.
- `reshape(n, -1, ...)` lays each sequence's blocks end to end; `[:, :max_len]` trims to the longest sequence.
- Shorter sequences get whatever block 0 holds at the end. Attention must never look at it: the mask below hides it.

**3. `padded_tables`** (lines 44–58)

```python
def padded_tables(tables: list[list[int]]) -> list[list[int]]:
    """Make every block table as long as the longest by adding block 0 (masked out later)."""
    width = max(len(t) for t in tables)
    return [t + [0] * (width - len(t)) for t in tables]


def slot_mapping(
    tables: list[list[int]], positions: list[int], query_lens: list[int], block_size: int
) -> list[int]:
    """Slots for a packed row: sequence i's positions are looked up in sequence i's table."""
    out, start = [], 0
    for table, n in zip(tables, query_lens, strict=True):
        out += slots_for(table, positions[start : start + n], block_size)
        start += n
    return out
```

- `[[3], [5, 1, 7]]` → `[[3, 0, 0], [5, 1, 7]]`: every table as long as the longest.

#### File 3 of 5 (edit this file): `folio/model/attention.py`

One attention call for the whole batch.

**1. Choosing the path** (lines 135–136)

```python
        if hasattr(store, "read_batch"):  # the paged store: all sequences in one call
            return self._decode_batched(q, meta, store, layer_idx)
```

- The paged store takes the batched path; Week 5's store keeps the loop.

**2. `_decode_batched`** (lines 150–173)

```python
    def _decode_batched(
        self, q: torch.Tensor, meta: AttnMetadata, store, layer_idx: int
    ) -> torch.Tensor:
        """Decode attention for the whole batch: one gather and one SDPA call per layer.

        Sequences have different lengths, so keys are padded to the longest and a mask hides
        the padding. enable_gqa lets SDPA share each KV head with its 7 query heads, so the
        repeat_kv copy is gone. A-W7-D3's profile found these two costs (~35% of a step).
        """
        seq_lens = meta.seq_lens.to(q.device)
        max_len = int(seq_lens.max())
        with record_function("folio.kv_read"):
            k, v = store.read_batch(layer_idx, max_len)  # [N, S, Hkv, d]
        positions = torch.arange(max_len, device=q.device)
        allowed = positions[None, :] < seq_lens[:, None]  # [N, S]: True for real keys
        with record_function("folio.decode_sdpa"):
            out = F.scaled_dot_product_attention(
                q.unsqueeze(2),  # [N, Hq, 1, d]: one query per sequence
                k.transpose(1, 2),  # [N, Hkv, S, d]
                v.transpose(1, 2),
                attn_mask=allowed[:, None, None, :],  # broadcast over heads and the query
                enable_gqa=True,
            )
        return out.squeeze(2)  # [N, Hq, d]
```

- `allowed[i, s]` is True for the real keys of sequence i (`s < seq_len`) and False for padding.
- Shapes for SDPA are `[batch, heads, tokens, 64]`: each sequence is one batch entry with one query token.
- `enable_gqa=True` lets SDPA pair 14 query heads with 2 KV heads itself, so the 7× `repeat_kv` copy disappears.
- 24 layers × 12 sequences = 288 small calls per step become 24.

#### File 4 of 5 (edit this file): `folio/model/runner.py`

The runner builds the padded tables.

**1. Import** (lines 10–10)

```python
from folio.cache.paged_store import PagedCacheStore, padded_tables, slot_mapping
```

- `padded_tables`.

**2. For decode steps** (lines 177–179)

```python
        if not sched.is_prefill:  # decode reads every sequence's blocks in one go
            tables = padded_tables([s.block_table for s in sched.seqs])
            self.store.batch_tables = torch.tensor(tables, dtype=torch.int64, device=self.device)
```

- Once per step, shared by all 24 layers.

#### File 5 of 5 (edit this file): `pyproject.toml`

A newer PyTorch.

**1. PyTorch 2.5** (lines 12–12)

```toml
    "torch>=2.5",  # 2.5 added SDPA's enable_gqa
```

- The first version whose SDPA has `enable_gqa`.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_decode_batched.py`

The batched path equals the loop.

**1. Imports** (lines 1–7)

```python
import torch

from folio.cache.paged import PagedKVPool
from folio.cache.paged_store import PagedCacheStore, padded_tables
from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
from folio.model.config import tiny_config
```

- The pool, the store, attention and the batch layout.

**2. Padding** (lines 10–11)

```python
def test_padded_tables():
    assert padded_tables([[3], [5, 1, 7], [2, 4]]) == [[3, 0, 0], [5, 1, 7], [2, 4, 0]]
```

- Block 0 fills the gaps.

**3. Same values** (lines 14–24)

```python
def test_read_batch_matches_gather():
    pool = PagedKVPool(1, 8, 4, 2, 8, torch.float32)
    pool.k.normal_()
    pool.v.normal_()
    store = PagedCacheStore(pool)
    tables = [[3], [5, 1, 7]]
    store.batch_tables = torch.tensor(padded_tables(tables))
    k, v = store.read_batch(0, 10)
    assert k.shape == (2, 10, 2, 8)
    k1, _ = pool.gather(0, torch.tensor(tables[1]), 10)
    torch.testing.assert_close(k[1], k1)  # same values as the one-sequence path
```

- The second sequence's batched keys equal its one-at-a-time `gather`.

**4. Same attention** (lines 27–47)

```python
def test_batched_decode_equals_loop():
    """The batched path and the per-sequence loop give the same attention output."""
    cfg = tiny_config()
    attn = Qwen2Attention(cfg).eval()
    pool = PagedKVPool(1, 16, 4, cfg.num_key_value_heads, cfg.head_dim, torch.float32)
    pool.k.normal_()
    pool.v.normal_()
    store = PagedCacheStore(pool)
    tables, lens = [[2, 9], [4, 11, 6, 1], [7]], [6, 15, 3]  # very different lengths
    store.block_tables = {f"r{i}": torch.tensor(t) for i, t in enumerate(tables)}
    store.batch_tables = torch.tensor(padded_tables(tables))
    q = torch.randn(3, cfg.num_attention_heads, cfg.head_dim)
    meta = AttnMetadata(
        is_prefill=False,
        seq_lens=torch.tensor(lens, dtype=torch.int32),
        query_lens=torch.ones(3, dtype=torch.int32),
        cu_query_lens=torch.arange(4, dtype=torch.int32),
    )
    batched = attn._decode_packed(q, meta, store, ["r0", "r1", "r2"], 0)
    loop = attn._decode_packed(q, meta, OneAtATime(store), ["r0", "r1", "r2"], 0)
    torch.testing.assert_close(batched, loop, atol=1e-5, rtol=1e-5)
```

- Three sequences of 6, 15 and 3 tokens: lots of padding, so a wrong mask would show.
- The same store with and without `read_batch` gives the same output within 10⁻⁵.

**5. `OneAtATime`** (lines 50–57)

```python
class OneAtATime:
    """The same store without read_batch, so attention falls back to its per-sequence loop."""

    def __init__(self, store: PagedCacheStore) -> None:
        self.store = store

    def read(self, layer: int, request_id: str, end: int):
        return self.store.read(layer, request_id, end)
```

- Wraps the store but exposes only `read`, so attention takes the old loop.

**1. Run today's tests**

The new tests plus every paged equality test: the speedup must not change a single token.

```bash
pytest tests/model/test_decode_batched.py tests/model/test_paged_equals_contiguous.py tests/model/test_paged_edges.py tests/e2e -m 'not model' -q
```

You should see:

```
64 passed, 4 deselected
```

**2. Run the real-model tests**

Loads the downloaded Qwen weights. Slow on a laptop CPU (a few minutes), which is why CI runs them nightly instead of on every PR.

```bash
pytest -q -m model
```

You should see:

```
... passed
```

**3. Measure before and after**

`git stash` sets your changes aside so you measure the old code first; `stash pop` brings them back. Compare the `Self CPU time total` lines (or repeat 3 times each for intervals, as in the design doc).

```bash
git stash
python scripts/profile_decode.py --steps 30
git stash pop
python scripts/profile_decode.py --steps 30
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

In `notes/a/W7D4.md`: the before and after numbers on your machine, and why padding wastes a little work but still wins.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/cache/paged_store.py
  modified:   folio/model/attention.py
  modified:   folio/model/runner.py
  modified:   pyproject.toml
Untracked files:
  notes/a/W7D4.md
  tests/model/test_decode_batched.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/cache/paged_store.py folio/model/attention.py folio/model/runner.py pyproject.toml notes/a/W7D4.md tests/model/test_decode_batched.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "perf(model): batched decode attention: one gather and one SDPA call per layer, 37% faster steps"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w7d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "perf(model): batched decode attention: one gather and one SDPA call per layer, 37% faster steps (A-W7-D4)" --body "Batched decode attention: PagedCacheStore.read_batch with padded tables and one SDPA call per layer (enable_gqa, masked padding). Median decode step 114.8 → 72.7 ms on a laptop CPU; token-match tests unchanged."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which profiler feature shows gaps between kernels caused by Python overhead?**

The trace timeline (export_chrome_trace), viewed in Perfetto or chrome://tracing.

**Q: Why must a performance fix be followed by the token-match tests?**

Optimizations often change reduction order, shapes or indexing; a fast engine that produces different tokens is wrong. Re-running equivalence tests guarantees the speedup didn't change what the model computes.

**Q: What's misleading about measuring a fix with one run before and one after?**

Run-to-run noise can be larger than the effect, so a single pair can show a speedup that doesn't exist (or hide a real one). Repeats with confidence intervals tell you whether the difference is real.

**Q: Hotspot: per-sequence attention loop = 35% of step with 16 sequences. Expected effect of vectorizing it?**

Fewer, larger kernels instead of 24 × 16 small ones per step: most of that 35% is launch and Python overhead, so a large share of it can disappear, at the cost of some padding FLOPs. Measure to confirm.

**Q: [Interview] Tell me about a performance optimization you made.**

Profile steady-state decode with torch.profiler; identify that X took Y% of step time because of Z (e.g. a per-sequence Python loop launching thousands of tiny kernels); change it (vectorize with padding and a mask); measure TPOT before/after with repeats and confidence intervals on fixed hardware; confirm outputs are unchanged with token-match tests; document what remains slow and why.

Needs: A-W7-D3 (profiles)

## A-W7-D5: An INT8 KV cache: quantize on write, dequantize on read

Week 7, day 5 · Must · learn 20 min, build 40 min

**Today's goal:** Store keys and values as 8-bit integers with one scale per token and head, so the same memory holds 1.94× the tokens, and check the model still starts its answers the same way.

### Before you start

- Batched decode attention is merged.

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
git switch -c a/w7d5-work
```

You should see:

```
Switched to a new branch 'a/w7d5-work'
```

### Step 1: Understand the idea (10 min)

**Representing numbers with fewer bits.** FP16 uses 16 bits per value: a sign, 5 exponent bits and 10 mantissa bits, so it covers a huge range with relative precision. INT8 has just 256 evenly spaced values (−128…127). To store real numbers in INT8 you choose a **scale** *s* that maps the data's range onto the integer grid.

**Symmetric (absmax) quantization**, for a group of values *x*:

```
s     = max|x| / 127                   # one scale per group
q     = clamp(round(x / s), −127, 127) # int8
x_hat = q × s                          # dequantized
```

Worked through, group [0.31, −0.80, 0.07, 0.52]: s = 0.8 / 127 ≈ 0.0063; q = [49, −127, 11, 83]; x̂ = [0.3087, −0.80, 0.0693, 0.5228]. Every error is at most half a grid step (s / 2).

**Range and outliers.** The scale is set by the largest absolute value, so one outlier stretches the grid for its whole group and small values get only a few levels. That's why groups are small: in Folio one group is **one token's 64 values for one KV head in one layer**.

**Where the scale lives.** Each group stores its scale in FP16 (2 bytes) next to its 64 one-byte codes. Per token for Qwen: 6,144 codes + 96 scales × 2 B = **6,336 bytes instead of 12,288** (1.94× fewer). One 16-token block: 101,376 bytes instead of 196,608. Under the same KV budget the pool holds 1.94× the blocks, so 1.94× the tokens.

**Quantize on write, dequantize on read.** A token's keys and values are written once and read on every later decode step, so they're quantized once, in `write`, and only dequantized in `gather` (to the model's dtype, right before attention). The model code doesn't change: the INT8 pool has the same `write`, `gather` and `gather_batch` as the FP16 one.

**What it costs in quality.** The rounding changes attention scores slightly. Greedy decoding picks the single most likely token, so a tiny change can flip a near-tie and the text goes a different (still sensible) way after a few tokens. That is expected, and why quality is measured with perplexity (Week 8), not by demanding identical text. Today's test demands only that the first tokens agree.

### Step 2: Read (10 min)

Read: [A Visual Guide to Quantization](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization) by Maarten Grootendorst (article, checked 2026-11-29)

Sections "Common Data Types" (FP16, BF16, INT8), "Symmetric Quantization" and "Range Mapping and Clipping".

Look for:

- The symmetric (absmax) formula and its worked figure.
- How one outlier stretches the grid for its whole group.
- Why smaller groups (more scales) mean less error.

### Step 3: Write the code (22 min)

#### File 1 of 5 (edit this file): `folio/cache/paged.py`

The INT8 pool.

**1. `gather_batch` moves into the pool** (lines 78–86)

```python
    def gather_batch(
        self, layer: int, tables: torch.Tensor, max_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Several sequences at once: tables int64 [N, max blocks] -> [N, max_len, Hkv, d]."""
        _, _, _, heads, head_dim = self.k.shape
        n = tables.shape[0]
        k = self.k[layer][tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        v = self.v[layer][tables].reshape(n, -1, heads, head_dim)[:, :max_len]
        return k, v
```

- Yesterday's batched read, now in the pool, so the INT8 pool can override it.

**2. Layout** (lines 89–113)

```python
class Int8PagedKVPool(PagedKVPool):
    """The same pool with keys and values stored as int8, plus one FP16 scale per token & head.

    Write: scale = max |x| over the head's 64 values / 127; store round(x / scale).
    Read: x ~ stored * scale, in the model's dtype. The error per value is at most scale / 2.
    Qwen: 6,144 int8 values + 96 FP16 scales = 6,336 B per token instead of 12,288 (1.94x).
    """

    def __init__(
        self,
        num_layers: int,
        num_blocks: int,
        block_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (num_layers, num_blocks, block_size, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=torch.int8, device=device)
        self.v = torch.zeros(shape, dtype=torch.int8, device=device)
        self.k_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)
        self.v_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size
        self.dtype = dtype  # what reads return: the model computes in this
```

- Codes: int8 in the same shape as before. Scales: FP16 with one number per token per head (the shape without the last dimension).
- `dtype` is what reads return: the model's own dtype.

**3. `bytes_per_block`** (lines 115–120)

```python
    @property
    def bytes_per_block(self) -> int:
        """int8 values plus FP16 scales, keys and values, every layer: 101,376 B for Qwen."""
        values = 2 * self.k[:, 0].numel()  # one block in every layer, K and V
        scales = 2 * self.k_scale[:, 0].numel() * self.k_scale.element_size()
        return values + scales
```

- Codes (1 byte each) plus scales (2 bytes each), K and V, every layer: 101,376 for Qwen.

**4. `write`: quantize, then scatter** (lines 122–127)

```python
    def write(self, layer, k, v, slot_mapping, check: bool = False) -> None:
        _, _, _, heads, head_dim = self.k.shape
        for x, store, scales in ((k, self.k, self.k_scale), (v, self.v, self.v_scale)):
            q, scale = quantize_int8(x)
            store[layer].view(-1, heads, head_dim)[slot_mapping] = q
            scales[layer].view(-1, heads)[slot_mapping] = scale
```

- Week 6's scatter, done twice: once for the codes, once for the scales.

**5. `gather`: gather, then dequantize** (lines 129–136)

```python
    def gather(self, layer, block_table, seq_len):
        _, _, _, heads, head_dim = self.k.shape
        out = []
        for store, scales in ((self.k, self.k_scale), (self.v, self.v_scale)):
            q = store[layer][block_table].reshape(-1, heads, head_dim)[:seq_len]
            s = scales[layer][block_table].reshape(-1, heads)[:seq_len]
            out.append(dequantize_int8(q, s, self.dtype))
        return out[0], out[1]
```

- The same indexing as the FP16 pool, for codes and scales, then back to the model's dtype.

**6. `gather_batch`** (lines 138–146)

```python
    def gather_batch(self, layer, tables, max_len):
        _, _, _, heads, head_dim = self.k.shape
        n = tables.shape[0]
        out = []
        for store, scales in ((self.k, self.k_scale), (self.v, self.v_scale)):
            q = store[layer][tables].reshape(n, -1, heads, head_dim)[:, :max_len]
            s = scales[layer][tables].reshape(n, -1, heads)[:, :max_len]
            out.append(dequantize_int8(q, s, self.dtype))
        return out[0], out[1]
```

- The batched version, for decode.

**7. `quantize_int8`** (lines 149–154)

```python
def quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric absmax quantization over the last dim: [..., d] -> int8 [..., d], scale [...]."""
    scale = (x.abs().amax(dim=-1).float() / 127.0).clamp(min=1e-5)  # all-zero head: no 0/0
    scale = scale.to(torch.float16).float()  # quantize with the scale exactly as it is stored
    q = torch.round(x.float() / scale.unsqueeze(-1)).clamp(-127, 127).to(torch.int8)
    return q, scale.to(torch.float16)
```

- `amax(dim=-1)` is each head's largest absolute value; ÷ 127 gives the scale.
- The scale is rounded to FP16 *before* dividing, so quantizing and dequantizing use exactly the same number.
- `clamp(min=1e-5)`: an all-zero head would otherwise divide by zero.

**8. `dequantize_int8`** (lines 157–185)

```python
def dequantize_int8(q: torch.Tensor, scale: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return (q.float() * scale.float().unsqueeze(-1)).to(dtype)


def slots_for(block_table: list[int], positions: list[int], block_size: int = 16) -> list[int]:
    """Where each position of a sequence lives in the pool, given the sequence's block table."""
    return [slot(block_table, p, block_size) for p in positions]


def pool_for_budget(
    cfg: ModelConfig,
    kv_budget_bytes: int,
    block_size: int = 16,
    dtype: torch.dtype = torch.float16,
    device: str | torch.device = "cpu",
) -> PagedKVPool:
    """The biggest pool that fits in kv_budget_bytes."""
    elem = torch.empty(0, dtype=dtype).element_size()
    per_token = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads * cfg.head_dim * elem
    num_blocks = blocks_for_budget(kv_budget_bytes, per_token, block_size)
    return PagedKVPool(
        cfg.num_hidden_layers,
        num_blocks,
        block_size,
        cfg.num_key_value_heads,
        cfg.head_dim,
        dtype,
        device,
    )
```

- Code × scale, computed in float32, returned in the model's dtype.

#### File 2 of 5 (edit this file): `folio/cache/paged_store.py`

The store asks the pool.

**1. `read_batch`** (lines 37–37)

```python
        return self.pool.gather_batch(layer, self.batch_tables, max_len)
```

- One line now: whichever pool it is decides how to read.

#### File 3 of 5 (edit this file): `folio/engine/factory.py`

Sizing the pool for INT8.

**1. `kv_bytes_per_token`** (lines 14–23)

```python
def kv_bytes_per_token(model: Qwen2ForCausalLM, kv_dtype: str = "auto") -> int:
    """K and V, every layer, every KV head: 12,288 B for Qwen in FP16.

    kv_dtype="int8": 1 byte per value plus one 2-byte scale per head: 6,336 B for Qwen.
    """
    c = model.cfg
    heads = 2 * c.num_hidden_layers * c.num_key_value_heads  # K and V, every layer
    if kv_dtype == "int8":
        return heads * (c.head_dim * 1 + 2)
    return heads * c.head_dim * model.model.embed_tokens.weight.element_size()
```

- INT8: 64 one-byte codes plus a 2-byte scale per head: 6,336 for Qwen.

**2. The option** (lines 38–38)

```python
    kv_dtype: str = "auto",
```

- `auto` keeps the model's dtype.

**3. More blocks** (lines 45–46)

```python
    per_token = kv_bytes_per_token(model, kv_dtype)
    num_blocks = blocks_for_budget(kv_budget_bytes, per_token, block_size)
```

- The same budget divided by a smaller block: 1.94× the blocks.

**4. Passed to the runner** (lines 49–49)

```python
    runner = PagedRunner(model, num_blocks, block_size, allocate=False, kv_dtype=kv_dtype)
```

- Which builds the INT8 pool.

**5. A second promise** (lines 54–54)

```python
    assert runner.pool.bytes_per_block == block_size * per_token  # the pool costs what we planned
```

- The pool really costs what the block count assumed.

#### File 4 of 5 (edit this file): `folio/model/runner.py`

Choosing the pool.

**1. Import** (lines 9–9)

```python
from folio.cache.paged import Int8PagedKVPool, PagedKVPool
```

- Both pools.

**2. The parameter** (lines 127–127)

```python
        kv_dtype: str = "auto",
```

- Default: the model's dtype, as before.

**3. Which pool** (lines 134–139)

```python
        if kv_dtype not in ("auto", "int8"):
            raise ValueError(
                f"kv_dtype must be 'auto' (the model's dtype) or 'int8', got {kv_dtype!r}"
            )
        pool_class = Int8PagedKVPool if kv_dtype == "int8" else PagedKVPool
        self.pool = pool_class(
```

- A typo is refused; otherwise both pools take the same arguments.

#### File 5 of 5 (edit this file): `folio/server/__main__.py`

`--kv-dtype`.

**1. The flag** (lines 54–54)

```python
    ap.add_argument("--kv-dtype", default="auto", choices=["auto", "int8"], help="KV precision")
```

- `auto` or `int8`.

**2. In the config** (lines 81–81)

```python
        "kv_dtype": args.kv_dtype,
```

- Every result records the KV precision.

**3. The budget** (lines 99–99)

```python
        block_bytes = 16 * kv_bytes_per_token(model, args.kv_dtype)
```

- Uses INT8's smaller block size.

**4. Passed on** (lines 112–112)

```python
            kv_dtype=args.kv_dtype,
```

- To the factory.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/cache/test_int8_pool.py`

Error bounds, sizes and the model.

**1. Imports** (lines 1–13)

```python
from pathlib import Path

import pytest
import torch

from folio.cache.paged import Int8PagedKVPool, PagedKVPool, dequantize_int8, quantize_int8
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
```

- Both pools, the two functions and the factory.

**2. The error bound** (lines 16–22)

```python
def test_round_trip_error_is_at_most_half_a_step():
    x = torch.randn(100, 2, 64) * 3
    q, scale = quantize_int8(x)
    assert q.dtype == torch.int8 and scale.shape == (100, 2)
    back = dequantize_int8(q, scale, torch.float32)
    step = scale.float().unsqueeze(-1)  # one int8 step is worth `scale`
    assert ((back - x).abs() <= 0.51 * step).all()  # 0.01: the stored scale is rounded to FP16
```

- Every value comes back within half a grid step (plus a hair for the scale's FP16 rounding).

**3. Zeros** (lines 25–27)

```python
def test_zero_head_does_not_divide_by_zero():
    q, scale = quantize_int8(torch.zeros(3, 2, 8))
    assert torch.isfinite(scale.float()).all() and (q == 0).all()
```

- Finite scales and zero codes.

**4. Sizes** (lines 30–33)

```python
def test_qwen_bytes_per_block():
    pool = Int8PagedKVPool(24, 1, 16, 2, 64)  # Qwen's dims, one block
    assert pool.bytes_per_block == 101_376  # 16 tokens x 6,336 B
    assert PagedKVPool(24, 1, 16, 2, 64).bytes_per_block == 196_608  # FP16, for comparison
```

- 101,376 vs 196,608 bytes per block, on Qwen's real dimensions (one block, so it's small).

**5. Write, then read** (lines 36–44)

```python
def test_write_then_gather():
    pool = Int8PagedKVPool(1, 4, 4, 2, 8, torch.float32)
    k, v = torch.randn(6, 2, 8), torch.randn(6, 2, 8)
    pool.write(0, k, v, torch.tensor([8, 9, 10, 11, 4, 5]))  # block 2, then block 1
    gk, gv = pool.gather(0, torch.tensor([2, 1]), 6)
    torch.testing.assert_close(gk, k, atol=0.05, rtol=0.05)
    torch.testing.assert_close(gv, v, atol=0.05, rtol=0.05)
    bk, _ = pool.gather_batch(0, torch.tensor([[2, 1]]), 6)
    torch.testing.assert_close(bk[0], gk)
```

- Six tokens into two scattered blocks come back within 0.05; the batched read gives the same.

**6. The tiny model** (lines 47–50)

```python
def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- As usual.

**7. 1.94× the blocks** (lines 53–60)

```python
def test_int8_holds_almost_twice_the_blocks():
    model = tiny_model()
    fp = build_paged_engine(model, kv_budget_bytes=2**20)
    int8 = build_paged_engine(model, kv_budget_bytes=2**20, kv_dtype="int8")
    ratio = int8.runner.pool.num_blocks / fp.runner.pool.num_blocks
    assert ratio == pytest.approx(
        kv_bytes_per_token(model) / kv_bytes_per_token(model, "int8"), rel=0.01
    )
```

- The ratio of block counts equals the ratio of bytes per token.

**8. The engine** (lines 63–70)

```python
def test_int8_engine_runs_to_the_end():
    engine = build_paged_engine(tiny_model(), kv_budget_bytes=2**20, kv_dtype="int8")
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * (5 + 9 * i), SamplingParams(0, max_tokens=30))
    while engine.has_unfinished():
        engine.step()
    assert all(s.num_output_tokens == 30 for s in engine.seqs.values())
    assert engine.scheduler.block_manager.num_free_blocks == engine.runner.pool.num_blocks
```

- Three requests finish with their exact lengths, and every block comes back.

**9. Real Qwen** (lines 73–97)

```python
@pytest.mark.model
def test_real_int8_agrees_with_fp_at_first():
    """INT8 changes the numbers slightly, so long greedy runs may diverge; the start must not."""
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    questions = ["What is a KV cache?", "Explain paging in operating systems."]
    prompts = [
        tok.encode(tok.apply_chat_template(
            [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
        ))
        for q in questions
    ]  # fmt: skip
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    outputs = {}
    for kv_dtype in ("auto", "int8"):
        engine = build_paged_engine(model, kv_budget_bytes=64 * 2**20, kv_dtype=kv_dtype)
        for i, p in enumerate(prompts):
            engine.add_request(f"r{i}", p, SamplingParams(temperature=0, max_tokens=8))
        while engine.has_unfinished():
            engine.step()
        outputs[kv_dtype] = {r: s.output_token_ids for r, s in engine.seqs.items()}
    assert outputs["int8"] == outputs["auto"]
```

- Two prompts, 8 tokens each: INT8 and FP16 greedy outputs are identical. Longer runs may diverge, which Week 8's perplexity measures properly.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/cache/test_int8_pool.py -m 'not model' -q
```

You should see:

```
6 passed, 1 deselected
```

**2. Run the real-model tests**

Loads the downloaded Qwen weights. Slow on a laptop CPU (a few minutes), which is why CI runs them nightly instead of on every PR.

```bash
pytest -q -m model
```

You should see:

```
... passed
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

In `notes/a/W7D5.md`: why the scale is rounded to FP16 before dividing, and what would go wrong otherwise.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/cache/paged.py
  modified:   folio/cache/paged_store.py
  modified:   folio/engine/factory.py
  modified:   folio/model/runner.py
  modified:   folio/server/__main__.py
Untracked files:
  notes/a/W7D5.md
  tests/cache/test_int8_pool.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/paged.py folio/cache/paged_store.py folio/engine/factory.py folio/model/runner.py folio/server/__main__.py notes/a/W7D5.md tests/cache/test_int8_pool.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): an INT8 paged KV pool: quantize on write, dequantize on read, 1.94x the blocks"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w7d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): an INT8 paged KV pool: quantize on write, dequantize on read, 1.94x the blocks (A-W7-D5)" --body "Adds Int8PagedKVPool (int8 codes + one FP16 scale per token and head; quantize on write, dequantize on read), kv_dtype in the runner and factory, and --kv-dtype. 6,336 vs 12,288 B per token for Qwen."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the three formulas of symmetric INT8 quantization.**

s = max|x| / 127; q = clamp(round(x / s), −127, 127); x̂ = q × s.

**Q: Bytes per INT8 block for Qwen2.5-0.5B, and why?**

101,376 = 16 tokens × 6,336 bytes (6,144 bytes of codes + 192 bytes of FP16 scales per token).

**Q: Why quantize at write time rather than at read time?**

Each token's K/V is written once but read on every later decode step; storing codes once saves the memory immediately, and reads only dequantize.

**Q: What breaks if an all-zero head gets a scale of 0?**

0 / 0 gives NaN codes and NaN values, which poison attention for that token. The scale is clamped to a small minimum (1e-5).

**Q: Why does the test compare only the first 8 tokens of INT8 and FP16 greedy runs?**

INT8 changes attention scores slightly, so greedy decoding eventually flips a near-tie and the texts diverge. That's expected; quality is measured with perplexity in Week 8.

**Q: [Interview] How do you implement an INT8 KV cache?**

Store int8 codes and a small FP16 scale per group (per token per KV head) in the paged pool; quantize each new K/V on write (absmax / 127) and scatter codes and scales by slot; on read, gather and dequantize before attention. Memory per token drops to about half plus scale overhead, nearly doubling capacity under a fixed budget.

Needs: C-W6-D2 (memory measurement methods), A-W7-D1 (paged engine factory)

Unblocks: B-W7-D1 (the activation peak sets the reserve)

## A-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7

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

Unblocks: A-W8-D1 (Week 8 starts from v0.7)
