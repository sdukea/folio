# Track A, week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Days: A-W6-D1 Paged KV layout: one pool of blocks, and slot mapping, A-W6-D2 Write path: scattering K and V into slots, A-W6-D3 Read path: gathering a sequence's blocks, A-W6-D4 Paged attention end to end: paged equals contiguous, A-W6-D5 Paged edge cases: block boundaries, reuse and block size, A-W6-D6 Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

## A-W6-D1: Paged KV layout: one pool of blocks, and slot mapping

Week 6, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Replace one big buffer per request with a single pool of 16-token blocks that every request shares, and compute where each token of a sequence lives in it.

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
git switch -c a/w6d1-work
```

You should see:

```
Switched to a new branch 'a/w6d1-work'
```

### Step 1: Understand the idea (8 min)

**The pool.** One pair of tensors for the whole server, sized by the memory budget:

```
k_pool, v_pool: [num_layers, num_blocks, block_size, num_kv_heads, head_dim]
              = [24,         4531,       16,         2,            64]   (FP16, 2 GiB budget)
```

Each block holds 16 tokens' K (or V) for one layer: 16 × 2 × 64 × 2 B = 4,096 bytes. K and V across all 24 layers make **196,608 bytes per block**, so 4,531 blocks take 890,830,848 bytes, just under the 890,982,656-byte KV budget from the Bible.

**Who owns what.** Track B's block manager (this week) decides which physical blocks each sequence gets and records them in its **block table**, e.g. `[7, 2, 9]`. Track A's code only *uses* tables: it never allocates.

**Slot mapping.** Treat each layer's pool as a flat array of `num_blocks × block_size` slots. The slot for a token at position *p* in a sequence with table *T*:

```
slot = T[p // 16] * 16 + p % 16
```

Worked example from the Bible: table [7, 2, 9], position 37 → logical block 2, offset 5 → physical block 9 → **slot 149**. For a step's new tokens, `slot_mapping` is the list of their slots, one per token in the packed row, the same order as `input_ids`. nano-vllm computes exactly this in `prepare_prefill`/`prepare_decode` (Week 5's readings).

**PagedAttention's idea (vLLM §4.1).** Attention is computed over a sequence's keys and values, which now live in non-contiguous blocks. vLLM rewrites the attention computation block by block: for each of the sequence's blocks, fetch K_j and V_j, compute that block's scores, and combine. Folio does the simplest correct version: gather the blocks back into order (A-W6-D3), then run ordinary attention.

**Today's build.** `PagedKVPool` (allocates the two tensors, reports bytes) and `slots_for(block_table, positions, block_size)`: pure arithmetic, fully testable before any attention code changes.

### Step 2: Read (12 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 4 (intro) and Section 4.1 "PagedAttention".

Look for:

- The KV block definition: a fixed number of tokens' keys and values.
- The block-wise attention formula (scores computed per block, then combined).
- The figure showing a sequence's blocks scattered in memory.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/cache/paged.py`

The pool. This week's later days add writing and reading.

**1. Imports** (lines 1–8)

```python
"""Paged KV memory: one pool of fixed-size blocks that every sequence shares (vLLM's design)."""

from __future__ import annotations

import torch

from folio.model.config import ModelConfig
from folio.utils.memory import blocks_for_budget
```

- The model config (for the shapes) and Week 1's `blocks_for_budget`.

**2. The pool** (lines 11–31)

```python
class PagedKVPool:
    """Keys and values for every layer, stored as num_blocks blocks of block_size tokens each.

    A token's place in the pool is its slot: block id * block_size + offset in the block.
    Which blocks a sequence owns is its block table, kept outside the pool (Track B).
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
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size
```

- Shape `[layers, num_blocks, block_size, kv_heads, head_dim]`: one block is 16 consecutive token slots in every layer.
- No block belongs to anyone yet. Which blocks a sequence owns is its **block table**, which B builds this week.

**3. `bytes_per_block` and `bytes`** (lines 33–41)

```python
    @property
    def bytes_per_block(self) -> int:
        """One block in every layer, keys and values: 196,608 bytes for Qwen in FP16."""
        layers, _, block_size, heads, head_dim = self.k.shape
        return 2 * layers * block_size * heads * head_dim * self.k.element_size()

    @property
    def bytes(self) -> int:
        return self.bytes_per_block * self.num_blocks
```

- Keys and values (×2), every layer, 16 tokens, 2 heads of 64, 2 bytes each: 196,608 bytes for Qwen in FP16.
- `element_size()` gives the bytes per number of the pool's dtype, so the same code works for FP32 and, in Week 8, INT8.

**4. `slots_for`: where a token lives** (lines 44–54)

```python
def slots_for(block_table: list[int], positions: list[int], block_size: int = 16) -> list[int]:
    """Where each position of a sequence lives in the pool, given the sequence's block table."""
    out = []
    for p in positions:
        logical = p // block_size  # which of the sequence's blocks: 0 for positions 0-15, ...
        if logical >= len(block_table):
            raise IndexError(
                f"position {p} needs block {logical}, but the table has {len(block_table)}"
            )
        out.append(block_table[logical] * block_size + p % block_size)
    return out
```

- Position p is in the sequence's logical block `p // 16`, at offset `p % 16`.
- The block table turns the logical block into a physical one, so the slot is `table[p // 16] * 16 + p % 16`.
- Example: table [7, 2, 9], position 37 → logical block 2 → physical block 9 → slot 9 × 16 + 5 = 149.

**5. `pool_for_budget`** (lines 57–76)

```python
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

- Bytes per token for the pool's dtype, then Week 1's `blocks_for_budget` decides how many whole blocks fit.
- Week 7 uses this to turn a `--memory` limit into a pool.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/cache/test_paged_layout.py`

The worked example and the memory numbers.

**1. Qwen's numbers** (lines 1–17)

```python
import pytest
import torch

from folio.cache.paged import PagedKVPool, pool_for_budget, slots_for
from folio.model.config import ModelConfig

QWEN = ModelConfig(
    vocab_size=151_936,
    hidden_size=896,
    intermediate_size=4864,
    num_hidden_layers=24,
    num_attention_heads=14,
    num_key_value_heads=2,
    rope_theta=1_000_000.0,
    rms_norm_eps=1e-6,
    tie_word_embeddings=True,
)  # Qwen2.5-0.5B's numbers, written out so CI needs no downloaded files
```

- Written out in full so CI doesn't need the downloaded `config.json`.

**2. The 37 → 149 example** (lines 20–25)

```python
def test_slot_example():
    table = [7, 2, 9]  # logical block 0 is physical block 7, block 1 is 2, block 2 is 9
    assert slots_for(table, [37]) == [149]  # block 2 (physical 9), offset 5: 9 * 16 + 5
    assert slots_for(table, list(range(16))) == list(range(112, 128))
    assert slots_for(table, list(range(16, 32))) == list(range(32, 48))
    assert slots_for(table, list(range(32, 37))) == list(range(144, 149))
```

- Plus every slot of a 37-token prompt: 112–127, then 32–47, then 144–148.

**3. The pool's size** (lines 28–31)

```python
def test_pool_bytes():
    pool = PagedKVPool(24, 4531, 16, 2, 64, torch.float16, device="meta")  # no memory used
    assert pool.bytes_per_block == 196_608
    assert pool.bytes == 890_830_848
```

- On the `meta` device the tensors have shapes but no memory, so a real-size pool of 4,531 blocks (890,830,848 bytes) costs nothing to test.

**4. From a budget** (lines 34–36)

```python
def test_pool_for_budget():
    pool = pool_for_budget(QWEN, 890_982_656, device="meta")
    assert pool.num_blocks == 4531
```

- 890,982,656 bytes holds 4,531 whole blocks.

**5. A clear error** (lines 39–41)

```python
def test_out_of_table():
    with pytest.raises(IndexError, match="position 16 needs block 1"):
        slots_for([7], [16])
```

- A position past the table names the block it needed.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/cache/test_paged_layout.py -q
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

In `notes/a/W6D1.md`: draw the pool, a block table [7, 2, 9] and where positions 0, 16 and 37 land.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/cache/paged.py
  notes/a/W6D1.md
  tests/cache/test_paged_layout.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/paged.py notes/a/W6D1.md tests/cache/test_paged_layout.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): a paged KV pool and slot mapping"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w6d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): a paged KV pool and slot mapping (A-W6-D1)" --body "Adds PagedKVPool (blocks × 16 slots, bytes_per_block), slots_for and pool_for_budget."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How many bytes does one KV block take for Qwen2.5-0.5B at FP16, and why?**

196,608: 16 tokens × 12,288 bytes per token (2 for K/V × 24 layers × 2 KV heads × 64 × 2 bytes).

**Q: Why does Track A compute slots from block tables but never allocate blocks?**

Allocation is a scheduling decision (who gets memory, who waits, who's preempted), which belongs to Track B. Keeping A's code to pure address arithmetic over B's tables means memory policy can change without touching model code.

**Q: What breaks if slot = table[p // 16] * 16 + p (forgetting the modulo)?**

Offsets beyond the block spill into other blocks: tokens overwrite other sequences' keys and values, silently corrupting their attention.

**Q: Table [3, 0, 5]. Slots for positions 14, 15, 16, 17?**

62, 63, 0, 1.

**Q: [Interview] What is PagedAttention?**

A way to store each sequence's KV cache in fixed-size blocks that can live anywhere in a shared GPU pool, tracked by a per-sequence block table, like OS virtual memory pages. Attention reads the sequence's blocks via the table. It eliminates reservation and external fragmentation, so far more sequences fit in the same memory (the vLLM paper found existing systems used only 20–38% of KV memory for real tokens).

Needs: A-W1-D4 (blocks_for_budget), B-W6-D1 (shared slot arithmetic)

Unblocks: A-W6-D2 (write path uses slot mapping), B-W6-D3 (B's block tables produce the slots)

## A-W6-D2: Write path: scattering K and V into slots

Week 6, day 2 · Must · learn 15 min, build 38 min

**Today's goal:** Write a step's new keys and values into the pool, each token straight to its slot, with optional checks for bad slot lists.

### Before you start

- The pool layout is merged.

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
git switch -c a/w6d2-work
```

You should see:

```
Switched to a new branch 'a/w6d2-work'
```

### Step 1: Understand the idea (7 min)

**Flatten, then index.** Each layer's pool `[num_blocks, 16, 2, 64]` can be viewed as `[num_blocks × 16, 2, 64]`: one row per slot. Writing a step's new keys is then:

```python
flat_k = pool.k[layer].view(-1, num_kv_heads, head_dim)   # [num_slots, 2, 64], a view, no copy
flat_k[slot_mapping] = k_new                              # k_new: [T, 2, 64]; slot_mapping: [T] int64
```

That's **integer array indexing** on the left side of an assignment (NumPy's and PyTorch's "advanced indexing"): row `slot_mapping[i]` receives `k_new[i]`. One call writes all T tokens of all sequences in the packed batch, whatever blocks they're in.

**`view` needs contiguous memory.** `pool.k[layer]` is a slice of a contiguous tensor along its first dimension, so it's contiguous and `view` works. (A `.reshape` would silently copy if it weren't, and your write would land in the copy, lost. Use `view` so a mistake fails loudly.)

**Repeated indices.** If `slot_mapping` contained the same slot twice, both writes target one row and the result is undefined: which one wins isn't guaranteed. NumPy's docs warn about exactly this in "Assigning values to indexed arrays". In Folio a duplicate slot is always a bug (two tokens claiming the same place), so check for it in debug mode: `assert slot_mapping.unique().numel() == slot_mapping.numel()`.

**What must stay untouched.** Every slot not in `slot_mapping` must keep its old value: other sequences' history lives there. The test writes into a pool pre-filled with a sentinel value and checks that every other slot still holds it.

**nano-vllm** does the same write with a small Triton kernel (`store_kvcache`), because on a GPU fusing it saves a launch. The semantics are identical to your one-line indexed assignment, and that's the reference you'll test against forever.

### Step 2: Read (10 min)

Read: [Indexing on ndarrays](https://numpy.org/doc/stable/user/basics.indexing.html#integer-array-indexing) by NumPy documentation (docs, checked 2026-11-29)

Under "Advanced indexing": "Integer array indexing"; then "Assigning values to indexed arrays".

Look for:

- How an integer index array selects rows.
- Advanced indexing on the left side of an assignment.
- The warning about repeated indices in assignments.

### Step 3: Write the code (14 min)

#### File 1 of 1 (edit this file): `folio/cache/paged.py`

The pool learns to write.

**1. `write`** (lines 44–63)

```python
    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        slot_mapping: torch.Tensor,
        check: bool = False,
    ) -> None:
        """Scatter keys and values ([T, Hkv, d]) of one layer into their slots (int64 [T])."""
        _, num_blocks, block_size, heads, head_dim = self.k.shape
        if check:  # off by default: these checks cost time on every layer of every step
            if slot_mapping.dtype != torch.int64:
                raise TypeError("slot_mapping must be int64")
            if slot_mapping.unique().numel() != slot_mapping.numel():
                raise ValueError("two tokens were given the same slot")
            if int(slot_mapping.min()) < 0 or int(slot_mapping.max()) >= num_blocks * block_size:
                raise ValueError("slot out of range")
        # View this layer's blocks as one long row of slots, then assign by index (no copy).
        self.k[layer].view(-1, heads, head_dim)[slot_mapping] = k.to(self.k.dtype)
        self.v[layer].view(-1, heads, head_dim)[slot_mapping] = v.to(self.v.dtype)
```

- `self.k[layer].view(-1, heads, head_dim)` sees that layer's blocks as one long row of `num_blocks × 16` slots. A view shares memory, so writing to it writes the pool.
- `[slot_mapping] = k` is indexed assignment: token i goes to slot `slot_mapping[i]`, however scattered the slots are, in one operation.
- `.to(self.k.dtype)` converts, because the model may compute in float32 while the pool stores float16.
- `check=True` catches two tokens sharing a slot or a slot outside the pool. It's off by default because it would run on every layer of every step.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/cache/test_paged_write.py`

Writes land where they should and nowhere else.

**1. A small pool** (lines 1–17)

```python
import pytest
import torch

from folio.cache.paged import PagedKVPool

LAYERS, BLOCKS, BS, H, D = 2, 8, 16, 2, 4  # 8 blocks of 16 = 128 slots per layer


def pool(fill: float = 7.0) -> PagedKVPool:
    p = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    p.k.fill_(fill)
    p.v.fill_(fill)
    return p


def slots_view(t: torch.Tensor, layer: int) -> torch.Tensor:
    return t[layer].reshape(-1, H, D)
```

- 2 layers, 8 blocks of 16: 128 slots per layer, filled with 7.0 so any stray write shows.

**2. Landing** (lines 20–26)

```python
def test_write_lands_in_slots():
    p, slots = pool(), torch.tensor([149 % 128, 5, 70])
    k, v = torch.randn(3, H, D), torch.randn(3, H, D)
    for layer in range(LAYERS):
        p.write(layer, k, v, slots)
        torch.testing.assert_close(slots_view(p.k, layer)[slots], k)
        torch.testing.assert_close(slots_view(p.v, layer)[slots], v)
```

- Three tokens to slots 21, 5 and 70 read back exactly, in both layers.

**3. Nothing else changes** (lines 29–35)

```python
def test_other_slots_untouched():
    p, slots = pool(), torch.tensor([21, 5, 70])
    p.write(0, torch.randn(3, H, D), torch.randn(3, H, D), slots)
    others = torch.ones(BLOCKS * BS, dtype=torch.bool)
    others[slots] = False
    assert (slots_view(p.k, 0)[others] == 7.0).all() and (slots_view(p.v, 0)[others] == 7.0).all()
    assert (p.k[1] == 7.0).all() and (p.v[1] == 7.0).all()  # the other layer too
```

- Every other slot of that layer, and the whole other layer, is still 7.0.

**4. The checks** (lines 38–43)

```python
def test_bad_slots_rejected():
    p, kv = pool(), torch.randn(2, H, D)
    with pytest.raises(ValueError, match="same slot"):
        p.write(0, kv, kv, torch.tensor([4, 4]), check=True)
    with pytest.raises(ValueError, match="out of range"):
        p.write(0, kv, kv, torch.tensor([4, 128]), check=True)
```

- A repeated slot and slot 128 (one past the end) are refused.

**5. A view** (lines 46–48)

```python
def test_view_not_copy():
    p = pool()
    assert p.k[0].view(-1, H, D).data_ptr() == p.k[0].data_ptr()
```

- The view's memory address is the pool's: no copy was made.

**6. Conversion** (lines 51–54)

```python
def test_dtype_cast():
    p = PagedKVPool(1, 2, BS, H, D, torch.float16)
    p.write(0, torch.ones(1, H, D), torch.ones(1, H, D), torch.tensor([3]))  # float32 in
    assert p.k.dtype == torch.float16 and p.k[0].reshape(-1, H, D)[3].sum() == H * D
```

- float32 values written into a float16 pool arrive intact.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/cache/test_paged_write.py -q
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

In `notes/a/W6D2.md`: why one indexed assignment is better than a Python loop over tokens.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/cache/paged.py
Untracked files:
  notes/a/W6D2.md
  tests/cache/test_paged_write.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/paged.py notes/a/W6D2.md tests/cache/test_paged_write.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): scatter keys and values into their slots"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w6d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): scatter keys and values into their slots (A-W6-D2)" --body "Adds PagedKVPool.write: one indexed scatter per layer through a view, dtype cast, optional slot checks."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the one-line scatter for layer l's keys.**

pool.k[l].view(-1, num_kv_heads, head_dim)[slot_mapping] = k_new

**Q: Why use view rather than reshape before the indexed assignment?**

view never copies: it errors if the memory isn't contiguous. reshape may silently return a copy, and the write would go into that temporary copy, leaving the pool unchanged with no error.

**Q: What would a duplicate slot in a real batch mean?**

Two tokens (possibly from different sequences) were given the same physical place: a block-table or allocator bug. One token's K/V would be lost, corrupting attention for whichever sequence owns it.

**Q: A decode step for 6 sequences: how many slots are written per layer?**

6, one per sequence's new token.

**Q: [Interview] How are new tokens' keys and values written into a paged KV cache?**

Each new token gets a slot index (physical block × block size + offset) from its sequence's block table. The pool is viewed as a flat array of slots per layer, and all new K/V rows are scattered with one indexed assignment (or a fused kernel on GPU). Slots must be unique, and every other slot must be left untouched.

Needs: A-W6-D1 (PagedKVPool and slots_for)

Unblocks: A-W6-D3 (read path)

## A-W6-D3: Read path: gathering a sequence's blocks

Week 6, day 3 · Must · learn 15 min, build 38 min

**Today's goal:** Read one sequence's keys and values back out of the pool in token order, and prove it gives exactly what a contiguous cache gives.

### Before you start

- The write path is merged.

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
git switch -c a/w6d3-work
```

You should see:

```
Switched to a new branch 'a/w6d3-work'
```

### Step 1: Understand the idea (7 min)

**One sequence.** Its block table lists physical blocks in logical order. Indexing the pool with the table pulls those blocks in that order:

```python
blocks = pool.k[layer][block_table]           # [n_blocks, 16, 2, 64]   (advanced indexing: a copy)
k_seq  = blocks.reshape(-1, 2, 64)[:seq_len]  # [n_blocks*16, 2, 64] → keep only real tokens
```

For table [7, 2, 9] and 37 tokens: gather blocks 7, 2, 9 → 48 rows → keep the first 37. The last block's slots 5–15 hold whatever was there before (zeros, or another sequence's stale data after reuse), so the `[:seq_len]` cut is **essential**, not cosmetic.

**vLLM §4.3** walks through decoding a request step by step: a new physical block is allocated only when the last one fills up, and the block table grows. That's exactly the shape your gather must handle: tables of different lengths, last blocks partly full.

**A batch of sequences.** Different sequences have different numbers of blocks, so a batch's block tables form a ragged list. Make it a tensor by padding with −1: `block_tables [N, max_blocks]`. Gathering with −1 would read the last block (Python's negative indexing), so clamp −1 to 0 before indexing, then rely on `seq_lens` to ignore the padded part. Per sequence *i*: `k_i = gathered[i].reshape(-1, 2, 64)[:seq_lens[i]]`.

**Cost.** The gather copies the sequence's whole history every step, for every layer: for a 2,000-token sequence at FP16, 2,000 × 12,288 B ≈ 23 MiB of copying per decode step across all layers. Real paged-attention kernels avoid the copy by reading blocks directly inside the attention computation. Folio's gather is the clear, testable reference; A-W7's profiling measures what it costs.

**Test oracle.** Write a sequence's K/V into a paged pool through a *shuffled* block table and into a contiguous cache; the gathered result must equal the contiguous cache exactly.

### Step 2: Read (10 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 4.3 "Decoding with PagedAttention and vLLM".

Look for:

- The worked example: blocks allocated on demand as a request generates tokens.
- How two requests' blocks interleave in physical memory.
- What "filled slots" in the last block means for memory waste.

### Step 3: Write the code (12 min)

#### File 1 of 1 (edit this file): `folio/cache/paged.py`

The pool learns to read.

**1. `gather`** (lines 65–76)

```python
    def gather(
        self, layer: int, block_table: torch.Tensor, seq_len: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One sequence's keys and values ([seq_len, Hkv, d]) in token order.

        block_table: int64 [n_blocks]. Indexing with it copies those blocks out in table order;
        the last block is only partly used, so the result is trimmed to seq_len tokens.
        """
        _, _, _, heads, head_dim = self.k.shape
        k = self.k[layer][block_table].reshape(-1, heads, head_dim)[:seq_len]
        v = self.v[layer][block_table].reshape(-1, heads, head_dim)[:seq_len]
        return k, v
```

- `self.k[layer][block_table]` picks the sequence's blocks in table order: `[n_blocks, 16, heads, head_dim]`.
- `reshape(-1, heads, head_dim)` lays them end to end as one row of tokens.
- The last block is usually only partly filled, so `[:seq_len]` cuts off the unused slots, which may hold another sequence's old data.

### Step 4: Test it (20 min)

#### File 1 of 1 (new file): `tests/cache/test_paged_read.py`

Paged reads equal contiguous reads, and never show stale data.

**1. Writing to both** (lines 1–17)

```python
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.paged import PagedKVPool, slots_for

LAYERS, BLOCKS, BS, H, D = 2, 12, 16, 2, 4


def write_both(n: int, table: list[int], pool: PagedKVPool) -> ContiguousKVCache:
    """Write the same n tokens into the pool (through the table) and into a contiguous cache."""
    cache = ContiguousKVCache(LAYERS, 64, H, D, torch.float32)
    slots = torch.tensor(slots_for(table, list(range(n))))
    for layer in range(LAYERS):
        k, v = torch.randn(n, H, D), torch.randn(n, H, D)
        pool.write(layer, k, v, slots)
        cache.write(layer, k, v, 0)
    return cache
```

- The same random keys and values go into the pool (through a table) and into a Week 4 contiguous cache.

**2. Same values** (lines 20–26)

```python
def test_gather_equals_contiguous():
    pool, table = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32), [7, 2, 9]
    cache = write_both(37, table, pool)
    for layer in range(LAYERS):
        k, v = pool.gather(layer, torch.tensor(table), 37)
        ck, cv = cache.read(layer, 37)
        assert torch.equal(k, ck) and torch.equal(v, cv)
```

- 37 tokens through the scattered table [7, 2, 9]: `torch.equal`, not just close, in every layer.

**3. No stale data** (lines 29–35)

```python
def test_no_stale_data():
    pool = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    pool.k.fill_(1e9)  # garbage, as if an earlier sequence had used these blocks
    pool.v.fill_(1e9)
    write_both(20, [4, 1], pool)
    k, v = pool.gather(0, torch.tensor([4, 1]), 20)
    assert k.shape == (20, H, D) and not (k == 1e9).any() and not (v == 1e9).any()
```

- The pool starts full of 10⁹ (garbage). A 20-token sequence reads back none of it.

**4. Sharing** (lines 38–43)

```python
def test_two_sequences_share_the_pool():
    pool = PagedKVPool(LAYERS, BLOCKS, BS, H, D, torch.float32)
    a, b = write_both(30, [0, 5], pool), write_both(18, [3, 8], pool)
    for table, n, cache in (([0, 5], 30, a), ([3, 8], 18, b)):
        k, _ = pool.gather(1, torch.tensor(table), n)
        assert torch.equal(k, cache.read(1, n)[0])
```

- Two sequences with different blocks each read back only their own data.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/cache/test_paged_read.py -q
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

In `notes/a/W6D3.md`: what the [:seq_len] trim protects against, with an example.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/cache/paged.py
Untracked files:
  notes/a/W6D3.md
  tests/cache/test_paged_read.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/paged.py notes/a/W6D3.md tests/cache/test_paged_read.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): gather a sequence's keys and values from its blocks"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w6d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): gather a sequence's keys and values from its blocks (A-W6-D3)" --body "Adds PagedKVPool.gather (blocks in table order, trimmed); equal to ContiguousKVCache, no stale data."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Gather for table [7, 2, 9] and seq_len 37: how many rows before and after trimming?**

48 before (3 blocks × 16), 37 after.

**Q: Why is trimming to seq_len a correctness requirement, not an optimization?**

Unused slots in the last block (and padded table entries) contain stale data from earlier sequences or other requests. Without trimming, attention would treat them as real keys and values: wrong outputs and a cross-user data leak.

**Q: What breaks if −1 padding isn't clamped before indexing?**

In PyTorch, −1 indexes the *last* block of the pool. The result has the right shape and is trimmed away in correct code, but an off-by-one in seq_len would silently read another sequence's block.

**Q: A 2,000-token sequence: how much does the gather copy per decode step across all layers (FP16)?**

2,000 × 12,288 B ≈ 24.6 MB (≈ 23.4 MiB).

**Q: [Interview] How do you read a sequence's KV cache when it's stored in non-contiguous blocks?**

Index the block pool with the sequence's block table (logical order → physical blocks), flatten blocks to token rows, and truncate to the sequence length, since the last block may be partly full and slots can hold stale data. Batched versions pad block tables and trim per sequence; optimized kernels read blocks in place instead of copying.

Needs: A-W6-D2 (write path)

Unblocks: A-W6-D4 (paged attention uses gather)

## A-W6-D4: Paged attention end to end: paged equals contiguous

Week 6, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Put the pool behind the store interface the model already uses, build a PagedRunner, and prove it produces exactly the batched runner's tokens and logits.

### Before you start

- The read path is merged.
- B's `BlockAllocator` and `BlockTable` (B-W6-D2, D3) are merged: the runner uses them.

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
git switch -c a/w6d4-work
```

You should see:

```
Switched to a new branch 'a/w6d4-work'
```

### Step 1: Understand the idea (7 min)

**A paged cache store.** Same interface as last week's `SeqCacheStore`, different storage:

```
store.write(layer, k, v, meta)      # pool.write(layer, k, v, meta.slot_mapping)
store.read(layer, i, meta)          # pool.gather(layer, meta.block_tables[i], meta.seq_lens[i])
```

`AttnMetadata` gains the two paged fields already declared in `interfaces.py`: `slot_mapping` (one slot per new token) and `block_tables` (padded). The runner builds them from each sequence's `block_table` (owned by Track B) and positions.

**Order of operations in a decode step, per layer:** project q/k/v → RoPE → **write** the new K/V into their slots → **gather** each sequence's full history (now including the new token) → attention → o_proj. Writing before reading matters: the new token must attend to itself.

**Where the block tables come from this week.** Track B's block manager is being built in parallel (B-W6-D2 to D5), and integration is A-W7-D1. Until then, tests use a tiny local allocator: hand out shuffled free block ids so tables are deliberately non-contiguous. Shuffled tables are a stronger test than sequential ones.

**What FlashAttention's API tells you** (today's reading). Its `flash_attn_with_kvcache` accepts `k_cache` shaped `(num_blocks, page_block_size, nheads_k, headdim)` plus a `block_table` of shape `(batch_size, max_num_blocks_per_seq)`: the same layout as Folio's pool and padded tables. Folio's gather-then-attend is the readable equivalent of that kernel; matching its layout means a fused kernel could replace your gather later without touching anything else.

**The equivalence test.** Same requests, same greedy sampling, two runners: `BatchedRunner` with contiguous caches and `PagedRunner` with the paged store. Tokens must be identical; logits within 1e-5 on the tiny model in float32. Then run the runner conformance suite with the paged runner added.

### Step 2: Read (10 min)

Read: [FlashAttention README: flash_attn_with_kvcache](https://github.com/Dao-AILab/flash-attention/blob/6de69f35f73de320fb4340a408755a6a14fb1f06/README.md#how-to-use-flashattention) by Tri Dao et al. (GitHub: Dao-AILab/flash-attention) (docs, checked 2026-11-29)

At commit 6de69f3: under "How to use FlashAttention", the `flash_attn_with_kvcache` signature and docstring (README lines 299–390), especially the `k_cache`, `v_cache`, `cache_seqlens` and `block_table` arguments.

Look for:

- The paged cache layout (num_blocks, page_block_size, nheads_k, headdim).
- block_table: (batch_size, max_num_blocks_per_seq), int32.
- cache_seqlens: why the kernel needs each sequence's true length.

### Step 3: Write the code (20 min)

#### File 1 of 4 (new file): `folio/cache/paged_store.py`

An adapter: the pool, with the same `write` and `read` as Week 5's `SeqCacheStore`, so the model code doesn't change at all.

**1. Imports** (lines 1–8)

```python
"""The paged pool behind SeqCacheStore's write/read interface, so the model is unchanged."""

from __future__ import annotations

import torch

from folio.cache.paged import PagedKVPool, slots_for
from folio.interfaces import AttnMetadata
```

- The pool, `slots_for` and the batch layout.

**2. `PagedCacheStore`** (lines 11–28)

```python
class PagedCacheStore:
    def __init__(self, pool: PagedKVPool) -> None:
        self.pool = pool
        self.block_tables: dict[str, torch.Tensor] = {}  # set by the runner before each step

    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttnMetadata,
        request_ids: list[str],
    ) -> None:
        """Every new token of the packed row goes straight to its slot: one scatter per layer."""
        self.pool.write(layer, k, v, meta.slot_mapping)

    def read(self, layer: int, request_id: str, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.pool.gather(layer, self.block_tables[request_id], end)
```

- `write` sends the whole packed row to its slots in one scatter per layer, whichever sequences the tokens belong to.
- `read` gathers one request's blocks; the runner fills `block_tables` before each step.

**3. `slot_mapping`** (lines 31–39)

```python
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

- Walks the packed row sequence by sequence, looking up each one's positions in its own table.

#### File 2 of 4 (edit this file): `folio/interfaces.py`

The batch layout gains one optional field.

**1. `slot_mapping`** (lines 158–158)

```python
    slot_mapping: torch.Tensor | None = None  # int64 [T]: each new token's slot in the paged pool
```

- Each new token's slot. Optional, so Week 5's runners don't need it.

#### File 3 of 4 (edit this file): `folio/model/runner.py`

The fourth runner.

**1. Imports** (lines 8–9)

```python
from folio.cache.paged import PagedKVPool
from folio.cache.paged_store import PagedCacheStore, slot_mapping
```

- The pool and the store…

**2. Imports from Track B** (lines 11–13)

```python
from folio.engine.block_allocator import BlockAllocator
from folio.engine.block_table import BlockTable
from folio.engine.blocks import BLOCK_SIZE
```

- …and B's allocator and block tables.

**3. Setup** (lines 109–136)

```python
class PagedRunner:
    """BatchedRunner's one forward pass per step, with every sequence's KV in one paged pool.

    Until B's block manager drives it (Week 7), the runner hands out blocks itself, from a
    BlockAllocator; seed shuffles the free list so tests use scattered blocks.
    """

    def __init__(
        self,
        model: Qwen2ForCausalLM,
        num_blocks: int = 256,
        block_size: int = BLOCK_SIZE,
        sampler: Sampler | None = None,
        seed: int | None = None,
    ) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        weight = model.model.embed_tokens.weight
        self.device = weight.device
        c = model.cfg
        self.pool = PagedKVPool(
            c.num_hidden_layers, num_blocks, block_size, c.num_key_value_heads, c.head_dim,
            weight.dtype, weight.device,
        )  # fmt: skip
        self.store = PagedCacheStore(self.pool)
        self.allocator = BlockAllocator(num_blocks, seed=seed)
        self.tables: dict[str, BlockTable] = {}
        self.block_size = block_size
```

- One pool for every request: `num_blocks × 16` tokens in total, instead of `max_len` reserved per request.
- Until Week 7 the runner hands out blocks itself from B's allocator; `seed` shuffles the free list so tests use scattered blocks.

**4. `execute`** (lines 138–158)

```python
    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        for seq in sched.seqs:  # make room for this step's tokens: a new block every 16 tokens
            table = self.tables.setdefault(seq.request_id, BlockTable(self.block_size))
            table.ensure_capacity(seq.num_tokens, self.allocator)
            seq.block_table = list(table.blocks)
        batch = build_packed_batch(sched, self.device)
        slots = slot_mapping(
            [s.block_table for s in sched.seqs],
            batch.positions.tolist(),
            batch.meta.query_lens.tolist(),
            self.block_size,
        )
        batch.meta.slot_mapping = torch.tensor(slots, dtype=torch.int64, device=self.device)
        self.store.block_tables = {
            s.request_id: torch.tensor(s.block_table, dtype=torch.int64, device=self.device)
            for s in sched.seqs
        }
        request_ids = [s.request_id for s in sched.seqs]
        logits = self.model.forward_packed(batch, self.store, request_ids)
        return self.sampler.sample(logits, [s.sampling_params for s in sched.seqs], request_ids)
```

- Grow each sequence's table to hold its tokens: one more block every 16 tokens.
- Build the packed batch as on Friday, then its slot mapping, then each request's table as a tensor.
- The same `forward_packed` call as `BatchedRunner`: only the store is different.

**5. `free`** (lines 160–165)

```python
    def free(self, seq: Sequence) -> None:
        table = self.tables.pop(seq.request_id, None)
        if table is not None:
            table.release(self.allocator)  # the blocks go back to the pool for the next request
        seq.block_table = []
        self.sampler.free(seq.request_id)
```

- The blocks go back to the free list for the next request.

#### File 4 of 4 (edit this file): `folio/server/__main__.py`

`--runner paged`.

**1. Import** (lines 22–22)

```python
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner, PagedRunner
```

- Adds `PagedRunner`.

**2. The table** (lines 27–32)

```python
RUNNERS = {
    "nocache": NoCacheRunner,
    "cached": CachedRunner,
    "batched": BatchedRunner,
    "paged": PagedRunner,
}
```

- One entry per line now.

### Step 4: Test it (14 min)

#### File 1 of 2 (edit this file): `tests/conformance/test_runner_contract.py`

The paged runner joins the contract.

**1. Import** (lines 15–15)

```python
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner, PagedRunner
```

- Adds `PagedRunner`.

**2. One line** (lines 31–31)

```python
    "paged": lambda: PagedRunner(tiny_model(), num_blocks=64, seed=0),
```

- Scattered blocks (seed 0) in a 64-block pool.

#### File 2 of 2 (new file): `tests/model/test_paged_equals_contiguous.py`

The milestone: paged = contiguous.

**1. Setup** (lines 1–22)

```python
from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, PagedRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
PROMPTS = [[1, 2, 3], [4, 5, 6, 7, 8] * 4, [9], [10, 11] * 10]  # 3, 20, 1 and 20 tokens
MAX_TOKENS = [20, 15, 30, 12]


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- Four prompts of 3, 20, 1 and 20 tokens: some cross a block boundary during the prefill, all of them during decoding.

**2. `record_logits`** (lines 25–35)

```python
def record_logits(runner) -> list[torch.Tensor]:
    """Keep every step's logits by wrapping the model's forward_packed."""
    seen, original = [], runner.model.forward_packed

    def wrapped(*args, **kwargs):
        out = original(*args, **kwargs)
        seen.append(out)
        return out

    runner.model.forward_packed = wrapped
    return seen
```

- Wraps the model's `forward_packed` to keep every step's logits, so the test can compare more than tokens.

**3. `serve`** (lines 38–50)

```python
def serve(runner, prompts=PROMPTS, max_tokens=MAX_TOKENS, join_step=3) -> dict:
    """Three requests start; the fourth joins at step join_step, as under real traffic."""
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    params = [SamplingParams(temperature=0, max_tokens=m) for m in max_tokens]
    for i in range(len(prompts) - 1):
        engine.add_request(f"r{i}", prompts[i], params[i])
    step = 0
    while engine.has_unfinished() or step <= join_step:
        if step == join_step:
            engine.add_request(f"r{len(prompts) - 1}", prompts[-1], params[-1])
        engine.step()
        step += 1
    return {rid: seq.output_token_ids for rid, seq in engine.seqs.items()}
```

- Three requests start; the fourth joins at step 3, as under real traffic.

**4. Equal** (lines 53–60)

```python
def test_paged_equals_contiguous():
    model = tiny_model()
    contiguous, paged = BatchedRunner(model), PagedRunner(model, num_blocks=32, seed=7)
    a_logits, b_logits = record_logits(contiguous), record_logits(paged)
    assert serve(paged) == serve(contiguous)
    assert len(a_logits) == len(b_logits)
    for a, b in zip(a_logits, b_logits, strict=True):
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)
```

- Same tokens, and every step's logits within 10⁻⁵.

**5. Clean up** (lines 63–67)

```python
def test_blocks_are_scattered_and_returned():
    paged = PagedRunner(tiny_model(), num_blocks=32, seed=7)
    serve(paged)
    assert paged.allocator.num_free == 32 and paged.tables == {}
    paged.allocator.check()
```

- After the run every block is free again and the allocator's conservation check passes.

**6. The real model** (lines 70–88)

```python
@pytest.mark.model
def test_real_paged():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    def chat(question: str) -> list[int]:
        messages = [{"role": "user", "content": question}]
        return tok.encode(
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    prompts = [chat("What is a KV cache?"), chat("Name three prime numbers.")]
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    paged = serve(PagedRunner(model, num_blocks=64, seed=3), prompts, [32, 32], join_step=0)
    contiguous = serve(BatchedRunner(model), prompts, [32, 32], join_step=0)
    assert paged == contiguous
```

- Two chat prompts, 32 tokens each: paged equals contiguous on real Qwen.

**1. Run today's tests**

3 tests here plus the conformance suite, now with 5 runners.

```bash
pytest tests/model/test_paged_equals_contiguous.py tests/conformance -q
```

You should see:

```
24 passed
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

In `notes/a/W6D4.md`: trace one decode step through PagedRunner: which tensors are built, and what the store does in each layer.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/interfaces.py
  modified:   folio/model/runner.py
  modified:   folio/server/__main__.py
  modified:   tests/conformance/test_runner_contract.py
Untracked files:
  folio/cache/paged_store.py
  notes/a/W6D4.md
  tests/model/test_paged_equals_contiguous.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py folio/model/runner.py folio/server/__main__.py tests/conformance/test_runner_contract.py folio/cache/paged_store.py notes/a/W6D4.md tests/model/test_paged_equals_contiguous.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): PagedRunner: one forward pass with KV in a shared paged pool, equal to contiguous"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w6d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): PagedRunner: one forward pass with KV in a shared paged pool, equal to contiguous (A-W6-D4)" --body "Adds PagedCacheStore, AttnMetadata.slot_mapping and PagedRunner (--runner paged); paged == contiguous in tokens and logits, tiny and real model; added to the conformance suite."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which two AttnMetadata fields does the paged path use?**

slot_mapping (where each new token's K/V is written) and block_tables (which blocks to gather for each sequence), together with seq_lens.

**Q: Why must the write happen before the gather in each layer?**

The new token attends to all earlier tokens and to itself. If you gather before writing, its own key and value aren't in the gathered history, so its attention output is wrong.

**Q: What breaks if the runner's slot_mapping order doesn't match input_ids order?**

Each token's K/V is written into another token's slot: sequences get each other's keys, outputs diverge, and the paged == contiguous test fails.

**Q: Why test with shuffled block tables rather than [0, 1, 2, …]?**

Sequential tables make paged memory look contiguous, so bugs that ignore the table (e.g. using logical block numbers as physical ones) still pass. Shuffled tables expose them.

**Q: [Interview] How did you verify your paged KV-cache implementation?**

By equivalence with the contiguous implementation: the same requests through both runners must produce identical greedy tokens and near-identical logits, with deliberately shuffled block tables, staggered joins and lengths straddling block boundaries; plus a shared runner contract suite and unit tests that writes never touch other slots and gathers never return stale data.

Needs: A-W6-D3 (gather), B-W6-D3 (slots come from these tables)

Unblocks: A-W7-D1 (wire PagedRunner to B's block manager)

## A-W6-D5: Paged edge cases: block boundaries, reuse and block size

Week 6, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Hunt the off-by-one bugs paging invites: every prompt length around a block boundary, freed blocks being reused, interleaved tables and random workloads.

### Before you start

- The paged runner is merged.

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
git switch -c a/w6d5-work
```

You should see:

```
Switched to a new branch 'a/w6d5-work'
```

### Step 1: Understand the idea (7 min)

**The edges that matter:**
- **Lengths 15, 16, 17.** At 16 tokens the first block is exactly full; token 17 needs a new block. Off-by-one errors in "do I need a new block?" show up here and nowhere else. Test every prompt length in 1…33 and every decode step across the boundaries.
- **Block reuse.** When sequence A finishes, its blocks return to the free list and sequence B may get them immediately, full of A's old keys and values. Correct code only ever reads B's *written* slots (thanks to `seq_len` trimming). Test: run A, free it, run B on A's exact blocks, and check B's output equals B run on a fresh pool.
- **One-token prompts and max_tokens 1.** The smallest cases exercise prefill-only sequences and empty decode phases.
- **Shuffled and interleaved tables.** Two sequences whose blocks alternate in physical memory ([0, 2, 4] and [1, 3, 5]).

**Why block size 16?** vLLM §7.2 measures it: too small a block means more blocks per sequence, longer block tables and less efficient kernels (each block is a separate memory read); too large a block wastes more of the last block per sequence (internal fragmentation, up to block_size − 1 tokens). vLLM found 16 large enough to use the GPU efficiently and small enough to avoid significant internal fragmentation, and made it the default. Folio uses 16 for the same reason: with Qwen2.5-0.5B, the worst-case waste per sequence is 15 × 12,288 B ≈ 180 KiB.

**What real kernels do (§5.1).** vLLM fuses "reshape and block write" (your scatter) and "block read and attention" (your gather + attention) into single GPU kernels, so it never materializes the gathered copy. That's the difference between Folio's reference implementation and a production engine: same semantics, more memory traffic. It's a good interview talking point: you know exactly what you simplified and why.

**Property-style loop.** Rather than a handful of hand-picked cases, loop over seeds: random prompt lengths 1–40, random max_tokens 1–40, random shuffled tables, and assert paged == contiguous for every one. Twenty seeds catch more edge cases than twenty hand-written tests.

### Step 2: Read (10 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Sections 5.1 "Kernel-level Optimization" and 7.2 "Impact of Block Size".

Look for:

- The three fused kernels in §5.1 and what each avoids.
- §7.2's trade-off: small blocks hurt GPU efficiency, large blocks waste memory.
- The conclusion that block size 16 is the default.

### Step 3: Test it (30 min)

#### File 1 of 1 (new file): `tests/model/test_paged_edges.py`

56 cases that run in a few seconds.

**1. Imports** (lines 1–14)

```python
"""Paged == contiguous at every block boundary, after block reuse, and on random workloads."""

import random
from functools import lru_cache

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, PagedRunner
```

- The engine, both runners and the tiny model.

**2. One model for every case** (lines 17–22)

```python
@lru_cache(maxsize=1)
def tiny_model() -> Qwen2ForCausalLM:
    """Built once for the whole file: the 55 cases share it."""
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- `lru_cache` builds the tiny model once and hands the same one to all 56 cases.

**3. Helpers** (lines 25–40)

```python
def serve(runner, prompts: list[list[int]], max_tokens: list[int]) -> list[list[int]]:
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=8))
    for i, (prompt, m) in enumerate(zip(prompts, max_tokens, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    return [engine.seqs[f"r{i}"].output_token_ids for i in range(len(prompts))]


def run_paged(prompts, max_tokens, seed: int | None, runner: PagedRunner | None = None):
    runner = runner or PagedRunner(tiny_model(), num_blocks=64, seed=seed)
    return serve(runner, prompts, max_tokens)


def run_contiguous(prompts, max_tokens):
    return serve(BatchedRunner(tiny_model()), prompts, max_tokens)
```

- `run_paged` and `run_contiguous` serve the same requests with the two runners.

**4. Every length from 1 to 33** (lines 43–47)

```python
@pytest.mark.parametrize("n", range(1, 34))
def test_prompt_lengths(n):
    """Prompts ending just before, on and after the 16 and 32 boundaries; decode crosses more."""
    prompt = list(range(10, 10 + n))
    assert run_paged([prompt], [20], seed=n) == run_contiguous([prompt], [20])
```

- Prompts that end just before, on and just after the 16- and 32-token boundaries, each decoding 20 more tokens across further boundaries.

**5. Reused blocks** (lines 50–56)

```python
def test_block_reuse_reads_no_stale_data():
    a, b = list(range(1, 31)), list(range(100, 125))
    runner = PagedRunner(tiny_model(), num_blocks=3)  # exactly A's 3 blocks (30 + 18 tokens)
    run_paged([a], [18], seed=None, runner=runner)
    assert runner.allocator.num_free == 3  # A finished and gave its blocks back
    reused = run_paged([b], [20], seed=None, runner=runner)  # B must use A's old blocks
    assert reused == run_paged([b], [20], seed=None)  # same as B on a fresh pool
```

- A pool of exactly 3 blocks: B can only use A's old blocks, and must still match B on a fresh pool. This is the stale-data bug in real use.

**6. Interleaved tables** (lines 59–78)

```python
class TableRecorder(PagedRunner):
    """Remembers the longest block table each request had."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.seen: dict[str, list[int]] = {}

    def execute(self, sched):
        out = super().execute(sched)
        for s in sched.seqs:
            self.seen[s.request_id] = list(s.block_table)
        return out


def test_interleaved_tables():
    """Two one-token prompts growing in step take turns at the free list."""
    runner = TableRecorder(tiny_model(), num_blocks=8)
    prompts, max_tokens = [[5], [6]], [40, 40]
    assert run_paged(prompts, max_tokens, None, runner) == run_contiguous(prompts, max_tokens)
    assert runner.seen == {"r0": [0, 2, 4], "r1": [1, 3, 5]}
```

- Two one-token prompts grow together, so they take turns at the free list: tables [0, 2, 4] and [1, 3, 5]. Both still match.

**7. The smallest case** (lines 81–82)

```python
def test_one_token_everything():
    assert run_paged([[7]], [1], seed=0) == run_contiguous([[7]], [1])
```

- A one-token prompt and one output token.

**8. 20 random workloads** (lines 85–92)

```python
@pytest.mark.parametrize("seed", range(20))
def test_random_workloads(seed):
    rng = random.Random(seed)
    prompts = [
        [rng.randrange(256) for _ in range(rng.randint(1, 40))] for _ in range(rng.randint(1, 4))
    ]
    max_tokens = [rng.randint(1, 40) for _ in prompts]
    assert run_paged(prompts, max_tokens, seed=seed) == run_contiguous(prompts, max_tokens)
```

- 1 to 4 requests of random lengths, each seed reproducible.

**1. Run today's tests**

About 4 seconds.

```bash
pytest tests/model/test_paged_edges.py -q
```

You should see:

```
56 passed
```

### Step 4: Save and share your work (6 min)

**1. Write your notes**

In `notes/a/W6D5.md`: which of these tests you'd expect to catch an off-by-one in slots_for, and why.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/a/W6D5.md
  tests/model/test_paged_edges.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/a/W6D5.md tests/model/test_paged_edges.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(model): paged equals contiguous at block boundaries, on reused blocks and random workloads"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w6d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(model): paged equals contiguous at block boundaries, on reused blocks and random workloads (A-W6-D5)" --body "Adds tests/model/test_paged_edges.py: lengths 1-33, block reuse without stale data, interleaved tables, 20 random workloads."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: At which sequence length does a sequence first need a second block (block size 16)?**

17 tokens (positions 0–15 fill the first block; position 16 needs the second).

**Q: Why did vLLM pick block size 16?**

Smaller blocks mean more, smaller memory reads and longer block tables, which hurts kernel efficiency; larger blocks waste more of each sequence's last block. 16 was measured to be efficient while keeping internal fragmentation small, so it's the default.

**Q: Which bug does the block-reuse test catch that fresh-pool tests can't?**

Reading beyond seq_len (or untrimmed padding): on a fresh pool those slots are zeros and may barely change results, but reused blocks contain another sequence's real keys and values, so the leak changes outputs.

**Q: Worst-case KV memory wasted per sequence in Folio at FP16?**

15 slots × 12,288 B = 184,320 B ≈ 180 KiB.

**Q: [Interview] What are the trade-offs in choosing the KV block size for paged attention?**

Small blocks minimize internal fragmentation (waste in each sequence's last block) and allow finer-grained sharing, but increase block-table size and per-block overhead in kernels, reducing efficiency. Large blocks are efficient to read but waste up to block_size − 1 tokens per sequence. vLLM measured 16 as a good default; Folio uses it too.

Needs: A-W6-D4 (PagedRunner)

Unblocks: A-W6-D6 (Week 6 milestone)

## A-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

Week 6, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team.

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

### Step 5: Check yourself

**Q: What's the contract between Track B's block manager and Track A's paged runner?**

Every scheduled sequence's block_table lists physical blocks in logical order and covers all positions written this step; A computes slots and gathers from it and never allocates or frees.

**Q: Why does `pytest --lf` matter during integration weeks?**

After merging several PRs, a few tests may fail. --lf reruns only those, giving a fast loop while fixing, before the full suite confirms everything is green.

**Q: If B's tables lag one token behind A's writes, which test catches it first?**

FakeModelRunner(check_tables=True) in B's tests, and in Week 7 the paged runner's slot computation (IndexError on a position beyond the table).

**Q: Which Week 7 day first runs A's paged runner with B's real block tables?**

A-W7-D1 (with B-W6-D5's memory-aware scheduler), followed by the end-to-end token-match test on A-W7-D2.

Needs: A-W6-D5 (paged edge cases), B-W6-D5 (memory-aware scheduler), C-W6-D5 (goodput)

Unblocks: A-W7-D1 (Week 7 starts from v0.6)
