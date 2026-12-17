# Track B, week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Days: B-W6-D1 Paging from first principles: how operating systems do it, B-W6-D2 Fragmentation and the block allocator, B-W6-D3 Block tables: each sequence's map of its KV memory, B-W6-D4 The BlockManager: can_allocate, can_append and running out of memory, B-W6-D5 Putting the block manager inside the scheduler, B-W6-D6 Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

## B-W6-D1: Paging from first principles: how operating systems do it

Week 6, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Write the block arithmetic the scheduler and the pool share, and explain in the design document how KV paging borrows from operating systems.

### Before you start

- Week 5 is merged and tagged v0.5.
- A's pool layout (A-W6-D1) is merged: you point its `slots_for` at your function.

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
git switch -c b/w6d1-work
```

You should see:

```
Switched to a new branch 'b/w6d1-work'
```

### Step 1: Understand the idea (8 min)

**The OS problem.** Each program wants a large, contiguous address space; physical memory is shared, limited and fragmented. Paging solves it by chopping both into fixed-size pieces:
- the **virtual address space** is split into *pages* (e.g. 4 KiB);
- **physical memory** is split into *frames* of the same size;
- a per-process **page table** maps virtual page number (VPN) → physical frame number (PFN).

**Address translation.** A virtual address splits into `VPN = address // page_size` and `offset = address % page_size`. The physical address is `page_table[VPN] × page_size + offset`. OSTEP §18.1 works through it with a tiny 64-byte address space and 16-byte pages.

**Folio's mapping, term by term:**

| OS | Folio | Example |
|---|---|---|
| process | sequence (request) | request r42 |
| virtual address | token position | 37 |
| page size | block size | 16 tokens |
| virtual page number | logical block = pos // 16 | 2 |
| offset | pos % 16 | 5 |
| page table | block table | [7, 2, 9] |
| physical frame | physical KV block | 9 |
| physical address | slot = 9 × 16 + 5 | 149 |
| free frame list | block allocator's free list | (B-W6-D2) |

**Why this works so well for KV caches.** Like processes, sequences grow unpredictably and need memory only as they go. Any free block serves any sequence, so there's no external fragmentation, and the only waste is the unused tail of each sequence's last block.

**Where the analogy ends.** OS page tables live in memory and need hardware (TLBs) to be fast (OSTEP §18.2–18.4). Folio's block tables are small Python lists passed to the runner each step. And Folio never needs to translate on every memory access; it computes slot mappings once per step.

**Today's build.** Pure functions in `folio/engine/blocks.py` (number of blocks for n tokens, logical block, offset, slot) plus the mapping table above in `docs/design.md`. These functions are shared with Track A's `slots_for`: one definition of the arithmetic.

### Step 2: Read (15 min)

Read: [Operating Systems: Three Easy Pieces, Chapter 18 "Paging: Introduction"](https://pages.cs.wisc.edu/~remzi/OSTEP/vm-paging.pdf) by Remzi and Andrea Arpaci-Dusseau (article, checked 2026-11-29)

Sections 18.1 "A Simple Example And Overview", 18.2 "Where Are Page Tables Stored?" and 18.3 "What's Actually In The Page Table?".

Look for:

- The 64-byte address space example and the translation of one address step by step.
- Why fixed-size pages avoid external fragmentation.
- What a page-table entry holds besides the frame number (valid bit, etc.).

### Step 3: Write the code (18 min)

#### File 1 of 3 (edit this file): `docs/design.md`

A new section: paged KV memory.

**1. The OS comparison** (lines 125–144)

```markdown
## Paged KV memory

### Paging, borrowed from operating systems

The KV cache is managed the way an operating system manages RAM (vLLM's PagedAttention paper
makes the same comparison):

| Operating system | Folio |
|---|---|
| Physical memory, cut into pages | The KV pool, cut into blocks of 16 tokens |
| A process | A sequence (one request) |
| A virtual page | A logical block: positions 0-15 are block 0, 16-31 block 1, ... |
| The page table | The block table: logical block i lives in physical block `table[i]` |
| The free list of pages | `BlockAllocator`'s free list |
| Allocating on demand when memory is touched | Adding a block when a sequence's next token needs one |
| Swapping pages to disk | Preemption: recompute or swap a sequence's KV (Week 7) |

Where the analogy ends: there is no hardware doing the translation (Folio computes each
token's slot itself, `slot = table[pos // 16] * 16 + pos % 16`), every block is the same size
so there is no fragmentation between blocks, and a sequence only ever grows at its end.
```

- Each row maps an operating-system idea to Folio's: pages to blocks, page tables to block tables, the free list to the allocator.
- The last paragraph matters as much as the table: no hardware translation, equal-sized blocks (so no fragmentation between them), and sequences only grow at the end.

#### File 2 of 3 (edit this file): `folio/cache/paged.py`

One shared formula instead of two copies.

**1. Import** (lines 7–7)

```python
from folio.engine.blocks import slot
```

- Your `slot`.

**2. `slots_for` uses it** (lines 47–47)

```python
    return [slot(block_table, p, block_size) for p in positions]
```

- A's loop becomes one line. If the formula ever changes, it changes in one place.

#### File 3 of 3 (new file): `folio/engine/blocks.py`

Four small functions every paging file uses.

**1. Block size** (lines 1–5)

```python
"""Block arithmetic shared by the scheduler (Track B) and the paged pool (Track A)."""

from __future__ import annotations

BLOCK_SIZE = 16  # tokens per KV block, as in vLLM
```

- 16 tokens per block, vLLM's default: big enough to keep tables short, small enough to waste at most 15 slots per sequence.

**2. `num_blocks_for`** (lines 8–10)

```python
def num_blocks_for(num_tokens: int, block_size: int = BLOCK_SIZE) -> int:
    """Blocks needed to hold num_tokens: a ceiling division, done in integers."""
    return (num_tokens + block_size - 1) // block_size
```

- Ceiling division in integers: `(n + 15) // 16`. 0 tokens need 0 blocks, 1 to 16 need 1, 17 needs 2.

**3. `logical_block` and `block_offset`** (lines 13–20)

```python
def logical_block(pos: int, block_size: int = BLOCK_SIZE) -> int:
    """Which of its blocks a sequence keeps position pos in: 0 for 0-15, 1 for 16-31, ..."""
    return pos // block_size


def block_offset(pos: int, block_size: int = BLOCK_SIZE) -> int:
    """Where in that block: 0 to block_size - 1."""
    return pos % block_size
```

- Which of the sequence's blocks a position is in, and where inside it.

**4. `slot`** (lines 23–30)

```python
def slot(block_table: list[int], pos: int, block_size: int = BLOCK_SIZE) -> int:
    """A position's place in the pool: its physical block's first slot plus the offset."""
    logical = logical_block(pos, block_size)
    if logical >= len(block_table):
        raise IndexError(
            f"position {pos} needs block {logical}, but the table has {len(block_table)}"
        )
    return block_table[logical] * block_size + block_offset(pos, block_size)
```

- The physical block's first slot plus the offset, with a clear error if the table is too short.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/engine/test_blocks.py`

The boundaries and the example.

**1. Ceiling division** (lines 1–10)

```python
import pytest

from folio.engine.blocks import block_offset, logical_block, num_blocks_for, slot


@pytest.mark.parametrize(
    ("tokens", "blocks"), [(0, 0), (1, 1), (16, 1), (17, 2), (32, 2), (33, 3), (37, 3)]
)
def test_num_blocks_for(tokens, blocks):
    assert num_blocks_for(tokens) == blocks
```

- Seven cases around 16 and 32.

**2. Splitting a position** (lines 13–14)

```python
def test_position_split():
    assert (logical_block(37), block_offset(37)) == (2, 5)
```

- 37 is block 2, offset 5.

**3. The example** (lines 17–20)

```python
def test_slot_example():
    assert slot([7, 2, 9], 37) == 149
    assert slot([7, 2, 9], 0) == 112
    assert slot([7, 2, 9], 16) == 32
```

- Table [7, 2, 9]: positions 37, 0 and 16 go to slots 149, 112 and 32.

**4. Too short a table** (lines 23–25)

```python
def test_slot_out_of_table():
    with pytest.raises(IndexError, match="needs block 1"):
        slot([7], 16)
```

- Raises and says which block was needed.

**1. Run today's tests**

Your tests plus A's cache tests, which now use your function.

```bash
pytest tests/engine/test_blocks.py tests/cache -q
```

You should see:

```
18 passed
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

In `notes/b/W6D1.md`: where the operating-system analogy breaks, in your own words.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
  modified:   folio/cache/paged.py
Untracked files:
  folio/engine/blocks.py
  notes/b/W6D1.md
  tests/engine/test_blocks.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md folio/cache/paged.py folio/engine/blocks.py notes/b/W6D1.md tests/engine/test_blocks.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): block arithmetic for paged KV memory; the paging design notes"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w6d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): block arithmetic for paged KV memory; the paging design notes (B-W6-D1)" --body "Adds folio/engine/blocks.py (num_blocks_for, logical_block, block_offset, slot), points slots_for at it, and adds the paging section to docs/design.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Map 'page table', 'frame' and 'offset' to Folio's terms.**

Page table → block table; frame → physical KV block; offset → position % 16.

**Q: Why do fixed-size blocks eliminate external fragmentation?**

Every free block can serve any sequence's next 16 tokens, so free memory is never 'too fragmented' to use: there's no need for a contiguous run of blocks.

**Q: What breaks if num_blocks_for uses floor division?**

A sequence of 17 tokens would get only 1 block; token 17 has no slot, so writing its K/V fails (or, worse, lands in a block the sequence doesn't own).

**Q: A sequence has 100 tokens. How many blocks, and how many slots are wasted?**

⌈100 / 16⌉ = 7 blocks = 112 slots, so 12 wasted.

**Q: [Interview] How does PagedAttention relate to operating-system virtual memory?**

Sequences are like processes, token positions like virtual addresses, KV blocks like physical frames and block tables like page tables: a position maps to (logical block, offset), the table gives the physical block, and the slot is block × block size + offset. As with paging, fixed-size blocks remove external fragmentation and allocate memory on demand.

Needs: B-W5-D6 (Week 5 engine)

Unblocks: A-W6-D1 (shared slot arithmetic), B-W6-D2 (block allocator)

## B-W6-D2: Fragmentation and the block allocator

Week 6, day 2 · Must · learn 15 min, build 38 min

**Today's goal:** Build the free list that hands out and takes back block ids: all or nothing, with guards against freeing twice and a check that no block is ever lost.

### Before you start

- The block arithmetic is merged.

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
git switch -c b/w6d2-work
```

You should see:

```
Switched to a new branch 'b/w6d2-work'
```

### Step 1: Understand the idea (7 min)

**Fragmentation, precisely** (OSTEP Chapter 17):
- **External fragmentation:** free memory exists but is split into pieces too small for a request. General-purpose allocators (malloc) fight it with splitting, coalescing and placement strategies (best fit, first fit, …).
- **Internal fragmentation:** an allocation is bigger than what's used inside it.

Fixed-size blocks remove external fragmentation by construction: every block is interchangeable, so any free block satisfies any request for one block. What's left is internal fragmentation in each sequence's last block (≤ 15 token slots). That's why Folio's allocator can be far simpler than malloc: no splitting, no coalescing, no placement strategy.

**The free list.** OSTEP §17.2 describes free lists: track free chunks so allocation is fast. For fixed-size blocks, a free list is just a collection of free block ids:

```
free = deque(range(num_blocks))
allocate(n):  if len(free) < n: raise OutOfBlocks   (all-or-nothing)
              return [free.popleft() for _ in range(n)]
free(ids):    free.extend(ids)
```

**All-or-nothing.** If a request needs 3 blocks and only 2 are free, allocate none. Partial allocations are how leaks and deadlocks start (a sequence holding blocks it can't use while waiting for more).

**Invariants, enforced:**
- no double free: freeing a block that's already free raises (track an `allocated` set);
- no foreign free: freeing an id that was never allocated raises;
- conservation: `num_free + num_allocated == num_blocks`, always.

The engine's tests will call a `check()` method after every step that asserts conservation. In Week 7, "memory never exceeds the cap" reduces to exactly this invariant: if the allocator never hands out more blocks than exist, the cap holds.

**Order.** Popping from the left and appending freed blocks on the right recycles the least-recently freed block first. Order doesn't affect correctness (A-W6-D5's tests prove any block can serve any sequence), only which physical blocks end up adjacent.

### Step 2: Read (15 min)

Read: [Operating Systems: Three Easy Pieces, Chapter 17 "Free-Space Management"](https://pages.cs.wisc.edu/~remzi/OSTEP/vm-freespace.pdf) by Remzi and Andrea Arpaci-Dusseau (article, checked 2026-11-29)

The chapter introduction and sections 17.1 "Assumptions", 17.2 "Low-level Mechanisms" (splitting, coalescing, the free list) and 17.3 "Basic Strategies".

Look for:

- The definitions of external and internal fragmentation in the introduction.
- How a free list is embedded and manipulated (17.2).
- Why fixed-size units (mentioned around segregated lists / slab ideas) make allocation simple.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/engine/block_allocator.py`

The free list.

**1. Imports and the error** (lines 1–10)

```python
"""A free list of fixed-size KV blocks."""

from __future__ import annotations

import random
from collections import deque


class OutOfBlocks(Exception):
    """Raised when a request needs more blocks than are free."""
```

- `OutOfBlocks` is its own exception type, so the scheduler can catch exactly this and nothing else.

**2. Setup** (lines 13–27)

```python
class BlockAllocator:
    """Hands out block ids 0 .. num_blocks - 1 and takes them back.

    Every block is the same size, so any free block is as good as any other: no searching,
    no splitting and no merging, unlike malloc. seed shuffles the free list, which tests use
    to prove nothing depends on a sequence's blocks being next to each other.
    """

    def __init__(self, num_blocks: int, seed: int | None = None) -> None:
        self.num_blocks = num_blocks
        ids = list(range(num_blocks))
        if seed is not None:
            random.Random(seed).shuffle(ids)
        self._free: deque[int] = deque(ids)
        self._allocated: set[int] = set()
```

- A `deque` of free ids (fast at both ends) and a `set` of allocated ones (fast membership checks).
- `seed` shuffles the free list: tests use it to prove nothing assumes a sequence's blocks are next to each other.

**3. `allocate`: all or nothing** (lines 29–35)

```python
    def allocate(self, n: int) -> list[int]:
        """n block ids, or OutOfBlocks with nothing taken (all or nothing)."""
        if n > len(self._free):
            raise OutOfBlocks(f"need {n} blocks, {len(self._free)} free")
        ids = [self._free.popleft() for _ in range(n)]
        self._allocated.update(ids)
        return ids
```

- Checks first, then takes. A request for 4 blocks with 3 free takes none, so a failed admission leaves no half-allocated sequence behind.

**4. `free`** (lines 37–42)

```python
    def free(self, ids: list[int]) -> None:
        for b in ids:
            if b not in self._allocated:  # freeing twice, or a block that was never handed out
                raise ValueError(f"block {b} is not allocated")
            self._allocated.remove(b)
            self._free.append(b)
```

- Freeing a block that isn't allocated is a bug (freed twice, or never handed out). It raises immediately instead of corrupting the free list.

**5. Counts** (lines 44–50)

```python
    @property
    def num_free(self) -> int:
        return len(self._free)

    @property
    def num_allocated(self) -> int:
        return len(self._allocated)
```

- How many are free and how many are in use.

**6. `check`: conservation** (lines 52–57)

```python
    def check(self) -> None:
        """Every block is either free or allocated, never both and never neither."""
        free = set(self._free)
        assert len(free) == len(self._free), "a block is on the free list twice"
        assert not (free & self._allocated), "a block is both free and allocated"
        assert len(free) + len(self._allocated) == self.num_blocks, "a block went missing"
```

- Every block is free or allocated, never both, never neither. Tests call it after every operation.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/engine/test_block_allocator.py`

The rules, and a random storm.

**1. Running out** (lines 1–13)

```python
import random

import pytest

from folio.engine.block_allocator import BlockAllocator, OutOfBlocks


def test_allocate_all_then_out():
    a = BlockAllocator(10)
    assert sorted(a.allocate(10)) == list(range(10))
    with pytest.raises(OutOfBlocks):
        a.allocate(1)
    assert a.num_free == 0
```

- 10 blocks: all 10 can be taken; the 11th raises; nothing is free.

**2. All or nothing** (lines 16–20)

```python
def test_all_or_nothing():
    a = BlockAllocator(3)
    with pytest.raises(OutOfBlocks):
        a.allocate(4)
    assert a.num_free == 3 and a.num_allocated == 0
```

- Asking for 4 of 3 takes none.

**3. Guards** (lines 23–33)

```python
def test_double_free():
    a = BlockAllocator(10)
    (b,) = a.allocate(1)
    a.free([b])
    with pytest.raises(ValueError, match="not allocated"):
        a.free([b])


def test_foreign_free():
    with pytest.raises(ValueError):
        BlockAllocator(10).free([999])
```

- Freeing twice, and freeing an id that never existed, both raise.

**4. Shuffling** (lines 36–38)

```python
def test_seed_shuffles():
    assert BlockAllocator(16, seed=1).allocate(16) != list(range(16))
    assert BlockAllocator(16, seed=1).allocate(16) == BlockAllocator(16, seed=1).allocate(16)
```

- A seed changes the order, and the same seed gives the same order.

**5. 1,000 random operations** (lines 41–54)

```python
def test_random_storm():
    rng, a, held = random.Random(0), BlockAllocator(64), []
    for _ in range(1000):
        if held and rng.random() < 0.5:
            ids = held.pop(rng.randrange(len(held)))
            a.free(ids)
        else:
            try:
                held.append(a.allocate(rng.randint(1, 8)))
            except OutOfBlocks:
                pass
        a.check()
        everything = [b for ids in held for b in ids]
        assert len(everything) == len(set(everything)) == a.num_allocated  # no block held twice
```

- Random allocations and frees with `check()` after each, and no block ever held by two owners.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_block_allocator.py -q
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

In `notes/b/W6D2.md`: why fixed-size blocks need no merging of neighbouring free blocks, unlike malloc.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/block_allocator.py
  notes/b/W6D2.md
  tests/engine/test_block_allocator.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/block_allocator.py notes/b/W6D2.md tests/engine/test_block_allocator.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): an all-or-nothing block allocator with a conservation check"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w6d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): an all-or-nothing block allocator with a conservation check (B-W6-D2)" --body "Adds BlockAllocator (deque free list, all-or-nothing allocate, double/foreign-free guards, seeded shuffle, conservation check) and OutOfBlocks."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which kind of fragmentation remains with fixed-size blocks?**

Internal fragmentation: unused slots in each sequence's last block (up to 15 tokens).

**Q: Why must allocation be all-or-nothing?**

A sequence holding some blocks while waiting for more can't run and blocks others from using that memory. Partial allocations lead to leaks and deadlock-like states where several sequences each hold part of what they need.

**Q: What happens to the server if one finished request's blocks are never freed?**

Those blocks are lost until restart. Each leak shrinks capacity; over time the allocator runs out, and admission control rejects or delays every new request even though nothing is running.

**Q: 1,000 blocks; 600 allocated. A request needs 450. What happens?**

OutOfBlocks: 400 free < 450. Nothing is allocated; the scheduler must keep the request waiting (or preempt someone, from Week 7).

**Q: [Interview] How would you design the block allocator for a paged KV cache?**

A free list of fixed-size block ids (e.g. a deque) plus a set of allocated ids. Allocation is all-or-nothing; freeing checks for double and foreign frees; an invariant (free + allocated = total, disjoint) is asserted in tests after every operation. Fixed-size blocks remove external fragmentation, so no splitting or coalescing is needed.

Needs: B-W6-D1 (block arithmetic)

Unblocks: B-W6-D3 (block tables allocate through it)

## B-W6-D3: Block tables: each sequence's map of its KV memory

Week 6, day 3 · Must · learn 15 min, build 38 min

**Today's goal:** Give each sequence a block table that grows by one block exactly when its next token needs one, and gives everything back when it finishes.

### Before you start

- The allocator is merged.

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
git switch -c b/w6d3-work
```

You should see:

```
Switched to a new branch 'b/w6d3-work'
```

### Step 1: Understand the idea (7 min)

**vLLM's KV cache manager (§4.2).** vLLM keeps, for each request, a *block table* mapping logical KV blocks (0, 1, 2, … in token order) to physical blocks, plus how many slots of each block are filled. New physical blocks are allocated only when needed, as the request generates tokens. That's on-demand allocation: memory follows actual use.

**Folio's BlockTable.**

```
table.blocks      = [7, 2, 9]     # physical ids in logical order (stored on Sequence.block_table)
table.num_tokens  = 37            # tokens with K/V stored
capacity          = 3 × 16 = 48 slots
```

Operations:
- `ensure_capacity(n, allocator)`: allocate blocks until capacity ≥ n tokens (all-or-nothing through the allocator). For a 37-token prompt: 3 blocks.
- `blocks_needed(n)`: how many *new* blocks reaching n tokens would take (used by admission checks before allocating anything).
- `slots(start, end)`: slots for positions start…end−1 (via B-W6-D1's `slot`). For a prefill: `slots(0, 37)`; for a decode at position 37: `slots(37, 38)` → `[149]`.
- `release(allocator)`: return all blocks.

**When does a decode step need a new block?** The token fed in a decode step sits at position `num_tokens − 1` (it was generated last step; its K/V is written this step). If that position equals the current capacity, a block is needed first. Positions run 0…n−1, so take the off-by-one slowly. At `num_tokens = 48` the fed token is at position 47, which fits (capacity 48). At `num_tokens = 49` it's at position 48, which needs block 4. So: **new block needed iff `num_tokens − 1 ≥ capacity`**, i.e. `num_tokens > capacity`.

**Where the table lives.** The physical ids go in `Sequence.block_table` (the field from Week 1), so the runner sees them via `sched.seqs`. The table object adds bookkeeping; the list is the contract with Track A.

### Step 2: Read (10 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 4.2 "KV Cache Manager".

Look for:

- The block table's columns: physical block number and number of filled positions.
- Why blocks are allocated only as tokens are generated.
- How the manager's design mirrors OS virtual memory.

### Step 3: Write the code (14 min)

#### File 1 of 1 (new file): `folio/engine/block_table.py`

One sequence's map.

**1. Imports** (lines 1–6)

```python
"""One sequence's block table: which physical block holds each of its logical blocks."""

from __future__ import annotations

from folio.engine.block_allocator import BlockAllocator
from folio.engine.blocks import BLOCK_SIZE, num_blocks_for, slot
```

- The allocator and the block arithmetic.

**2. The table and its capacity** (lines 9–17)

```python
class BlockTable:
    def __init__(self, block_size: int = BLOCK_SIZE) -> None:
        self.block_size = block_size
        self.blocks: list[int] = []  # blocks[i] is the physical id of logical block i

    @property
    def capacity(self) -> int:
        """Tokens the table can hold without another block."""
        return len(self.blocks) * self.block_size
```

- `blocks[i]` is the physical block holding logical block i. Capacity is 16 tokens per block.

**3. Growing** (lines 19–27)

```python
    def blocks_needed(self, num_tokens: int) -> int:
        """Extra blocks needed to hold num_tokens (0 if they already fit)."""
        return max(0, num_blocks_for(num_tokens, self.block_size) - len(self.blocks))

    def ensure_capacity(self, num_tokens: int, allocator: BlockAllocator) -> None:
        """Grow the table to hold num_tokens. All or nothing: on OutOfBlocks it is unchanged."""
        n = self.blocks_needed(num_tokens)
        if n:
            self.blocks += allocator.allocate(n)
```

- `blocks_needed`: how many more blocks `num_tokens` would need.
- `ensure_capacity` takes them all at once from the allocator, or nothing, since `allocate` is all or nothing.

**4. The decode rule** (lines 29–32)

```python
    def needs_block_for_decode(self, num_tokens: int) -> bool:
        """A decode step writes the newest token, at position num_tokens - 1. It needs a new
        block exactly when that position is past the table's capacity."""
        return num_tokens > self.capacity
```

- A decode step writes the newest token, at position `num_tokens − 1`. It needs a new block exactly when that position is past the capacity, i.e. `num_tokens > capacity`.
- With 3 blocks (48 slots): 48 tokens fit; the 49th needs a 4th block.

**5. `slots` and `release`** (lines 34–40)

```python
    def slots(self, start: int, end: int) -> list[int]:
        """Slots of positions start .. end - 1."""
        return [slot(self.blocks, p, self.block_size) for p in range(start, end)]

    def release(self, allocator: BlockAllocator) -> None:
        allocator.free(self.blocks)
        self.blocks = []
```

- `slots` lists the slots of a range of positions; `release` returns every block.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/engine/test_block_table.py`

Settle the off-by-one once.

**1. A prompt** (lines 1–8)

```python
from folio.engine.block_allocator import BlockAllocator
from folio.engine.block_table import BlockTable


def test_prompt_allocation():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(37, alloc)
    assert table.blocks == [0, 1, 2] and table.capacity == 48
```

- 37 tokens take blocks 0, 1, 2 (a fresh allocator hands them out in order); capacity 48.

**2. Slots** (lines 11–15)

```python
def test_slots_with_table():
    table = BlockTable()
    table.blocks = [7, 2, 9]
    assert table.slots(37, 38) == [149]
    assert table.slots(0, 3) == [112, 113, 114]
```

- The 37 → 149 example again, through the table.

**3. The rule** (lines 18–22)

```python
def test_decode_rule():
    table = BlockTable()
    table.blocks = [0, 1, 2]
    assert not table.needs_block_for_decode(48)  # position 47: the last slot of block 2
    assert table.needs_block_for_decode(49)  # position 48: the first slot of a 4th block
```

- 48 tokens: no new block. 49: a new one.

**4. Growing token by token** (lines 25–33)

```python
def test_growth():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(30, alloc)
    grew_at = []
    for n in range(31, 51):  # the sequence grows one token per decode step
        if table.needs_block_for_decode(n):
            table.ensure_capacity(n, alloc)
            grew_at.append(n)
    assert grew_at == [33, 49]
```

- From 30 to 50 tokens, blocks are added exactly at 33 and 49.

**5. Giving back** (lines 36–41)

```python
def test_release():
    table, alloc = BlockTable(), BlockAllocator(10)
    table.ensure_capacity(40, alloc)
    table.release(alloc)
    assert alloc.num_free == 10 and table.blocks == []
    alloc.check()
```

- Everything returns and the allocator's check passes.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_block_table.py -q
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

In `notes/b/W6D3.md`: walk a sequence from 30 to 50 tokens: at which counts does it get a block, and why?

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/block_table.py
  notes/b/W6D3.md
  tests/engine/test_block_table.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/block_table.py notes/b/W6D3.md tests/engine/test_block_table.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): per-sequence block tables with the decode growth rule"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w6d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): per-sequence block tables with the decode growth rule (B-W6-D3)" --body "Adds BlockTable (capacity, blocks_needed, all-or-nothing ensure_capacity, the decode rule, slots, release)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Where are a sequence's physical block ids stored for Track A to read?**

In Sequence.block_table (a list of ints), which travels to the runner inside SchedulerOutput.seqs.

**Q: Why allocate blocks on demand instead of reserving max_tokens' worth at admission?**

Most requests stop well before max_tokens. Reserving up front recreates the contiguous cache's waste; on-demand allocation means memory tracks real usage, so more sequences fit.

**Q: What breaks if the decode rule were 'needs a block iff num_tokens >= capacity'?**

At 48 tokens with 48 slots it would allocate a block one step early: harmless for correctness but wasteful; the mirror mistake (num_tokens − 1 > capacity) would allocate a step late, leaving position 48 without a slot and crashing or corrupting the write.

**Q: A sequence grows from 1 to 100 tokens. At which token counts are blocks added?**

At 1, 17, 33, 49, 65, 81 and 97 tokens: 7 blocks in total.

**Q: [Interview] What does a KV cache manager track per request?**

A block table mapping the request's logical KV blocks (token order) to physical blocks in the shared pool, plus the number of filled slots. Blocks are allocated on demand as tokens are generated and all freed when the request finishes or is preempted. The runner turns the table into slot mappings (writes) and block-table tensors (reads).

Needs: A-W6-D1 (B's block tables produce the slots), B-W6-D2 (BlockAllocator)

Unblocks: A-W6-D4 (slots come from these tables), B-W6-D4 (BlockManager wraps allocator + tables)

## B-W6-D4: The BlockManager: can_allocate, can_append and running out of memory

Week 6, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Build the object that owns KV memory for the scheduler: can this request start, can this sequence take another step, and what happens when memory runs out.

### Before you start

- Block tables are merged.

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
git switch -c b/w6d4-work
```

You should see:

```
Switched to a new branch 'b/w6d4-work'
```

### Step 1: Understand the idea (7 min)

**Why memory management is the problem (vLLM §3).** The paper's §3 explains why KV memory, not compute, limits serving: the KV cache grows and shrinks unpredictably with each request, and existing systems reserved a contiguous chunk per request sized for the maximum length. Its profiling found that only **20.4%–38.2%** of KV memory in those systems held actual token states; the rest was reserved-but-unused space and fragmentation. Paging plus on-demand allocation is the fix, and the BlockManager is where Folio applies it.

**The BlockManager API (shape borrowed from nano-vllm):**

```
can_allocate(seq) -> bool     # enough free blocks for all of seq's current tokens (+ watermark)?
allocate(seq)                 # create its BlockTable, allocate, set seq.block_table
can_append(seq) -> bool       # if seq needs a new block for its next decode, is one free?
may_append(seq)               # allocate that block if needed (called before each decode step)
free(seq)                     # release all its blocks; clear seq.block_table
num_free_blocks, num_blocks
```

**The watermark.** Admitting a request that exactly fills memory means the very next decode step of *anyone* may find no free block. Keep a small reserve: `can_allocate` requires `free − needed ≥ watermark` (e.g. 1% of blocks, at least 1). It reduces how often Week 7's preemption must kick in.

**Running out, on purpose.** What should happen when `can_append` is False for a running sequence? In Week 7 the answer is preemption. Today, make it explicit and safe: `may_append` raises `OutOfBlocks`, and nothing is half-updated. Tests drive a tiny pool (e.g. 6 blocks) into exhaustion and check that:
- `can_allocate` refuses a request that doesn't fit;
- `may_append` refuses cleanly when no block is free;
- after `free`, capacity returns exactly;
- allocator conservation (`check()`) holds after every operation.

**Abort and finish.** Both must call `free(seq)`. The engine's `runner.free` hook (B-W4-D3) gets a sibling: `block_manager.free(seq)`. Tests count frees per request: exactly one, whatever the exit path.

### Step 2: Read (12 min)

Read: [Efficient Memory Management for Large Language Model Serving with PagedAttention (SOSP '23)](https://arxiv.org/abs/2309.06180) by Woosuk Kwon et al. (paper, checked 2026-11-29)

Section 3 "Memory Challenges in LLM Serving" and 3.1 "Memory Management in Existing Systems" (including Figure 2).

Look for:

- Why the KV cache's size is unknown in advance.
- The three kinds of waste in existing systems: reserved, internal fragmentation, external fragmentation.
- Figure 2: only 20.4%–38.2% of KV memory used for actual tokens.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/engine/block_manager.py`

One allocator, one table per running request.

**1. Imports** (lines 1–10)

```python
"""The block manager owns KV memory: which sequence holds which blocks."""

from __future__ import annotations

import math

from folio.engine.block_allocator import BlockAllocator, OutOfBlocks
from folio.engine.block_table import BlockTable
from folio.engine.blocks import BLOCK_SIZE
from folio.interfaces import Sequence
```

- The allocator, block tables and `Sequence`.

**2. Setup and the watermark** (lines 13–25)

```python
class BlockManager:
    def __init__(
        self,
        num_blocks: int,
        block_size: int = BLOCK_SIZE,
        watermark: float = 0.01,
        seed: int | None = None,
    ) -> None:
        self.allocator = BlockAllocator(num_blocks, seed=seed)
        self.block_size = block_size
        # Keep a few blocks free when admitting, so running sequences can still grow.
        self.watermark_blocks = math.ceil(watermark * num_blocks)
        self.tables: dict[str, BlockTable] = {}
```

- The watermark keeps a few blocks (1% of the pool, rounded up) free when admitting newcomers, so sequences already running can still grow. vLLM does the same.

**3. `can_allocate`** (lines 27–30)

```python
    def can_allocate(self, seq: Sequence) -> bool:
        """Would the prompt fit and still leave the watermark free?"""
        needed = BlockTable(self.block_size).blocks_needed(seq.num_tokens)
        return self.allocator.num_free - needed >= self.watermark_blocks
```

- Would the prompt's blocks fit and still leave the watermark free?

**4. `allocate`** (lines 32–37)

```python
    def allocate(self, seq: Sequence) -> None:
        """Blocks for the whole prompt. seq.block_table mirrors them for the runner."""
        table = BlockTable(self.block_size)
        table.ensure_capacity(seq.num_tokens, self.allocator)  # raises OutOfBlocks if it can't
        self.tables[seq.request_id] = table
        seq.block_table = list(table.blocks)
```

- Blocks for the whole prompt. `seq.block_table` mirrors them so the runner can read them in Week 7.

**5. `can_append`** (lines 39–42)

```python
    def can_append(self, seq: Sequence) -> bool:
        """Can the sequence take its next decode step? Only a full last block needs a free one."""
        table = self.tables[seq.request_id]
        return not table.needs_block_for_decode(seq.num_tokens) or self.allocator.num_free >= 1
```

- Only a sequence whose last block is full needs a free block for its next step.

**6. `may_append`** (lines 44–49)

```python
    def may_append(self, seq: Sequence) -> None:
        """Add a block if this decode step's token needs one. Nothing changes on OutOfBlocks."""
        table = self.tables[seq.request_id]
        if table.needs_block_for_decode(seq.num_tokens):
            table.ensure_capacity(seq.num_tokens, self.allocator)
            seq.block_table = list(table.blocks)
```

- Adds the block if needed. If the allocator raises, nothing has changed: `ensure_capacity` is all or nothing.

**7. `free`** (lines 51–56)

```python
    def free(self, seq: Sequence) -> None:
        """Return the sequence's blocks. Safe to call twice: the second call does nothing."""
        table = self.tables.pop(seq.request_id, None)
        if table is not None:
            table.release(self.allocator)
        seq.block_table = []
```

- Returns the blocks. `pop(..., None)` makes a second call harmless (a request aborted just as it finished), while the allocator still catches real double frees.

**8. `num_free_blocks` and exports** (lines 58–63)

```python
    @property
    def num_free_blocks(self) -> int:
        return self.allocator.num_free


__all__ = ["BlockManager", "OutOfBlocks"]
```

- `__all__` lets the scheduler import `OutOfBlocks` from here.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/engine/test_block_manager.py`

A 6-block pool, filled up.

**1. A helper** (lines 1–10)

```python
import pytest

from folio.engine.block_manager import BlockManager, OutOfBlocks
from folio.interfaces import SamplingParams, Sequence, SequenceStatus


def seq(rid: str, n: int) -> Sequence:
    s = Sequence(rid, prompt_token_ids=list(range(n)), sampling_params=SamplingParams())
    s.set_status(SequenceStatus.RUNNING)  # only running sequences get tokens appended
    return s
```

- A running sequence with an n-token prompt.

**2. The watermark** (lines 13–17)

```python
def test_can_allocate_with_watermark():
    bm = BlockManager(6, watermark=0.01)  # ceil(0.06) = 1 block kept free
    assert bm.watermark_blocks == 1
    assert bm.can_allocate(seq("a", 80))  # 5 blocks: leaves 1 free
    assert not bm.can_allocate(seq("b", 81))  # 6 blocks: would leave 0
```

- With 1 block reserved, 80 tokens (5 blocks) fit and 81 (6 blocks) don't.

**3. Running out cleanly** (lines 20–30)

```python
def test_may_append_exhaustion():
    bm = BlockManager(6, watermark=0.0)
    full = seq("full", 96)  # exactly 6 blocks: the pool is now empty
    bm.allocate(full)
    full.append_token(1)  # 97 tokens: the next decode step needs a 7th block
    assert not bm.can_append(full)
    before = list(full.block_table)
    with pytest.raises(OutOfBlocks):
        bm.may_append(full)
    assert full.block_table == before and bm.tables["full"].blocks == before
    bm.allocator.check()
```

- A sequence filling all 6 blocks reaches token 97: no free block, `may_append` raises, and its table is exactly as before.

**4. Mid-block** (lines 33–40)

```python
def test_append_within_block_needs_nothing():
    bm = BlockManager(6, watermark=0.0)
    s = seq("a", 20)  # 2 blocks, room for 32 tokens
    bm.allocate(s)
    s.append_token(1)
    assert bm.can_append(s)
    bm.may_append(s)
    assert len(s.block_table) == 2
```

- A token that fits in the last block needs nothing.

**5. Freeing** (lines 43–52)

```python
def test_free_restores():
    bm = BlockManager(6, watermark=0.0)
    seqs = [seq(f"r{i}", 30) for i in range(3)]  # 2 blocks each
    for s in seqs:
        bm.allocate(s)
    assert bm.num_free_blocks == 0
    for s in seqs:
        bm.free(s)
    assert bm.num_free_blocks == 6 and all(s.block_table == [] for s in seqs)
    bm.allocator.check()
```

- Three sequences freed: all 6 blocks back.

**6. Freeing twice** (lines 55–62)

```python
def test_free_twice_is_noop():
    bm = BlockManager(6)
    s = seq("a", 10)
    bm.allocate(s)
    bm.free(s)
    bm.free(s)  # e.g. a request aborted just as it finished
    assert bm.num_free_blocks == 6
    bm.allocator.check()
```

- The second call does nothing.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_block_manager.py -q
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

In `notes/b/W6D4.md`: what the watermark protects against, with a concrete example.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/block_manager.py
  notes/b/W6D4.md
  tests/engine/test_block_manager.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/block_manager.py notes/b/W6D4.md tests/engine/test_block_manager.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): the BlockManager: admission and growth checks with a watermark"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w6d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): the BlockManager: admission and growth checks with a watermark (B-W6-D4)" --body "Adds BlockManager (watermarked can_allocate, allocate, can_append, may_append, idempotent free) over BlockAllocator and BlockTable."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What fraction of KV memory held real tokens in the pre-vLLM systems the paper profiled?**

Only 20.4%–38.2%; the rest was reserved, internally fragmented or externally fragmented.

**Q: Why keep a watermark of free blocks when admitting requests?**

Running sequences need new blocks as they grow. If admission uses every free block, the next decode step of any sequence may find none and force a preemption immediately. A small reserve makes that rarer.

**Q: What breaks if may_append updates seq.block_table before the allocator succeeds?**

On OutOfBlocks, the sequence's table would claim a block it doesn't own (or have a wrong length). The runner could compute slots into blocks owned by others: memory corruption.

**Q: Pool of 4,531 blocks, watermark 1%. How many blocks are reserved?**

ceil(45.31) = 46 blocks (≈ 9 MB at FP16).

**Q: [Interview] What happens in your engine when KV memory runs out?**

Admission control refuses to start requests that don't fit (with a free-block watermark for running sequences' growth). If a running sequence needs a new block and none is free, the block manager refuses cleanly without partial updates, and the scheduler preempts a sequence (Folio: recompute) to free blocks. Allocator invariants are asserted after every operation in tests.

Needs: B-W6-D3 (BlockTable)

Unblocks: B-W6-D5 (the scheduler uses the manager), B-W7-D2 (admission control builds on can_allocate)

## B-W6-D5: Putting the block manager inside the scheduler

Week 6, day 5 · Must · learn 10 min, build 42 min

**Today's goal:** Make the continuous scheduler respect KV memory: newcomers start only when their blocks fit, every decode step reserves room first, and finished requests give their blocks back.

### Before you start

- The block manager is merged.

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
git switch -c b/w6d5-work
```

You should see:

```
Switched to a new branch 'b/w6d5-work'
```

### Step 1: Understand the idea (5 min)

**What nano-vllm's BlockManager does** (today's reading): `can_allocate` / `allocate` at admission, `can_append` / `may_append` before each decode, `deallocate` when a sequence finishes. (It also hashes blocks for prefix caching; skip that part.) Folio's scheduler calls its manager at the same points.

**The continuous scheduler, now memory-aware:**

```
admission (prefill step):
    while waiting and slots free:
        seq = waiting[0]
        if not block_manager.can_allocate(seq): break     # wait for memory, keep FIFO order
        block_manager.allocate(seq); admit(seq)

decode step:
    for seq in running:
        if block_manager.can_append(seq): block_manager.may_append(seq)
        else: ???                                          # Week 7: preempt. Today: raise.

finish/abort (engine):
    block_manager.free(seq)                                # alongside runner.free(seq)
```

**Today's "???".** Until preemption lands, a decode that can't get a block raises a clear `OutOfBlocks`. Tests size pools so it doesn't happen except in one test that checks the error is raised cleanly. That keeps the failure visible instead of silently corrupting memory.

**Block tables in every step.** Because `allocate` and `may_append` update `seq.block_table`, every `SchedulerOutput.seqs` entry carries a table covering every position the runner will write this step. Add a step invariant: for each scheduled sequence, `capacity ≥ num_tokens` (the tokens whose K/V exist after this step).

**Make the fake runner check it.** Give `FakeModelRunner` an optional `check_tables=True` mode that asserts each sequence's table covers its positions, so the engine tests catch table bugs today, a week before the real paged runner exists.

**End state test.** Drain workload_8 through a memory-aware engine with a pool large enough for everything: every request completes, and afterwards `num_free_blocks == num_blocks`. Then a pool sized so only 2 requests fit at once: the scheduler admits 2, the rest wait for memory, and everyone still completes.

### Step 2: Read (10 min)

Read: [nano-vllm: engine/block_manager.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py#L26-L120) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `BlockManager` (lines 26–120): `__init__`, `_allocate_block`, `_deallocate_block`, `can_allocate`, `allocate`, `deallocate`, `can_append`, `may_append`. Skip `compute_hash` and `hash_blocks`.

Look for:

- What `can_append` checks and when `may_append` allocates a new block.
- How `deallocate` returns blocks (reference counts are for prefix sharing).
- Where the scheduler calls each method (compare with scheduler.py from Week 3).

### Step 3: Write the code (20 min)

#### File 1 of 2 (edit this file): `folio/engine/fake_runner.py`

The fake model can check block tables.

**1. Two options** (lines 20–21)

```python
        check_tables: bool = False,
        block_size: int = 16,
```

- Off by default.

**2. Storing them** (lines 29–30)

```python
        self.check_tables = check_tables  # assert each sequence's blocks cover its tokens
        self.block_size = block_size
```

- Kept for `execute`.

**3. The check** (lines 35–40)

```python
        if self.check_tables:
            for seq in sched.seqs:  # a real runner would write past its blocks here
                room = len(seq.block_table) * self.block_size
                assert room >= seq.num_tokens, (
                    f"{seq.request_id}: {seq.num_tokens} tokens, {room} slots"
                )
```

- Every scheduled sequence must have enough slots for all its tokens, or a real runner would write past its blocks.

#### File 2 of 2 (edit this file): `folio/engine/scheduler.py`

The continuous scheduler gets an optional block manager.

**1. Import** (lines 8–8)

```python
from folio.engine.block_manager import BlockManager, OutOfBlocks
```

- The manager and its error.

**2. Docstring** (lines 124–125)

```python
    With a block_manager, requests also need KV blocks: a newcomer starts only if its prompt's
    blocks fit, and every decode step first makes sure each running sequence has room.
```

- What changes with memory limits.

**3. The parameter** (lines 134–134)

```python
        block_manager: BlockManager | None = None,
```

- `None` keeps every earlier test unchanged: memory isn't limited.

**4. Storing it** (lines 143–143)

```python
        self.block_manager = block_manager  # None: memory is not limited (Weeks 3-5)
```

- Kept for `schedule` and `finish`.

**5. Before a decode step** (lines 158–158)

```python
            self._reserve_decode_blocks()
```

- Make room for every running sequence's next token first.

**6. Admission needs memory** (lines 173–177)

```python
        bm = self.block_manager
        if bm is not None and not bm.can_allocate(self.waiting[0]):
            if not self.running:  # nothing will ever finish and free memory for it
                raise OutOfBlocks(f"{self.waiting[0].request_id} needs more blocks than are free")
            return False  # wait until a running request finishes and frees its blocks
```

- If the first waiting request's prompt doesn't fit, nobody starts this step: they wait until a running request finishes.
- If nothing is running, nothing will ever free memory, so waiting would hang forever: raise instead. (Week 7 rejects such requests up front.)

**7. Allocating on admission** (lines 189–192)

```python
            if self.block_manager is not None:
                if not self.block_manager.can_allocate(self.waiting[0]):
                    break  # first come, first served: nobody overtakes the head of the queue
                self.block_manager.allocate(self.waiting[0])
```

- First come, first served: if the head of the queue doesn't fit, the scheduler stops there instead of letting smaller requests overtake it.

**8. `_reserve_decode_blocks`** (lines 200–215)

```python
    def _reserve_decode_blocks(self) -> None:
        """Give every running sequence room for this step's token, or change nothing."""
        bm = self.block_manager
        if bm is None:
            return
        short = [s.request_id for s in self.running if not bm.can_append(s)]
        if short:  # checked for everyone first, so a failure leaves every table as it was
            raise OutOfBlocks(f"no free block for {short}; preemption arrives in Week 7")
        for seq in self.running:
            bm.may_append(seq)

    def finish(self, seq: Sequence) -> None:
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
```

- Checks every running sequence before changing any, so a failure leaves all tables as they were.
- Running out mid-decode raises `OutOfBlocks` for now. Week 7 adds preemption: pausing a request to free its blocks.

**9. Freeing on finish** (lines 216–217)

```python
        if self.block_manager is not None:
            self.block_manager.free(seq)  # its blocks go back for the next request
```

- The engine already calls `finish` when a request ends or is aborted, so freeing blocks needs no engine change.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/engine/test_memory_aware.py`

Memory limits, end to end with the fake model.

**1. Helpers** (lines 1–23)

```python
import pytest

from folio.engine.block_manager import BlockManager, OutOfBlocks
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams


def make_engine(num_blocks: int, max_num_seqs: int = 8):
    bm = BlockManager(num_blocks, block_size=16, watermark=0.0)
    sched = ContinuousScheduler(max_num_seqs=max_num_seqs, block_manager=bm)
    runner = FakeModelRunner(vocab_size=256, check_tables=True)
    return LLMEngine(runner, scheduler=sched), bm, sched


def run(engine, sched) -> int:
    """Run to the end; return the most requests that were ever running at once."""
    most = 0
    while engine.has_unfinished():
        engine.step()
        most = max(most, len(sched.running))
    return most
```

- An engine with a block manager (no watermark) and the checking fake runner; `run` reports the most requests ever running at once.

**2. A big pool** (lines 26–34)

```python
def test_big_pool_all_complete_and_blocks_return(workload_8):
    engine, bm, sched = make_engine(num_blocks=200)
    for rid, prompt, params in workload_8:
        engine.add_request(rid, prompt, params)
    run(engine, sched)  # check_tables=True: every step's tables covered every token
    for rid, _, params in workload_8:
        assert engine.seqs[rid].num_output_tokens == params.max_tokens
    assert bm.num_free_blocks == 200
    bm.allocator.check()
```

- Week 4's workload completes, every table always covered its tokens, and all 200 blocks return.

**3. Memory limits concurrency** (lines 37–43)

```python
def test_memory_limits_concurrency():
    engine, bm, sched = make_engine(num_blocks=10)  # 64-token prompts take 4 blocks each
    for i in range(4):
        engine.add_request(f"r{i}", list(range(64)), SamplingParams(max_tokens=8))
    assert run(engine, sched) == 2  # a third prompt never fits next to two others
    assert all(s.num_output_tokens == 8 for s in engine.seqs.values())
    assert bm.num_free_blocks == 10
```

- 64-token prompts take 4 blocks each; in 10 blocks at most 2 run at once even though 8 slots are free.

**4. Running dry** (lines 46–53)

```python
def test_out_of_blocks_is_clean():
    engine, bm, sched = make_engine(num_blocks=2)
    for i in range(2):
        engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=40))
    with pytest.raises(OutOfBlocks, match="Week 7"):
        run(engine, sched)  # both need a second block at token 17, and none is free
    bm.allocator.check()
    assert [len(s.block_table) for s in sched.running] == [1, 1]  # nothing half-changed
```

- Two sequences each need a second block at token 17 and none is free: `OutOfBlocks`, with every table unchanged.

**5. Can never fit** (lines 56–60)

```python
def test_too_big_to_ever_fit():
    engine, _, sched = make_engine(num_blocks=2)
    engine.add_request("huge", list(range(100)), SamplingParams(max_tokens=1))
    with pytest.raises(OutOfBlocks, match="huge"):
        engine.step()
```

- A 100-token prompt in a 2-block pool raises at once instead of waiting forever.

**1. Run today's tests**

Every engine test: the old ones show nothing changed without a block manager.

```bash
pytest tests/engine -q
```

You should see:

```
182 passed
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

In `notes/b/W6D5.md`: why the scheduler stops at the first request that doesn't fit, rather than skipping to a smaller one.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/fake_runner.py
  modified:   folio/engine/scheduler.py
Untracked files:
  notes/b/W6D5.md
  tests/engine/test_memory_aware.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/fake_runner.py folio/engine/scheduler.py notes/b/W6D5.md tests/engine/test_memory_aware.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): the scheduler admits and decodes within KV block limits"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w6d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): the scheduler admits and decodes within KV block limits (B-W6-D5)" --body "ContinuousScheduler(block_manager=...): memory-gated FCFS admission, all-or-nothing decode reservation, blocks freed on finish/abort; FakeModelRunner(check_tables=True)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: At which three points does the scheduler/engine call the block manager?**

Admission (can_allocate + allocate), before each decode step (can_append + may_append), and finish/abort (free).

**Q: Why stop admission at the first waiting request that doesn't fit, instead of skipping to smaller ones?**

Skipping would let small requests repeatedly overtake a large one, starving it. FIFO admission with a stop keeps fairness; smarter policies (SJF with aging) come in Week 8.

**Q: What breaks if blocks are freed on finish but not on abort?**

Every disconnected client leaks its blocks; under real traffic capacity shrinks steadily until admission blocks everyone.

**Q: Pool of 10 blocks, watermark 0; requests need 4, 4 and 4 blocks over their lifetime. How many can run at once?**

Two (8 blocks); the third waits until one finishes and frees its 4.

**Q: [Interview] How does a continuous-batching scheduler integrate with a paged KV cache?**

Admission requires enough free blocks for the request's prompt (with a watermark); before every decode step, each running sequence reserves a new block if its next token crosses a block boundary; finished and aborted sequences free their blocks immediately. Block tables travel with the scheduled sequences so the runner can compute slot mappings. When a reservation fails, the scheduler preempts.

Needs: B-W6-D4 (BlockManager)

Unblocks: A-W7-D1 (the paged runner consumes these block tables), B-W7-D1 (memory budget sets num_blocks)

## B-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6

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

Unblocks: B-W7-D1 (Week 7 starts from v0.6)
