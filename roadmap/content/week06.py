"""Week 6 day pages: paged KV memory, the block manager, and the benchmark protocol."""

from common import integration_day
from week01 import CI_CHECKS
from week02 import run_tests

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W6-D1", "title": "Paged KV layout: one pool of blocks, and slot mapping",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Replace one big buffer per request with a single pool of 16-token blocks that every request shares, and compute where each token of a sequence lives in it.",
        "before": ["Week 5 is merged and tagged v0.5."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 16, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/cache/paged.py": {"purpose": "The pool. This week's later days add writing and reading.", "chunks": [
                ('"""', None, "Imports", ["The model config (for the shapes) and Week 1's `blocks_for_budget`."]),
                ("class PagedKVPool", "self.num_blocks, self.block_size", "The pool", [
                    "Shape `[layers, num_blocks, block_size, kv_heads, head_dim]`: one block is 16 consecutive token slots in every layer.",
                    "No block belongs to anyone yet. Which blocks a sequence owns is its **block table**, which B builds this week."]),
                ("@property^0", None, "`bytes_per_block` and `bytes`", [
                    "Keys and values (×2), every layer, 16 tokens, 2 heads of 64, 2 bytes each: 196,608 bytes for Qwen in FP16.",
                    "`element_size()` gives the bytes per number of the pool's dtype, so the same code works for FP32 and, in Week 8, INT8."]),
                ("def slots_for(", None, "`slots_for`: where a token lives", [
                    "Position p is in the sequence's logical block `p // 16`, at offset `p % 16`.",
                    "The block table turns the logical block into a physical one, so the slot is `table[p // 16] * 16 + p % 16`.",
                    "Example: table [7, 2, 9], position 37 → logical block 2 → physical block 9 → slot 9 × 16 + 5 = 149."]),
                ("def pool_for_budget(", None, "`pool_for_budget`", [
                    "Bytes per token for the pool's dtype, then Week 1's `blocks_for_budget` decides how many whole blocks fit.",
                    "Week 7 uses this to turn a `--memory` limit into a pool."]),
            ]},
            "tests/cache/test_paged_layout.py": {"step": "test", "purpose": "The worked example and the memory numbers.", "chunks": [
                ("import pytest", None, "Qwen's numbers", ["Written out in full so CI doesn't need the downloaded `config.json`."]),
                ("def test_slot_example", None, "The 37 → 149 example", ["Plus every slot of a 37-token prompt: 112–127, then 32–47, then 144–148."]),
                ("def test_pool_bytes", None, "The pool's size", ["On the `meta` device the tensors have shapes but no memory, so a real-size pool of 4,531 blocks (890,830,848 bytes) costs nothing to test."]),
                ("def test_pool_for_budget", None, "From a budget", ["890,982,656 bytes holds 4,531 whole blocks."]),
                ("def test_out_of_table", None, "A clear error", ["A position past the table names the block it needed."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_paged_layout.py", "4 passed"), CI_CHECKS],
        "notes": "draw the pool, a block table [7, 2, 9] and where positions 0, 16 and 37 land.",
        "pr_body": "Adds PagedKVPool (blocks × 16 slots, bytes_per_block), slots_for and pool_for_budget.",
        "check": "reuse",
    },
    {
        "id": "A-W6-D2", "title": "Write path: scattering K and V into slots",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Write a step's new keys and values into the pool, each token straight to its slot, with optional checks for bad slot lists.",
        "before": ["The pool layout is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 14, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/cache/paged.py": {"purpose": "The pool learns to write.", "chunks": [
                ("    def write(", "self.v[layer].view(-1, heads, head_dim)[slot_mapping]", "`write`", [
                    "`self.k[layer].view(-1, heads, head_dim)` sees that layer's blocks as one long row of `num_blocks × 16` slots. A view shares memory, so writing to it writes the pool.",
                    "`[slot_mapping] = k` is indexed assignment: token i goes to slot `slot_mapping[i]`, however scattered the slots are, in one operation.",
                    "`.to(self.k.dtype)` converts, because the model may compute in float32 while the pool stores float16.",
                    "`check=True` catches two tokens sharing a slot or a slot outside the pool. It's off by default because it would run on every layer of every step."]),
            ]},
            "tests/cache/test_paged_write.py": {"step": "test", "purpose": "Writes land where they should and nowhere else.", "chunks": [
                ("import pytest", None, "A small pool", ["2 layers, 8 blocks of 16: 128 slots per layer, filled with 7.0 so any stray write shows."]),
                ("def test_write_lands_in_slots", None, "Landing", ["Three tokens to slots 21, 5 and 70 read back exactly, in both layers."]),
                ("def test_other_slots_untouched", None, "Nothing else changes", ["Every other slot of that layer, and the whole other layer, is still 7.0."]),
                ("def test_bad_slots_rejected", None, "The checks", ["A repeated slot and slot 128 (one past the end) are refused."]),
                ("def test_view_not_copy", None, "A view", ["The view's memory address is the pool's: no copy was made."]),
                ("def test_dtype_cast", None, "Conversion", ["float32 values written into a float16 pool arrive intact."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_paged_write.py", "5 passed"), CI_CHECKS],
        "notes": "why one indexed assignment is better than a Python loop over tokens.",
        "pr_body": "Adds PagedKVPool.write: one indexed scatter per layer through a view, dtype cast, optional slot checks.",
        "check": "reuse",
    },
    {
        "id": "A-W6-D3", "title": "Read path: gathering a sequence's blocks",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Read one sequence's keys and values back out of the pool in token order, and prove it gives exactly what a contiguous cache gives.",
        "before": ["The write path is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 12, "test_min": 20, "ship_min": 6,
        "files": {
            "folio/cache/paged.py": {"purpose": "The pool learns to read.", "chunks": [
                ("    def gather(", "return k, v", "`gather`", [
                    "`self.k[layer][block_table]` picks the sequence's blocks in table order: `[n_blocks, 16, heads, head_dim]`.",
                    "`reshape(-1, heads, head_dim)` lays them end to end as one row of tokens.",
                    "The last block is usually only partly filled, so `[:seq_len]` cuts off the unused slots, which may hold another sequence's old data."]),
            ]},
            "tests/cache/test_paged_read.py": {"step": "test", "purpose": "Paged reads equal contiguous reads, and never show stale data.", "chunks": [
                ("import torch", None, "Writing to both", ["The same random keys and values go into the pool (through a table) and into a Week 4 contiguous cache."]),
                ("def test_gather_equals_contiguous", None, "Same values", ["37 tokens through the scattered table [7, 2, 9]: `torch.equal`, not just close, in every layer."]),
                ("def test_no_stale_data", None, "No stale data", ["The pool starts full of 10⁹ (garbage). A 20-token sequence reads back none of it."]),
                ("def test_two_sequences_share_the_pool", None, "Sharing", ["Two sequences with different blocks each read back only their own data."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_paged_read.py", "3 passed"), CI_CHECKS],
        "notes": "what the [:seq_len] trim protects against, with an example.",
        "pr_body": "Adds PagedKVPool.gather (blocks in table order, trimmed); equal to ContiguousKVCache, no stale data.",
        "check": "reuse",
    },
    {
        "id": "A-W6-D4", "title": "Paged attention end to end: paged equals contiguous",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Put the pool behind the store interface the model already uses, build a PagedRunner, and prove it produces exactly the batched runner's tokens and logits.",
        "before": ["The read path is merged.", "B's `BlockAllocator` and `BlockTable` (B-W6-D2, D3) are merged: the runner uses them."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/interfaces.py": {"purpose": "The batch layout gains one optional field.", "chunks": [
                ("slot_mapping:", ".", "`slot_mapping`", ["Each new token's slot. Optional, so Week 5's runners don't need it."]),
            ]},
            "folio/cache/paged_store.py": {"purpose": "An adapter: the pool, with the same `write` and `read` as Week 5's `SeqCacheStore`, so the model code doesn't change at all.", "chunks": [
                ('"""', None, "Imports", ["The pool, `slots_for` and the batch layout."]),
                ("class PagedCacheStore", None, "`PagedCacheStore`", [
                    "`write` sends the whole packed row to its slots in one scatter per layer, whichever sequences the tokens belong to.",
                    "`read` gathers one request's blocks; the runner fills `block_tables` before each step."]),
                ("def slot_mapping(", None, "`slot_mapping`", ["Walks the packed row sequence by sequence, looking up each one's positions in its own table."]),
            ]},
            "folio/model/runner.py": {"purpose": "The fourth runner.", "chunks": [
                ("from folio.cache.paged import", "from folio.cache.paged_store import", "Imports", ["The pool and the store…"]),
                ("from folio.engine.block_allocator import", "from folio.engine.blocks import", "Imports from Track B", ["…and B's allocator and block tables."]),
                ("class PagedRunner", "self.block_size = block_size", "Setup", [
                    "One pool for every request: `num_blocks × 16` tokens in total, instead of `max_len` reserved per request.",
                    "Until Week 7 the runner hands out blocks itself from B's allocator; `seed` shuffles the free list so tests use scattered blocks."]),
                ("@torch.no_grad()^0", None, "`execute`", [
                    "Grow each sequence's table to hold its tokens: one more block every 16 tokens.",
                    "Build the packed batch as on Friday, then its slot mapping, then each request's table as a tensor.",
                    "The same `forward_packed` call as `BatchedRunner`: only the store is different."]),
                ("    def free(", None, "`free`", ["The blocks go back to the free list for the next request."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--runner paged`.", "chunks": [
                ("from folio.model.runner import", ".", "Import", ["Adds `PagedRunner`."]),
                ("RUNNERS = {", "=}", "The table", ["One entry per line now."]),
            ]},
            "tests/conformance/test_runner_contract.py": {"step": "test", "purpose": "The paged runner joins the contract.", "chunks": [
                ("from folio.model.runner import", ".", "Import", ["Adds `PagedRunner`."]),
                ('"paged":', ".", "One line", ["Scattered blocks (seed 0) in a 64-block pool."]),
            ]},
            "tests/model/test_paged_equals_contiguous.py": {"step": "test", "purpose": "The milestone: paged = contiguous.", "chunks": [
                ("from pathlib import Path", None, "Setup", ["Four prompts of 3, 20, 1 and 20 tokens: some cross a block boundary during the prefill, all of them during decoding."]),
                ("def record_logits(", None, "`record_logits`", ["Wraps the model's `forward_packed` to keep every step's logits, so the test can compare more than tokens."]),
                ("def serve(", None, "`serve`", ["Three requests start; the fourth joins at step 3, as under real traffic."]),
                ("def test_paged_equals_contiguous", None, "Equal", ["Same tokens, and every step's logits within 10⁻⁵."]),
                ("def test_blocks_are_scattered_and_returned", None, "Clean up", ["After the run every block is free again and the allocator's conservation check passes."]),
                ("@pytest.mark.model", None, "The real model", ["Two chat prompts, 32 tokens each: paged equals contiguous on real Qwen."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_paged_equals_contiguous.py tests/conformance", "24 passed", "3 tests here plus the conformance suite, now with 5 runners."), CI_CHECKS],
        "notes": "trace one decode step through PagedRunner: which tensors are built, and what the store does in each layer.",
        "pr_body": "Adds PagedCacheStore, AttnMetadata.slot_mapping and PagedRunner (--runner paged); paged == contiguous in tokens and logits, tiny and real model; added to the conformance suite.",
        "check": "reuse",
    },
    {
        "id": "A-W6-D5", "title": "Paged edge cases: block boundaries, reuse and block size",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Hunt the off-by-one bugs paging invites: every prompt length around a block boundary, freed blocks being reused, interleaved tables and random workloads.",
        "before": ["The paged runner is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 4, "test_min": 30, "ship_min": 6,
        "files": {
            "tests/model/test_paged_edges.py": {"step": "test", "purpose": "56 cases that run in a few seconds.", "chunks": [
                ('"""', None, "Imports", ["The engine, both runners and the tiny model."]),
                ("@lru_cache", None, "One model for every case", ["`lru_cache` builds the tiny model once and hands the same one to all 56 cases."]),
                ("def serve(", None, "Helpers", ["`run_paged` and `run_contiguous` serve the same requests with the two runners."]),
                ('@pytest.mark.parametrize("n"', None, "Every length from 1 to 33", ["Prompts that end just before, on and just after the 16- and 32-token boundaries, each decoding 20 more tokens across further boundaries."]),
                ("def test_block_reuse", None, "Reused blocks", ["A pool of exactly 3 blocks: B can only use A's old blocks, and must still match B on a fresh pool. This is the stale-data bug in real use."]),
                ("class TableRecorder", None, "Interleaved tables", ["Two one-token prompts grow together, so they take turns at the free list: tables [0, 2, 4] and [1, 3, 5]. Both still match."]),
                ("def test_one_token_everything", None, "The smallest case", ["A one-token prompt and one output token."]),
                ('@pytest.mark.parametrize("seed"', None, "20 random workloads", ["1 to 4 requests of random lengths, each seed reproducible."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_paged_edges.py", "56 passed", "About 4 seconds.")],
        "notes": "which of these tests you'd expect to catch an off-by-one in slots_for, and why.",
        "pr_body": "Adds tests/model/test_paged_edges.py: lengths 1-33, block reuse without stale data, interleaved tables, 20 random workloads.",
        "check": "reuse",
    },
]

# ============================================================ TRACK B
DAYS += [
    {
        "id": "B-W6-D1", "title": "Paging from first principles: how operating systems do it",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Write the block arithmetic the scheduler and the pool share, and explain in the design document how KV paging borrows from operating systems.",
        "before": ["Week 5 is merged and tagged v0.5.", "A's pool layout (A-W6-D1) is merged: you point its `slots_for` at your function."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/engine/blocks.py": {"purpose": "Four small functions every paging file uses.", "chunks": [
                ('"""', None, "Block size", ["16 tokens per block, vLLM's default: big enough to keep tables short, small enough to waste at most 15 slots per sequence."]),
                ("def num_blocks_for(", None, "`num_blocks_for`", ["Ceiling division in integers: `(n + 15) // 16`. 0 tokens need 0 blocks, 1 to 16 need 1, 17 needs 2."]),
                ("def logical_block(", None, "`logical_block` and `block_offset`", ["Which of the sequence's blocks a position is in, and where inside it."]),
                ("def slot(", None, "`slot`", ["The physical block's first slot plus the offset, with a clear error if the table is too short."]),
            ]},
            "folio/cache/paged.py": {"purpose": "One shared formula instead of two copies.", "chunks": [
                ("from folio.engine.blocks import", ".", "Import", ["Your `slot`."]),
                ("return [slot(", ".", "`slots_for` uses it", ["A's loop becomes one line. If the formula ever changes, it changes in one place."]),
            ]},
            "tests/engine/test_blocks.py": {"step": "test", "purpose": "The boundaries and the example.", "chunks": [
                ("import pytest", None, "Ceiling division", ["Seven cases around 16 and 32."]),
                ("def test_position_split", None, "Splitting a position", ["37 is block 2, offset 5."]),
                ("def test_slot_example", None, "The example", ["Table [7, 2, 9]: positions 37, 0 and 16 go to slots 149, 112 and 32."]),
                ("def test_slot_out_of_table", None, "Too short a table", ["Raises and says which block was needed."]),
            ]},
            "docs/design.md": {"purpose": "A new section: paged KV memory.", "chunks": [
                ("## Paged KV memory", None, "The OS comparison", [
                    "Each row maps an operating-system idea to Folio's: pages to blocks, page tables to block tables, the free list to the allocator.",
                    "The last paragraph matters as much as the table: no hardware translation, equal-sized blocks (so no fragmentation between them), and sequences only grow at the end."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_blocks.py tests/cache", "18 passed", "Your tests plus A's cache tests, which now use your function."), CI_CHECKS],
        "notes": "where the operating-system analogy breaks, in your own words.",
        "pr_body": "Adds folio/engine/blocks.py (num_blocks_for, logical_block, block_offset, slot), points slots_for at it, and adds the paging section to docs/design.md.",
        "check": "reuse",
    },
    {
        "id": "B-W6-D2", "title": "Fragmentation and the block allocator",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Build the free list that hands out and takes back block ids: all or nothing, with guards against freeing twice and a check that no block is ever lost.",
        "before": ["The block arithmetic is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/engine/block_allocator.py": {"purpose": "The free list.", "chunks": [
                ('"""', None, "Imports and the error", ["`OutOfBlocks` is its own exception type, so the scheduler can catch exactly this and nothing else."]),
                ("class BlockAllocator", "self._allocated: set[int] = set()", "Setup", [
                    "A `deque` of free ids (fast at both ends) and a `set` of allocated ones (fast membership checks).",
                    "`seed` shuffles the free list: tests use it to prove nothing assumes a sequence's blocks are next to each other."]),
                ("    def allocate(", None, "`allocate`: all or nothing", ["Checks first, then takes. A request for 4 blocks with 3 free takes none, so a failed admission leaves no half-allocated sequence behind."]),
                ("    def free(", None, "`free`", ["Freeing a block that isn't allocated is a bug (freed twice, or never handed out). It raises immediately instead of corrupting the free list."]),
                ("@property^0", None, "Counts", ["How many are free and how many are in use."]),
                ("    def check(", None, "`check`: conservation", ["Every block is free or allocated, never both, never neither. Tests call it after every operation."]),
            ]},
            "tests/engine/test_block_allocator.py": {"step": "test", "purpose": "The rules, and a random storm.", "chunks": [
                ("import random", None, "Running out", ["10 blocks: all 10 can be taken; the 11th raises; nothing is free."]),
                ("def test_all_or_nothing", None, "All or nothing", ["Asking for 4 of 3 takes none."]),
                ("def test_double_free", None, "Guards", ["Freeing twice, and freeing an id that never existed, both raise."]),
                ("def test_seed_shuffles", None, "Shuffling", ["A seed changes the order, and the same seed gives the same order."]),
                ("def test_random_storm", None, "1,000 random operations", ["Random allocations and frees with `check()` after each, and no block ever held by two owners."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_block_allocator.py", "6 passed"), CI_CHECKS],
        "notes": "why fixed-size blocks need no merging of neighbouring free blocks, unlike malloc.",
        "pr_body": "Adds BlockAllocator (deque free list, all-or-nothing allocate, double/foreign-free guards, seeded shuffle, conservation check) and OutOfBlocks.",
        "check": "reuse",
    },
    {
        "id": "B-W6-D3", "title": "Block tables: each sequence's map of its KV memory",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Give each sequence a block table that grows by one block exactly when its next token needs one, and gives everything back when it finishes.",
        "before": ["The allocator is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 14, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/engine/block_table.py": {"purpose": "One sequence's map.", "chunks": [
                ('"""', None, "Imports", ["The allocator and the block arithmetic."]),
                ("class BlockTable", None, "The table and its capacity", ["`blocks[i]` is the physical block holding logical block i. Capacity is 16 tokens per block."]),
                ("    def blocks_needed(", None, "Growing", [
                    "`blocks_needed`: how many more blocks `num_tokens` would need.",
                    "`ensure_capacity` takes them all at once from the allocator, or nothing, since `allocate` is all or nothing."]),
                ("    def needs_block_for_decode(", None, "The decode rule", [
                    "A decode step writes the newest token, at position `num_tokens − 1`. It needs a new block exactly when that position is past the capacity, i.e. `num_tokens > capacity`.",
                    "With 3 blocks (48 slots): 48 tokens fit; the 49th needs a 4th block."]),
                ("    def slots(", None, "`slots` and `release`", ["`slots` lists the slots of a range of positions; `release` returns every block."]),
            ]},
            "tests/engine/test_block_table.py": {"step": "test", "purpose": "Settle the off-by-one once.", "chunks": [
                ("from folio.engine.block_allocator import", None, "A prompt", ["37 tokens take blocks 0, 1, 2 (a fresh allocator hands them out in order); capacity 48."]),
                ("def test_slots_with_table", None, "Slots", ["The 37 → 149 example again, through the table."]),
                ("def test_decode_rule", None, "The rule", ["48 tokens: no new block. 49: a new one."]),
                ("def test_growth", None, "Growing token by token", ["From 30 to 50 tokens, blocks are added exactly at 33 and 49."]),
                ("def test_release", None, "Giving back", ["Everything returns and the allocator's check passes."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_block_table.py", "5 passed"), CI_CHECKS],
        "notes": "walk a sequence from 30 to 50 tokens: at which counts does it get a block, and why?",
        "pr_body": "Adds BlockTable (capacity, blocks_needed, all-or-nothing ensure_capacity, the decode rule, slots, release).",
        "check": "reuse",
    },
    {
        "id": "B-W6-D4", "title": "The BlockManager: can_allocate, can_append and running out of memory",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Build the object that owns KV memory for the scheduler: can this request start, can this sequence take another step, and what happens when memory runs out.",
        "before": ["Block tables are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/engine/block_manager.py": {"purpose": "One allocator, one table per running request.", "chunks": [
                ('"""', None, "Imports", ["The allocator, block tables and `Sequence`."]),
                ("class BlockManager", "self.tables: dict", "Setup and the watermark", [
                    "The watermark keeps a few blocks (1% of the pool, rounded up) free when admitting newcomers, so sequences already running can still grow. vLLM does the same."]),
                ("    def can_allocate(", None, "`can_allocate`", ["Would the prompt's blocks fit and still leave the watermark free?"]),
                ("    def allocate(", None, "`allocate`", ["Blocks for the whole prompt. `seq.block_table` mirrors them so the runner can read them in Week 7."]),
                ("    def can_append(", None, "`can_append`", ["Only a sequence whose last block is full needs a free block for its next step."]),
                ("    def may_append(", None, "`may_append`", ["Adds the block if needed. If the allocator raises, nothing has changed: `ensure_capacity` is all or nothing."]),
                ("    def free(", None, "`free`", ["Returns the blocks. `pop(..., None)` makes a second call harmless (a request aborted just as it finished), while the allocator still catches real double frees."]),
                ("@property^0", None, "`num_free_blocks` and exports", ["`__all__` lets the scheduler import `OutOfBlocks` from here."]),
            ]},
            "tests/engine/test_block_manager.py": {"step": "test", "purpose": "A 6-block pool, filled up.", "chunks": [
                ("import pytest", None, "A helper", ["A running sequence with an n-token prompt."]),
                ("def test_can_allocate_with_watermark", None, "The watermark", ["With 1 block reserved, 80 tokens (5 blocks) fit and 81 (6 blocks) don't."]),
                ("def test_may_append_exhaustion", None, "Running out cleanly", ["A sequence filling all 6 blocks reaches token 97: no free block, `may_append` raises, and its table is exactly as before."]),
                ("def test_append_within_block_needs_nothing", None, "Mid-block", ["A token that fits in the last block needs nothing."]),
                ("def test_free_restores", None, "Freeing", ["Three sequences freed: all 6 blocks back."]),
                ("def test_free_twice_is_noop", None, "Freeing twice", ["The second call does nothing."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_block_manager.py", "5 passed"), CI_CHECKS],
        "notes": "what the watermark protects against, with a concrete example.",
        "pr_body": "Adds BlockManager (watermarked can_allocate, allocate, can_append, may_append, idempotent free) over BlockAllocator and BlockTable.",
        "check": "reuse",
    },
    {
        "id": "B-W6-D5", "title": "Putting the block manager inside the scheduler",
        "time": {"learn_min": 10, "build_min": 42},
        "goal": "Make the continuous scheduler respect KV memory: newcomers start only when their blocks fit, every decode step reserves room first, and finished requests give their blocks back.",
        "before": ["The block manager is merged."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "code_min": 20, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "The continuous scheduler gets an optional block manager.", "chunks": [
                ("from folio.engine.block_manager import", ".", "Import", ["The manager and its error."]),
                ("With a block_manager, requests", "blocks fit, and every decode step", "Docstring", ["What changes with memory limits."]),
                ("block_manager: BlockManager | None = None,", ".", "The parameter", ["`None` keeps every earlier test unchanged: memory isn't limited."]),
                ("self.block_manager = block_manager", ".", "Storing it", ["Kept for `schedule` and `finish`."]),
                ("self._reserve_decode_blocks()", ".", "Before a decode step", ["Make room for every running sequence's next token first."]),
                ("bm = self.block_manager^0", "return False  # wait until", "Admission needs memory", [
                    "If the first waiting request's prompt doesn't fit, nobody starts this step: they wait until a running request finishes.",
                    "If nothing is running, nothing will ever free memory, so waiting would hang forever: raise instead. (Week 7 rejects such requests up front.)"]),
                ("if self.block_manager is not None:^0", "self.block_manager.allocate(", "Allocating on admission", ["First come, first served: if the head of the queue doesn't fit, the scheduler stops there instead of letting smaller requests overtake it."]),
                ("    def _reserve_decode_blocks(", None, "`_reserve_decode_blocks`", [
                    "Checks every running sequence before changing any, so a failure leaves all tables as they were.",
                    "Running out mid-decode raises `OutOfBlocks` for now. Week 7 adds preemption: pausing a request to free its blocks."]),
                ("if self.block_manager is not None:^0", "self.block_manager.free(seq)", "Freeing on finish", ["The engine already calls `finish` when a request ends or is aborted, so freeing blocks needs no engine change."]),
            ]},
            "folio/engine/fake_runner.py": {"purpose": "The fake model can check block tables.", "chunks": [
                ("check_tables: bool = False,", "block_size: int = 16,", "Two options", ["Off by default."]),
                ("self.check_tables = check_tables", "self.block_size = block_size", "Storing them", ["Kept for `execute`."]),
                ("if self.check_tables:", "=)", "The check", ["Every scheduled sequence must have enough slots for all its tokens, or a real runner would write past its blocks."]),
            ]},
            "tests/engine/test_memory_aware.py": {"step": "test", "purpose": "Memory limits, end to end with the fake model.", "chunks": [
                ("import pytest", None, "Helpers", ["An engine with a block manager (no watermark) and the checking fake runner; `run` reports the most requests ever running at once."]),
                ("def test_big_pool_all_complete_and_blocks_return", None, "A big pool", ["Week 4's workload completes, every table always covered its tokens, and all 200 blocks return."]),
                ("def test_memory_limits_concurrency", None, "Memory limits concurrency", ["64-token prompts take 4 blocks each; in 10 blocks at most 2 run at once even though 8 slots are free."]),
                ("def test_out_of_blocks_is_clean", None, "Running dry", ["Two sequences each need a second block at token 17 and none is free: `OutOfBlocks`, with every table unchanged."]),
                ("def test_too_big_to_ever_fit", None, "Can never fit", ["A 100-token prompt in a 2-block pool raises at once instead of waiting forever."]),
            ]},
        },
        "test_run": [run_tests("tests/engine", "182 passed", "Every engine test: the old ones show nothing changed without a block manager."), CI_CHECKS],
        "notes": "why the scheduler stops at the first request that doesn't fit, rather than skipping to a smaller one.",
        "pr_body": "ContinuousScheduler(block_manager=...): memory-gated FCFS admission, all-or-nothing decode reservation, blocks freed on finish/abort; FakeModelRunner(check_tables=True).",
        "check": "reuse",
    },
]

# ============================================================ TRACK C
DAYS += [
    {
        "id": "C-W6-D1", "title": "Benchmark methodology: active benchmarking and a written protocol",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Write down the rules every official number follows, add repeats to the benchmark, and record the exact commit in every results file.",
        "before": ["Week 5 is merged and tagged v0.5."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 24, "test_min": 10, "ship_min": 6,
        "files": {
            "docs/benchmarking.md": {"purpose": "The protocol. A and B review it, so the whole team agrees on what counts as a result.", "chunks": [
                ("# Folio benchmark protocol", "## Rules", "Official vs informal", ["One sentence that decides what may appear in the README and on the resume."]),
                ("1. **Hardware.**", "isn't reported.", "The 10 rules", [
                    "Each rule names the flag or file that enforces it, so following the protocol is checkable, not a matter of memory.",
                    "The ones people skip most: one change at a time (3), open-loop arrivals (6), warm-up (7) and repeats (8)."]),
                ("## Pre-run checklist", None, "The checklist", ["Six things to confirm before pressing enter. The last one (know what you expect) is what turns a surprising number into an investigation instead of a headline."]),
                ("## Watching a run", None, "Active benchmarking", ["What to watch while a run is going and what each signal means. A benchmark you didn't watch is a number you can't explain."]),
            ]},
            "folio/bench/env.py": {"purpose": "Which code produced a number.", "chunks": [
                ("=import subprocess", ".", "Import", ["To run `git`."]),
                ("def git_commit(", None, "`git_commit`", [
                    "`git rev-parse HEAD` is the current commit; a non-empty `git status --porcelain` means uncommitted changes, marked `-dirty`.",
                    "Any failure (no git, not a repository, a hang past 5 seconds) gives `None` rather than stopping the benchmark."]),
            ]},
            "folio/bench/run.py": {"purpose": "Repeats and the commit.", "chunks": [
                ("from folio.bench.env import", ".", "Import", ["The new function."]),
                ('ap.add_argument("--repeats"', ".", "`--repeats`", ["Default 1, so existing commands behave as before."]),
                ('config["git_commit"]', "return paths[-1]", "The repeat loop", [
                    "The commit goes into the config shared by every repeat.",
                    "Each repeat sends the same payloads at the same times, so the only difference between them is noise. Files are named `<name>-r1.json`, `-r2`, …"]),
            ]},
            "tests/bench/test_repeats.py": {"step": "test", "purpose": "Repeats and the commit, against the in-process fake server.", "chunks": [
                ("import re", None, "A helper", ["Five synthetic requests at once against the fake app."]),
                ("def test_repeats_write_files", None, "Three files", ["`--repeats 3` writes `x-r1`, `x-r2`, `x-r3`, each with 5 completed."]),
                ("def test_git_commit_recorded", None, "The commit", ["40 hex characters, optionally `-dirty`, and the same as `git_commit()` gives."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_repeats.py", "2 passed"),
                     {"title": "Watch one run", "cmd": "python -m folio.server --device mps --runner batched\npython -m folio.bench.run --name protocol-check --n 20 --rate 1",
                      "explain": "While it runs, watch `curl -s localhost:8000/v1/engine/stats` and Activity Monitor (or `nvidia-smi` on Colab), as the protocol describes. Write what you saw in your notes; don't commit this result."},
                     CI_CHECKS],
        "notes": "what you saw while watching a run, and one thing in it that surprised you.",
        "pr_body": "Adds docs/benchmarking.md (10 rules, pre-run checklist, active benchmarking), bench.run --repeats, and config.git_commit in every results file.",
        "check": "reuse",
    },
    {
        "id": "C-W6-D2", "title": "Measuring memory: CUDA, MPS and process RSS",
        "time": {"learn_min": 10, "build_min": 42},
        "goal": "Measure the server's memory while a benchmark runs (GPU memory where there is one, process memory everywhere) and save the peak with every result.",
        "before": ["The protocol is merged."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "code_min": 24, "test_min": 12, "ship_min": 6,
        "files": {
            "pyproject.toml": {"purpose": "A new dependency.", "chunks": [
                ('"psutil",', ".", "`psutil`", ["Reads a process's memory on Linux, macOS and Windows alike."]),
            ]},
            "folio/bench/memory.py": {"purpose": "The monitor.", "chunks": [
                ('"""', None, "Imports", ["`threading` for the background sampler, `psutil` for RSS, `torch` for GPU memory."]),
                ("def detect_device(", None, "`detect_device`", ["CUDA, then Apple's MPS, then CPU."]),
                ("class MemoryMonitor", "self._thread: threading.Thread | None = None", "Setup", ["RSS (resident set size) is the memory the process actually occupies in RAM."]),
                ("    def _sample(", None, "Sampling in the background", [
                    "`_run` loops in its own thread, sampling every 50 ms and keeping the maximum.",
                    "`self._stop.wait(interval)` both sleeps and notices `stop()` at once, unlike `time.sleep`."]),
                ("    def start(", None, "`start` and `stop`", ["`daemon=True` means a forgotten thread can't keep the server process alive."]),
                ("    def reset(", None, "`reset`", ["Python doesn't always give freed memory back to the system, so the peak restarts at the current RSS, not 0. CUDA keeps its own exact peak, reset here too."]),
                ("    def snapshot(", None, "`snapshot`", [
                    "Always the device, RSS and peak RSS.",
                    "CUDA adds what tensors use now, what PyTorch has reserved from the driver, and the exact peak. MPS adds the two numbers Apple's backend reports."]),
            ]},
            "folio/server/app.py": {"purpose": "The server runs a monitor and serves it.", "chunks": [
                ("from folio.bench.memory import", ".", "Import", ["The monitor."]),
                ("app.state.memory.start()", ".", "Started with the server", ["In the lifespan, before the engine starts…"]),
                ("app.state.memory.stop()", ".", "Stopped with the server", ["…and stopped after it."]),
                ("app.state.memory = MemoryMonitor()", ".", "Created with the app", ["Stored on `app.state` like the engine."]),
                ('@app.get("/v1/engine/memory")', 'return app.state.memory.snapshot()', "`GET /v1/engine/memory`", ["The snapshot as JSON."]),
                ('@app.post("/v1/engine/memory/reset")', 'return app.state.memory.snapshot()', "`POST /v1/engine/memory/reset`", ["POST because it changes something: the start of the peak measurement."]),
            ]},
            "folio/bench/results.py": {"purpose": "Results files gain a `memory` section.", "chunks": [
                ("memory: dict | None = None,", ".", "The parameter", ["Optional, so old callers still work."]),
                ('"memory": memory or {},', ".", "Saved", ["Empty if the server doesn't report memory."]),
            ]},
            "folio/bench/run.py": {"purpose": "Each repeat resets the peak first and records it after.", "chunks": [
                ("server_memory(args.base_url, transport, reset=True)", ".", "Reset", ["So the peak belongs to this repeat only."]),
                ("memory = server_memory(args.base_url, transport)", ".", "Read", ["Right after the last request finishes."]),
                ("paths.append(write_results(", ".", "Saved", ["Passed to the results file."]),
                ("def server_memory(", None, "`server_memory`", ["One GET or POST; `{}` from a server without the endpoints."]),
            ]},
            "tests/bench/test_memory.py": {"step": "test", "purpose": "The monitor really sees memory.", "chunks": [
                ("import time", None, "100 MB", ["A 100 MB tensor raises the peak by at least 90 MB; after deleting it and resetting, the peak is lower."]),
                ("def test_memory_endpoints", None, "Endpoints", ["Both answer, with a known device and a peak."]),
                ("def test_results_have_memory", None, "In the results", ["A benchmark against the fake app saves a peak RSS."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_memory.py", "3 passed"),
                     {"title": "Reinstall", "cmd": 'uv pip install -e ".[dev]"', "explain": "Installs `psutil`. Do this before running the tests."},
                     CI_CHECKS],
        "notes": "why RSS may stay high after a big tensor is freed.",
        "pr_body": "Adds MemoryMonitor (RSS peak thread; CUDA and MPS numbers), GET /v1/engine/memory and POST /reset, and a memory section in every results file.",
        "check": "reuse",
    },
    {
        "id": "C-W6-D3", "title": "Repeats, variance and confidence intervals",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Turn repeated runs into a mean with a 95% confidence interval, flag noisy points, and draw error bars on the progression chart.",
        "before": ["Memory measurement is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/stats.py": {"purpose": "The statistics.", "chunks": [
                ('"""', None, "Constants", [
                    "`T95`: Student's t values. With only 3 repeats, the interval must be 4.3 standard errors wide, not the 1.96 you may remember: few samples mean more uncertainty.",
                    "The four headline metrics, and the 10% noise threshold from the protocol."]),
                ("def summarize_repeats(", None, "`summarize_repeats`", [
                    "Standard error is `stdev / √n`; the 95% interval is t × that. Worked example: [0.82, 0.88, 0.85] → 0.85 ± 0.0745.",
                    "One run has no spread, so no interval: `None`, never a misleading 0.",
                    "`cv` (stdev ÷ mean) compares spread across metrics of different sizes."]),
                ("def metric(", None, "`metric`", ["\"ttft_s.p99\" means `summary[\"ttft_s\"][\"p99\"]`."]),
                ("def aggregate_repeats(", None, "`aggregate_repeats`", ["Writes `<name>-agg.json`: each headline metric's summary, the config and environment of the runs, and `noisy` if any metric varies by more than 10%."]),
                ("def intervals_overlap(", None, "`intervals_overlap`", ["If two intervals don't overlap, the difference is real. If they do, you can't claim one setup is faster."]),
            ]},
            "folio/bench/run.py": {"purpose": "Repeats end with an aggregate.", "chunks": [
                ("from folio.bench.stats import", ".", "Import", ["The aggregator."]),
                ("if args.repeats == 1:", "return aggregate_repeats(", "Returning the aggregate", ["One run returns its results file, as before; several return the aggregate."]),
            ]},
            "folio/bench/plots.py": {"purpose": "Charts accept aggregates and draw error bars.", "chunks": [
                ("from folio.bench.stats import", ".", "Import", ["The aggregate format and `metric`."]),
                ('"""A results file, or an aggregate', "return doc if doc.get", "`load` accepts both", ["Checks the `schema` field to tell them apart."]),
                ("def value(", None, "`value`", ["A number and its error bar: mean ± ci95 from an aggregate, or the single value with no bar."]),
                ("throughput, tp_err = zip(", "right.bar_label(bars", "Error bars", ["`yerr` draws the bars, `capsize` the little caps. A single run gets a zero-height bar, i.e. none."]),
            ]},
            "tests/bench/test_bench_stats.py": {"step": "test", "purpose": "The worked example, the flag and the chart.", "chunks": [
                ("import json", None, "Imports", ["Results, plots, stats and the fake server."]),
                ("def test_ci_example", None, "The example", ["0.85 ± 4.303 × 0.03 ÷ √3."]),
                ("def test_single_value", None, "One value", ["No interval."]),
                ("def test_overlap", None, "Overlap", ["1.0 ± 0.1 overlaps 1.15 ± 0.1 but not 1.3 ± 0.1."]),
                ("def fake_run(", None, "Fake runs", ["Results files whose timings scale with `scale`."]),
                ("def test_noisy_flag", None, "The noisy flag", ["Runs within 2% of each other aren't noisy; 1.0, 1.5, 0.6 are."]),
                ("def test_repeats_write_aggregate_and_chart", None, "End to end", ["`--repeats 3` writes three files and an aggregate, and the chart draws from it with error bars."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_bench_stats.py", "5 passed"), CI_CHECKS],
        "notes": "why 3 repeats give a wide interval, and what you'd do if two setups' intervals overlap.",
        "pr_body": "Adds folio/bench/stats.py (t-based 95% CI, cv, aggregate files with a noisy flag, overlap), aggregates after --repeats, and error bars in the progression chart.",
        "check": "reuse",
    },
    {
        "id": "C-W6-D4", "title": "Official runs on Colab/Kaggle: the benchmark notebook",
        "time": {"learn_min": 10, "build_min": 45},
        "goal": "Write the notebook that produces official numbers on a T4, make sweeps resumable after a disconnect, and document how to run it.",
        "before": ["Confidence intervals are merged.", "A Google account for Colab (or a Kaggle account)."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "code_min": 22, "test_min": 18, "ship_min": 5,
        "files": {
            "notebooks/colab_benchmark.py": {"purpose": "The notebook, stored as a Python file so Git diffs stay readable. `# %%` lines start cells.", "chunks": [
                ("# %% [markdown]", None, "Introduction", ["What it does and how to open it. jupytext converts between this file and a real notebook."]),
                ("# %% Parameters", None, "Parameters", ["The only cell you edit: which commit, how the server starts, the rates, how many requests and repeats."]),
                ("# %% 1. Check the GPU", None, "1. The GPU", ["`sh` runs a shell command and stops on failure. The notebook refuses to continue on anything but a T4 (rule 1)."]),
                ("# %% 2. Get the code", None, "2. The code", ["Clones, checks out the exact commit, installs."]),
                ("# %% 3. Model weights", None, "3. Data", ["Week 1's scripts: weights, datasets, preprocessing."]),
                ("# %% 4. Start the server", None, "4. The server", ["Started in the background with its log in `results/`, then polled until `/health` answers (up to 3 minutes)."]),
                ("# %% 5. Mount Drive", None, "5. The sweep", [
                    "Colab can disconnect at any time, so results are copied to Google Drive after every repeat.",
                    "`--skip-existing` makes a rerun continue where the last one stopped."]),
                ("# %% 6. Record the GPU state", None, "6. Context", ["`nvidia-smi` output and the server's memory, saved next to the results."]),
                ("# %% 7. Stop the server", None, "7. Finish", ["Stops the server and copies one last time."]),
            ]},
            "folio/bench/sweep.py": {"purpose": "Resumable sweeps.", "chunks": [
                ("\"--skip-existing\"^1", "=)", "`--skip-existing`", ["A flag, off by default."]),
                ("existing = out / f", "continue", "Skipping done rates", ["A rate whose results file exists is listed in the index but not run again."]),
            ]},
            "pyproject.toml": {"purpose": "Notebook cells import where they're used.", "chunks": [
                ("[tool.ruff.lint.per-file-ignores]", '"notebooks/*.py"', "A lint exception", ["Only for `notebooks/`: rule E402 (imports at the top) doesn't fit cells."]),
            ]},
            "docs/benchmarking.md": {"purpose": "How to make an official run.", "chunks": [
                ("## Official runs", None, "Official runs", ["Five steps, from tagging the commit to the PR with the results."]),
            ]},
            "tests/bench/test_sweep.py": {"step": "test", "purpose": "Resuming works.", "chunks": [
                ("def test_skip_existing", None, "`test_skip_existing`", ["Delete the last rate's file as if Colab had disconnected; the rerun leaves the others untouched (same modification time) and runs only the missing one."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_sweep.py", "4 passed"),
                     {"title": "Try the notebook on Colab", "cmd": "pip install jupytext\njupytext --to ipynb notebooks/colab_benchmark.py",
                      "explain": "Upload the `.ipynb` to Colab, choose a T4 runtime, set `COMMIT` to your branch, `N = 20` and `RATES = \"0.5,1\"`, and run every cell. Check results appear in Drive. Don't commit these practice results; official runs start next week."},
                     CI_CHECKS],
        "notes": "anything that went wrong on Colab and how you fixed it.",
        "pr_body": "Adds notebooks/colab_benchmark.py (T4 check, install, server, resumable sweep with Drive copies), sweep --skip-existing, and the Official runs section of the protocol.",
        "check": "reuse",
    },
    {
        "id": "C-W6-D5", "title": "Goodput and SLO attainment",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Measure what users care about: the share of requests meeting latency targets, and goodput, the highest request rate at which 90% still do.",
        "before": ["The notebook is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/bench/slo.py": {"purpose": "Attainment and goodput.", "chunks": [
                ('"""', None, "The idea", ["An SLO here is a TTFT limit and a TPOT limit. Goodput (from the DistServe paper) is the highest rate where enough requests meet both."]),
                ("def attains(", None, "`attains`", ["Failed requests always miss. A one-token reply has no TPOT, so only its TTFT counts."]),
                ("def slo_attainment(", None, "`slo_attainment`", ["The share of requests that met both limits."]),
                ("def goodput_from_sweep(", None, "`goodput_from_sweep`", [
                    "Finds where attainment drops below the goal and interpolates linearly between the last passing and first failing rate.",
                    "Example: 95% at 1 req/s and 70% at 2 req/s cross 90% at 1 + 0.05 ÷ 0.25 = 1.2 req/s.",
                    "If every rate passes, the highest rate is only a lower bound; if the lowest fails, `None`."]),
            ]},
            "folio/bench/results.py": {"purpose": "Summaries can include attainment.", "chunks": [
                ("from folio.bench.slo import", ".", "Import", ["The attainment function."]),
                ("slo: tuple[float, float] | None = None,", ".", "The parameter", ["(TTFT limit, TPOT limit) in seconds."]),
                ("summary = summarize(records, duration_s)", "=}", "Adding it to the summary", ["Under `summary.slo`, with the limits used, so the number can't be separated from what it measured."]),
                ('"summary": summary,', ".", "Saving it", ["The extended summary goes into the file."]),
            ]},
            "folio/bench/run.py": {"purpose": "Two new options.", "chunks": [
                ('ap.add_argument("--ttft-slo"', 'ap.add_argument("--tpot-slo"', "`--ttft-slo` and `--tpot-slo`", ["Both are needed for attainment."]),
                ("slo = (args.ttft_slo", ".", "The pair", ["`None` unless both are given."]),
                ("paths.append(", "=)", "Passed on", ["To every results file."]),
            ]},
            "folio/bench/sweep.py": {"purpose": "Sweeps report goodput.", "chunks": [
                ("from folio.bench.slo import", ".", "Import", ["The goodput function."]),
                ('ap.add_argument("--ttft-slo"', 'ap.add_argument("--slo-goal"', "Options", ["The limits, and the share of requests that must meet them (90%)."]),
                ("slo = bool(", ".", "SLOs on?", ["Only when both limits are given."]),
                ('+ (["--ttft-slo"', ".", "Passed to each run", ["So every rate's results file has its attainment."]),
                ("if slo:", "index[\"goodput_lower_bound\"]", "Goodput in the index", ["Attainment per rate, goodput, and whether it's only a lower bound."]),
            ]},
            "tests/bench/test_slo.py": {"step": "test", "purpose": "The rules and the worked example.", "chunks": [
                ("import json", None, "A helper", ["A record with a given TTFT and TPOT."]),
                ("def test_attains", None, "`attains`", ["Pass; first token too late; tokens too slow; failed; one token judged on TTFT."]),
                ("def test_attainment_fraction", None, "A fraction", ["3 of 4 → 0.75."]),
                ("def test_goodput_interpolated", None, "The example", ["1.2 req/s."]),
                ("def test_goodput_none", None, "Never passes", ["`None`."]),
                ("def test_goodput_all_pass", None, "Always passes", ["The highest rate."]),
                ("def test_sweep_index_has_goodput", None, "In a sweep", ["The fake server meets generous limits at every rate: goodput 4, marked as a lower bound."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_slo.py", "6 passed"), CI_CHECKS],
        "notes": "why goodput is a better headline number than raw throughput.",
        "pr_body": "Adds folio/bench/slo.py (attainment, interpolated goodput), --ttft-slo/--tpot-slo in bench.run and the sweep, attainment in summaries and goodput in sweep indexes.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W6_TEACH = """About 6 minutes each.

- **A:** the pool's shape, the slot formula on the 37 → 149 example, and the paged = contiguous evidence (including block reuse).
- **B:** the OS comparison, the allocator's all-or-nothing rule, the decode growth rule (48 vs 49 tokens) and memory-gated admission.
- **C:** the 10 protocol rules, the confidence-interval example, and goodput on the 0.95 → 0.70 example."""
W6_REVIEW = "A reviews B's block manager, B reviews C's goodput code, C reviews A's PagedRunner."
W6_MILESTONE = "**Week 6 milestone:** paged attention gives exactly the contiguous cache's outputs; the allocator and block manager are tested under random load; the benchmark protocol is written and agreed."
for _t, _tag in (("A", None), ("B", None), ("C", "v0.6")):
    DAYS.append(integration_day(
        f"{_t}-W6-D6", "Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6",
        "Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team." + (" Then tag v0.6." if _tag else ""),
        merge_note="Merge B's block arithmetic, allocator and block table before A's PagedRunner, and C's PRs in day order (they all touch folio/bench/run.py).",
        teach=W6_TEACH, review=W6_REVIEW, milestone=W6_MILESTONE, tag=_tag))
