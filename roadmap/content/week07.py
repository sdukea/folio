"""Week 7 day pages: the memory cap. Paged engine end to end, admission and preemption, the
memory-cap experiment, a profiled speedup and an INT8 KV cache."""

from common import integration_day
from week01 import CI_CHECKS
from week02 import run_tests

MODEL_TESTS = {"title": "Run the real-model tests", "cmd": "pytest -q -m model",
               "explain": "Loads the downloaded Qwen weights. Slow on a laptop CPU (a few minutes), which is why CI runs them nightly instead of on every PR.",
               "expect": "... passed"}

A_W7_D1_MD = """**One number, two consumers.** The KV pool (A) and the [[block-allocator|block allocator]] inside Track B's BlockManager must agree on how many blocks exist. If the pool has 4,000 blocks and the allocator thinks there are 4,531, the scheduler hands out block ids past the end of the pool. So one factory computes `num_blocks` once and builds both:

```
num_blocks    = blocks_for_budget(kv_budget_bytes, kv_bytes_per_token(model))   # A-W1-D4
runner        = PagedRunner(model, num_blocks, allocate=False)                 # owns the pool
block_manager = BlockManager(num_blocks)                                       # owns the bookkeeping
scheduler     = ContinuousScheduler(block_manager=block_manager, ...)
engine        = LLMEngine(runner, scheduler=scheduler, tokenizer=tok)
```

**How nano-vllm does it** (today's reading). `allocate_kv_cache` measures free GPU memory after loading the model and a [[warmup|warm-up]], computes `block_bytes = 2 × layers × block_size × kv_heads × head_dim × itemsize`, divides the usable memory by it and allocates one tensor. Same formula as Folio's (196,608 bytes per block for Qwen2.5-0.5B in FP16); a different source for the budget: nano-vllm uses whatever memory is left, Folio uses an explicit cap (Track B's `--memory`, B-W7-D1).

**Division of labour, now enforced.**
- B allocates and frees blocks, and keeps `seq.block_table` covering every token before each step.
- A's runner only reads `seq.block_table` to build slot mappings and block tables. With `allocate=False` it has no allocator at all, and raises a clear error if a table is too short instead of writing out of bounds.
- `runner.free(seq)` releases only runner-side state (the sampler's random generator); block release is B's `block_manager.free`, which the engine already calls.

**Why keep `allocate=True` at all?** Week 6's tests and scripts use the runner on its own, without a scheduler. Keeping that mode (the default) means those tests still run unchanged, while the engine path uses B's block manager only.

**Server flag.** `--runner paged` now builds the whole stack above through the factory, with a KV budget in bytes. Tomorrow B replaces that flag with a real memory cap."""

A_W7_D5_MD = """**Representing numbers with fewer bits.** FP16 uses 16 bits per value: a sign, 5 exponent bits and 10 mantissa bits, so it covers a huge range with relative precision. INT8 has just 256 evenly spaced values (−128…127). To store real numbers in INT8 you choose a **[[scale|scale]]** *s* that maps the data's range onto the integer grid.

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

**What it costs in quality.** The rounding changes attention scores slightly. Greedy decoding picks the single most likely token, so a tiny change can flip a near-tie and the text goes a different (still sensible) way after a few tokens. That is expected, and why quality is measured with perplexity (Week 8), not by demanding identical text. Today's test demands only that the first tokens agree."""

A_W7_D5_READ = {
    "title": "A Visual Guide to Quantization", "author": "Maarten Grootendorst", "type": "article",
    "url": "https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-quantization", "minutes": 10,
    "what": "Sections \"Common Data Types\" (FP16, BF16, INT8), \"Symmetric Quantization\" and \"Range Mapping and Clipping\".",
    "look_for": ["The symmetric (absmax) formula and its worked figure.", "How one outlier stretches the grid for its whole group.",
                 "Why smaller groups (more scales) mean less error."],
    "verified": "2026-11-29"}

A_W7_D5_CHECK = [
    {"q": "Write the three formulas of symmetric INT8 quantization.", "a": "s = max|x| / 127; q = clamp(round(x / s), −127, 127); x̂ = q × s."},
    {"q": "Bytes per INT8 block for Qwen2.5-0.5B, and why?", "a": "101,376 = 16 tokens × 6,336 bytes (6,144 bytes of codes + 192 bytes of FP16 scales per token)."},
    {"q": "Why quantize at write time rather than at read time?", "a": "Each token's K/V is written once but read on every later decode step; storing codes once saves the memory immediately, and reads only dequantize."},
    {"q": "What breaks if an all-zero head gets a scale of 0?", "a": "0 / 0 gives NaN codes and NaN values, which poison attention for that token. The scale is clamped to a small minimum (1e-5)."},
    {"q": "Why does the test compare only the first 8 tokens of INT8 and FP16 greedy runs?", "a": "INT8 changes attention scores slightly, so greedy decoding eventually flips a near-tie and the texts diverge. That's expected; quality is measured with perplexity in Week 8."},
    {"label": "Interview", "q": "How do you implement an INT8 KV cache?", "a": "Store int8 codes and a small FP16 scale per group (per token per KV head) in the paged pool; quantize each new K/V on write (absmax / 127) and scatter codes and scales by slot; on read, gather and dequantize before attention. Memory per token drops to about half plus scale overhead, nearly doubling capacity under a fixed budget."},
]

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W7-D1", "title": "Wire the paged runner to Track B's block manager",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Build the paged engine in one place, so the KV pool and B's block manager always agree on the number of blocks, and let the runner read block tables instead of allocating.",
        "before": ["Week 6 is merged and tagged v0.6."],
        "understand": A_W7_D1_MD, "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/factory.py": {"purpose": "The one place that builds the paged engine.", "chunks": [
                ('"""', None, "Imports", ["B's BlockManager and scheduler, A's PagedRunner, and Week 1's `blocks_for_budget`."]),
                ("def kv_bytes_per_token(", None, "`kv_bytes_per_token`", [
                    "K and V (×2), every layer, every KV head, 64 numbers each, at the model's own element size.",
                    "Read from the model's weights, so a float32 model on a laptop CPU gets 24,576 bytes and an FP16 model on a GPU 12,288."]),
                ("def build_paged_engine(", None, "`build_paged_engine`", [
                    "The `*` makes everything after the tokenizer keyword-only: `kv_budget_bytes=` must be named at every call, so nobody passes a block count by mistake.",
                    "`num_blocks` is computed once and given to both the runner (which allocates the pool) and the BlockManager.",
                    "The `assert` states the invariant the whole design rests on. A budget too small for even one block is refused with a clear message.",
                    "`allocate=False`: the runner never hands out blocks; B's block manager does."]),
            ]},
            "folio/model/runner.py": {"purpose": "PagedRunner learns to follow B's block tables.", "chunks": [
                ("allocate=True: the runner", "seed shuffles the free list", "The docstring", ["The two modes, and who owns the blocks in each."]),
                ("allocate: bool = True,", ".", "The parameter", ["`True` by default, so Week 6's tests run unchanged."]),
                ("self.allocator = BlockAllocator(", ".", "No allocator in engine mode", ["`None` when B owns the blocks: there is nothing in the runner that could allocate by mistake."]),
                ("        for seq in sched.seqs:", "=)", "Before each step", [
                    "With its own allocator: grow each table as in Week 6.",
                    "Without: only check that B's table covers every token. If not, raise with the numbers, instead of computing slots past the table's end."]),
                ('"""A request ended.', "seq.block_table = []", "`free`", ["Only clears tables the runner made itself; B's tables are freed by the block manager."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--runner paged` uses the factory.", "chunks": [
                ("from folio.engine.factory import", ".", "Import", ["The factory."]),
                ('"--kv-budget-bytes"^1', "=)", "`--kv-budget-bytes`", ["A temporary flag (512 MiB by default). B-W7-D1 replaces it with `--memory`, a cap for the whole server."]),
                ('"kv_budget_bytes":', ".", "In the config", ["`GET /v1/engine/config` and every results file show the budget."]),
                ('if args.runner == "paged":', "engine = LLMEngine(runner, scheduler=make_scheduler(args)", "Building the engine", [
                    "Paged: the factory builds runner, block manager and scheduler together.",
                    "Every other runner: exactly as before."]),
            ]},
            "tests/engine/test_factory.py": {"step": "test", "purpose": "The factory's promise, on the tiny model.", "chunks": [
                ("import pytest", None, "The tiny model", ["Random weights, 2 layers: every test runs in well under a second."]),
                ("def test_block_counts_agree", None, "Counts agree", ["A budget of 10 blocks plus 100 spare bytes gives exactly 10 blocks on both sides."]),
                ("def test_budget_too_small", None, "Too small", ["100 bytes can't hold a block: a clear error."]),
                ("def test_paged_engine_drains", None, "A staggered workload", [
                    "Three requests start, two more arrive at step 2: all five finish with their exact lengths.",
                    "Afterwards all 64 blocks are free: nothing leaked."]),
                ("def test_runner_never_allocates", None, "The runner never allocates", ["No allocator, and a sequence with an empty block table is refused with the message the code promises."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_factory.py", "4 passed"), CI_CHECKS],
        "notes": "draw the factory: which object owns the pool, which owns the block tables, and where num_blocks comes from.",
        "pr_body": "Adds build_paged_engine (one block count for the pool and B's BlockManager), PagedRunner(allocate=False) that only reads block tables, and --runner paged through the factory.",
        "check": "reuse",
    },
    {
        "id": "A-W7-D2", "title": "End-to-end token match through the paged engine",
        "time": {"learn_min": 10, "build_min": 45},
        "goal": "Prove the whole paged engine computes exactly what the model should: against the contiguous engine on the tiny model, and against Hugging Face on real Qwen, in-process and over HTTP.",
        "before": ["The factory is merged."],
        "understand": "reuse", "understand_min": 4, "read": "reuse",
        "code_min": 8, "test_min": 31, "ship_min": 6,
        "files": {
            ".github/workflows/model-tests.yml": {"purpose": "The nightly job for the slow tests. Track C owns `.github/`, so C reviews this PR.", "chunks": [
                ("name: model-tests", "workflow_dispatch:", "When it runs", [
                    "`schedule` with a cron expression: every night at 03:00 UTC.",
                    "`workflow_dispatch` adds a **Run workflow** button, for checking a fix without waiting a night."]),
                ("jobs:", None, "The job", [
                    "`actions/cache` keeps the ~1 GB of weights between nights, keyed by the model name; the download script skips files that are already there.",
                    "CPU-only PyTorch, as in the PR workflow, then only the tests marked `model`. 90 minutes is a generous limit."]),
            ]},
            "pyproject.toml": {"purpose": "Strict markers.", "chunks": [
                ("addopts =", ".", "`--strict-markers`", ["A marker that isn't registered (a typo like `@pytest.mark.modle`) is now an error at collection, not a silent no-op."]),
            ]},
            "tests/e2e/test_paged_token_match.py": {"step": "test", "purpose": "Three layers of evidence.", "chunks": [
                ('"""', None, "The workload", ["Six greedy requests of 1 to 33 tokens arriving at steps 0, 0, 2, 3, 3 and 7: prompts cross block boundaries, and requests join while others decode."]),
                ("def tiny_model(", None, "The tiny model", ["As in every tiny test."]),
                ("def serve(", None, "`serve`", ["Adds each request at its arrival step and runs to the end. EOS tokens are dropped from the outputs, so they compare like Hugging Face's."]),
                ("def test_tiny_paged_e2e", None, "Layer 1: tiny, in-process (every PR)", ["The paged engine and the contiguous `BatchedRunner` engine give identical tokens, and all 64 blocks come back."]),
                ("def chat_prompts(", None, "Real prompts", ["Three questions in Qwen's chat template, as the server would format them."]),
                ("def hf_greedy(", None, "The reference", ["Hugging Face's `generate` with sampling off and no repetition penalty, in float32: Week 4's ground truth."]),
                ("def real_paged_engine(", None, "The real paged engine", ["float32 on the CPU, like the reference, with a 64 MiB KV budget."]),
                ("def test_real_paged_vs_hf^1", None, "Layer 2: real model, in-process", ["All three prompts batched together through the paged engine: token for token the same as Hugging Face, with the first difference reported if not."]),
                ("def test_real_paged_http^1", None, "Layer 3: over HTTP", [
                    "The same prompts sent at the same time through the real app (tokenizer, bridge, engine), from three threads.",
                    "The returned text must equal Hugging Face's tokens decoded: the server adds nothing and loses nothing."]),
            ]},
        },
        "test_run": [run_tests("tests/e2e/test_paged_token_match.py -m 'not model'", "1 passed, 2 deselected", "The tiny layer, as CI runs it."),
                     {"title": "Run the real-model layers", "cmd": "pytest -q tests/e2e/test_paged_token_match.py -m model",
                      "explain": "About 20 seconds on a laptop CPU. Needs the weights from Week 1 (`bash scripts/download_data.sh --model`).", "expect": "2 passed, 1 deselected"},
                     {"title": "See strict markers fail", "cmd": "echo 'import pytest\n@pytest.mark.modle\ndef test_x(): pass' > tests/test_typo.py\npytest -q tests/test_typo.py; rm tests/test_typo.py",
                      "explain": "A misspelled marker now stops collection with `'modle' not found in markers`. The `rm` deletes the throwaway file.", "expect": "ERROR ... 'modle' not found in `markers` configuration option"},
                     CI_CHECKS],
        "notes": "where you'd look first if layer 1 passed but layer 3 failed.",
        "pr_body": "Adds the paged token-match tests (tiny vs contiguous; real Qwen vs HF in-process and over HTTP), --strict-markers, and a nightly model-tests workflow (reviewer: C). Week 7 milestone (A).",
        "check": "reuse",
    },
    {
        "id": "A-W7-D3", "title": "Profiling a decode step with torch.profiler",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Measure where a steady decode step spends its time, with Folio's phases labelled, and write down the top hotspots with numbers.",
        "before": ["The token-match tests are merged."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/model/attention.py": {"purpose": "Labels for attention's phases.", "chunks": [
                ("from torch.profiler import", ".", "Import", ["`record_function` names a region; when no profiler runs it costs almost nothing."]),
                ('with record_function("folio.kv_write"):', "store.write(layer_idx", "Writing K and V", ["Every layer's write to the cache."]),
                ('with record_function("folio.kv_read"):', "outs.append(self._sdpa(", "The decode loop", ["Three labels per sequence per layer: reading its cache, repeating its KV heads for the query heads, and the attention call."]),
            ]},
            "folio/model/runner.py": {"purpose": "Labels for the runner's phases.", "chunks": [
                ("from torch.profiler import", ".", "Import", ["The same function."]),
                ('with record_function("folio.prepare_inputs"):', '"""The packed batch, plus', "Three phases", [
                    "Building inputs, the forward pass and sampling, each in its own labelled block.",
                    "Input building moved into `_prepare` so it fits in one `with`."]),
                ("        return batch", ".", "`_prepare` returns the batch", ["The same code as before, now in its own method."]),
            ]},
            "scripts/profile_decode.py": {"purpose": "The profiling script.", "chunks": [
                ('"""', None, "What it does", ["Prints the top operators and saves the table and a Chrome trace under `results/profiles/`."]),
                ("def parse_args(", None, "Options", ["12 sequences with 300-token prompts, 10 warm-up steps, 5 profiled steps by default."]),
                ("def steady_decode_engine(", None, "Getting to steady state", [
                    "`ignore_eos` and a huge `max_tokens` keep every sequence decoding for as long as needed.",
                    "Steps run until nobody waits (all prefilled), then the warm-up steps: the first steps pay one-time costs a server doesn't pay again."]),
                ("def profile_decode(", None, "Profiling", ["CPU activity always; CUDA activity on a GPU, with a `synchronize` so GPU work is finished before the step counts as done."]),
                ("def main(", None, "Running it", ["Sorted by **self** time: the time an operator itself took, not counting what it called. That's where time is really spent."]),
            ]},
            "docs/design.md": {"purpose": "The findings.", "chunks": [
                ("## Profiling findings", None, "Profiling findings", [
                    "Setup first: numbers mean nothing without hardware, dtype and workload.",
                    "Each hotspot gets its share, why it's slow and whether it's essential. The matmuls are the real work; the per-sequence attention loop (about 47% together) is overhead."]),
            ]},
            "tests/model/test_profile_labels.py": {"step": "test", "purpose": "Labels change nothing, and show up.", "chunks": [
                ("from torch.profiler import", None, "The tiny model", ["As usual."]),
                ("def run(", None, "`run`", ["Three requests through the paged engine, with or without a profiler; returns the outputs and the names the profiler saw."]),
                ("def test_labels_do_not_change_outputs", None, "The test", ["Same tokens either way, and four of the labels appear in the profile."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_profile_labels.py", "1 passed"),
                     {"title": "Profile your machine", "cmd": "python scripts/profile_decode.py --device cpu",
                      "explain": "Use `--device mps` on an Apple GPU or `cuda` on Colab. Takes about a minute. Compare your top rows with the table in `docs/design.md`: the order should be similar even if the times differ. Don't commit the results.",
                      "expect": "Self CPU time total: ..."},
                     CI_CHECKS],
        "notes": "your top 8 rows by self time, one sentence each on what they are.",
        "pr_body": "Adds record_function labels for Folio's phases, scripts/profile_decode.py (steady decode, tables and a Chrome trace) and the Profiling findings in docs/design.md.",
        "check": "reuse",
    },
    {
        "id": "A-W7-D4", "title": "Fixing the top hotspot: batched decode attention",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Replace the per-sequence decode loop with one gather and one attention call per layer, measure the speedup properly, and prove the outputs didn't change.",
        "before": ["The profiling findings are merged."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "understand_fix": [("- **repeat_kv without copying**", "- **repeat_kv without copying** (part of today's fix)"),
                           ("- **vectorized decode attention**", "- **vectorized decode attention** (today's fix)")],
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/cache/paged_store.py": {"purpose": "Reading every sequence at once.", "chunks": [
                ("self.batch_tables:", ".", "Padded tables", ["One `[N, max blocks]` tensor, set by the runner for decode steps."]),
                ("    def read_batch(", None, "`read_batch`", [
                    "`pool.k[layer][batch_tables]` picks every sequence's blocks in one indexing operation: `[N, max blocks, 16, heads, 64]`.",
                    "`reshape(n, -1, ...)` lays each sequence's blocks end to end; `[:, :max_len]` trims to the longest sequence.",
                    "Shorter sequences get whatever block 0 holds at the end. Attention must never look at it: the mask below hides it."]),
                ("def padded_tables(", None, "`padded_tables`", ["`[[3], [5, 1, 7]]` → `[[3, 0, 0], [5, 1, 7]]`: every table as long as the longest."]),
            ]},
            "folio/model/attention.py": {"purpose": "One attention call for the whole batch.", "chunks": [
                ('if hasattr(store, "read_batch"):', "return self._decode_batched(", "Choosing the path", ["The paged store takes the batched path; Week 5's store keeps the loop."]),
                ("    def _decode_batched(", "return out.squeeze(2)", "`_decode_batched`", [
                    "`allowed[i, s]` is True for the real keys of sequence i (`s < seq_len`) and False for padding.",
                    "Shapes for SDPA are `[batch, heads, tokens, 64]`: each sequence is one batch entry with one query token.",
                    "`enable_gqa=True` lets SDPA pair 14 query heads with 2 KV heads itself, so the 7× `repeat_kv` copy disappears.",
                    "24 layers × 12 sequences = 288 small calls per step become 24."]),
            ]},
            "folio/model/runner.py": {"purpose": "The runner builds the padded tables.", "chunks": [
                ("from folio.cache.paged_store import", ".", "Import", ["`padded_tables`."]),
                ("if not sched.is_prefill:", "self.store.batch_tables =", "For decode steps", ["Once per step, shared by all 24 layers."]),
            ]},
            "pyproject.toml": {"purpose": "A newer PyTorch.", "chunks": [
                ('"torch>=2.5",', ".", "PyTorch 2.5", ["The first version whose SDPA has `enable_gqa`."]),
            ]},
            "docs/design.md": {"purpose": "The fix and its measurement.", "chunks": [
                ("### The fix: batched decode attention", None, "The result", [
                    "Median step time over 30 decode steps, 3 repeats: 114.8 ± 2.7 ms → 72.7 ± 2.6 ms (95% CIs, which don't overlap).",
                    "And the line that makes it a real speedup: the token-match tests still pass."]),
            ]},
            "tests/model/test_decode_batched.py": {"step": "test", "purpose": "The batched path equals the loop.", "chunks": [
                ("import torch", None, "Imports", ["The pool, the store, attention and the batch layout."]),
                ("def test_padded_tables", None, "Padding", ["Block 0 fills the gaps."]),
                ("def test_read_batch_matches_gather", None, "Same values", ["The second sequence's batched keys equal its one-at-a-time `gather`."]),
                ("def test_batched_decode_equals_loop", "torch.testing.assert_close(batched, loop", "Same attention", [
                    "Three sequences of 6, 15 and 3 tokens: lots of padding, so a wrong mask would show.",
                    "The same store with and without `read_batch` gives the same output within 10⁻⁵."]),
                ("class OneAtATime", None, "`OneAtATime`", ["Wraps the store but exposes only `read`, so attention takes the old loop."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_decode_batched.py tests/model/test_paged_equals_contiguous.py tests/model/test_paged_edges.py tests/e2e -m 'not model'", "64 passed, 4 deselected",
                               "The new tests plus every paged equality test: the speedup must not change a single token."),
                     MODEL_TESTS,
                     {"title": "Measure before and after", "cmd": "git stash\npython scripts/profile_decode.py --steps 30\ngit stash pop\npython scripts/profile_decode.py --steps 30",
                      "explain": "`git stash` sets your changes aside so you measure the old code first; `stash pop` brings them back. Compare the `Self CPU time total` lines (or repeat 3 times each for intervals, as in the design doc)."},
                     CI_CHECKS],
        "notes": "the before and after numbers on your machine, and why padding wastes a little work but still wins.",
        "pr_body": "Batched decode attention: PagedCacheStore.read_batch with padded tables and one SDPA call per layer (enable_gqa, masked padding). Median decode step 114.8 → 72.7 ms on a laptop CPU; token-match tests unchanged.",
        "check": "reuse",
    },
    {
        "id": "A-W7-D5", "title": "An INT8 KV cache: quantize on write, dequantize on read",
        "time": {"learn_min": 20, "build_min": 40},
        "goal": "Store keys and values as 8-bit integers with one scale per token and head, so the same memory holds 1.94× the tokens, and check the model still starts its answers the same way.",
        "before": ["Batched decode attention is merged."],
        "understand": A_W7_D5_MD, "understand_min": 10, "read": A_W7_D5_READ,
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/cache/paged.py": {"purpose": "The INT8 pool.", "chunks": [
                ("    def gather_batch(", "        return k, v", "`gather_batch` moves into the pool", ["Yesterday's batched read, now in the pool, so the INT8 pool can override it."]),
                ("class Int8PagedKVPool", "self.dtype = dtype", "Layout", [
                    "Codes: int8 in the same shape as before. Scales: FP16 with one number per token per head (the shape without the last dimension).",
                    "`dtype` is what reads return: the model's own dtype."]),
                ("    @property^0", "return values + scales", "`bytes_per_block`", ["Codes (1 byte each) plus scales (2 bytes each), K and V, every layer: 101,376 for Qwen."]),
                ("    def write(self, layer, k, v, slot_mapping", None, "`write`: quantize, then scatter", ["Week 6's scatter, done twice: once for the codes, once for the scales."]),
                ("    def gather(self, layer, block_table, seq_len):", None, "`gather`: gather, then dequantize", ["The same indexing as the FP16 pool, for codes and scales, then back to the model's dtype."]),
                ("    def gather_batch(self, layer, tables, max_len):", None, "`gather_batch`", ["The batched version, for decode."]),
                ("def quantize_int8(", None, "`quantize_int8`", [
                    "`amax(dim=-1)` is each head's largest absolute value; ÷ 127 gives the scale.",
                    "The scale is rounded to FP16 *before* dividing, so quantizing and dequantizing use exactly the same number.",
                    "`clamp(min=1e-5)`: an all-zero head would otherwise divide by zero."]),
                ("def dequantize_int8(", None, "`dequantize_int8`", ["Code × scale, computed in float32, returned in the model's dtype."]),
            ]},
            "folio/cache/paged_store.py": {"purpose": "The store asks the pool.", "chunks": [
                ("return self.pool.gather_batch(", ".", "`read_batch`", ["One line now: whichever pool it is decides how to read."]),
            ]},
            "folio/engine/factory.py": {"purpose": "Sizing the pool for INT8.", "chunks": [
                ("def kv_bytes_per_token(", "return heads * c.head_dim", "`kv_bytes_per_token`", ["INT8: 64 one-byte codes plus a 2-byte scale per head: 6,336 for Qwen."]),
                ('kv_dtype: str = "auto",', ".", "The option", ["`auto` keeps the model's dtype."]),
                ("per_token = kv_bytes_per_token(", "num_blocks = blocks_for_budget(", "More blocks", ["The same budget divided by a smaller block: 1.94× the blocks."]),
                ("runner = PagedRunner(", ".", "Passed to the runner", ["Which builds the INT8 pool."]),
                ("assert runner.pool.bytes_per_block", ".", "A second promise", ["The pool really costs what the block count assumed."]),
            ]},
            "folio/model/runner.py": {"purpose": "Choosing the pool.", "chunks": [
                ("from folio.cache.paged import", ".", "Import", ["Both pools."]),
                ('kv_dtype: str = "auto",', ".", "The parameter", ["Default: the model's dtype, as before."]),
                ('if kv_dtype not in ("auto", "int8"):', "self.pool = pool_class(", "Which pool", ["A typo is refused; otherwise both pools take the same arguments."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--kv-dtype`.", "chunks": [
                ('ap.add_argument("--kv-dtype"', ".", "The flag", ["`auto` or `int8`."]),
                ('"kv_dtype": args.kv_dtype,', ".", "In the config", ["Every result records the KV precision."]),
                ("block_bytes = 16 * kv_bytes_per_token(", ".", "The budget", ["Uses INT8's smaller block size."]),
                ("kv_dtype=args.kv_dtype,", ".", "Passed on", ["To the factory."]),
            ]},
            "tests/cache/test_int8_pool.py": {"step": "test", "purpose": "Error bounds, sizes and the model.", "chunks": [
                ("from pathlib import Path", None, "Imports", ["Both pools, the two functions and the factory."]),
                ("def test_round_trip_error_is_at_most_half_a_step", None, "The error bound", ["Every value comes back within half a grid step (plus a hair for the scale's FP16 rounding)."]),
                ("def test_zero_head_does_not_divide_by_zero", None, "Zeros", ["Finite scales and zero codes."]),
                ("def test_qwen_bytes_per_block", None, "Sizes", ["101,376 vs 196,608 bytes per block, on Qwen's real dimensions (one block, so it's small)."]),
                ("def test_write_then_gather", None, "Write, then read", ["Six tokens into two scattered blocks come back within 0.05; the batched read gives the same."]),
                ("def tiny_model(", None, "The tiny model", ["As usual."]),
                ("def test_int8_holds_almost_twice_the_blocks", None, "1.94× the blocks", ["The ratio of block counts equals the ratio of bytes per token."]),
                ("def test_int8_engine_runs_to_the_end", None, "The engine", ["Three requests finish with their exact lengths, and every block comes back."]),
                ("@pytest.mark.model", None, "Real Qwen", ["Two prompts, 8 tokens each: INT8 and FP16 greedy outputs are identical. Longer runs may diverge, which Week 8's perplexity measures properly."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_int8_pool.py -m 'not model'", "6 passed, 1 deselected"), MODEL_TESTS, CI_CHECKS],
        "notes": "why the scale is rounded to FP16 before dividing, and what would go wrong otherwise.",
        "pr_body": "Adds Int8PagedKVPool (int8 codes + one FP16 scale per token and head; quantize on write, dequantize on read), kv_dtype in the runner and factory, and --kv-dtype. 6,336 vs 12,288 B per token for Qwen.",
        "check": A_W7_D5_CHECK,
    },
]

B_W7_D2_MD = """**Three outcomes when a request arrives:**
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

**FIFO and head-of-line blocking.** With FIFO admission, a large request at the head that's waiting for memory blocks smaller requests behind it, even ones that would fit. That's deliberate for fairness today (no starvation of large requests); Week 8's policies ([[sjf|SJF]] with [[aging|aging]]) revisit it with measurements."""

B_W7_D2_CHECK = [
    {"q": "Name the three ways a request is rejected with HTTP 400.", "a": "Its prompt needs more blocks than num_blocks − watermark; prompt + max_tokens needs more blocks than the whole pool; or prompt + max_tokens exceeds --max-model-len."},
    {"q": "Why reject impossible requests at add_request instead of letting them wait?", "a": "With FIFO admission, an impossible request at the head waits forever and blocks everyone behind it. Rejecting immediately frees the queue and gives the client a clear, actionable error."},
    {"q": "400 or 429: which should a client retry, and why?", "a": "429. It means the server is busy (the queue is full) and Retry-After says when to try again. 400 means the request itself can never run here; retrying it changes nothing."},
    {"q": "Why must the HTTP handler check the request before starting a streaming response?", "a": "The 200 status is sent with the first byte of the stream. After that, the server can't change it to 400; it could only end the stream with an error the client may not understand."},
    {"q": "Pool of 10 blocks of 16 tokens, watermark 0.2. Is a 144-token prompt with max_tokens 1 admitted?", "a": "No. 144 tokens need 9 blocks, but admission may use only 10 − 2 = 8. A 128-token prompt (8 blocks) is admitted."},
    {"label": "Interview", "q": "What does admission control do in an LLM server with a fixed KV memory budget?", "a": "It decides whether a new request can start: admit if its prompt's KV blocks fit with a safety margin for running sequences' growth, queue it if it would fit later, reject it outright (400) if it can never fit or exceeds the max context length so it doesn't block the queue, and return 429 when the queue is full so clients back off. Knobs like max batch size, max context length and the watermark trade concurrency against preemption frequency."},
]

DAYS += [
    # ============================================================ TRACK B
    {
        "id": "B-W7-D1", "title": "The memory budget: from --memory to a number of blocks",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Turn one flag, `--memory 2GiB`, into an exact number of KV blocks: cap minus measured weights minus an activation reserve, and refuse to start when it doesn't fit.",
        "before": ["Week 6 is merged and tagged v0.6.", "A-W7-D1's factory is merged (it takes the KV budget in bytes)."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [
            ("Start from Track A's measured activation peak (A-W7-D5) for the largest allowed step (`max_num_batched_tokens`) and add a margin (e.g. 20%). Record both in the server config.",
             "Folio's default is 256 MiB (`--activation-reserve`). On the T4, compare it with the peak memory C's benchmark records (C-W6-D2) for the largest allowed step (`max_num_batched_tokens`), and raise it if the peak comes close."),
            ("(`kv_budget` below one maximal request's blocks, or negative)", "(less than one block of KV, or negative)"),
        ],
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/budget.py": {"purpose": "Where the bytes of a memory cap go.", "chunks": [
                ('"""', None, "The formula, in the docstring", ["The worked example from today's reading, so anyone opening the file sees the numbers."]),
                ("# KB, MB and GB", None, "Units", ["Two families: powers of 10 (disks, cloud prices) and powers of 2 (memory, PyTorch). 2 GB is 7% less than 2 GiB."]),
                ("def parse_size(", None, "`parse_size`", [
                    "The regular expression takes a number (`1.5`, `.5`, `2048`) and an optional unit, with spaces allowed around them.",
                    "No unit means bytes. An unknown unit (`tb`) or text (`two GiB`) is refused with a message listing the allowed units."]),
                ("@dataclass(frozen=True)", "return max(0, self.kv_bytes // block_bytes)", "`MemoryBudget`", [
                    "`frozen=True`: once built, the numbers can't change by accident.",
                    "`kv_bytes` is what's left after weights and the reserve; `num_blocks` rounds it down to whole blocks, and never below 0."]),
                ("    def report(", None, "`report`", ["Every term as a dict: the server config shows exactly where the cap went."]),
                ("    def check(", None, "`check`", [
                    "Returns quietly when enough blocks fit.",
                    "Otherwise one error naming every term in MiB and how much is missing: the person reading it knows which number to change."]),
                ("def weight_bytes(", None, "`weight_bytes`", ["Measured from the model, not assumed: float32 doubles it. `parameters()` yields the tied embedding once, so it's counted once."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--memory` replaces `--kv-budget-bytes`.", "chunks": [
                ("from folio.engine.budget import", ".", "Imports", ["The budget, and the size parser."]),
                ("from folio.engine.factory import build_paged_engine, kv_bytes_per_token", ".", "", ["`kv_bytes_per_token` too, to size one block."]),
                ('ap.add_argument("--memory"', "=)", "Two flags", ["`--memory 2GiB` is the cap for the whole server; `--activation-reserve 256MiB` is the part kept for a step's temporary tensors."]),
                ("def server_config(args: argparse.Namespace, memory", ".", "", ["The config takes the budget's breakdown."]),
                ('"memory": memory,', ".", "", ["Shown at `GET /v1/engine/config` and saved with every result."]),
                ("memory = None", "memory = budget.report(block_bytes)", "At startup", [
                    "Weights are measured after loading, so the budget is exact for this dtype and device.",
                    "`budget.check(1, ...)` refuses to start if not even one block fits: better than a server that starts and can never admit anyone."]),
                ("kv_budget_bytes=budget.kv_bytes,", ".", "", ["The factory gets what's left for KV."]),
                ("server_config=server_config(args, memory),", ".", "", ["Passed to the app."]),
            ]},
            "tests/engine/test_budget.py": {"step": "test", "purpose": "Units, the worked example and failing fast.", "chunks": [
                ("import pytest", None, "Constants", ["Qwen's FP16 weights: 494,032,768 parameters × 2 bytes."]),
                ("@pytest.mark.parametrize(", None, "Six sizes", ["Both unit families, decimals, spaces and plain bytes."]),
                ('@pytest.mark.parametrize("text"', None, "Three refusals", ["Unknown unit, words, empty."]),
                ("def test_budget_example", None, "The example", ["890,982,656 bytes of KV → 4,531 blocks."]),
                ("def test_report", None, "The report", ["The same numbers in the dict."]),
                ("def test_fail_fast", None, "Too small", ["1 GiB can't hold 988 MB of weights plus 256 MiB: 0 blocks and an error naming both."]),
                ("def test_weight_bytes_tied_once", None, "Tied weights", ["Equals the sum over `state_dict`, which lists every weight once."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_budget.py", "13 passed"),
                     {"title": "See the startup check", "cmd": "python -m folio.server --runner paged --memory 1GiB",
                      "explain": "Needs the downloaded weights. The server refuses to start and names each term. Try `--memory 3GiB` (on a CPU the float32 weights alone take 1,885 MiB) and open `http://localhost:8000/v1/engine/config` to see the breakdown (Ctrl+C to stop).",
                      "expect": "ValueError: memory cap too small: cap 1,024 MiB - weights ..."},
                     CI_CHECKS],
        "notes": "the 2 GiB worked example by hand, and what you'd change if the server refused to start.",
        "pr_body": "Adds folio/engine/budget.py (parse_size with KB/KiB units, MemoryBudget, measured weight_bytes) and --memory/--activation-reserve for --runner paged, with a startup check and the breakdown in the server config.",
        "check": "reuse",
    },
    {
        "id": "B-W7-D2", "title": "Admission control: who may start, and who can never fit",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Reject requests that could never finish with HTTP 400, answer 429 when the queue is full, and let everything else wait its turn.",
        "before": ["The memory budget is merged."],
        "understand": B_W7_D2_MD, "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/engine.py": {"purpose": "The engine checks every request.", "chunks": [
                ("from folio.engine.blocks import num_blocks_for", ".", "Import", ["Week 6's block arithmetic."]),
                ("class RequestTooLarge(ValueError):", '"""Too many requests are already waiting', "Two errors", [
                    "`RequestTooLarge` is a `ValueError`: the request's values are wrong.",
                    "`QueueFull` is a `RuntimeError`: the request is fine, the server is busy right now."]),
                ("max_model_len: int | None = None,", "max_waiting: int | None = None,", "Two limits", ["`None` means no limit, so every existing caller works unchanged."]),
                ("self.max_model_len = max_model_len", "self.max_waiting = max_waiting", "", ["Stored on the engine."]),
                ("self.check_request(len(prompt_token_ids), params)", ".", "Checked on the way in", ["Before a `Sequence` exists, so a rejected request leaves no trace."]),
                ("    def check_request(", "raise QueueFull(", "`check_request` and `check_queue`", [
                    "`max_model_len` first: the cheapest check.",
                    "No block manager (Week 5's engines) means memory isn't limited: nothing more to check.",
                    "The two memory rules from today's reading, with a message naming the pool in blocks and tokens.",
                    "`check_queue` counts the waiting queue plus `queued`: requests the bridge has accepted but the engine hasn't seen yet."]),
            ]},
            "folio/engine/factory.py": {"purpose": "Passed through.", "chunks": [
                ("max_model_len: int | None = None,", "max_waiting: int | None = None,", "Two options", ["The same two limits."]),
                ("return LLMEngine(", "=)", "", ["Given to the engine."]),
            ]},
            "folio/server/__main__.py": {"purpose": "Three flags.", "chunks": [
                ('ap.add_argument("--watermark"', 'ap.add_argument("--max-waiting"', "The flags", ["The watermark was fixed at 1%; now it's a flag. Both limits are off by default."]),
                ('"watermark": args.watermark,', '"max_waiting": args.max_waiting,', "In the config", ["Every result records them."]),
                ("watermark=args.watermark,", "max_waiting=args.max_waiting,", "To the factory", ["For `--runner paged`."]),
                ("        engine = LLMEngine(", "=)", "Other runners", ["`max_model_len` and the queue limit work without a block manager too."]),
            ]},
            "folio/server/app.py": {"purpose": "400 and 429, in OpenAI's format.", "chunks": [
                ("from fastapi import FastAPI, HTTPException, Request", "from fastapi.responses import", "Imports", ["`Request` and `JSONResponse` for the handlers."]),
                ("from folio.engine.engine import QueueFull", ".", "", ["The two errors."]),
                ("    def openai_error(", "check_engine(prompt, params)", "Error handlers", [
                    "`openai_error` builds OpenAI's error body, so SDKs raise their usual exceptions.",
                    "`@app.exception_handler`: whenever a route raises this exception, FastAPI calls this function for the response.",
                    "429 adds `Retry-After: 1`.",
                    "`check` asks the engine (the bridge, in the real server) before streaming starts. The fake engine has no `check`, so nothing changes there."]),
                ("check(req.prompt, params)", ".", "Completions", ["Checked first, then the stream starts."]),
                ("check(prompt, params)", ".", "Chat", ["The same, after rendering the messages."]),
            ]},
            "folio/server/bridge.py": {"purpose": "The bridge checks too.", "chunks": [
                ("self.engine.add_request(request_id, prompt_ids, params)^1", "stream.fail(exc)", "In the engine loop", ["A request rejected here fails only its own stream. Before, the exception would have stopped the loop for everyone."]),
                ("    def check(self, prompt", "check_queue(queued=", "`check`", [
                    "Tokenizes the prompt to count its tokens, then asks the engine.",
                    "It only *reads* the engine's settings and its queue length, so calling it from an HTTP handler while the engine thread runs is safe."]),
            ]},
            "tests/engine/test_admission.py": {"step": "test", "purpose": "Every outcome, in the engine and over HTTP.", "chunks": [
                ("import openai", "return order", "Helpers", ["An engine over a pool of `n` blocks, and a loop that returns the order requests finished in."]),
                ("def test_reject_never_fits", None, "65 vs 64 tokens", ["The worked example: one token over is rejected, exactly full is served."]),
                ("def test_watermark_counts", None, "The watermark", ["9 blocks rejected, 8 admitted, with 2 of 10 kept free."]),
                ("def test_wait_then_admit", None, "Wait, then start", ["r2 fits the pool but not right now: it waits, and starts after r1 finishes."]),
                ("def test_max_model_len", None, "`max_model_len`", ["110 rejected, 100 allowed."]),
                ("def test_queue_full", None, "Queue full", ["Two waiting with a limit of 2: full. After a step both run, so it's empty again."]),
                ("class CharTokenizer", None, "Over HTTP", ["One token per character, so prompt lengths are easy to control. The app runs on the fake runner with 4 blocks."]),
                ("def test_http_400", None, "400", ["80 characters can't fit 64 tokens: 400 before the stream starts. A short prompt still gets 200."]),
                ("def test_openai_sdk", None, "The SDK", ["The OpenAI client raises its own `BadRequestError`."]),
                ("def test_http_429", None, "429", ["One request already queued with a limit of 1: 429 with `Retry-After: 1`."]),
            ]},
            "tests/engine/test_memory_aware.py": {"step": "test", "purpose": "Week 6's tests, updated.", "chunks": [
                ("from folio.engine.engine import LLMEngine, RequestTooLarge", ".", "", ["The new error."]),
                ('engine.add_request(f"r{i}", list(range(16)), SamplingParams(max_tokens=16))', ".", "", ["`max_tokens=40` would now be rejected (it can't fit 2 blocks); 16 still runs out of blocks at token 17."]),
                ("with pytest.raises(RequestTooLarge):", 'engine.add_request("huge"', "", ["A 100-token prompt in 2 blocks used to fail at its first step; now it's refused before it's queued."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_admission.py tests/engine/test_memory_aware.py", "12 passed"),
                     {"title": "Start the real server", "cmd": "python -m folio.server --runner paged --memory 3GiB --max-model-len 2048",
                      "explain": "Leave it running in this terminal. On a laptop CPU the weights are float32 and take 1,885 MiB, so the cap is 3 GiB here.",
                      "expect": "Uvicorn running on http://127.0.0.1:8000"},
                     {"title": "See a 400 from it", "cmd": "curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{\"model\":\"q\",\"prompt\":\"hi\",\"max_tokens\":4000}'",
                      "explain": "In a second terminal. The request asks for 4,000 tokens with a limit of 2,048. Afterwards, press Ctrl+C in the first terminal to stop the server.",
                      "expect": "{\"error\":{\"message\":\"... this server allows at most 2048 (max_model_len)\",\"type\":\"invalid_request_error\",...}}"},
                     CI_CHECKS],
        "notes": "the 400 vs 429 difference in your own words, with one example of each.",
        "pr_body": "Admission control: RequestTooLarge (HTTP 400) for requests that can never fit the KV pool or max_model_len, QueueFull (HTTP 429, Retry-After) with --max-waiting, checks before streaming starts, and --watermark/--max-model-len/--max-waiting flags.",
        "check": B_W7_D2_CHECK,
    },
    {
        "id": "B-W7-D3", "title": "Preemption by recompute",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "When a running sequence needs a block and none is free, take the newest sequence's blocks, send it to the front of the queue, and rebuild its KV later, without changing a single output token.",
        "before": ["Admission control is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [("`block_manager.free(seq)`; `runner.free(seq)`;", "`block_manager.free(seq)`;"),
                           ("If several are preempted in one step, keep their relative order.",
                            "If several are preempted in one step, keep their relative order. The engine then calls `runner.preempt(seq)` for each: the runner drops any blocks it holds itself but keeps the sampler's random generator, so a seeded request continues the same random stream.")],
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "Preempt instead of failing.", "chunks": [
                ("preempted = self._reserve_decode_blocks()", "return self.schedule()", "In `schedule`", [
                    "The decode path now gets back the list of sequences it preempted.",
                    "If every running sequence was preempted, there is nothing to decode: schedule again, which admits from the queue (the victims are at its front)."]),
                ("=self.running[:],", "preempted=preempted,", "", ["The step's output says who was preempted, for the engine and the timeline."]),
                ("    def _reserve_decode_blocks(", "return preempted", "`_reserve_decode_blocks`", [
                    "`list(self.running)` copies the list: the loop removes victims from the real one while walking it.",
                    "Oldest first. While a sequence can't grow, preempt the newest running sequence, which may be the sequence itself (then stop: it has nothing to grow into).",
                    "`while ... else`: the `else` runs only when the `while` ended normally (there's room now), not after `break`. Only then is the block added."]),
                ("    def _preempt(", "self.waiting.appendleft(seq)", "`_preempt`", [
                    "Free all its blocks at once and mark it PREEMPTED.",
                    "`appendleft` puts it at the front of the queue. Victims are taken newest first, so putting each at the front leaves them in admission order."]),
            ]},
            "folio/engine/engine.py": {"purpose": "The engine tells the runner and records it.", "chunks": [
                ("for seq in sched.preempted:", "preempt(seq)", "Tell the runner", ["Before the step runs. Runners without `preempt` (the fake one) are skipped."]),
                ("preempted=tuple(s.request_id", ".", "In the timeline", ["Each step records who was preempted."]),
                ('"preemptions": sum(', ".", "In the stats", ["`GET /v1/engine/stats` now counts preemptions."]),
            ]},
            "folio/engine/timeline.py": {"purpose": "Shown in the timeline.", "chunks": [
                ("preempted: tuple[str, ...] = ()", ".", "The field", ["Empty by default."]),
                ("if r.preempted:", "done +=", "Printed", ["`<- r2 preempted` at the end of the step's line."]),
            ]},
            "folio/model/runner.py": {"purpose": "The runner forgets its blocks, not its sampler.", "chunks": [
                ("    def preempt(self, seq", "table.release(self.allocator)", "`preempt`", [
                    "Different from `free`, which runs when a request ends and drops the sampler too.",
                    "With `allocate=False` the runner has no tables: nothing to do."]),
            ]},
            "folio/server/fake_engine.py": {"purpose": "The fake server's stats.", "chunks": [
                ('"preemptions": 0,', ".", "", ["The same keys as the real engine."]),
            ]},
            "tests/engine/test_memory_aware.py": {"step": "test", "purpose": "Out of blocks now preempts.", "chunks": [
                ("=from folio.engine.block_manager import BlockManager", ".", "", ["`OutOfBlocks` is no longer raised here."]),
                ("def test_out_of_blocks_preempts", "assert bm.num_free_blocks == 2", "", ["Both requests need a second block at token 17: r1 (older) keeps going, r2 is preempted once, and both still produce all 16 tokens."]),
            ]},
            "tests/engine/test_preemption.py": {"step": "test", "purpose": "Preemption must be invisible.", "chunks": [
                ("from folio.engine.block_manager import BlockManager", None, "Imports", ["The fake runner, the tiny model and the factory."]),
                ("def fake_engine(", None, "`fake_engine`", ["The fake runner checks every block table: a sequence without room fails loudly."]),
                ("def serve(", None, "`serve`", ["Runs a workload to the end, checks the allocator after every step, and returns each request's tokens and streamed text."]),
                ("def test_preemption_invisible_fake", None, "Invisible (fake runner)", [
                    "13 blocks: exactly what the longest request needs alone, so preemption happens a lot.",
                    "Same tokens and same streamed text as with 1,000 blocks: nothing is sent twice after a resume."]),
                ("def test_preemption_invisible_tiny_model", None, "Invisible (tiny model)", ["Real attention over the paged pool: recomputing a prefix gives the same keys and values, so the same tokens."]),
                ("def test_victim_is_newest", None, "The newest goes first", ["Three sequences each need a new block and none is free: r3 then r2 are preempted, and wait in the order r2, r3."]),
                ("def test_resume_before_newcomers", None, "Victims resume first", ["r2 (preempted) is admitted again before r3, which arrived earlier than r2's preemption but later than r2 itself."]),
                ("def test_preemptions_in_timeline", None, "In the timeline", ["r2's preemption is recorded."]),
            ]},
            "tests/engine/test_stats.py": {"step": "test", "purpose": "The stats keys.", "chunks": [
                ('"preemptions",', ".", "", ["Real and fake engines must report the same keys."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_preemption.py tests/engine/test_memory_aware.py tests/engine/test_stats.py", "12 passed"), CI_CHECKS],
        "notes": "draw the queue before and after a step in which r3 and r2 are preempted.",
        "pr_body": "Preemption by recompute: when a running sequence can't grow, the newest running sequence is preempted (blocks freed, front of the queue) and re-prefilled later. Recorded in the timeline and stats; outputs unchanged (fake runner and tiny model).",
        "check": "reuse",
    },
    {
        "id": "B-W7-D4", "title": "Never exceed the cap: invariants under random load and a burst",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Check the block manager's promises after every step of 100 random workloads, warn when preemptions pile up, and write the burst check that proves the server stays under its cap.",
        "before": ["Preemption is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [
            ("(or a scaled-down cap on your laptop with the tiny model)", "(on a laptop: the real model on the CPU with a smaller cap; the memory check itself needs CUDA)"),
            ("- poll `/v1/engine/memory` (C-W6-D2) and `/v1/engine/stats`;", "- read the server's preemption count before and after, and the peak memory C's results file records (C-W6-D2);"),
            ("and that preemptions happened (the burst actually pressed on memory)", "and report how many preemptions it took (zero means the burst never pressed on memory)"),
        ],
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "A warning when preemptions pile up.", "chunks": [
                ("import logging", ".", "", ["Python's standard logging."]),
                ('log = logging.getLogger("folio.scheduler")', "PREEMPTION_WARN =", "The threshold", ["More than 10 preemptions in the last 50 steps."]),
                ("self._recent_preemptions: deque", "self._warned = False", "State", ["A `deque` with `maxlen` drops the oldest step automatically: a sliding window."]),
                ("    def _watch_preemptions(", "self._warned = False  # calm again", "`_watch_preemptions`", [
                    "Warns once when the window's total crosses the threshold, with the two flags that fix it.",
                    "Resets when things calm down, so a second bad stretch warns again."]),
                ("self._watch_preemptions(len(preempted))", ".", "Called every decode step", ["With this step's count (often 0)."]),
            ]},
            "tests/engine/test_cap_invariants.py": {"step": "test", "purpose": "Promises that hold after every step.", "chunks": [
                ('"""', None, "Imports", ["The scheduler module itself, so a test can lower its threshold."]),
                ("def check_all_invariants(", None, "The invariants", [
                    "Conservation: the allocator's own check (free + allocated = all, none twice).",
                    "One owner per block: no block appears in two tables.",
                    "Coverage: every running sequence's table had room for the last step's tokens.",
                    "Waiting and preempted sequences hold no blocks."]),
                ("def random_workload(", None, "`random_workload`", ["A seeded generator: 3–10 requests with random prompts, lengths and arrival steps, on 6–20 blocks. The same seed always gives the same workload."]),
                ("def serve(", None, "`serve`", [
                    "Adds requests at their arrival step; requests that can never fit are rejected in both runs.",
                    "Progress: more than 50 steps per token means the engine is stuck (livelock), and the test fails."]),
                ("@pytest.mark.parametrize(\"seed\"", None, "100 workloads", ["Every invariant after every step, and the same tokens as an unlimited pool."]),
                ("def test_preemption_warning", None, "The warning fires", ["8 growing requests in 6 blocks thrash; the threshold is lowered to 3 so the test stays short."]),
                ("def test_no_warning", None, "...and only then", ["With 100 blocks there's nothing to warn about."]),
            ]},
            "scripts/burst_cap_test.py": {"purpose": "The burst check, against a running server.", "chunks": [
                ('"""', None, "What it checks", ["How to run it, and the three conditions for passing."]),
                ("def check_burst(", None, "`check_burst`", [
                    "`peak_allocated` exists only on CUDA; elsewhere `under_cap` is `None` (not measurable) rather than a guess.",
                    "No request lost: completed + failed = sent.",
                    "Passes if nothing was lost and the cap wasn't broken."]),
                ("def main(", None, "`main`", [
                    "Refuses to run against a server without a memory cap.",
                    "Reads the preemption count before and after, replays BurstGPT through C's benchmark runner, and saves the verdict next to the results."]),
            ]},
            "tests/bench/test_burst_cap.py": {"step": "test", "purpose": "The verdict's rules.", "chunks": [
                ("import sys", None, "Importing a script", ["`scripts/` isn't a package, so its folder is added to the import path."]),
                ("def test_under_cap_passes", None, "Under the cap", ["Passes, with 41 preemptions reported."]),
                ("def test_over_cap_fails", None, "Over", ["2.1 GiB with a 2 GiB cap fails."]),
                ("def test_lost_request_fails", None, "A lost request", ["301 sent, 300 accounted for: fails."]),
                ("def test_cpu_cannot_measure", None, "No CUDA", ["Not measurable, so it's judged on lost requests only."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_cap_invariants.py tests/bench/test_burst_cap.py", "106 passed"),
                     {"title": "Run the burst on the T4", "cmd": "python -m folio.server --device cuda --runner paged --memory 1.5GiB &\nsleep 30\npython scripts/burst_cap_test.py --n 300 --rate 8\nkill %1",
                      "explain": "In the Colab notebook (Week 6). On a laptop, use `--device cpu --memory 3GiB --n 40 --rate 2`: `under_cap` will be `null`, but lost requests and preemptions are still checked. Don't commit the results.",
                      "expect": "\"passed\": true"},
                     CI_CHECKS],
        "notes": "one sentence per invariant: what bug would break it?",
        "pr_body": "Adds randomized block invariants (100 seeded workloads, checked every step, outputs equal to an unlimited pool), a preemption-rate warning in the scheduler, and scripts/burst_cap_test.py with its verdict tests.",
        "check": "reuse",
    },
    {
        "id": "B-W7-D5", "title": "Swapping vs recompute, and measuring what preemption costs",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Count the tokens preemption makes the model compute twice, report the cost per run, and write the memory-management design with a measured example.",
        "before": ["The invariants and burst check are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [
            ("On the burst from yesterday, record them. These numbers feed Week 11's analysis (B-W11-D2: \"preemption cost\") and explain",
             "Today's design doc measures them on a small laptop workload; on the T4, record them for yesterday's burst too. They explain"),
            ("and the measured preemption cost on the burst.", "and the measured preemption cost."),
        ],
        "code_min": 18, "test_min": 12, "ship_min": 10,
        "files": {
            "folio/interfaces.py": {"purpose": "A counter on each sequence.", "chunks": [
                ("recomputed_tokens: int = 0", ".", "", ["Starts at 0; grows at every preemption."]),
            ]},
            "folio/engine/scheduler.py": {"purpose": "Counted at preemption.", "chunks": [
                ("seq.recomputed_tokens += seq.num_tokens", ".", "", ["Every token it has (prompt and output) is prefilled again when it resumes."]),
            ]},
            "folio/engine/engine.py": {"purpose": "In the stats.", "chunks": [
                ('"recomputed_tokens": sum(', ".", "", ["Summed over every request."]),
            ]},
            "folio/server/fake_engine.py": {"purpose": "Same keys.", "chunks": [
                ('"recomputed_tokens": 0,', ".", "", ["As always, the fake engine matches."]),
            ]},
            "folio/engine/stats.py": {"purpose": "What preemption cost a run.", "chunks": [
                ("def preemption_metrics(", None, "`preemption_metrics`", [
                    "`processed` counts every token the model handled: prompts, outputs and the recomputation.",
                    "`recompute_fraction` is the share of that work that was thrown away and redone. 0 means preemption cost nothing.",
                    "`if generated else 0.0` avoids dividing by zero on an empty run."]),
            ]},
            "docs/design.md": {"purpose": "Memory management, written down.", "chunks": [
                ("## Memory management", None, "From a cap to blocks, and who may start", ["The budget formula with its example, and the four admission outcomes."]),
                ("### When memory runs out mid-decode", None, "Preemption", [
                    "The policy (newest first, front of the queue, recompute) and the reason for each choice.",
                    "Swap is a rejected alternative, with numbers: 12 KiB per token each way."]),
                ("**Measured cost**", "the cap is too small for the load", "Measured cost", ["Informal laptop numbers, labelled as such: with 120 blocks for a load that needs 176, 23% of the work was recomputation and the run took 56% longer."]),
            ]},
            "tests/engine/test_preemption_cost.py": {"step": "test", "purpose": "Exact counts.", "chunks": [
                ("import pytest", None, "Imports", ["The scheduler, the metrics and the fake runner."]),
                ("def test_recomputed_tokens_exact", None, "By hand", ["Preempted at 30 tokens, then at 45: 75 recomputed, 2 preemptions."]),
                ("def serve(", None, "`serve`", ["A workload on a pool of the given size."]),
                ("def test_metrics_fraction", None, "The formulas", ["On 13 blocks: the metrics match the stats and the formulas."]),
                ("def test_no_preemption_zero", None, "No preemption", ["With 1,000 blocks every metric is 0."]),
            ]},
            "tests/engine/test_stats.py": {"step": "test", "purpose": "The stats keys.", "chunks": [
                ('"recomputed_tokens",', ".", "", ["One more key."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_preemption_cost.py tests/engine/test_stats.py", "6 passed"), CI_CHECKS],
        "notes": "the three reasons Folio doesn't swap, and the measured cost table.",
        "pr_body": "Counts recomputed tokens per sequence and in stats, adds preemption_metrics (preemptions per 1k tokens, recompute fraction), and the Memory management section of docs/design.md with a measured cost table. Week 7 milestone (B).",
        "check": "reuse",
    },
]

C_W7_D5_MD = """**Two jobs today:** run every stage of the project on the T4 under the same conditions, and make the README's results table come straight from those runs.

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

**The README's Results section** now says where official numbers come from, holds the generated table and the progression chart, and lists every chart with the week it lands. Until the T4 runs are done, the table holds a placeholder: nothing is reported before it's measured."""

C_W7_D5_CHECK = [
    {"q": "What do Folio's error bars represent?", "a": "95% confidence intervals of the mean across repeats (3 runs), stated in the caption."},
    {"q": "Why might the paged bar not beat continuous batching on throughput?", "a": "At a load where memory isn't the bottleneck, paging adds gather work without letting more requests run; its benefit appears when memory limits concurrency, which the memory chart shows."},
    {"q": "Why generate the README table instead of typing it?", "a": "Typed numbers drift from the results files (a rerun, a typo, a copied old value). Generated from the same files as the charts, the table can always be rebuilt and checked."},
    {"q": "What does update_readme do if the markers are missing?", "a": "It raises a ValueError naming the markers, instead of silently leaving the README unchanged."},
    {"q": "Continuous: 410 ± 30 tokens/s; paged: 395 ± 25. What do you write?", "a": "The intervals overlap, so at this load paged and contiguous continuous batching perform the same within measurement uncertainty; paging's benefit is capacity under a memory cap (see the memory chart)."},
    {"label": "Interview", "q": "How do you show an optimization progression without overclaiming?", "a": "Measure every variant on the same hardware, precision, workload and protocol, repeat runs and plot means with 95% confidence intervals (stated in the caption), order bars as the story, generate tables from the results files, and only claim differences whose intervals don't overlap. Pair throughput with the metric where the optimization actually matters (e.g. capacity under a memory cap for paging)."},
]

DAYS += [
    # ============================================================ TRACK C
    {
        "id": "C-W7-D1", "title": "Designing the memory-cap experiment",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Write the experiment's spec with predictions before measuring anything, add `ignore_eos` so every request has an exact length, and build the probe that sends one burst and reports what happened.",
        "before": ["Week 6 is merged and tagged v0.6."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [
            ("later precision (FP16, INT8; C-W8-D5)", "later precision (FP16, INT8, INT4: Week 8)"),
            ("max_model_len 2,048, watermark 1%, same commit.", "max_model_len 2,048, watermark 0, same commit."),
            ("**A second, realistic variant.**", "**An optional, realistic variant.**"),
        ],
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "docs/experiments/memory-cap.md": {"purpose": "The experiment's spec, written first.", "chunks": [
                ("# Experiment", None, "Question", ["One sentence a reader can answer with a number."]),
                ("## Definition", None, "Definition", ["Three conditions, each measurable from the server's own stats. Without a definition, \"how many users fit\" means whatever the experimenter wants."]),
                ("## Predictions", None, "Predictions", [
                    "Computed before any run, from block arithmetic: 64 blocks per request when paged, 128 when reserved.",
                    "`max_num_seqs` far above the prediction, so the slot limit never binds."]),
                ("## Variables", None, "Variables", ["What changes, what's measured, and everything held fixed."]),
                ("## Procedure", None, "Procedure", ["A fresh server per configuration, and a rule for deviations: more than 10% needs an explanation."]),
                ("## Threats to validity", None, "Threats to validity", ["What could make the numbers wrong, and why it doesn't matter here."]),
            ]},
            "folio/interfaces.py": {"purpose": "A new sampling option (all three tracks approve `interfaces.py` changes).", "chunks": [
                ("ignore_eos: bool = False", ".", "`ignore_eos`", ["Off by default: normal requests still stop at EOS."]),
            ]},
            "folio/engine/stop.py": {"purpose": "Respect it.", "chunks": [
                ("if token_id in self.eos_ids and not self.params.ignore_eos:", ".", "", ["EOS stops the sequence only when `ignore_eos` is off. `max_tokens` still stops it."]),
            ]},
            "folio/server/schemas.py": {"purpose": "Accept it over HTTP.", "chunks": [
                ("ignore_eos: bool = False  # not in OpenAI", ".", "Completions", ["Not part of OpenAI's API; vLLM accepts the same field, so benchmark clients work with both."]),
                ("ignore_eos=self.ignore_eos,", ".", "", ["Passed into `SamplingParams`."]),
                ("=ignore_eos: bool = False", ".", "Chat", ["The same for chat requests."]),
                ("ignore_eos=self.ignore_eos,", ".", "", ["And passed on."]),
            ]},
            "folio/bench/memcap.py": {"purpose": "Predict, then probe.", "chunks": [
                ('"""', None, "Imports", ["`httpx` for HTTP, Week 6's block arithmetic for predictions."]),
                ("def predict_max_users(", None, "`predict_max_users`", [
                    "Paged: blocks for the tokens a request really has. Reserved: blocks for `max_model_len` from the start.",
                    "Usable blocks ÷ blocks per request, rounded down."]),
                ("def synthetic_prompt(", None, "`synthetic_prompt`", ["`\" hi\"` is one token for Qwen, so the prompt's length is easy to control."]),
                ("async def burst_once(", None, "`burst_once`: the request", ["Greedy, with `ignore_eos`: every request generates exactly `output_tokens`."]),
                ("    async with httpx.AsyncClient", "memory = (await client.get", "Sending the burst", [
                    "Resets the memory peak and reads the stats before, so the numbers belong to this burst only.",
                    "A background task polls `/v1/engine/stats` every 100 ms for the largest `running` count.",
                    "`asyncio.gather` sends all `n` requests at once and waits for every answer."]),
                ("    completed = sum(", None, "The report", ["Completed means status 200 *and* the exact number of tokens. Preemptions are the counter's change during the burst."]),
            ]},
            "tests/bench/test_memcap.py": {"step": "test", "purpose": "Predictions, `ignore_eos` and a burst against the fake server.", "chunks": [
                ("import asyncio", None, "Imports", ["The app, the bridge and the fake runner: a real server without a model."]),
                ("def test_predictions", None, "Predictions", ["70 paged and 35 reserved at 2 GiB, as in the spec. A misspelled mode is refused."]),
                ("def test_ignore_eos():", None, "`ignore_eos` in the stop checker", ["EOS five times in a row: it stops only at `max_tokens`."]),
                ("def test_ignore_eos_through_engine", None, "...and in the engine", ["The fake runner emits EOS at token 2; the request still gets all 5."]),
                ("class CharTokenizer", None, "A tiny tokenizer", ["One token per character."]),
                ("def test_burst_once_fake", None, "A burst", [
                    "`lifespan_context` starts the app's engine loop as a real server does; `ASGITransport` sends HTTP requests to the app in-process.",
                    "4 requests ran together, none preempted, all complete."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_memcap.py", "4 passed"), CI_CHECKS],
        "notes": "your own predictions table for the three caps, computed by hand.",
        "pr_body": "Adds docs/experiments/memory-cap.md (definition, predictions, procedure), SamplingParams.ignore_eos through the API, and folio/bench/memcap.py (predict_max_users, burst_once).",
        "check": "reuse",
    },
    {
        "id": "C-W7-D2", "title": "A reserved (contiguous) mode to compare against",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Add a KV mode that reserves `max_model_len` tokens for every request up front, as a contiguous cache must, so the experiment can measure exactly what paging buys.",
        "before": ["B-W7-D2's admission control is merged (it adds `max_model_len`)."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/block_manager.py": {"purpose": "One policy switch in B's block manager (B reviews).", "chunks": [
                ('"""mode="paged"', '="""', "The docstring", ["What each mode does, and why reserved exists."]),
                ('mode: str = "paged",', "max_model_len: int | None = None,", "Two parameters", ["Paged by default: nothing changes for anyone else."]),
                ('if mode not in ("paged", "reserved"):', "self.mode, self.max_model_len =", "Checks", ["A typo is refused, and reserved mode can't run without knowing how much to reserve."]),
                ("    def tokens_to_admit(", "return self.max_model_len if", "`tokens_to_admit`", ["The one difference: reserved asks for `max_model_len` tokens of blocks, paged for the tokens the sequence has."]),
                ('"""Would the sequence\'s blocks fit', "needed = BlockTable", "`can_allocate`", ["Uses `tokens_to_admit`."]),
                ('"""Blocks to start:', "table.ensure_capacity(self.tokens_to_admit", "`allocate`", ["So does the allocation itself."]),
                ('if self.mode == "reserved":', "return True  # its reservation", "`can_append`", ["A reserved sequence never needs another block: its reservation covers every position."]),
            ]},
            "folio/engine/engine.py": {"purpose": "Admission checks the same rule.", "chunks": [
                ("admit = num_blocks_for(bm.tokens_to_admit", "if admit > admit_limit", "", ["A reserved request needs its whole reservation to fit, not just its prompt."]),
            ]},
            "folio/engine/factory.py": {"purpose": "Passed through.", "chunks": [
                ('kv_mode: str = "paged",', ".", "", ["The option."]),
                ("block_manager = BlockManager(", "=)", "", ["`max_model_len` is the reservation's size."]),
            ]},
            "folio/server/__main__.py": {"purpose": "`--kv-mode`.", "chunks": [
                ('"--kv-mode"^1', "=)", "The flag", ["`choices` makes argparse refuse anything else."]),
                ('"kv_mode": args.kv_mode,', ".", "", ["In the config, so every result is labelled."]),
                ("kv_mode=args.kv_mode,", ".", "", ["To the factory."]),
            ]},
            "tests/engine/test_reserved_mode.py": {"step": "test", "purpose": "Reserved holds more and fits fewer, with the same outputs.", "chunks": [
                ("import pytest", None, "Imports", ["The block manager, the factory and the prediction function."]),
                ("def fake_engine(", None, "`fake_engine`", ["16 blocks, 32 slots: memory is the only limit."]),
                ("def peak_running(", None, "`peak_running`", ["Runs to the end and returns the most requests that ever ran together."]),
                ("def test_reserved_allocates_once", None, "Allocated once", ["4 blocks for 64 tokens at admission, though the prompt needs 1, and never more during 40 decode steps."]),
                ("def test_reserved_concurrency", None, "4 vs 8", ["The same 8 requests: reserved runs 4 at a time, paged all 8. Both match `predict_max_users`."]),
                ("def test_reserved_rejects_overflow", None, "Overflow", ["70 tokens can't fit a 64-token reservation."]),
                ("def test_reserved_needs_max_model_len", None, "Needs a size", ["No `max_model_len`, no reserved mode."]),
                ("def tiny_model(", None, "The tiny model", ["As usual."]),
                ("def test_modes_same_outputs", None, "Same outputs", ["Only the allocation policy differs, so the tokens are identical."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_reserved_mode.py", "5 passed"), CI_CHECKS],
        "notes": "why reserved mode is a conservative baseline.",
        "pr_body": "Adds BlockManager(mode=\"reserved\") that reserves max_model_len tokens of blocks at admission and never grows, --kv-mode in the server, and tests (4 vs 8 concurrent requests, identical outputs). Reviewer: B.",
        "check": "reuse",
    },
    {
        "id": "C-W7-D3", "title": "Running the memory-cap experiment on the T4",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Find the largest burst that fits for each (cap, mode) by probing around the prediction and bisecting, and add the experiment to the T4 notebook.",
        "before": ["The reserved mode is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "understand_fix": [
            ("max_model_len 2,048, watermark 1%, FP16", "max_model_len 2,048, watermark 0, FP16"),
            ("and `--skip-existing`, so disconnections don't lose progress.", "copying results to Google Drive after each configuration, so a disconnection loses at most one."),
            ("peak allocated memory (`/v1/engine/memory`), duration, output tokens/s.", "peak memory (`/v1/engine/memory`), plus the server's config and the environment."),
            ("**Also run the realistic variant**", "**Optional: the realistic variant**"),
        ],
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/memcap.py": {"purpose": "The search.", "chunks": [
                ("import argparse", ".", "Imports", ["For the command line."]),
                ("import json", "from pathlib import Path", "", ["Files, and a type for the burst function."]),
                ("from folio.bench.env import environment", ".", "", ["Week 6's environment record (GPU, versions, commit)."]),
                ('MEMCAP_SCHEMA = "folio.memcap/v1"', None, "Schema and type", ["`Burst` is any async function that returns a burst report: the real one, or a fake in tests."]),
                ("def passed(", None, "`passed`", ["The spec's three conditions, in one line."]),
                ("async def find_max_users(", "return passed(results[n])", "`find_max_users`: probing", [
                    "Everything after `*` must be named. `burst=burst_once` by default; tests pass a fake.",
                    "`probe(n)` runs a burst once (results are remembered, so no burst is ever sent twice) and saves it as `n-<n>.json`."]),
                ("    lo, hi = max(1", "return lo", "The search", [
                    "Start at 80% and 120% of the prediction.",
                    "If 80% fails, halve until something passes; if 120% passes, double until something fails.",
                    "Then bisect: `lo` always passes and `hi` always fails, and the gap halves each time.",
                    "`index.json` records the answer, the prediction and every probe."]),
                ("def main(", None, "Command line", ["Reads the server's config to save with the results."]),
            ]},
            "notebooks/colab_benchmark.py": {"purpose": "The experiment, as a notebook cell.", "chunks": [
                ("MEMCAP = False", "MEMCAP_CAPS", "Parameters", ["Off by default: the experiment takes about an hour."]),
                ("# %% 7. Stop the server", ".", "", ["Cell 7 only stops the main server now."]),
                ("# %% 8. Memory-cap", "config = json.load(", "Cell 8: one server per configuration", ["Six servers in turn (3 caps × 2 modes), each fresh, waiting for `/health` as cell 4 does."]),
                ('blocks = config["memory"]["num_blocks"]', 'shutil.copytree("results", DRIVE_DIR', "Probing", [
                    "The prediction uses the block count the server really has.",
                    "Results are copied to Drive after each configuration."]),
                ("# %% 9. Copy everything", ".", "", ["The final copy moves to cell 9."]),
            ]},
            "tests/bench/test_memcap.py": {"step": "test", "purpose": "The search, on fake servers.", "chunks": [
                ("=import json", ".", "", ["To read the index."]),
                ("from folio.bench.memcap import burst_once, find_max_users", ".", "", ["The new function."]),
                ("def test_find_max_users_fake", None, "Finds 37", ["A fake server that fits 37: found in at most 8 bursts, none repeated, with 38 recorded as failing."]),
                ("def test_find_max_users_far_off", None, "A bad prediction", ["Predicted 70, really 5: the search walks down and still finds it."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_memcap.py", "6 passed"),
                     {"title": "Run the experiment on the T4", "cmd": "# In the Colab notebook: set MEMCAP = True, then Runtime → Run all",
                      "explain": "About an hour. Each configuration's folder (`results/memcap/2GiB-paged/` and so on) holds one file per burst and an `index.json`. Compare each `max_users` with its prediction; explain any gap over 10% in the experiment doc."},
                     CI_CHECKS],
        "notes": "predicted vs measured for each of the six configurations.",
        "pr_body": "Adds find_max_users (probe around the prediction, then bisect; one file per burst plus index.json), a CLI, and the memory-cap cell in the T4 notebook.",
        "check": "reuse",
    },
    {
        "id": "C-W7-D4", "title": "The memory chart",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Draw max simultaneous users per memory cap as grouped bars, paged next to reserved, with each prediction marked on its bar.",
        "before": ["The memory-cap experiment code is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/plots.py": {"purpose": "A memory chart.", "chunks": [
                ("MODE_STYLE = {", None, "Colours", ["One colour and plain-words label per mode, used by every memory chart from now on."]),
                ("def draw_memory(", None, "`draw_memory`", [
                    "`dict.fromkeys` removes repeated caps but keeps their order.",
                    "Each mode's bars are shifted half a bar left or right of the cap's position, so they sit side by side.",
                    "Values are written inside the bars, clear of the dashed prediction ticks.",
                    "`set_ylim(bottom=0)`: bars must start at zero."]),
                ("def memory_chart(", "return save(fig, out)", "`memory_chart`", ["Adds the note (model, dtype, GPU, request lengths) at the bottom and saves PNG and SVG."]),
                ('elif chart["kind"] == "memory":', "made.append(memory_chart(", "In the spec", ["`python -m folio.bench.plots` now builds memory charts too."]),
            ]},
            "results/charts/spec.json": {"purpose": "The chart's entry.", "chunks": [
                ('"entries": [', None, "Reformatted", ["Saved with one value per line by the script that edited it: the same data."]),
                ('"kind": "memory"^1', None, "The memory chart", ["Six folders: three caps × two modes, with the note."]),
            ]},
            "tests/bench/test_plots.py": {"step": "test", "purpose": "Files, and the rules.", "chunks": [
                ("import matplotlib.pyplot as plt", ".", "", ["To inspect the axes."]),
                ("from folio.bench.plots import (", "=)", "", ["The new functions."]),
                ("def fake_memcap(", None, "Fake results", ["An `index.json` with just the two numbers the chart reads."]),
                ("def memcap_entries(", None, "Four entries", ["Two caps × two modes."]),
                ("def test_memory_chart_files", None, "Files", ["PNG and SVG exist and aren't empty."]),
                ("def test_memory_chart_zero_baseline", None, "The rules", ["Starts at zero, caps in order, one group of bars per mode."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_plots.py", "6 passed"), CI_CHECKS],
        "notes": "sketch the chart by hand with your predicted numbers before you see the real one.",
        "pr_body": "Adds the memory chart (grouped bars per cap, paged vs reserved, dashed predictions, zero baseline) and its spec entry.",
        "check": "reuse",
    },
    {
        "id": "C-W7-D5", "title": "The progression on the T4, and a README table nobody types",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Run all five stages of the project on the T4 under one protocol, and generate the README's results table from those runs.",
        "before": ["The memory chart is merged."],
        "understand": C_W7_D5_MD, "understand_min": 8, "read": "reuse",
        "code_min": 20, "test_min": 12, "ship_min": 8,
        "files": {
            "folio/bench/table.py": {"purpose": "The README's table, from results files.", "chunks": [
                ('"""', None, "Usage", ["Print the table, or rewrite it in the README."]),
                ("# (column title", None, "Columns", ["Each column: its title, the metric's name in the results file, a multiplier (seconds → ms), decimals and a unit."]),
                ("def cell(", None, "`cell`", ["`12.3 ± 0.4 s` for an aggregate of repeats, `12.3 s` for a single run (no interval)."]),
                ("def results_table(", None, "`results_table`", ["A header row, the `|---|` row, then one row per variant, in the order given."]),
                ("def update_readme(", None, "`update_readme`", [
                    "Refuses a README without both markers.",
                    "`re.DOTALL` lets `.*?` cross line breaks; `?` makes it stop at the first end marker.",
                    "A `lambda` as the replacement means the table is inserted as-is (a `\\\\` in it isn't treated specially)."]),
                ("def main(", None, "Command line", ["Takes the progression entries from the chart spec: the table and the chart always show the same runs."]),
            ]},
            "results/charts/spec.json": {"purpose": "The progression points at the T4 runs.", "chunks": [
                ('"results/progression-t4/nocache-agg.json"', '"results/progression-t4/paged-agg.json"', "Five variants", ["Aggregate files (mean and CI over 3 repeats) from the T4."]),
            ]},
            "notebooks/colab_benchmark.py": {"purpose": "The progression, as a notebook cell.", "chunks": [
                ("PROGRESSION = False", ".", "Parameter", ["Off by default: about 1.5 hours."]),
                ("# %% 10. Progression", "if PROGRESSION:", "The five variants", ["Each one's server flags, from the table in today's reading."]),
                ("    for variant, flags in PROGRESSION_FLAGS.items():", "folio.bench.table --readme README.md", "Running them", [
                    "A fresh server per variant, the same run command for each (3 repeats), results copied to Drive after each.",
                    "Last, the README table is regenerated."]),
                ("# %% 11. Copy everything", ".", "", ["The final copy is now cell 11."]),
            ]},
            "README.md": {"purpose": "The Results section.", "chunks": [
                ("Official numbers come from", "before it is measured.", "Where numbers come from", ["The T4 and the protocol for official numbers; laptop numbers are informal."]),
                ("### Progression: what each stage buys", "![Progression chart]", "The progression", ["The workload in one line, how the table is made, and the markers (invisible on GitHub)."]),
                ("### Charts", "Rebuild every chart", "Charts", ["Every chart with the question it answers and the week it lands."]),
            ]},
            "tests/bench/test_table.py": {"step": "test", "purpose": "The table and the README update.", "chunks": [
                ("import json", None, "Imports", ["Results writing and aggregation from earlier weeks."]),
                ("def fake_run(", None, "`fake_run`", ["Four requests with known timings, scaled per repeat."]),
                ("def test_single_runs", None, "One run", ["Values without `±`."]),
                ("def test_aggregates", None, "Three repeats", ["Mean ± CI, and the right number of columns."]),
                ("def test_update_readme", None, "Rewriting", ["Only the part between the markers changes."]),
                ("def test_readme_without_markers", None, "No markers", ["A clear error."]),
                ("def test_cli_reads_the_spec", None, "From the spec", ["The command reads the progression entries."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_table.py", "5 passed"),
                     {"title": "Run the progression on the T4", "cmd": "# In the Colab notebook: set PROGRESSION = True, then Runtime → Run all",
                      "explain": "About 1.5 hours. The last step rewrites the README's table; download `results/progression-t4/`, the new `README.md` and the chart, and commit them in the integration PR."},
                     CI_CHECKS],
        "notes": "what the progression shows, in two sentences you'd say in an interview.",
        "pr_body": "Adds folio/bench/table.py (README results table generated between markers, mean ± CI), points the progression spec at T4 aggregates, adds the progression cell to the notebook and rewrites the README's Results section. Week 7 milestone (C).",
        "check": C_W7_D5_CHECK,
    },
]

# ============================================================ DAY 6
W7_TEACH = """About 6 minutes each.

- **A:** the factory's one block count, the token-match evidence (tiny, real, HTTP), the profile and the 37% batched-decode speedup, and INT8's 6,336 bytes per token.
- **B:** from `--memory` to 4,531 blocks, the three ways to get a 400 (and when 429), preemption by recompute and why newest first, and what preemption cost in the measured example.
- **C:** the experiment's definition and predictions, reserved vs paged (4 vs 8 in the test), the bisection, and the memory chart's rules."""
W7_REVIEW = "A reviews B's preemption code, B reviews C's reserved mode, C reviews A's INT8 pool."
W7_MILESTONE = "**Week 7 milestone:** the server runs under a memory cap with admission control and preemption; the paged engine matches Hugging Face token for token; the memory-cap experiment and the progression are ready to run on the T4."
for _t, _tag in (("A", None), ("B", None), ("C", "v0.7")):
    DAYS.append(integration_day(
        f"{_t}-W7-D6", "Integration: the memory cap, preemption, the experiment, tag v0.7",
        "Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built." + (" Then tag v0.7." if _tag else ""),
        merge_note="Merge A's factory before B's budget (B uses kv_bytes_per_token), B's admission before C's reserved mode, and each track's PRs in day order (several touch folio/server/__main__.py).",
        teach=W7_TEACH, review=W7_REVIEW, milestone=W7_MILESTONE, tag=_tag))
