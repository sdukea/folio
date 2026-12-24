"""Week 5 day pages: packed batches, prefill stalls and scheduling policies, rate sweeps and charts."""

from common import integration_day
from week01 import CI_CHECKS
from week02 import run_tests

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W5-D1", "title": "Packed batches: one row of tokens, many sequences",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Turn a scheduler step into one row of token ids, plus the offsets that say where each sequence starts and ends, so a whole batch can go through the model in one pass.",
        "before": ["Week 4 is merged and tagged v0.4."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 16, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/interfaces.py": {"purpose": "The shared description of a packed batch's layout, which B's and C's code also see.", "chunks": [
                ("=import torch", ".", "Import", ["The new dataclass holds tensors."]),
                ("class AttnMetadata^1", "cu_query_lens: torch.Tensor", "`AttnMetadata`", [
                    "`is_prefill`: whether this step processes prompts or one new token per sequence.",
                    "`query_lens`: how many tokens each sequence adds this step (its prompt length in a prefill, 1 in a decode).",
                    "`seq_lens`: each sequence's total length after this step, which is what attention reads from the cache.",
                    "`cu_query_lens`: running totals with a 0 in front, so sequence i's tokens are `row[cu[i]:cu[i+1]]`. \"cu\" stands for cumulative; FlashAttention and vLLM use the same name."]),
            ]},
            "folio/model/batch.py": {"purpose": "Builds the packed batch the model will read from Wednesday.", "chunks": [
                ('"""', None, "Imports", ["B's `make_inputs` already lists every token and position in order; this file only turns them into tensors."]),
                ("@dataclass", None, "`PackedBatch`", [
                    "`input_ids` and `positions` are one flat row each: no padding, so a 1-token sequence costs 1 slot, not as many as the longest prompt.",
                    "`last_token_index` says where each sequence's last token sits in the row. Only that token's scores are needed to choose the next token."]),
                ("def build_packed_batch(", None, "`build_packed_batch`", [
                    "`torch.cumsum` turns query lengths [3, 2] into [3, 5]; putting 0 in front gives `cu = [0, 3, 5]`.",
                    "`cu[1:] - 1` is each sequence's last index: [2, 4].",
                    "`device` lets the runner build the batch straight on the GPU."]),
            ]},
            "tests/model/test_batch.py": {"step": "test", "purpose": "Worked examples you can check by hand.", "chunks": [
                ("import random", None, "A helper", ["A running sequence with a given prompt."]),
                ("def test_prefill_packing", None, "Prefill", ["Prompts [5, 6, 7] and [8, 9]: one row of 5 ids, positions restart at 0 for the second sequence, `cu = [0, 3, 5]`."]),
                ("def test_decode_packing", None, "Decode", ["After each sequence has one output token, the row is just the two new tokens, at positions 3 and 2."]),
                ("def test_matches_make_inputs", None, "Agrees with B", ["Five random prompts give exactly the lists `make_inputs` gives."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_batch.py", "3 passed"), CI_CHECKS],
        "notes": "draw the packed row, the positions and cu_query_lens for prompts of lengths 4, 1 and 3.",
        "pr_body": "Adds AttnMetadata to folio/interfaces.py and build_packed_batch (flat ids/positions, cu_query_lens, last_token_index).",
        "check": "reuse",
    },
    {
        "id": "A-W5-D2", "title": "The per-sequence causal mask for packed prefill",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Let several prompts share one attention call without seeing each other: each token attends only to earlier tokens of its own sequence.",
        "before": ["Packed batches are merged."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/model/masks.py": {"purpose": "The mask that keeps packed sequences apart.", "chunks": [
                ('"""', None, "Imports and the convention", ["In this file True means \"may attend\". Week 4's masks used True for \"blocked\", so attention flips it with `~`."]),
                ("def seq_ids(", None, "`seq_ids`", ["`repeat_interleave` repeats sequence number i `query_lens[i]` times: lengths [3, 2] give [0, 0, 0, 1, 1]."]),
                ("def packed_causal_mask(", None, "`packed_causal_mask`", [
                    "`sid[:, None] == sid[None, :]` compares every token with every token: a [T, T] grid that is True only inside each sequence's own square.",
                    "`positions[None, :] <= positions[:, None]` is the usual causal rule: a key may not come after the query.",
                    "Both must hold, so the result is a staircase of small triangles down the diagonal."]),
            ]},
            "folio/model/attention.py": {"purpose": "Attention gains a packed path next to the one-sequence path.", "chunks": [
                ("from folio.interfaces import", ".", "Import", ["The batch layout."]),
                ("from folio.model.masks import", ".", "Import", ["The new mask."]),
                ("    def forward_packed(", "return self.o_proj(", "`forward_packed`", [
                    "The projections and RoPE are the same as before but run once over the whole row of `T` tokens.",
                    "`cos` and `sin` were looked up at each token's own position, so the second prompt's first token is rotated as position 0.",
                    "`repeat_kv` expands the 2 key/value heads to the 14 query heads, as in Week 2.",
                    "The mask does the rest: SDPA computes a [T, T] score grid, and everything outside a token's own triangle is ignored."]),
                ("    @staticmethod", "return torch.cat([torch.arange", "`_positions`", ["Rebuilds positions 0, 1, 2… for each sequence from the query lengths. That is right for prompts; decode (Thursday) won't need it."]),
            ]},
            "tests/model/test_packed_attention.py": {"step": "test", "purpose": "Packing changes nothing about each sequence's result.", "chunks": [
                ("import torch", None, "Helpers", [
                    "`meta_for` builds the layout for given prompt lengths.",
                    "`packed_run` concatenates prompts, runs them together and splits the output; `solo_run` runs one prompt the Week 2 way."]),
                ("def test_mask_example", None, "The mask by hand", ["Lengths [3, 2] give a 3×3 triangle and a 2×2 triangle, with nothing between them."]),
                ("@torch.no_grad()^0", None, "Packed equals solo", ["Prompts of 4, 1 and 6 tokens packed together give the same output as each run alone, to 10⁻⁵."]),
                ("def test_order_invariance^1", None, "Order doesn't matter", ["Packing a, b, c or c, a, b gives each sequence the same output."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_packed_attention.py", "3 passed"), CI_CHECKS],
        "notes": "draw the 5×5 mask for lengths [3, 2], and explain what would go wrong without the same-sequence check.",
        "pr_body": "Adds packed_causal_mask (per-sequence causal staircase) and Qwen2Attention.forward_packed; packed output equals solo and doesn't depend on order.",
        "check": "reuse",
    },
    {
        "id": "A-W5-D3", "title": "Packed prefill through the full model, writing per-sequence caches",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Run a packed prefill through all 24 layers, saving each sequence's keys and values in its own cache, and score only each sequence's last token.",
        "before": ["The packed mask is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/cache/store.py": {"purpose": "Holds every running request's cache. Week 6 replaces it with one shared paged pool behind the same methods.", "chunks": [
                ('"""', None, "Imports", ["The Week 4 cache, the batch layout and the model config."]),
                ("class SeqCacheStore", "self.caches: dict", "A dictionary of caches", ["One `ContiguousKVCache` per request id. dtype and device match the model's weights."]),
                ("def add(", None, "`add` and `free`", ["`add` makes a cache for a new request; `free` drops it. `pop(..., None)` makes freeing twice harmless."]),
                ("def write(", None, "`write`: splitting the row", [
                    "The packed keys and values `[T, kv_heads, head_dim]` are cut with `cu_query_lens`: rows `cu[i]` to `cu[i+1]` belong to request i.",
                    "`seq_lens − query_lens` is where this step's tokens start in that request's cache: 0 for a prompt, the old length for a decode token."]),
                ("def read(", None, "`read`", ["Passes through to the request's own cache."]),
            ]},
            "folio/model/attention.py": {"purpose": "Packed attention can now save keys and values.", "chunks": [
                ("from folio.cache.store import", ".", "Import", ["The store."]),
                ("    def forward_packed(", "    ) -> torch.Tensor:", "New parameters", ["A store, the request ids in batch order and the layer number. Without a store nothing is saved, so Tuesday's tests still pass."]),
                ("With a store,", ".", "Docstring", ["One more sentence."]),
                ("if store is not None:", "store.write(", "Saving", ["Keys are saved after RoPE and before `repeat_kv`: the cache keeps 2 heads, not 14, as in Week 4."]),
            ]},
            "folio/model/qwen2.py": {"purpose": "The layer, the model and the language-model head each get a packed path.", "chunks": [
                ("from folio.cache.store import", "from folio.model.attention import", "Imports", ["The store, the layout and the batch."]),
                ("from folio.model.batch import", ".", "Import", ["The packed batch type."]),
                ("    def forward_packed(", "return h + self.mlp", "The layer", ["Exactly the Week 2 layer (norm, attention, add; norm, MLP, add), with the packed attention call."]),
                ("    def forward_packed(", "return self.norm(x)", "The model", [
                    "Embeds the row, looks up cos and sin at each token's position, runs every layer (layer i writes slot i of each cache) and applies the final norm.",
                    "The MLP and norms work token by token, so packing doesn't affect them at all."]),
                ("    def forward_packed(", "return hidden[batch.last_token_index]", "The head", [
                    "`hidden[batch.last_token_index]` picks each sequence's last token: `[num_seqs, hidden]`.",
                    "Only those rows go through the 151,936-wide output layer, giving one row of scores per sequence."]),
            ]},
            "tests/model/test_packed_model.py": {"step": "test", "purpose": "Packed prefill gives the same scores and the same cache contents as one prompt at a time.", "chunks": [
                ("from pathlib import Path", None, "Setup", ["A tiny model with seeded random weights, and running sequences with greedy sampling."]),
                ("def packed_prefill(", None, "`packed_prefill`", ["Builds the sequences, a store with a cache for each, and one prefill step, then calls `forward_packed`."]),
                ("def solo_prefill(", None, "`solo_prefill`", ["One prompt the Week 4 way, with its own contiguous cache: the answer to compare against."]),
                ("PROMPTS = ", ".", "Three prompts", ["Lengths 5, 2 and 9."]),
                ("@torch.no_grad()^0", None, "Same scores", ["Each sequence's scores match the solo run to 10⁻⁴, and the chosen token is the same."]),
                ("def test_cache_contents_match^1", None, "Same cache", ["Every layer's saved keys and values match what the solo run saved."]),
                ("@pytest.mark.model", None, "The real model", ["Two chat prompts through Qwen pick the same next token packed as alone. Skipped if the weights aren't downloaded."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_packed_model.py", "3 passed", "The real-model test takes about 15 seconds."), CI_CHECKS],
        "notes": "why scoring only last_token_index saves work, and roughly how much for three 500-token prompts.",
        "pr_body": "Adds SeqCacheStore and forward_packed through layer, model and LM head; packed prefill equals solo prefill in scores and cache contents (tiny and real model).",
        "check": "reuse",
    },
    {
        "id": "A-W5-D4", "title": "Packed decode: one new token per sequence, many caches",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Handle decode steps in the packed path: each sequence's single new token attends to that sequence's whole cached history.",
        "before": ["Packed prefill is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/model/attention.py": {"purpose": "`forward_packed` now handles both kinds of step.", "chunks": [
                ('"""Attention for a packed batch', "With a store, every sequence", "Docstring", ["Describes both kinds of step."]),
                ("if meta.is_prefill:", "return self.o_proj(", "Two branches", [
                    "Prefill: unchanged from Tuesday.",
                    "Decode: each row of `q` is one sequence's newest token, and it needs that sequence's cache, so the work moves to `_decode_packed`."]),
                ("    def _decode_packed(", "return torch.cat(outs)", "`_decode_packed`", [
                    "For each sequence: read its keys and values up to `seq_lens[i]`, which already include the token just written.",
                    "The query is the newest token, so every key is earlier and nothing is blocked: an all-False mask.",
                    "This loops over sequences, one small attention call each. Week 6's paged attention reads every cache in one call; the projections and MLP, most of the work, are already batched."]),
            ]},
            "tests/model/test_packed_decode.py": {"step": "test", "purpose": "Packed decoding gives exactly the tokens one-at-a-time generation gives.", "chunks": [
                ("import torch", None, "Helpers", ["A tiny model and running sequences."]),
                ("class PackedLoop", None, "`PackedLoop`", [
                    "Plays the engine by hand: on a prefill it adds caches, then it builds the batch, runs `forward_packed` and appends each sequence's greedy token."]),
                ("PROMPTS = ", ".", "Three prompts", ["Lengths 4, 1 and 3."]),
                ("@torch.no_grad()^0", None, "Equal to solo generation", ["One prefill and five decode steps give each sequence exactly the 6 tokens `generate_cached` gives."]),
                ("def test_staggered_join^1", None, "A late joiner", ["A fourth request is prefilled alone after the others have started, then all four decode together. Every sequence still matches."]),
                ("def test_decode_positions^1", None, "Positions", ["In a decode step each token's position is its sequence's length minus 1."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_packed_decode.py", "3 passed"), CI_CHECKS],
        "notes": "which parts of a decode step are batched now and which still loop per sequence.",
        "pr_body": "forward_packed handles decode: each sequence's new token attends to its own cache; packed decode equals generate_cached, including a staggered join.",
        "check": "reuse",
    },
    {
        "id": "A-W5-D5", "title": "BatchedRunner: one forward pass per step",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Wrap the packed model in a ModelRunner, so B's engine runs every scheduled sequence in one forward pass, and make it selectable in the server.",
        "before": ["Packed decode is merged.", "B's conformance suite (B-W5-D3) is merged: you add your runner to it."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/model/runner.py": {"purpose": "The third runner, next to `NoCacheRunner` and `CachedRunner`.", "chunks": [
                ("from folio.cache.store import", ".", "Import", ["The store."]),
                ("from folio.model.batch import", ".", "Import", ["The batch builder."]),
                ("class BatchedRunner", "self.store = ", "Setup", ["One store for all requests, on the model's device and dtype."]),
                ("@torch.no_grad()^0", None, "`execute`", [
                    "On a prefill, each newcomer gets a cache sized for its prompt plus `max_tokens`, so it can never overflow.",
                    "Then: build the batch, one `forward_packed` call, and the Week 4 sampler picks one token per sequence. `CachedRunner` called the model once per sequence; this calls it once per step."]),
                ("def free(", None, "`free`", ["Frees the request's cache and its random generator."]),
            ]},
            "folio/server/__main__.py": {"purpose": "The server can run the new runner.", "chunks": [
                ("from folio.model.runner import", ".", "Import", ["All three runners."]),
                ("RUNNERS = ", ".", "`--runner batched`", ["One more entry in the table."]),
            ]},
            "tests/conformance/test_runner_contract.py": {"step": "test", "purpose": "Your runner joins B's conformance suite.", "chunks": [
                ("from folio.model.runner import", ".", "Import", ["Adds `BatchedRunner`."]),
                ('"batched":', ".", "One line", ["Every contract test now also runs against the batched runner."]),
            ]},
            "tests/model/test_batched_runner.py": {"step": "test", "purpose": "Through the real engine.", "chunks": [
                ("from folio.engine.engine import", None, "Serving a workload", ["Four requests of different lengths through `LLMEngine` with continuous batching; returns every request's tokens."]),
                ("def test_batched_equals_cached", None, "Same tokens", ["The batched runner gives exactly the cached runner's tokens for every request."]),
                ("def test_free_releases_cache", None, "Nothing left behind", ["After everything finishes, the store is empty."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_batched_runner.py tests/conformance", "19 passed", "Your 2 tests plus the conformance suite, now 17 tests with the batched runner."), CI_CHECKS],
        "notes": "how many model calls a step with 8 running sequences makes with CachedRunner and with BatchedRunner.",
        "pr_body": "Adds BatchedRunner (one forward_packed call per engine step), --runner batched on the server, and the runner to the conformance suite.",
        "check": "reuse",
    },
]

# ============================================================ TRACK B
DAYS += [
    {
        "id": "B-W5-D1", "title": "Prefill/decode interference and the token budget",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Record when every output token is made, and measure how long running requests freeze while a long prompt is prefilled.",
        "before": ["Week 4 is merged and tagged v0.4."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 20, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/interfaces.py": {"purpose": "Each sequence remembers when each of its tokens was made.", "chunks": [
                ("token_times:", ".", "`token_times`", ["`field(default_factory=list)` gives every sequence its own empty list (a plain `= []` would be shared by all of them)."]),
            ]},
            "folio/engine/engine.py": {"purpose": "One line in `step`.", "chunks": [
                ("seq.token_times.append(now)", ".", "Stamping", ["Every new token gets the step's clock reading, the same `now` used for the first-token time."]),
            ]},
            "folio/engine/stats.py": {"purpose": "Statistics computed from the timestamps.", "chunks": [
                ('"""', None, "Imports", ["Just the engine type."]),
                ("def inter_token_gaps(", None, "`inter_token_gaps`", [
                    "`zip(times, times[1:])` pairs each timestamp with the next; the differences are the gaps a user sees between words.",
                    "`strict=False` because the two lists differ in length by one, on purpose."]),
            ]},
            "scripts/measure_stalls.py": {"purpose": "A repeatable experiment with fake timings, so the numbers are exact on any laptop.", "chunks": [
                ('"""', None, "Imports and costs", ["Decode costs 25 ms per step; prefill 2 ms per prompt token. Round numbers that make the arithmetic easy to check."]),
                ("class FakeClock", None, "`FakeClock`", ["A clock that only moves when told to. The engine reads it like `time.monotonic`."]),
                ("class TimedRunner", None, "`TimedRunner`", ["The fake model, but each step moves the clock forward by what that step would cost, instead of sleeping."]),
                ("def scenario(", None, "`scenario`", [
                    "Four short requests start decoding. After 5 steps the long prompts arrive. Then the engine runs to the end.",
                    "Returns each running request's longest gap: normally 25 ms, much longer if a prefill landed between two of its tokens."]),
                ("def main(", None, "Two experiments", ["One 1,000-token prompt with the default budget, and two 400-token prompts with a 512-token budget."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "tests/engine/test_stalls.py": {"step": "test", "purpose": "The experiment's numbers, pinned.", "chunks": [
                ("import sys", None, "Imports", ["Scripts aren't a package, so the test adds `scripts/` to the import path first (hence `noqa: E402`)."]),
                ("def test_stall_equals_prefill_cost", None, "The stall is the prefill", ["Every running request's longest gap is one decode step plus exactly 1,000 × 2 ms."]),
                ("def test_budget_splits_admission", None, "The budget splits admission", ["Two 400-token prompts don't fit a 512-token budget together, so they're prefilled in separate steps."]),
                ("def test_gaps_normal_decode", None, "Without newcomers", ["Every gap is exactly 25 ms."]),
                ("def test_token_times_recorded", None, "Timestamps", ["3 tokens give 3 timestamps and 2 gaps."]),
            ]},
            "docs/design.md": {"purpose": "You record the measurement and what it means.", "chunks": [
                ("### Prefill stalls running requests", None, "The write-up", [
                    "The table comes straight from the script.",
                    "The key point: a prefill step contains only newcomers, so everyone already running waits for it. The budget splits the work but doesn't shorten the freeze, because the split steps still run back to back."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_stalls.py", "4 passed"),
                     {"title": "Run the experiment", "cmd": "python scripts/measure_stalls.py", "explain": "Fake timings, so you get exactly these numbers.",
                      "expect": "budget 4096, newcomers [1000]:\n  run0 longest gap  2025.0 ms (normal 25 ms)\n...\nbudget  512, newcomers [400, 400]:\n  run0 longest gap  1625.0 ms (normal 25 ms)"},
                     CI_CHECKS],
        "notes": "what a user would see during a 2-second stall, and why the 512 budget barely helps.",
        "pr_body": "Adds Sequence.token_times, engine/stats.py (inter_token_gaps) and scripts/measure_stalls.py; documents 2,025 ms / 1,625 ms stalls in docs/design.md.",
        "check": "reuse",
    },
    {
        "id": "B-W5-D2", "title": "Prefill-first vs decode-first: two admission policies",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Add a decode-first policy that never makes a newcomer wait forever, compare it with prefill-first, and report the trade-off honestly.",
        "before": ["The stall measurement is merged."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 20, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "The continuous scheduler gets a `policy` option.", "chunks": [
                ('policy="prefill_first": when', 'runs, or when the first waiting', "Docstring", ["Both policies in two sentences."]),
                ("    def __init__(", "self._head_wait = 0", "New settings", [
                    "`policy` defaults to prefill-first, so existing code behaves as before. A typo raises `ValueError` instead of silently picking one.",
                    "`max_wait_steps` bounds decode-first: without it, a newcomer could wait as long as the longest running reply.",
                    "`_head_wait` counts decode steps that ran while a slot was free and someone was waiting."]),
                ("if self._should_admit(free):", "self._head_wait = 0", "Admitting resets the count", ["The decision moves into `_should_admit`."]),
                ("if self.waiting and free > 0:", "self._head_wait += 1", "Counting the wait", ["Only counts steps where the newcomer could have started but didn't."]),
                ("    def _should_admit(", "return self._head_wait >= self.max_wait_steps", "`_should_admit`", [
                    "No one waiting or no free slot: don't admit.",
                    "Prefill-first, or nothing running (no one to stall): admit.",
                    "Decode-first: admit only once the first waiting request has waited `max_wait_steps`."]),
            ]},
            "tests/engine/conftest.py": {"step": "test", "purpose": "Every engine test now also runs with decode-first.", "chunks": [
                ('"continuous-decode-first":', ".", "One line", ["The lifecycle tests from Week 3 must pass under the new policy too."]),
            ]},
            "scripts/compare_policies.py": {"purpose": "The experiment.", "chunks": [
                ('"""', None, "Imports", ["Reuses Monday's fake clock and timed runner."]),
                ("def run_policy(", None, "`run_policy`", [
                    "Six long replies (400 tokens) stream while a 100-token newcomer arrives every 12 steps, 30 newcomers in all.",
                    "Measures the newcomers' mean TTFT, how many gaps in the long replies were longer than a normal step (stalls), and the longest gap."]),
                ("def main(", None, "The table", ["One row per policy."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "tests/engine/test_policies.py": {"step": "test", "purpose": "The rules and the trade-off.", "chunks": [
                ("import sys", None, "Imports", ["Adds `scripts/` to the import path, as on Monday."]),
                ("def test_unknown_policy", None, "Typos fail", ["An unknown policy name raises."]),
                ("def test_decode_first_bounded_wait", None, "The wait is bounded", ["With `max_wait_steps=10`, the newcomer's prefill comes exactly 11 steps after the first one: 10 waited decode steps, then admission."]),
                ("def test_policy_tradeoff", None, "The trade-off", ["Prefill-first gives newcomers lower TTFT; decode-first gives the long replies no more stalls."]),
            ]},
            "docs/design.md": {"purpose": "You record the comparison and the decision.", "chunks": [
                ("### Prefill-first vs decode-first", None, "The write-up", [
                    "Decode-first made newcomers wait 10× longer and saved only 12 stalls out of 174, because slots free up one at a time and each newcomer still needs its own prefill.",
                    "The decision: keep prefill-first. The real fix for stalls is chunked prefill, which is designed in B-W8-D3 (docs/future-work.md)."]),
            ]},
        },
        "test_run": [run_tests("tests/engine", "149 passed", "Every engine test, now also under decode-first."),
                     {"title": "Compare the policies", "cmd": "python scripts/compare_policies.py", "explain": "Run from the repository root.",
                      "expect": "policy           newcomer TTFT  stalls  longest gap\nprefill_first           201 ms     174       225 ms\ndecode_first           2120 ms     162       225 ms"},
                     CI_CHECKS],
        "notes": "the case for and against decode-first in your own words, and what chunked prefill would change.",
        "pr_body": "Adds ContinuousScheduler(policy='decode_first', max_wait_steps) with bounded waiting, scripts/compare_policies.py and the result in docs/design.md (prefill-first stays the default).",
        "check": "reuse",
    },
    {
        "id": "B-W5-D3", "title": "A conformance suite for ModelRunners",
        "time": {"learn_min": 15, "build_min": 38},
        "goal": "Write down the rules every ModelRunner must follow as tests, and run them against every runner so A's BatchedRunner is checked the moment it's added.",
        "before": ["The policies are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 4, "test_min": 28, "ship_min": 6,
        "files": {
            "tests/conformance/test_runner_contract.py": {"step": "test", "purpose": "The contract, as tests.", "chunks": [
                ('"""', None, "Imports", ["The fake runner and both real runners."]),
                ("VOCAB = ", None, "A tiny model", ["Seeded random weights, so two calls build identical models."]),
                ("RUNNERS: dict", None, "The runner table", ["Name to factory. A factory, not an instance, so each test gets a fresh runner with no leftover caches."]),
                ("@pytest.fixture", None, "`make_runner`", ["`params=sorted(RUNNERS)` makes pytest run every test once per runner; the test ids show which, e.g. `test_staggered_join[cached]`."]),
                ("def make_seq(", None, "Helpers", [
                    "`make_seq`: a running sequence with greedy sampling.",
                    "`step`: one `execute` call, appending each returned token like the engine does."]),
                ("def run_sequences(", None, "`run_sequences`", [
                    "Generates `max_tokens` for every prompt. `join_at` lets a prompt join late: it's prefilled alone while the others keep decoding, the situation continuous batching creates."]),
                ("def test_one_token_per_sequence", None, "Rule 1", ["One valid token id per sequence, in order."]),
                ("def test_prefill_then_decode", None, "Rule 2", ["A prefill followed by decodes produces the right number of tokens."]),
                ("def test_staggered_join", None, "Rule 3", ["A request joining at step 3 doesn't disturb the others."]),
                ("def test_batch_independence", None, "Rule 4", ["A sequence's tokens are the same alone or with neighbours. This is the rule a batching bug breaks."]),
                ("def test_real_runners_agree", None, "The two real runners agree", ["Same model, same prompts: the no-cache and cached runners give the same tokens."]),
            ]},
        },
        "test_run": [run_tests("tests/conformance", "13 passed", "4 rules × 3 runners, plus the agreement test.")],
        "test_prep": [{"title": "Create the folder", "cmd": "mkdir -p tests/conformance", "explain": "A new test folder."}],
        "notes": "which rule you think a batching bug would break first, and why.",
        "pr_body": "Adds tests/conformance/test_runner_contract.py: four contract rules run against every runner in RUNNERS, plus nocache == cached.",
        "check": "reuse",
    },
    {
        "id": "B-W5-D4", "title": "Engine statistics at GET /v1/engine/stats",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Give the engine a stats snapshot (queue sizes, step counts, the last step's size and time) and serve it, so you can watch continuous batching happen through the real server.",
        "before": ["The conformance suite is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/engine/engine.py": {"purpose": "The engine times each step and reports a snapshot.", "chunks": [
                ("self._last_step_s = 0.0", ".", "A new field", ["How long the latest forward pass took."]),
                ("started = self.clock()", ".", "Timing the step", ["Read the clock before the model runs…"]),
                ("self._last_step_s = now - started", ".", "Step time", ["…and after: just the model's time."]),
                ("    def stats(", "=}", "`stats`", [
                    "Running and waiting come from the scheduler's queues; finished from the sequences.",
                    "Step counts come from the timeline B built in Week 4: `kind` is `P` for prefill, `D` for decode.",
                    "Plain numbers only, so it turns into JSON directly."]),
            ]},
            "folio/server/bridge.py": {"purpose": "The bridge passes it through.", "chunks": [
                ("    def stats(", None, "`stats`", ["Only reads numbers, so it's safe while the engine thread is mid-step; at worst a number is one step old."]),
            ]},
            "folio/server/fake_engine.py": {"purpose": "The fake engine answers in the same format.", "chunks": [
                ("    def stats(", None, "`stats`", ["All zeros, with exactly the real keys, so C's code can be tested against the fake server."]),
            ]},
            "folio/server/app.py": {"purpose": "The endpoint.", "chunks": [
                ("from fastapi import", ".", "Import", ["`HTTPException` sends an error status."]),
                ('@app.get("/v1/engine/stats")', "return app.state.engine.stats()", "`GET /v1/engine/stats`", ["An engine without `stats` gets a clear 404 rather than a crash."]),
            ]},
            "tests/engine/test_stats.py": {"step": "test", "purpose": "The snapshot, the endpoint, and the real model sharing steps.", "chunks": [
                ("import asyncio", None, "Setup", ["The expected keys, and a one-character-per-token tokenizer for the bridge."]),
                ("def test_stats_counts", None, "The counts add up", ["Running + waiting + finished is every request; steps is prefill + decode steps."]),
                ("def test_stats_endpoint", None, "Through the server", ["After one completion, the endpoint reports 1 finished."]),
                ("@pytest.mark.model", None, "The real model", ["Four requests of 8 tokens through the real model and bridge take fewer than 32 steps: they shared steps instead of taking turns."]),
            ]},
            "docs/design.md": {"purpose": "A short section on monitoring.", "chunks": [
                ("### Watching the engine", None, "The write-up", ["What the numbers are and that C's sweep uses them to wait until the server is idle."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_stats.py", "3 passed", "The real-model test takes about 20 seconds."),
                     {"title": "Watch it live", "cmd": "python -m folio.server --device mps --runner cached\ncurl -s localhost:8000/v1/engine/stats",
                      "explain": "Start the server in one terminal; in another, run the curl while a benchmark is running (use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere).",
                      "expect": "{\"running\":4,\"waiting\":2,\"finished\":12,\"steps\":388,...}"},
                     CI_CHECKS],
        "notes": "what the stats showed while requests arrived and drained.",
        "pr_body": "Adds LLMEngine.stats() (queues, step counts, last step size/time), GET /v1/engine/stats via the bridge (404 if unsupported), fake-engine stats, and a design note.",
        "check": "reuse",
    },
    {
        "id": "B-W5-D5", "title": "End-to-end equality: batched results equal sequential results",
        "time": {"learn_min": 10, "build_min": 40},
        "goal": "Prove batch invariance end to end: every request gets the same greedy tokens whether it runs alone or in a full batch, with the tiny model and the real one.",
        "before": ["A's BatchedRunner (A-W5-D5) is merged: these tests use it."],
        "understand": "reuse", "understand_min": 6, "read": "reuse",
        "code_min": 4, "test_min": 30, "ship_min": 6,
        "files": {
            "tests/e2e/test_batched_equals_sequential.py": {"step": "test", "purpose": "The strongest check that batching is correct.", "chunks": [
                ('"""', None, "Workload", ["Eight prompts with different lengths and different `max_tokens`, so requests join and leave at different steps."]),
                ("def tiny_model(", None, "Helpers", [
                    "`run` serves the workload with the batched runner. `max_num_seqs=1` makes it sequential; `max_num_seqs=8` batches everyone.",
                    "`explain` turns a failure into \"r3 differs at token 4\" using A's `first_divergence`."]),
                ("def test_tiny_batched_equals_sequential", None, "Tiny model", ["Sequential and batched give identical tokens for all eight requests."]),
                ("class IdTokenizer", None, "Through the bridge", ["Prompts are written as numbers in text, so the bridge's tokenizer just splits them. Eight concurrent `generate` calls give the same tokens as the sequential run."]),
                ("@pytest.mark.model", None, "The real model", [
                    "Three chat prompts, 32 tokens each, through real Qwen in float32 on the CPU.",
                    "Float32 matters: in float16, different batch shapes can round differently and flip a near-tie. That is a known effect in every serving system, not a bug."]),
            ]},
        },
        "test_prep": [{"title": "Create the folder", "cmd": "mkdir -p tests/e2e", "explain": "End-to-end tests get their own folder."}],
        "test_run": [run_tests("tests/e2e", "3 passed", "The real-model test takes about a minute.")],
        "notes": "why the real-model test uses float32, and what you'd do if it failed in float16.",
        "pr_body": "Adds tests/e2e/test_batched_equals_sequential.py: batched == sequential for 8 requests (direct and through the bridge) and for real Qwen in float32.",
        "check": "reuse",
    },
]

# ============================================================ TRACK C
DAYS += [
    {
        "id": "C-W5-D1", "title": "BurstGPT replay: real arrival patterns with time scaling",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Replay real request times and lengths from the BurstGPT trace, sped up or slowed down to any average rate while keeping its bursts.",
        "before": ["Week 4 is merged and tagged v0.4.", "`data/processed/burstgpt.parquet` exists (from Week 1's data script)."],
        "understand": "reuse", "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/traces.py": {"purpose": "Turns the trace into payloads and send times for the load generator.", "chunks": [
                ('"""', None, "Imports", ["`pyarrow.parquet` reads the processed trace from Week 1."]),
                ("def synthetic_prompt(", None, "`synthetic_prompt`", [
                    "The trace has lengths, not text. `\"hello\" + \" hello\" * (n − 1)` is exactly n tokens for Qwen's tokenizer: \"hello\" and \" hello\" (with the space) are one token each.",
                    "Repeated words are fine for timing: the model's speed doesn't depend on what the words mean."]),
                ("def load_burstgpt(", None, "`load_burstgpt`", ["Reads n consecutive rows from `start` and shifts times so the first request is at 0."]),
                ("def scale_times(", None, "`scale_times`", [
                    "The trace's rate is (requests − 1) ÷ time span. Multiplying every time by original ÷ target changes the average rate but keeps the shape: a burst stays a burst, just faster or slower."]),
                ("def burstgpt_workload(", None, "`burstgpt_workload`", [
                    "One payload per row: a prompt of the recorded request length and `max_tokens` of the recorded response length.",
                    "Both are capped (prompts at 1,024, replies at `max_tokens_cap`) so one huge request can't dominate a laptop run. A zero-length response still asks for 1 token."]),
            ]},
            "folio/bench/run.py": {"purpose": "`--trace burstgpt` picks the new workload.", "chunks": [
                ("from folio.bench.traces import", ".", "Import", ["The workload builder."]),
                ('ap.add_argument("--trace"', ".", "The option", ["`poisson` (the default, from Week 4) or `burstgpt`."]),
                ('if args.trace == "burstgpt":', "times = arrival_times(", "Choosing the workload", ["BurstGPT supplies both the payloads and the times; otherwise it's Week 4's ShareGPT prompts with Poisson arrivals."]),
            ]},
            "tests/bench/test_traces.py": {"step": "test", "purpose": "Scaling, shifting, capping and the prompt length.", "chunks": [
                ("from pathlib import Path", None, "A tiny trace", ["Three rows written to a temporary Parquet file in the processed format."]),
                ("@pytest.mark.skipif", None, "Exact prompt lengths", ["1, 7 and 300 tokens with the real tokenizer. Skipped if the tokenizer isn't downloaded."]),
                ("def test_scale_times", None, "Scaling", ["Times [0, 1, 3, 6] are 0.5 requests per second; at 0.25 they double."]),
                ("def test_window_shift", None, "Shifting", ["The first request moves to time 0."]),
                ("def test_caps", None, "Caps", ["A 5,000-token prompt becomes 100 tokens, a 400-token reply 64, and a 0-token reply 1."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_traces.py", "6 passed"), CI_CHECKS],
        "notes": "plot or describe the gaps between the first 50 BurstGPT requests: how bursty is it compared with Poisson?",
        "pr_body": "Adds folio/bench/traces.py (BurstGPT loading, time scaling, exact-length synthetic prompts, caps) and bench.run --trace burstgpt.",
        "check": "reuse",
    },
    {
        "id": "C-W5-D2", "title": "Request-rate sweeps: finding where latency breaks",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Run the same workload at increasing rates, waiting for the server to go idle between rates and stopping once latency is clearly broken.",
        "before": ["BurstGPT replay is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/sweep.py": {"purpose": "One command for a whole sweep.", "chunks": [
                ('"""', None, "Imports", ["It reuses `bench.run` for each rate instead of copying it."]),
                ("async def wait_idle(", None, "`wait_idle`", [
                    "Polls `GET /v1/engine/stats` every half second until nothing is running or waiting, so one rate's leftovers don't slow the next.",
                    "B adds that endpoint on Thursday; until then the server answers 404 and the sweep just pauses 5 seconds.",
                    "Gives up with a clear error after 10 minutes rather than hanging forever."]),
                ("def parse_args(", None, "Options", [
                    "`--rates 0.5,1,2` lists the rates; `--tag` names the folder.",
                    "Two stopping rules: p99 TTFT above `--ttft-p99-limit`, or more than 5% of requests failing. Past that point higher rates only take longer and teach nothing.",
                    "`argparse.SUPPRESS` hides the options that exist only for tests."]),
                ("def run(", None, "`run`", [
                    "For each rate: wait until idle, run one benchmark into `results/sweep-<tag>/rate-<rate>.json`, read its summary, and check the stopping rules.",
                    "`--warmup 0` because the server is already warm after the first rate.",
                    "`index.json` lists the rates and files and why it stopped, so the charts (Thursday) know what to draw."]),
                ("def main(", None, "`main`", ["Prints where the index went."]),
            ]},
            "tests/bench/test_sweep.py": {"step": "test", "purpose": "The sweep against the in-process fake server.", "chunks": [
                ("import json", None, "A helper", ["Three rates of 5 synthetic requests each, with no idle pause."]),
                ("def test_sweep_writes_index", None, "The index", ["One file per rate, all present, and no early stop."]),
                ("def test_sweep_stops_early", None, "Early stopping", ["With a p99 limit of 0, the first rate already breaks it, so only one rate runs."]),
                ("async def test_wait_idle", None, "Waiting", ["A stand-in server that is busy on the first poll and idle on the second: `wait_idle` asks exactly twice."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_sweep.py", "3 passed"), CI_CHECKS],
        "notes": "what \"the knee\" of a latency-vs-rate curve means and why the sweep stops after it.",
        "pr_body": "Adds python -m folio.bench.sweep: rates in order, idle waits via /v1/engine/stats (5 s fallback), early stop on p99 TTFT or failure rate, index.json.",
        "check": "reuse",
    },
    {
        "id": "C-W5-D3", "title": "Static vs continuous batching on the real model",
        "time": {"learn_min": 10, "build_min": 45},
        "goal": "Let the server choose its scheduler from the command line, record the server's settings in every results file, and sweep static against continuous batching on the real model.",
        "before": ["The sweep is merged."],
        "understand": "reuse", "understand_min": 5, "read": "reuse",
        "code_min": 16, "test_min": 26, "ship_min": 6, "read_minutes": 5,
        "files": {
            "folio/server/__main__.py": {"purpose": "Scheduler options, and the settings as a dictionary.", "chunks": [
                ("from folio.engine.scheduler import (", ")", "Import", ["All three schedulers and their shared type."]),
                ("def parse_args(", "    ap = argparse", "`parse_args`", ["Parsing moves into its own function so tests can call it with a list of flags."]),
                ('ap.add_argument("--scheduler"', 'ap.add_argument("--max-num-batched-tokens"', "Three new options", ["Continuous with 8 sequences and 4,096 tokens per step by default, the values B has used all along."]),
                ("return ap.parse_args(argv)", ".", "Returning the options", ["`argv=None` means \"read the real command line\"."]),
                ("def make_scheduler(", None, "`make_scheduler`", ["Turns the options into a scheduler object."]),
                ("def server_config(", None, "`server_config`", ["Everything that affects performance, as plain values. The server shows it and every result saves it, so no number is ever separated from how it was measured."]),
                ("def build_real_app(", None, "`build_real_app`", ["Takes the parsed options, builds the chosen scheduler and passes `server_config` to the app."]),
                ("def main(", None, "`main`", ["Parse, build, serve."]),
            ]},
            "folio/server/app.py": {"purpose": "The config endpoint.", "chunks": [
                ("server_config: dict | None = None,", ".", "A new parameter", ["Optional, so tests and the fake server still work."]),
                ('@app.get("/v1/engine/config")', "return server_config or", "`GET /v1/engine/config`", ["Without a config it at least names the engine class."]),
            ]},
            "folio/bench/run.py": {"purpose": "Results record the server's settings.", "chunks": [
                ("=import httpx", ".", "Import", ["For one GET request."]),
                ('config["server"] = fetch_server_config(', ".", "Recording it", ["Stored under `config.server` in the results file."]),
                ("def fetch_server_config(", None, "`fetch_server_config`", ["Asks the server; an older server without the endpoint gives `{}` instead of an error."]),
            ]},
            "tests/server/test_cli.py": {"step": "test", "purpose": "Options, endpoint and results file, in-process.", "chunks": [
                ("import httpx", None, "Options build the scheduler", ["`--scheduler static --max-num-seqs 4` gives a static scheduler of size 4; no options give continuous."]),
                ("def config_app(", None, "The endpoint", ["The fake app with a config from options reports those options."]),
                ("def test_results_embed_server_config", None, "Saved with the results", ["A benchmark against that app writes `config.server.scheduler = \"static\"`."]),
            ]},
            "tests/server/test_disconnect.py": {"step": "test", "purpose": "Week 3's test uses the new signature.", "chunks": [
                ("from folio.server.__main__ import", ".", "Import", ["Also `parse_args`."]),
                ("with TestClient(build_real_app(", ".", "The call", ["`build_real_app` now takes parsed options."]),
            ]},
            "results/README.md": {"purpose": "You record the comparison.", "chunks": [
                ("## Week 5: static vs continuous", None, "The table and what it means", [
                    "Use your own numbers. Continuous batching cuts median TTFT five- to sevenfold at low rates: newcomers start at the next step instead of waiting for a whole group.",
                    "Throughput doesn't move, because the cached runner still runs a step's sequences one after another. A's batched runner (Friday) is what raises it."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_cli.py", "3 passed"),
                     {"title": "Start the server with static batching", "cmd": "python -m folio.server --device mps --runner cached --scheduler static --max-num-seqs 4",
                      "explain": "Use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere. Leave it running.", "expect": "Uvicorn running on http://127.0.0.1:8000"},
                     {"title": "Sweep it", "cmd": "python -m folio.bench.sweep --tag static --rates 0.5,1,2 --n 12", "explain": "In a second terminal. About 5 minutes.", "expect": "wrote results/sweep-static/index.json"},
                     {"title": "Repeat with continuous batching", "cmd": "python -m folio.server --device mps --runner cached --scheduler continuous --max-num-seqs 4\npython -m folio.bench.sweep --tag continuous --rates 0.5,1,2 --n 12",
                      "explain": "Stop the first server (Ctrl-C), start this one, then sweep. Same workload, only the scheduler differs.", "expect": "wrote results/sweep-continuous/index.json"},
                     {"title": "Read the numbers", "cmd": "python -c \"import json; [print(f, json.load(open(f))['summary']['ttft_s']) for f in ['results/sweep-static/rate-1.json','results/sweep-continuous/rate-1.json']]\"",
                      "explain": "TTFT percentiles at 1 request per second for both. Copy your numbers into the table in `results/README.md`."},
                     CI_CHECKS],
        "extra_paths": ["results/sweep-static/index.json", "results/sweep-continuous/index.json"],
        "notes": "why continuous batching lowers TTFT but not throughput with the cached runner.",
        "pr_body": "Adds --scheduler/--max-num-seqs/--max-num-batched-tokens, GET /v1/engine/config, server config in every results file, and the static vs continuous sweep in results/README.md.",
        "check": "reuse",
    },
    {
        "id": "C-W5-D4", "title": "Charts with matplotlib: the progression chart",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Draw the project's charts only from results files, listed in one spec file, so a single command rebuilds every chart.",
        "before": ["The static vs continuous sweeps are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/bench/plots.py": {"purpose": "Every chart in the project comes from here.", "chunks": [
                ('"""', None, "Imports", [
                    "`matplotlib.use(\"Agg\")` draws to files instead of a window, so it works in CI and on Colab. It must run before `pyplot` is imported, hence the `noqa: E402` lines."]),
                ("def load(", None, "`load`", ["A clear error naming the missing file, instead of a confusing one from deep inside JSON parsing."]),
                ("def footnote(", None, "`footnote`", ["Device, runner and rate in small grey text: a chart without them can't be interpreted."]),
                ("def save(", None, "`save`", ["PNG for the README and SVG for slides (sharp at any size). `plt.close` frees the figure's memory."]),
                ("def progression_chart(", None, "`progression_chart`", [
                    "One bar per stage of the project: throughput on the left (higher is better) and p99 TTFT on the right (lower is better).",
                    "`bar_label` prints each value on its bar. Linear axes: a log scale would hide how large the gains are."]),
                ("def latency_vs_rate_chart(", None, "`latency_vs_rate_chart`", ["Reads each sweep's `index.json` and draws p99 TTFT against rate, one line per sweep. Where a line shoots up is that setup's limit."]),
                ("def build_from_spec(", None, "`build_from_spec`", ["Draws every chart listed in the spec. An unknown kind is an error, not silently skipped."]),
                ('if __name__ == "__main__":', None, "The command", ["`python -m folio.bench.plots` rebuilds all charts."]),
            ]},
            "results/charts/spec.json": {"purpose": "The list of charts. Each week adds entries.", "chunks": [
                (None, None, "The whole file", ["The progression so far (no cache → KV cache) and the static vs continuous sweeps from yesterday."]),
            ]},
            "results/charts/README.md": {"purpose": "How to rebuild and add charts.", "chunks": [
                (None, None, "The whole file", ["Charts are never edited by hand: change the spec and rerun."]),
            ]},
            "pyproject.toml": {"purpose": "A new dependency.", "chunks": [
                ('"matplotlib",', ".", "matplotlib", ["Charts need it, so it's a real dependency: CI's `pip install -e \".[dev]\"` must install it too, or the chart tests can't even be imported."]),
            ]},
            "tests/bench/test_plots.py": {"step": "test", "purpose": "Charts are written, from spec, with clear errors.", "chunks": [
                ("import json", None, "Fake results", ["Four requests whose timings scale with `scale`, written as a real results file."]),
                ("def test_progression_chart_files", None, "Both files", ["PNG and SVG exist and aren't empty."]),
                ("def test_latency_chart_from_index", None, "From a sweep folder", ["Three rates and an index give a chart."]),
                ("def test_spec_builds_every_chart", None, "From a spec", ["One entry gives one chart."]),
                ("def test_missing_file_errors", None, "A missing file", ["The error message names the file."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_plots.py", "4 passed"),
                     {"title": "Build the charts", "cmd": "python -m folio.bench.plots results/charts/spec.json", "explain": "Then open the PNGs and check the bars and lines match your tables.",
                      "expect": "wrote results/charts/progression.png and .svg\nwrote results/charts/static-vs-continuous.png and .svg"},
                     CI_CHECKS],
        "extra_paths": ["results/charts/progression.png", "results/charts/progression.svg", "results/charts/static-vs-continuous.png", "results/charts/static-vs-continuous.svg"],
        "notes": "what a reader should conclude from each chart in one sentence each.",
        "pr_body": "Adds folio/bench/plots.py (progression and latency-vs-rate charts, PNG+SVG, footnotes) driven by results/charts/spec.json.",
        "check": "reuse",
    },
    {
        "id": "C-W5-D5", "title": "A bench-smoke CI job that uploads results",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Add a CI job that starts the whole server with a tiny random model, sends 8 requests through the real benchmark, fails if any don't complete, and uploads the results.",
        "before": ["A's BatchedRunner (A-W5-D5) is merged: the tiny server uses it."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/server/__main__.py": {"purpose": "A `--tiny` option that needs no downloads.", "chunks": [
                ("from folio.model.config import", "from folio.model.loader import", "Imports", ["The tiny config and seeded random weights from Week 2."]),
                ("from folio.server.chat import", ".", "Import", ["`PlainRenderer` joins chat messages without Qwen's template files."]),
                ('ap.add_argument("--tiny"', ".", "The option", ["A flag: present means True."]),
                ("class CharTokenizer", None, "`CharTokenizer`", ["Stands in for Qwen's tokenizer: one token per character on the way in, letters on the way out. Enough for the server to work end to end."]),
                ("def build_tiny_app(", None, "`build_tiny_app`", [
                    "The real engine, the real scheduler, A's batched runner, the real bridge and app. Only the model weights and tokenizer are stand-ins.",
                    "So the smoke test exercises every line a real request goes through, in seconds, on a CI machine without a GPU."]),
                ("def main(", None, "`main`", ["`--tiny` picks the tiny app."]),
            ]},
            "scripts/check_smoke.py": {"purpose": "Turns the results file into a pass or fail for CI.", "chunks": [
                ('"""', None, "Imports", ["Reads Week 4's results format."]),
                ("def main(", None, "`main`", ["Passes only if exactly the expected number completed and none failed. Returning 1 makes the CI step fail."]),
                ('if __name__ == "__main__":', None, "Arguments", ["Optional path and count from the command line; `sys.exit` passes the result to the shell."]),
            ]},
            ".github/workflows/bench-smoke.yml": {"purpose": "The CI job.", "chunks": [
                ("name: bench-smoke", None, "When it runs", ["Only on pull requests that touch the engine, the benchmark, the server or the runners, so documentation PRs stay fast."]),
                ("jobs:", None, "Setup", ["The same Python and install as the main CI job (CPU-only PyTorch)."]),
                ("- name: Start the server", None, "Start the server", ["`&` runs it in the background; the loop waits up to 60 seconds for `/health` to answer."]),
                ("- name: Run the smoke benchmark", None, "Benchmark and check", ["8 requests all at once, up to 16 tokens each, through the real load generator; then the check script."]),
                ("- uses: actions/upload-artifact@v4", None, "Upload", ["`if: always()` uploads even when the job fails: the server log is most useful exactly then. Kept 14 days."]),
            ]},
            "tests/bench/test_check_smoke.py": {"step": "test", "purpose": "The check script on good and bad results.", "chunks": [
                ("import sys", None, "Fake results", ["Eight records, some of them failed."]),
                ("def test_all_ok_passes", None, "Pass and fail", ["All completed gives 0; one failure gives 1."]),
            ]},
            "tests/server/test_tiny.py": {"step": "test", "purpose": "The tiny server works, without starting a process.", "chunks": [
                (None, None, "The whole file", ["One completion of 4 tokens through the tiny app, and the config names the tiny model."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_check_smoke.py tests/server/test_tiny.py", "3 passed"),
                     {"title": "Run the smoke test yourself", "cmd": "python -m folio.server --tiny --port 8001\npython -m folio.bench.run --base-url http://localhost:8001 --synthetic --n 8 --rate inf --max-tokens-cap 16 --name smoke\npython scripts/check_smoke.py results/smoke.json 8",
                      "explain": "Start the tiny server in one terminal; run the other two lines in a second. This is exactly what CI does. Afterwards delete `results/smoke.json`: it's only a check, not a result to commit.", "expect": "completed 8/8, failed 0: OK"},
                     CI_CHECKS],
        "notes": "what the smoke job would catch that unit tests don't.",
        "pr_body": "Adds the bench-smoke workflow (tiny server, 8 requests, check_smoke.py, artifact upload) and python -m folio.server --tiny.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W5_TEACH = """About 6 minutes each.

- **A:** draw a packed row with `cu_query_lens`, show the staircase mask, and explain why decode still loops per sequence until Week 6.
- **B:** the stall measurement, the policy comparison (and why prefill-first stayed), and the four conformance rules.
- **C:** BurstGPT scaling, the sweep and its stopping rules, the static vs continuous table and the two charts."""
W5_REVIEW = "A reviews B's batch-invariance test, B reviews C's sweep, C reviews A's BatchedRunner."
W5_MILESTONE = "**Week 5 milestone:** every scheduled sequence runs in one forward pass; batched output equals sequential output on the real model; the static vs continuous sweep and the progression chart are in `results/`."
W5_EXTRA = """**Batched runner sweep.** With everything merged, run the real comparison as a team:

```bash
python -m folio.server --device mps --runner batched --max-num-seqs 8
python -m folio.bench.sweep --tag batched --rates 0.5,1,2 --n 12
```

On an Apple laptop GPU this gave 40.0 output tokens/s at 2 req/s, against 32.4 for the cached runner, with p99 TTFT falling from 7.6 s to 4.5 s. Add `["batched", "results/sweep-batched/rate-2.json"]` to the progression chart's entries and rebuild the charts."""
for _t, _tag in (("A", None), ("B", None), ("C", "v0.5")):
    DAYS.append(integration_day(
        f"{_t}-W5-D6", "Integration: real continuous batching end to end, progression chart, tag v0.5",
        "Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart." + (" Then tag v0.5." if _tag else ""),
        merge_note="Merge B's conformance suite before A's BatchedRunner, and A's BatchedRunner before B's end-to-end test and C's smoke job.",
        teach=W5_TEACH, review=W5_REVIEW, milestone=W5_MILESTONE + "\n\n" + W5_EXTRA, tag=_tag))
