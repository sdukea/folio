"""Week 4 day pages: the KV cache, continuous batching and the first benchmark numbers."""

from common import integration_day
from week01 import CI_CHECKS
from week02 import run_tests

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W4-D1", "title": "The sampler: temperature, top-k, top-p and seeds",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Turn the model's scores into a chosen token the way OpenAI's API does: greedy, or random but controlled by temperature, top-k, top-p and a seed.",
        "before": ["Week 3 is merged and tagged v0.3."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/sampler.py": {"purpose": "Used by the cached runner from Thursday to pick each next token.", "chunks": [
                ('"""', None, "Imports", ["Only `torch` and `SamplingParams`."]),
                ("def apply_top_k(", None, "`apply_top_k`", [
                    "`torch.topk(logits, k).values[..., -1, None]` is the k-th highest score; anything below it becomes −∞, which softmax turns into probability 0.",
                    "k ≤ 0 means \"off\"."]),
                ("def apply_top_p(", None, "`apply_top_p`: the nucleus", [
                    "Sorts from least to most likely and adds up probabilities. Tokens whose running total is ≤ 1 − p together form the unlikely tail; they're removed.",
                    "The most likely token is always kept, even if p is tiny.",
                    "`scatter` puts the removal flags back in the original token order. Hugging Face uses exactly this rule."]),
                ("class Sampler", None, "One random generator per request", [
                    "Each request gets its own `torch.Generator`. With a seed, the same request always gets the same tokens, even when it shares a batch with others."]),
                ("@torch.no_grad()", None, "`sample`", [
                    "Greedy (temperature 0): just `argmax`.",
                    "Otherwise: divide by temperature, apply top-k then top-p, turn into probabilities, and draw one token with `torch.multinomial` using the request's generator.",
                    "`zip(..., strict=True)` pairs each row with its request and raises if the counts differ."]),
                ("def free(", None, "`free`", ["Called when a request ends, so generators don't pile up."]),
            ]},
            "tests/model/test_sampler.py": {"step": "test", "purpose": "Worked examples, reproducibility, and that the probabilities really are followed.", "chunks": [
                ("import math", None, "A helper", ["`log(probs)` gives scores whose softmax is exactly those probabilities."]),
                ("def test_greedy_is_argmax", None, "Greedy and top-k", ["Temperature 0 picks the highest score; top-k keeps exactly k scores."]),
                ("def test_top_p_worked_example", None, "The worked example", ["Probabilities 0.5, 0.3, 0.15, 0.05 with p = 0.8 keep the top two and renormalize them to 0.625 and 0.375."]),
                ("def test_top_k_one_is_greedy", None, "Two equivalences", ["top_k = 1 always picks the best token; the same seed gives the same 20 draws."]),
                ("def test_frequencies", None, "The odds are right", ["10,000 draws from 0.5 / 0.3 / 0.2 land within 2 points of those numbers."]),
                ("def test_free_forgets_generator", None, "Freeing", ["`free` removes the request's generator."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_sampler.py", "7 passed"), CI_CHECKS],
        "notes": "work through top-p = 0.8 on the four-token example by hand.",
        "pr_body": "Adds the Sampler: greedy, temperature, top-k, HF's top-p rule and per-request seeded generators.",
        "check": "reuse",
    },
    {
        "id": "A-W4-D2", "title": "The KV cache, built as one buffer per request",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Build the simplest KV cache: two pre-allocated tensors per request that keys and values are written into and read back from.",
        "before": ["The sampler is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/cache/contiguous.py": {"purpose": "One request's cache. Week 6 replaces it with paged memory shared by everyone.", "chunks": [
                ('"""', None, "Imports", ["Just `torch`."]),
                ("class ContiguousKVCache", "self.length = 0", "Two big tensors, reserved up front", [
                    "Shape `[layers, max_len, kv_heads, head_dim]`: every layer's keys for every position. Qwen with 2,048 positions in FP16 reserves 24 MiB per request, used or not.",
                    "`length` counts how many positions hold real data."]),
                ("def write(", None, "`write`", [
                    "Copies new keys and values into positions `start` to `end − 1` with slice assignment. Writing past `max_len` is an error, not a silent overflow."]),
                ("def read(", None, "`read`", [
                    "Returns positions 0 to `end − 1` as **views**: no copying, just a window onto the same memory. Reading beyond what was written is an error."]),
                ("@property", None, "`bytes`", ["The memory reserved: the whole buffer, not just the part used. That waste is what paging fixes."]),
            ]},
            "tests/cache/test_contiguous.py": {"step": "test", "purpose": "Round trips, views, the memory formula and the guards.", "chunks": [
                ("import pytest", None, "A small cache", ["2 layers, 8 positions, 2 heads of 4: small enough to check by eye."]),
                ("def test_write_read_roundtrip", None, "Writes then reads", ["A 3-token prompt, then 2 more tokens; reading 5 returns all of them in order."]),
                ("def test_read_is_view", None, "Reads are views", ["The read tensor shares memory with the cache: same storage address."]),
                ("def test_bytes_match_formula", None, "The 24 MiB figure", ["Built on the `meta` device (no memory used), a real-size cache reserves exactly 12,288 bytes × 2,048 positions, matching Week 1's formula."]),
                ("def test_overflow_and_overread_raise", None, "Guards", ["Writing too much and reading what isn't there both raise."]),
            ]},
        },
        "test_run": [run_tests("tests/cache/test_contiguous.py", "4 passed"), CI_CHECKS],
        "notes": "why reserving max_len for every request wastes memory when many users share a GPU.",
        "pr_body": "Adds ContiguousKVCache (pre-allocated K/V buffers per request, guarded writes, view reads, 24 MiB at 2,048 tokens).",
        "check": "reuse",
    },
    {
        "id": "A-W4-D3", "title": "Prefill and decode through the cache",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Make the forward pass write each token's keys and values into the cache, and let a decode step process only the newest token.",
        "before": ["The contiguous cache is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/model/attention.py": {"purpose": "Attention learns to use a cache, and a general mask built from positions.", "chunks": [
                ("from folio.cache.contiguous import", ".", "Import", ["The cache type, for annotations."]),
                ("def causal_mask_from_positions(", None, "A mask from positions", [
                    "Compares every key position with every query position: True (blocked) where the key comes later.",
                    "For a prefill this is the usual upper triangle. For one decode token at the newest position, every key is earlier, so nothing is blocked."]),
                ("    def core(", "out = self._einsum(q, k, v, mask)", "Using the cache in `core`", [
                    "With a cache: write the new keys and values at their positions, then read **all** keys and values from position 0 to the newest. A decode step's query (1 token) attends to the whole history.",
                    "Keys are stored after RoPE, so they never need rotating again.",
                    "Without a cache, `mask` stays `None`, meaning the plain causal triangle, as before."]),
                ("    def forward(", "return self.o_proj(", "`forward` passes the cache along", ["`layer_idx` says which layer's slots to use."]),
                ("    def _einsum(", None, "Both paths take the mask", [
                    "Queries and keys can now differ in length (1 query vs S keys), so scores are `[heads, T, S]` and the mask is `[T, S]`.",
                    "SDPA's boolean mask means \"may attend\", the opposite of ours, hence `~mask`."]),
            ]},
            "folio/model/qwen2.py": {"purpose": "The cache and positions flow from the model through every layer to attention.", "chunks": [
                ("from folio.cache.contiguous import", ".", "Import", ["The cache type."]),
                ("attn = self.self_attn(^9", "return h + self.mlp", "The layer forwards them", ["Same maths as before, with the cache, layer index and positions handed to attention."]),
                ("cache: ContiguousKVCache | None = None,", ".", "The model takes a cache", ["Optional: without it nothing changes."]),
                ("for i, layer in enumerate(self.layers):", "x = layer(", "Each layer gets its index", ["`enumerate` counts layers, so layer i writes to slot i of the cache."]),
                ("last_only: bool = False,^2", "return hidden @ self.model.embed_tokens.weight.T", "`last_only`", [
                    "Generation only needs the last position's scores. `hidden[-1:]` skips the other positions before the big 151,936-wide output layer: for a 500-token prompt, 500× less work there."]),
            ]},
            "tests/model/test_cached_forward.py": {"step": "test", "purpose": "The cache changes speed, never results.", "chunks": [
                ("import torch", None, "Helpers", ["A tiny model with random weights and a float32 cache."]),
                ("def test_mask_prefill_and_decode", None, "The mask", ["Prefill gives the triangle; a decode token at position 7 sees all 8 keys."]),
                ("def test_cached_equals_uncached^1", None, "Cached equals uncached", [
                    "A 10-token prefill, then 5 decode steps feeding back the predicted token, compared with one 15-token pass without a cache. Each step's scores must match to 10⁻⁴."]),
                ("def test_sdpa_and_einsum_agree_with_cache^1", None, "Both paths agree with a cache", ["The same prefill and decode through both attention paths."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_cached_forward.py", "3 passed"), CI_CHECKS],
        "notes": "the shapes of q, the cached k and the scores during a prefill of 10 tokens and the decode step after it.",
        "pr_body": "Threads a KV cache and positions through the model: causal_mask_from_positions, cache writes/reads in attention, last_only; cached decode equals the uncached pass.",
        "check": "reuse",
    },
    {
        "id": "A-W4-D4", "title": "Token-identical to Hugging Face with the cache, and a CachedRunner",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Generate with the cache, prove it matches Hugging Face token for token, and give B's engine a runner that keeps one cache per request.",
        "before": ["Cached forward is merged.", "C needs the runner tomorrow: open the PR early."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/generate.py": {"purpose": "You add cached generation and a helper for comparing token lists.", "chunks": [
                ("from folio.cache.contiguous import", ".", "Import", ["The cache."]),
                ("def generate_cached^1", None, "`generate_cached`", [
                    "Makes a cache big enough for the prompt plus every new token, on the model's device and dtype.",
                    "The first pass is the whole prompt (prefill). After that, `ids` is just the new token and `positions` moves on by one: each step processes one token."]),
                ("def first_divergence(", None, "`first_divergence`", ["Where two token lists first differ, or `None` if they're identical. On a failed test it points at the exact token."]),
            ]},
            "folio/model/runner.py": {"purpose": "You add `CachedRunner` next to `NoCacheRunner`.", "chunks": [
                ("from folio.cache.contiguous import", "from folio.model.sampler import Sampler", "Imports", ["The cache, the `Sequence` type and the sampler."]),
                ("class CachedRunner", None, "`CachedRunner`", [
                    "A prefill step creates the request's cache and runs the whole prompt; a decode step runs just the newest token against the stored history.",
                    "The sampler picks the token, so temperature and seeds work through the engine.",
                    "`_new_cache` reserves prompt + `max_tokens` positions: the worst case, reserved up front.",
                    "`free` is the hook B's engine calls when a request ends."]),
            ]},
            "tests/model/test_token_match.py": {"step": "test", "purpose": "Cached generation against uncached, against the engine, and against Hugging Face.", "chunks": [
                ("from pathlib import Path", None, "Setup", ["A tiny model for the fast tests."]),
                ("def test_first_divergence", None, "The helper and a fast equivalence", ["Cached and uncached generation give the same 12 tokens on the tiny model."]),
                ("def test_cached_runner_in_engine", None, "In B's engine", ["Two requests with different lengths finish correctly, and afterwards the engine has freed both caches."]),
                ("@pytest.mark.model", None, "Token for token with Hugging Face", ["Three chat prompts, 64 tokens each. If anything differs, the message names the first differing token."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_token_match.py", "6 passed", "The three model tests take about 25 seconds."), CI_CHECKS],
        "notes": "why matching Hugging Face token for token over 64 tokens is a strong correctness check.",
        "pr_body": "Adds generate_cached, first_divergence and CachedRunner (per-request caches, sampler, free hook); 64 tokens identical to HF greedy on three prompts.",
        "after": "Tell C the cached runner is merged: tomorrow's benchmark uses it.",
        "check": "reuse",
    },
    {
        "id": "A-W4-D5", "title": "Measuring what the cache buys",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Time generation with and without the cache at two lengths, and estimate how close decode is to the memory-bandwidth limit.",
        "before": ["The cached runner is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/utils/memory.py": {"purpose": "One more memory formula.", "chunks": [
                ("def bytes_per_decode_step(", None, "Bytes one decode step reads", ["Every weight once (988 MB in FP16), plus the KV cache so far. Dividing by the step time gives the memory bandwidth actually achieved."]),
            ]},
            "tests/test_memory_math.py": {"step": "test", "purpose": "You import the new function and pin one example.", "chunks": [
                ("from folio.utils.memory import (", ")", "The import", ["Now one name per line."]),
                ("def test_bytes_per_decode_step", None, "An example", ["988,065,536 bytes of weights plus 512 tokens × 12,288 bytes of cache."]),
            ]},
            "scripts/bench_cache.py": {"purpose": "The measurement.", "chunks": [
                ('"""', None, "Imports and the prompt", ["The prompt is 32 arbitrary token ids: content doesn't affect timing."]),
                ("def sync(", None, "Timing helpers", ["`timed` runs one generation between GPU synchronizations; `measure_tpot` uses the same trick as `hf_baseline.py`: time 1 token and N tokens, subtract, divide by N − 1."]),
                ("def main(", None, "Run and report", [
                    "Both runners generate exactly N tokens (`eos_ids=frozenset()` never stops early).",
                    "For the cached runner it also computes the bandwidth achieved at the average context length, and the utilization if you give the device's peak bandwidth."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "results/cache_speedup/README.md": {"purpose": "What the numbers mean.", "chunks": [
                (None, None, "The whole file", ["Use your own numbers. The key observation: without the cache the time per token grows with the text; with it, it stays nearly flat."]),
            ]},
        },
        "test_run": [run_tests("tests/test_memory_math.py", "8 passed"),
                     {"title": "Measure", "cmd": "python scripts/bench_cache.py --device mps", "explain": "Use `cuda` on Colab (add `--peak-gbps 320` on a T4) or `cpu` on other laptops. Takes a few minutes on a GPU; on a CPU it can take more than 10, so start it and read on.",
                      "expect": "{'runner': 'no cache', 'new_tokens': 64, 'tpot_ms': 36.79}\n{'runner': 'kv cache', 'new_tokens': 64, 'tpot_ms': 23.35, 'achieved_gbps': 42.3}\n{'runner': 'no cache', 'new_tokens': 256, 'tpot_ms': 61.08}\n{'runner': 'kv cache', 'new_tokens': 256, 'tpot_ms': 27.43, 'achieved_gbps': 36.1}"},
                     CI_CHECKS],
        "extra_paths": ["results/cache_speedup/your-laptop-mps.json"],
        "add_targets": ["folio/utils/memory.py", "tests/test_memory_math.py", "scripts/bench_cache.py", "results/cache_speedup", "notes/a/W4D5.md"],
        "notes": "your speedup at 64 and 256 tokens, and why decode is limited by memory bandwidth rather than arithmetic.",
        "pr_body": "Adds bytes_per_decode_step and scripts/bench_cache.py (TPOT with/without cache, achieved bandwidth, optional MBU), with my laptop's results.",
        "check": "reuse",
    },
]

# ============================================================ TRACK B
DAYS += [
    {
        "id": "B-W4-D1", "title": "Orca's idea, and a simulator to check schedulers against",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Write a tiny simulator of static and continuous batching, and pin its numbers: it becomes the specification the real scheduler must match.",
        "before": ["Week 3 is merged and tagged v0.3."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/engine/sim.py": {"purpose": "A few dozen lines that count steps: no model, no engine, no tokens.", "chunks": [
                ('"""', None, "The rules", ["Every request needs `max_tokens` steps of work: one prefill for its first token, then one decode step per token."]),
                ("@dataclass", None, "The result", ["When each request finished, and the average of those: the number users feel."]),
                ("def simulate(", "return SimResult(step, done)", "Static batching", [
                    "Groups of `max_num_seqs` in arrival order. Each member finishes after its own `max_tokens` steps, but the group lasts as long as its longest member, and only then does the next group start."]),
                ('if policy == "continuous":', None, "Continuous batching", [
                    "`running` maps each request to the tokens it has produced.",
                    "Prefill-first: if a slot is free and someone's waiting, this step prefills the newcomers (1 token each) and the others pause. Otherwise everyone decodes one token.",
                    "A request leaves the moment it reaches its length, freeing its slot for the next step."]),
            ]},
            "tests/engine/test_sim.py": {"step": "test", "purpose": "The numbers every later scheduler test refers to.", "chunks": [
                ("import pytest", None, "Static on workload_8", ["The same 260 steps and completion times as last week's real static scheduler."]),
                ("def test_workload8_continuous", None, "Continuous on workload_8", ["204 steps, and mean completion falls from 154.4 to 74.0 steps."]),
                ("def test_counterexample", None, "More steps, yet better", ["Lengths 10, 1, 1, 1 with 2 slots: continuous takes one more step in total (12 vs 11) but the average request finishes in 4.5 steps instead of 8.25."]),
                ("def test_unknown_policy", None, "Typos fail loudly", ["An unknown policy name raises."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_sim.py", "4 passed"), CI_CHECKS],
        "notes": "in two sentences, why continuous batching can take more total steps yet still be better for users.",
        "pr_body": "Adds a step-level simulator of static and continuous (prefill-first) batching; pins workload_8 (260/154.375 vs 204/74.0) and the [10,1,1,1] counterexample.",
        "check": "reuse",
    },
    {
        "id": "B-W4-D2", "title": "The continuous-batching scheduler",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Build the scheduler that refills a slot the step after a request finishes, and prove it behaves exactly like the simulator.",
        "before": ["The simulator is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "You add `ContinuousScheduler` at the end.", "chunks": [
                ("class ContinuousScheduler", None, "Settings and `add`", [
                    "`max_num_seqs`: how many requests may run at once. `max_num_batched_tokens`: the most tokens one step may hold.",
                    "The same utilization counters as the static scheduler, for comparison."]),
                ("def schedule(self) -> SchedulerOutput | None:", "return out", "`schedule`", [
                    "If there's a free slot and someone is waiting: a prefill step for newcomers only.",
                    "Otherwise: one decode step for every running request.",
                    "This is iteration-level scheduling: the decision is made again before every single step."]),
                ("def _admit(", None, "`_admit`: who gets in", ["Takes waiting requests in order while there are free slots and their prompts fit the token budget. The first always gets in, so a long prompt can't be stuck forever."]),
                ("    def finish(self, seq: Sequence) -> None:^0", None, "`finish` and utilization", ["Removing a finished request is what frees its slot for the next step."]),
            ]},
            "tests/engine/conftest.py": {"step": "test", "purpose": "The parametrized fixture gains a third scheduler.", "chunks": [
                ("from folio.engine.scheduler import", ".", "Import", ["The new scheduler."]),
                ('"continuous": lambda', ".", "A third entry", ["Every lifecycle test now also runs against continuous batching: 21 runs."]),
            ]},
            "tests/engine/test_continuous.py": {"step": "test", "purpose": "The scheduler equals the simulator, and the budget works.", "chunks": [
                ("from conftest import", None, "A helper", ["Records the step on which each request finished."]),
                ("def test_matches_simulator", None, "Exactly like the simulator", ["Same 204 steps and the same completion step for every request."]),
                ("def test_token_budget_splits_admissions", None, "The budget", [
                    "Three 6-token prompts with a budget of 10: only one fits per prefill step.",
                    "One 50-token prompt with a budget of 10: admitted alone anyway, and served."]),
            ]},
        },
        "test_run": [run_tests("tests/engine", "76 passed", "Includes every lifecycle scenario under all three schedulers."), CI_CHECKS],
        "notes": "trace the first 25 steps of workload_8 under continuous batching: which requests run in each step.",
        "pr_body": "Adds ContinuousScheduler (prefill-first, token budget, utilization); matches the simulator on workload_8 and joins the lifecycle fixtures.",
        "check": "reuse",
    },
    {
        "id": "B-W4-D3", "title": "Joining and leaving mid-batch: freeing memory and a step timeline",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Free a request's runner memory the moment it ends, and record what every step ran so batching can be seen.",
        "before": ["The continuous scheduler is merged.", "A's `CachedRunner` (A-W4-D4) will rely on today's `free` hook."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/engine/timeline.py": {"purpose": "A record of every step, and a way to print it.", "chunks": [
                ('"""', None, "Imports", ["A frozen dataclass per step."]),
                ("@dataclass(frozen=True)", None, "`StepRecord`", ["Step number, prefill or decode, which requests ran, and which finished."]),
                ("def render_timeline(", None, "`render_timeline`", ["One aligned line per step. `{r.step:>4}` right-aligns the number in 4 characters."]),
            ]},
            "folio/engine/engine.py": {"purpose": "The engine frees runner memory and records the timeline.", "chunks": [
                ("from folio.engine.timeline import", ".", "Import", ["The record type."]),
                ("self.timeline: list", ".", "The timeline", ["One record per forward pass."]),
                ("            self._release(seq)^0", "return outputs", "Recording each step", [
                    "Finishing a request now goes through `_release`.",
                    "After the step, one `StepRecord` is appended: the step kind, every request that ran, and every request that finished."]),
                ("        self._release(seq)^0", ".", "Aborts release too", ["An aborted request frees its memory immediately."]),
                ("def _release(", "free(seq)", "`_release`", [
                    "Frees the scheduler slot, then calls the runner's `free(seq)` if it has one. `getattr(self.runner, \"free\", None)` returns `None` for runners without it, like the fake."]),
            ]},
            "tests/engine/test_midbatch.py": {"step": "test", "purpose": "Joining, leaving, freeing and the timeline.", "chunks": [
                ("from folio.engine.engine", None, "A helper", ["Reads a step's kind and requests from the timeline."]),
                ("def test_midbatch_join", None, "Joining mid-batch", ["Two requests running; a third arrives after step 5. Step 6 prefills only it; step 7 decodes all three together."]),
                ("def test_leave_frees_slot", None, "Leaving frees a slot", ["With 2 slots, the waiting request is prefilled the step right after one finishes."]),
                ("class RecordingRunner", None, "`free` is called exactly once per request", ["Including the aborted one."]),
                ("def test_timeline_records", None, "The timeline", ["One record per step, only P and D, and the printed form."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_midbatch.py", "4 passed"),
                     {"title": "Look at a timeline", "cmd": 'python -c "from folio.engine.engine import LLMEngine; from folio.engine.fake_runner import FakeModelRunner; from folio.engine.scheduler import ContinuousScheduler; from folio.engine.timeline import render_timeline; from folio.interfaces import SamplingParams as P; e = LLMEngine(FakeModelRunner(), scheduler=ContinuousScheduler(4)); [e.add_request(f\'r{i}\', [1], P(max_tokens=m)) for i, m in enumerate([20, 50, 200, 30, 40, 10, 60, 25])]; [e.step() for _ in range(25)]; print(render_timeline(e.timeline))"',
                      "explain": "The first 25 steps of workload_8. Paste them into your notes.", "expect": "step  kind  requests\n   1  P     r0 r1 r2 r3\n   2  D     r0 r1 r2 r3\n..."},
                     CI_CHECKS],
        "notes": "paste the first 25 timeline lines and point out where a request joins and where one leaves.",
        "pr_body": "Calls runner.free(seq) when requests finish or abort, and records a StepRecord timeline with render_timeline; mid-batch join/leave tested.",
        "check": "reuse",
    },
    {
        "id": "B-W4-D4", "title": "Proving continuous batching wins",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Compare the three schedulers on the same workload, check the engine against the simulator on 50 random workloads, and write the result up.",
        "before": ["The free hook and timeline are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "ship_min": 12,
        "files": {
            "tests/engine/test_compare.py": {"step": "code", "purpose": "The evidence for the design document.", "chunks": [
                ("import random", None, "Running a workload", ["One engine per run, so schedulers don't share state."]),
                ("def test_scheduler_table", None, "The comparison table", ["Prints the table (run with `-s` to see it) and pins all three schedulers' numbers."]),
                ("def random_workload(", None, "50 random workloads", [
                    "8 to 20 requests of 1 to 200 tokens each, seeded so failures can be reproduced.",
                    "Every request gets exactly its tokens; the engine takes exactly the simulator's number of steps; and continuous batching's mean completion is never worse than static's."]),
            ]},
            "docs/design.md": {"purpose": "You add the comparison and what it means.", "chunks": [
                ("### Static vs continuous batching", None, "The write-up", ["The table, the counterexample, and the reason: users feel their own completion time, not the total number of steps."]),
            ]},
        },
        "code_run": [{"title": "Run the comparison", "cmd": "pytest tests/engine/test_compare.py -q -s", "explain": "`-s` shows the printed table.",
                      "expect": "policy        steps  mean completion\nfifo            435          274.375\nstatic          260          154.375\ncontinuous      204           74.000\n...\n51 passed"}],
        "notes": "any random workload where a result surprised you, and why.",
        "pr_body": "Adds test_compare.py (FIFO/static/continuous table on workload_8; engine == simulator on 50 random workloads) and the comparison in docs/design.md.",
        "check": "reuse",
    },
    {
        "id": "B-W4-D5", "title": "Timestamps for latency, and aborts mid-batch",
        "time": {"learn_min": 10, "build_min": 40},
        "goal": "Let tests control the engine's clock, compute each request's TTFT, TPOT and end-to-end time, and check an abort doesn't disturb the others.",
        "before": ["The comparison is merged."],
        "understand": "reuse", "understand_min": 6, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/engine/engine.py": {"purpose": "One clock for every timestamp, and a metrics function.", "chunks": [
                ("clock: Callable[[], float] = time.monotonic,", "self.clock = clock", "A clock parameter", [
                    "A function that returns the time. By default the real clock; tests pass a fake that only moves when told, so timings are exact."]),
                ("seq.arrival_time = self.clock()", ".", "Arrival", ["Stamped with the engine's clock, unless the caller gives an arrival time."]),
                ("now = self.clock()", ".", "Each step", ["One reading per step for first-token and finish times."]),
                ("seq.finish_time = self.clock()", ".", "Aborts", ["Same clock."]),
                ("def request_metrics(", None, "`request_metrics`", ["TTFT = first token − arrival; end-to-end = finish − arrival; TPOT = (finish − first token) ÷ (tokens − 1), undefined for a single token."]),
            ]},
            "tests/engine/test_timing.py": {"step": "test", "purpose": "Exact timings with a fake clock.", "chunks": [
                ("import pytest", None, "A fake clock and a ticking runner", ["Each forward pass advances the clock by exactly 25 ms."]),
                ("def make_engine", None, "Helpers", ["A continuous engine wired to the fake clock."]),
                ("def test_ttft_and_tpot_exact", None, "Exact numbers", ["One prefill step to the first token (25 ms), five steps in total (125 ms), 25 ms per token."]),
                ("def test_queueing_shows_in_ttft", None, "Waiting shows in TTFT", ["With one slot, the second request waits for the first's 10 steps: its TTFT is 11 steps."]),
                ("def test_abort_one_of_four", None, "Abort one of four", ["The others finish normally, and the waiting request takes the freed slot on the next step."]),
                ("def test_metrics_none_for_single_token", None, "One token, no TPOT", ["TPOT needs at least two tokens."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_timing.py", "4 passed"), CI_CHECKS],
        "notes": "why a fake clock makes timing tests reliable, and what TTFT includes besides prefill.",
        "pr_body": "Adds an injectable clock to LLMEngine and request_metrics (TTFT/TPOT/E2E); exact timing and mid-batch abort tests.",
        "check": "reuse",
    },
]

# ============================================================ TRACK C
DAYS += [
    {
        "id": "C-W4-D1", "title": "Serving metrics: TTFT, TPOT, ITL, E2E and throughput",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Define every latency and throughput metric from raw timestamps, exactly as serving benchmarks do.",
        "before": ["Week 3 is merged and tagged v0.3."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/bench/metrics.py": {"purpose": "Pure functions: timestamps in, numbers out. Easy to test.", "chunks": [
                ('"""', None, "Imports", ["Dataclasses only."]),
                ("@dataclass", None, "`RequestRecord`", ["What the client saw: when it sent the request, when each chunk with text arrived, token counts, and whether it failed."]),
                ("def ttft(", None, "TTFT and E2E", ["Time to first token: first chunk − send. End-to-end: last chunk − send. Both `None` for failed requests."]),
                ("def tpot(", None, "TPOT", ["Average gap between tokens after the first: (last − first chunk) ÷ (tokens − 1)."]),
                ("def itls(", None, "ITL", ["Every individual gap. TPOT is their average; ITL percentiles reveal stalls an average hides."]),
                ("def aggregate(", None, "Run totals", ["Completed and failed counts, output tokens per second and requests per second over the run."]),
            ]},
            "tests/bench/test_metrics.py": {"step": "test", "purpose": "Worked examples for each metric.", "chunks": [
                ("import pytest", None, "The worked example", ["First chunk after 0.35 s, 120 tokens ending at 3.00 s: TPOT = 2.65 ÷ 119 ≈ 22.3 ms."]),
                ("def test_itls", None, "Gaps, single tokens and failures", ["Gaps 0.1 and 0.2; no TPOT for one token; a failed request has no metrics and counts as failed."]),
                ("def test_aggregate_throughput", None, "Throughput", ["200 tokens and 2 requests in 4 s: 50 tokens/s and 0.5 requests/s."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_metrics.py", "5 passed"), CI_CHECKS],
        "notes": "why TPOT and ITL can disagree, with an example of a stall.",
        "pr_body": "Adds RequestRecord and the serving metrics (TTFT, TPOT, ITL, E2E, aggregate throughput) with worked-example tests.",
        "check": "reuse",
    },
    {
        "id": "C-W4-D2", "title": "A load generator that times every chunk",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Send many streaming requests at once and timestamp every chunk; ask the server for exact token counts at the end of each stream.",
        "before": ["The metrics are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/server/schemas.py": {"purpose": "Requests can ask for a usage chunk.", "chunks": [
                ("class StreamOptions", "include_usage: bool = False", "`StreamOptions`", ["OpenAI's `stream_options: {\"include_usage\": true}` asks for a final chunk with token counts."]),
                ("stream_options: StreamOptions | None = None^0", ".", "On completions", ["Optional; absent means no usage chunk."]),
                ("stream_options: StreamOptions | None = None^0", ".", "On chat", ["The same option."]),
            ]},
            "folio/server/sse.py": {"purpose": "The completion stream counts tokens and can end with usage.", "chunks": [
                ("async def completion_stream(", "yield sse_event(\"[DONE]\")", "Counting and the usage chunk", [
                    "Two new keyword arguments: the prompt's token count and whether to send usage.",
                    "Each output's tokens are added up; if asked, a usage chunk goes out just before `[DONE]`."]),
                ("def usage_chunk(", None, "`usage_chunk`", ["OpenAI's format: empty `choices` and a `usage` object with the three counts."]),
            ]},
            "folio/server/chat.py": {"purpose": "The chat stream does the same.", "chunks": [
                ("from folio.server.sse import", ".", "Import", ["The shared usage builder."]),
                ("async def chat_stream(", ") -> AsyncIterator[bytes]:", "New parameters", ["The same two keyword arguments."]),
                ('reason, completion_tokens = None, 0', "completion_tokens += ", "Counting", ["Adds each output's tokens."]),
                ("if include_usage:", "yield sse_event(\"[DONE]\")", "The usage chunk", ["Sent after the final empty chunk, before `[DONE]`."]),
            ]},
            "folio/server/app.py": {"purpose": "Both endpoints pass the prompt length and the option along.", "chunks": [
                ("stream = completion_stream(", "stream,", "Completions", ["`bool(req.stream_options and req.stream_options.include_usage)` is false when the option is missing."]),
                ("stream = chat_stream(", "stream,", "Chat", ["The same for chat."]),
            ]},
            "folio/bench/loadgen.py": {"purpose": "The client side of every benchmark.", "chunks": [
                ('"""', None, "Imports", ["`httpx.AsyncClient` sends many requests concurrently from one event loop."]),
                ("def has_text(", None, "`has_text`", ["Only chunks with generated text count for timing; role and usage chunks don't."]),
                ("async def send_request(", None, "`send_request`", [
                    "Asks for usage, notes the send time, then reads the stream line by line, timestamping each chunk with text.",
                    "Token counts come from the usage chunk (exact); without one, it counts text chunks.",
                    "Any failure (refused connection, HTTP error) is caught and recorded in the result, so one bad request never stops a benchmark."]),
                ("async def run_concurrent(", None, "`run_concurrent`", ["An `asyncio.Semaphore` lets at most `concurrency` requests run at once: a closed-loop benchmark."]),
                ("def endpoint(", None, "`endpoint`", ["Chat payloads have `messages`; completion payloads have `prompt`."]),
            ]},
            "tests/bench/test_loadgen.py": {"step": "test", "purpose": "The usage chunk, concurrency and failures, against the in-process app.", "chunks": [
                ("import json", None, "The usage chunk", ["The second-to-last line carries usage with empty choices."]),
                ("async def test_concurrent_records", None, "Ten requests, four at a time", ["`httpx.ASGITransport` sends requests straight into the app without a network. Every record has 5 timestamps and 5 tokens."]),
                ("async def test_failures_recorded", None, "Failures are recorded", ["A request to a missing URL becomes a failed record with the error; the next request still works."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_loadgen.py", "3 passed"), CI_CHECKS],
        "notes": "why the load generator records failures instead of raising them.",
        "pr_body": "Adds stream_options.include_usage to both streaming endpoints and folio/bench/loadgen.py (per-chunk timestamps, usage parsing, error capture, bounded concurrency).",
        "check": "reuse",
    },
    {
        "id": "C-W4-D3", "title": "Realistic arrivals: Poisson and bursts",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Schedule requests the way real users arrive, randomly at an average rate, and send each on time however busy the server is.",
        "before": ["The load generator is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/bench/arrivals.py": {"purpose": "When each request should be sent.", "chunks": [
                ('"""', None, "Imports", ["NumPy's random generator."]),
                ("def arrival_times(", None, "`arrival_times`", [
                    "Gaps between requests are drawn from a gamma distribution with mean 1/rate. With shape (`burstiness`) 1 that's exponential gaps: Poisson arrivals.",
                    "Shape below 1 keeps the same average but clumps requests into bursts with quiet gaps: harder on a server.",
                    "`np.cumsum` adds the gaps up into send times. A fixed seed gives the same schedule every run."]),
            ]},
            "folio/bench/loadgen.py": {"purpose": "You add the open-loop runner.", "chunks": [
                ("async def run_with_arrivals(", None, "`run_with_arrivals`", [
                    "Each request sleeps until its scheduled time, then sends. Requests don't wait for each other: an **open loop**, like real users who don't wait for a slow server.",
                    "Returns the records and the run's duration, for throughput."]),
            ]},
            "tests/bench/test_arrivals.py": {"step": "test", "purpose": "The statistics, reproducibility and on-time sending.", "chunks": [
                ("import httpx", None, "Average gap", ["At 4 requests/s, 20,000 gaps average 0.25 s within 3%."]),
                ("@pytest.mark.parametrize", None, "Variability", ["The coefficient of variation (spread ÷ mean) is 1 for Poisson and 2 for burstiness 0.25."]),
                ("def test_reproducible", None, "Seeds and infinite rate", ["Same seed, same times; `inf` sends everything at once."]),
                ("async def test_open_loop_schedule", None, "Requests go out on time", ["Replies take about 0.1 s, yet requests scheduled 0.1 s apart still start within 20 ms of their times."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_arrivals.py", "6 passed"), CI_CHECKS],
        "notes": "the difference between open-loop and closed-loop benchmarks, and why open loop shows queueing that closed loop hides.",
        "pr_body": "Adds arrival_times (Poisson and gamma bursts, seeded) and run_with_arrivals (open-loop sending on schedule).",
        "check": "reuse",
    },
    {
        "id": "C-W4-D4", "title": "Percentiles, summaries and the results file",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Summarize a run with means and percentiles, and save it in a standard results file that records the machine and the settings.",
        "before": ["Arrivals are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/bench/metrics.py": {"purpose": "You add percentiles and a summary.", "chunks": [
                ("import numpy as np", ".", "Import", ["For percentiles."]),
                ("def pct(", None, "`pct`", ["Mean, median, p90 and p99. p99 is the latency only 1 in 100 requests exceeds: what an unlucky user experiences."]),
                ("def summarize(", None, "`summarize`", [
                    "Run totals plus the distribution of each metric over successful requests.",
                    "ITL is computed over every gap of every request, not per request, so long requests count in proportion to their length.",
                    "`(x := ttft(r))` (the walrus operator) computes a value and names it inside the comprehension."]),
            ]},
            "folio/bench/results.py": {"purpose": "The results format every chart and experiment reads.", "chunks": [
                ('"""', "SCHEMA = ", "Imports and the format name", ["A version name in every file means old files can be detected if the format changes."]),
                ("def write_results(", None, "`write_results`", [
                    "The summary file records the settings (`config`), the machine (`environment()`), the workload and the summary. It's small and committed.",
                    "The raw file adds every request's timestamps; it's big and gitignored.",
                    "`asdict` turns each record into a plain dict for JSON."]),
                ("def read_results(", None, "`read_results`", ["Refuses files in another format with a clear error."]),
            ]},
            "tests/bench/test_results.py": {"step": "test", "purpose": "Percentiles, summaries and the file round trip.", "chunks": [
                ("import json", None, "Percentiles", ["Of 1 to 100: mean and median 50.5, p90 90.1, p99 99.01 (linear interpolation). An empty list gives `None`s."]),
                ("def test_summarize_itl_over_all_gaps", None, "ITL over all gaps", ["Three gaps across two requests: the median is 0.1."]),
                ("def test_roundtrip", None, "Files", ["Write then read; the raw file has every request; another format is refused; an all-failed run has no percentiles."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_results.py", "6 passed"), CI_CHECKS],
        "notes": "why benchmarks report p99 and not just the mean, and what the results file records about the machine.",
        "pr_body": "Adds pct and summarize (ITL over all gaps) and the folio.results/v1 format (summary + raw files, environment and config).",
        "check": "reuse",
    },
    {
        "id": "C-W4-D5", "title": "First real numbers: no cache vs KV cache through the API",
        "time": {"learn_min": 10, "build_min": 40},
        "goal": "Turn the pieces into one benchmark command, and measure the KV cache's effect on TTFT and TPOT through the real server.",
        "before": ["The results file is merged.", "A's `CachedRunner` (A-W4-D4) is merged."],
        "understand": "reuse", "understand_min": 6, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/bench/run.py": {"purpose": "`python -m folio.bench.run` runs one benchmark and writes a results file.", "chunks": [
                ('"""', None, "Imports", ["Everything from this week."]),
                ("def parse_args(", None, "The options", ["Name, request count, rate, seed, burstiness, a cap on answer length (to keep laptop runs short), synthetic prompts, warm-up requests."]),
                ("def build_payloads(", None, "The requests", ["A seeded ShareGPT sample with answer lengths capped, or a fixed synthetic prompt; plus a description of the workload."]),
                ("def run(", None, "`run`", ["Warm up (not recorded), send on the Poisson schedule, and write the results with the settings used. Taking a `transport` lets tests run it in-process."]),
                ("def main(", None, "`main`", ["The command-line entry point."]),
            ]},
            "folio/server/__main__.py": {"purpose": "The server can run either runner.", "chunks": [
                ("from folio.model.runner import", ".", "Import", ["Both runners."]),
                ("RUNNERS = ", "engine = LLMEngine(RUNNERS[runner](model)", "`--runner`", ["A name-to-class table picks the runner."]),
                ('ap.add_argument("--runner"', ".", "The option", ["`choices` rejects anything else with a helpful message."]),
                ("app = build_real_app(", "uvicorn.run(", "Passing it on", ["The chosen runner goes into the app."]),
            ]},
            "tests/bench/test_run.py": {"step": "test", "purpose": "The whole command, end to end, in-process.", "chunks": [
                (None, None, "The whole file", ["Five synthetic requests all at once against the fake app; the results file says 5 completed, 0 failed."]),
            ]},
            "results/README.md": {"purpose": "Explains the results folder and records this week's comparison.", "chunks": [
                ("# Results", None, "The folder", ["Summary files are committed; raw files aren't."]),
                ("## Week 4 baseline", None, "The comparison", ["Use your laptop's numbers. The cache cuts TPOT, most at p99, and TTFT falls because the one-at-a-time queue drains faster."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_run.py", "1 passed"),
                     {"title": "Start the server with the cache", "cmd": "python -m folio.server --device mps --runner cached", "explain": "Use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere. Leave it running.", "expect": "Uvicorn running on http://127.0.0.1:8000"},
                     {"title": "Benchmark it", "cmd": "python -m folio.bench.run --name baseline-cached-rate0.5 --n 10 --rate 0.5", "explain": "10 ShareGPT requests at 0.5 per second.", "expect": "wrote results/baseline-cached-rate0.5.json"},
                     {"title": "Repeat without the cache", "cmd": "python -m folio.server --device mps --runner nocache\npython -m folio.bench.run --name baseline-nocache-rate0.5 --n 10 --rate 0.5",
                      "explain": "Stop the first server (Ctrl-C), start this one, then benchmark. Same rate and seed, so only the runner differs."},
                     CI_CHECKS],
        "extra_paths": ["results/baseline-cached-rate0.5.json", "results/baseline-nocache-rate0.5.json"],
        "add_targets": ["folio/bench/run.py", "folio/server/__main__.py", "tests/bench/test_run.py", "results/README.md", "results/baseline-cached-rate0.5.json", "results/baseline-nocache-rate0.5.json", "notes/c/W4D5.md"],
        "notes": "your two runs' TTFT and TPOT, and why TTFT improved even though the cache only speeds up decode steps.",
        "pr_body": "Adds python -m folio.bench.run and --runner nocache|cached on the server; first baseline results (cache vs no cache) in results/.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W4_TEACH = """About 6 minutes each.

- **A:** the sampler, the cache-aware forward pass, and the evidence: token-identical to Hugging Face, and the speedup table.
- **B:** the simulator, continuous batching, the step timeline (show a few lines), and the comparison table.
- **C:** the metrics, open-loop arrivals, the results file, and the cache vs no-cache numbers through the API."""
W4_REVIEW = "A reviews B's continuous scheduler, B reviews C's load generator, C reviews A's cached runner."
W4_MILESTONE = "**Week 4 milestone:** greedy output with the KV cache is token-identical to Hugging Face; continuous batching matches the simulator; the first benchmark numbers are in `results/`."
for _t, _tag in (("A", None), ("B", None), ("C", "v0.4")):
    DAYS.append(integration_day(
        f"{_t}-W4-D6", "Integration: the cache, continuous batching and first numbers, tag v0.4",
        "Merge every Week 4 PR, run everything on `main`, and compare numbers as a team." + (" Then tag v0.4." if _tag else ""),
        merge_note="Merge A's cached runner and B's free hook before C's benchmark PR.",
        teach=W4_TEACH, review=W4_REVIEW, milestone=W4_MILESTONE, tag=_tag))
