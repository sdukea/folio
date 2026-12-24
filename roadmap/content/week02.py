"""Week 2 day pages: parallel start on fakes. Code comes from the `reference` branch."""

from common import integration_day
from week01 import CI_CHECKS

INSTALL_NOTE = {
    "title": "Update your install",
    "cmd": 'uv pip install -e ".[dev]"',
    "explain": "Only needed when `pyproject.toml` changed since you last installed. It's quick when nothing changed.",
}


def run_tests(path: str, expect: str, explain: str = "") -> dict:
    return {"title": "Run today's tests", "cmd": f"pytest {path} -q", "explain": explain or "Runs only today's tests.", "expect": expect}


DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W2-D1", "title": "Reading Qwen's code: the config and the weight loader",
        "time": {"learn_min": 22, "build_min": 36},
        "goal": "Turn `config.json` into a `ModelConfig`, list every weight the model needs, and load the real weights from disk.",
        "before": ["Week 1 is merged and tagged v0.1.", "The weights are downloaded (`bash scripts/download_data.sh --model`)."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 10, "ship_min": 6,
        "files": {
            "folio/model/config.py": {"purpose": "The model's settings as a typed object, so code writes `cfg.hidden_size` instead of `cfg[\"hidden_size\"]` and typos fail early.", "chunks": [
                ('"""', None, "Imports", ["`json` reads the file, `dataclass` builds the class, `Path` handles file paths."]),
                ("@dataclass(frozen=True)", "tie_word_embeddings: bool", "The nine fields", [
                    "Exactly the nine settings the model's shapes depend on. `frozen=True` because the model's shape never changes after loading.",
                    "`rms_norm_eps` is the tiny number RMSNorm adds to avoid dividing by zero (tomorrow)."]),
                ("def head_dim(self)^1", None, "Two derived numbers", [
                    "`head_dim` = 896 ÷ 14 = **64** numbers per head.",
                    "`num_kv_groups` = 14 ÷ 2 = **7** query heads per key/value head."]),
                ("@classmethod", None, "`from_json`: read a Hugging Face config", [
                    "A `@classmethod` is called on the class itself: `ModelConfig.from_json(path)`. `cls` is the class.",
                    "`cls.__dataclass_fields__` lists the nine field names; the dict comprehension picks just those from the JSON, ignoring the dozens of other settings in `config.json`.",
                    "`cls(**{...})` passes them as keyword arguments."]),
                ("def tiny_config", None, "`tiny_config`: a miniature model for tests", [
                    "Same structure as Qwen (grouped heads, tied embeddings, same RoPE settings), but tiny: 2 layers, hidden size 64, 4 query heads sharing 2 KV heads (head_dim 16).",
                    "Tests run in milliseconds on any laptop and in CI, without the 988 MB weights."]),
            ]},
            "folio/model/loader.py": {"purpose": "Knows every weight's name and shape, makes random weights for tests, and loads the real file.", "chunks": [
                ('"""', None, "Imports", ["`load_file` from `safetensors.torch` reads a `.safetensors` file straight into PyTorch tensors."]),
                ("def expected_shapes(", None, "`expected_shapes`: the model's blueprint", [
                    "Short names keep it readable: `h` = hidden size (896), `i` = MLP size (4,864), `q` = 14 × 64 = 896, `kv` = 2 × 64 = 128.",
                    "Starts with the two tensors outside the layers, then loops over the layers. `f\"model.layers.{n}.\"` builds the exact names Hugging Face uses, such as `model.layers.0.self_attn.q_proj.weight`.",
                    "Shapes are `[out, in]`, as PyTorch stores linear layers. Q, K and V have biases; `o_proj` doesn't.",
                    "For Qwen this returns 290 entries, matching your Week 1 checkpoint inspection."]),
                ("def random_weights(", None, "`random_weights`: fake weights with real names", [
                    "Norm weights start at 1 (so a norm changes nothing yet); everything else is random noise scaled by 0.02, small like real weights.",
                    "A seeded `Generator` gives the same weights every run, so tests are repeatable."]),
                ("def load_weights(", None, "`load_weights`: the real thing", [
                    "Reads all 290 tensors. They're stored in bfloat16; `.to(dtype)` converts them, float32 by default, the safest choice for checking our maths against Hugging Face."]),
            ]},
            "tests/model/test_loader.py": {"step": "test", "purpose": "Checks the config, the blueprint and the real checkpoint agree.", "chunks": [
                ("import math", None, "Setup", [
                    "`needs_config` is a reusable marker: `skipif` skips a test when the condition is true, here when the config file hasn't been downloaded (as on CI)."]),
                ("@needs_config", None, "The derived numbers", ["Reads the real `config.json` and checks 896, 24, 64 and 7."]),
                ("def test_random_weights_match_expected_shapes", None, "Random weights have the right shapes", [
                    "The tiny model has 2 layers × 12 tensors + 2 = 26.", "`weights.keys() == expected.keys()` checks no name is missing or extra."]),
                ("@pytest.mark.model", None, "The real checkpoint matches the blueprint", [
                    "Marked `model`: CI skips it. Compares all 290 names and shapes in one dictionary comparison, then the total of 494,032,768."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_loader.py", "3 passed", "Includes the `model` test, since you have the weights."), CI_CHECKS],
        "notes": "the nine config fields and which tensor shapes each one controls.",
        "pr_body": "Adds ModelConfig (from_json, head_dim, num_kv_groups, tiny_config) and the loader (expected_shapes, random_weights, load_weights), tested against the real 290-tensor checkpoint.",
        "check": "reuse",
    },
    {
        "id": "A-W2-D2", "title": "Token embedding and RMSNorm",
        "time": {"learn_min": 23, "build_min": 34},
        "goal": "Write the embedding lookup and RMSNorm, and prove RMSNorm matches Hugging Face's bit for bit.",
        "before": ["Yesterday's config and loader are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 14, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/layers.py": {"purpose": "The model's small building blocks. Today: the first two.", "chunks": [
                ('"""', None, "Imports", ["`nn` is PyTorch's neural-network module: `nn.Module` is the base for layers, `nn.Parameter` marks a tensor as a weight."]),
                ("def embed(", None, "`embed`: ids to vectors", [
                    "Indexing a `[151936, 896]` table with a tensor of ids returns those rows: ids `[9707, 11]` give a `[2, 896]` tensor. That's the whole embedding layer."]),
                ("class RMSNorm", "self.eps = eps", "`RMSNorm`: the setup", [
                    "`super().__init__()` sets up PyTorch's module machinery; always the first line.",
                    "`self.weight` is one learned scale per number (896 of them), starting at 1. Wrapping it in `nn.Parameter` makes it show up in `state_dict()`, so real weights can be loaded into it."]),
                ("def forward(", None, "`forward`: the calculation", [
                    "RMS = square root of the mean of the squares. Dividing by it makes every token's vector a similar size, which keeps 24 layers of maths stable.",
                    "`x.pow(2).mean(-1, keepdim=True)` averages over the last dimension; `keepdim` keeps a size-1 dimension so the result divides each row.",
                    "`torch.rsqrt` is 1 ÷ √x in one step. `self.eps` (10⁻⁶) avoids dividing by zero.",
                    "The work happens in float32 even if the input is bfloat16, then is cast back before the weight multiply. This **exact order** matches Hugging Face, which is why our output can be identical, not just close."]),
            ]},
            "tests/model/test_layers.py": {"step": "test", "purpose": "A hand-checked example, an exact match against Hugging Face, and the embedding lookup.", "chunks": [
                ("import pytest", None, "Imports", ["`Qwen2RMSNorm` is Hugging Face's own implementation: our answer key."]),
                ("def test_rmsnorm_worked_example", None, "An example you can check by hand", [
                    "For [1, 2, 3, 4]: mean of squares = (1+4+9+16) ÷ 4 = 7.5, √7.5 ≈ 2.7386, so the output is each number ÷ 2.7386."]),
                ("@pytest.mark.parametrize", None, "Identical to Hugging Face, in two precisions", [
                    "Both modules get the same random weight, then both are converted to the test's dtype, like the real model.",
                    "`torch.no_grad()` turns off gradient tracking: we're only running the layer, not training.",
                    "`torch.equal` demands **exactly** the same bits. It passes because the operations happen in the same order."]),
                ("def test_embed_selects_rows", None, "Embedding picks rows", ["`torch.arange(12.0).reshape(4, 3)` is a small table [[0,1,2], [3,4,5], ...]; ids [2, 0] must give rows 2 and 0."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_layers.py", "4 passed"), CI_CHECKS],
        "notes": "why RMSNorm computes in float32, and why matching Hugging Face's order of operations makes the outputs identical.",
        "pr_body": "Adds embed and RMSNorm (float32 internally, HF's exact operation order); RMSNorm is bit-identical to Qwen2RMSNorm in float32 and bfloat16.",
        "check": "reuse",
    },
    {
        "id": "A-W2-D3", "title": "RoPE I: rotation speeds and the cos/sin table",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Compute RoPE's rotation speeds and precompute a cos/sin table for every position, matching Hugging Face.",
        "before": ["Your embedding and RMSNorm PR is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/rope.py": {"purpose": "Rotary position embeddings, part 1: the angles. Tomorrow you'll use them to rotate queries and keys.", "chunks": [
                ('"""', None, "Imports", ["Only `torch` is needed."]),
                ("def rope_inv_freq(", None, "`rope_inv_freq`: how fast each pair spins", [
                    "RoPE treats each head's 64 numbers as 32 pairs and rotates each pair by an angle that grows with the token's position.",
                    "`torch.arange(0, 64, 2)` gives 0, 2, 4, …, 62; dividing by 64 gives exponents from 0 to almost 1.",
                    "Speed = θ^(−exponent) with θ = 1,000,000: the first pair turns 1 radian per position, the last only 0.0000015. Fast pairs tell neighbours apart; slow pairs still change over thousands of tokens.",
                    "`theta**exponents` raises one number to many powers at once."]),
                ("class RotaryCache", None, "`RotaryCache`: angles for every position, computed once", [
                    "`torch.outer(positions, inv_freq)` multiplies every position by every speed: a `[max_positions, 32]` table of angles.",
                    "`torch.cat([freqs, freqs])` repeats it to 64 columns. Hugging Face pairs number j with number j + 32 (the \"rotate half\" layout), so both halves need the same angles.",
                    "Computing cos and sin once at start-up means each forward pass only looks them up."]),
                ("def lookup(", None, "`lookup`", [
                    "Indexing with a tensor of positions returns those rows. A position beyond the table raises a clear error instead of an index error deep inside PyTorch."]),
            ]},
            "tests/model/test_rope.py": {"step": "test", "purpose": "Pins the speeds, two properties of the table, and an exact comparison with Hugging Face.", "chunks": [
                ("import torch", None, "Imports and constants", ["`Qwen2RotaryEmbedding` is Hugging Face's version."]),
                ("def test_inv_freq_values", None, "The speeds", ["The first speed is exactly 1; the second is 10⁶^(−1/32) ≈ 0.6494; the last ≈ 1.54 × 10⁻⁶."]),
                ("def test_position_zero_is_identity", None, "Position 0 doesn't rotate", ["Angle 0 everywhere: cos = 1 and sin = 0, so the first token's vectors are unchanged."]),
                ("def test_rotate_half_layout", None, "Both halves match", ["Checks the `cat([freqs, freqs])` layout."]),
                ("def test_matches_hf", None, "Matches Hugging Face", [
                    "Builds Hugging Face's rotary module from a config with Qwen's numbers, asks it for 5 positions including 2,047, and compares to 10⁻⁶."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_rope.py", "4 passed"), CI_CHECKS],
        "notes": "why RoPE uses many different rotation speeds, with the fastest and slowest speed for Qwen.",
        "pr_body": "Adds rope_inv_freq and RotaryCache (cos/sin tables in HF's rotate_half layout), matching Qwen2RotaryEmbedding to 1e-6.",
        "check": "reuse",
    },
    {
        "id": "A-W2-D4", "title": "RoPE II: rotating queries and keys",
        "time": {"learn_min": 22, "build_min": 36},
        "goal": "Apply the rotation to queries and keys, and prove the attention score then depends only on the distance between tokens.",
        "before": ["Yesterday's RoPE table is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 12, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/model/rope.py": {"purpose": "You add two functions at the end of the file.", "chunks": [
                ("def rotate_half(", None, "`rotate_half`: the trick behind the rotation", [
                    "Splits the last dimension into halves x1 and x2 and returns [−x2, x1].",
                    "Rotating a pair (a, b) by angle θ gives (a·cos θ − b·sin θ, b·cos θ + a·sin θ). Writing it as `x·cos + rotate_half(x)·sin` rotates all 32 pairs at once, with no loop."]),
                ("def apply_rotary(", None, "`apply_rotary`: rotate queries and keys", [
                    "`cos[:, None, :]` adds a heads dimension of size 1: `[T, 1, 64]`. PyTorch then **broadcasts** it over all heads, because every head at a position uses the same angles.",
                    "Only queries and keys are rotated, never values: the rotation exists to make the query·key score position-aware."]),
            ]},
            "tests/model/test_rope.py": {"step": "test", "purpose": "You add an import and three tests.", "chunks": [
                ("from transformers.models.qwen2", ".", "New import", ["Hugging Face's `apply_rotary_pos_emb`."]),
                ("from folio.model.rope import", ".", "Import your function", ["`apply_rotary` joins the import."]),
                ("def test_apply_rotary_matches_hf", None, "Matches Hugging Face", [
                    "Hugging Face's tensors are `[batch, heads, T, d]` while ours are `[T, heads, d]`, so `transpose(0, 1)` swaps the first two dimensions and `[None]` adds a batch dimension."]),
                ("def score(", None, "The property that makes RoPE work", [
                    "`score` rotates a query to position m and a key to position n, then takes their dot product.",
                    "Positions (5, 3) and (12, 10) are both 2 apart, so the scores must be equal; (5, 0) is 5 apart, so it differs. Attention sees *how far apart* tokens are, not where they are.",
                    "A rotation never changes a vector's length, so `norm` (length) is the same before and after."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_rope.py", "7 passed", "Yesterday's 4 plus today's 3."), CI_CHECKS],
        "notes": "why the attention score depends only on the distance between two tokens after RoPE.",
        "pr_body": "Adds rotate_half and apply_rotary; matches HF's apply_rotary_pos_emb, and tests that scores depend only on relative position and that rotation preserves length.",
        "check": "reuse",
    },
    {
        "id": "A-W2-D5", "title": "Grouped-query attention: projections, shared heads and the mask",
        "time": {"learn_min": 17, "build_min": 40},
        "goal": "Build Qwen2's attention layer: project, rotate, share K and V across heads, mask the future, and mix the values.",
        "before": ["RoPE II is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/attention.py": {"purpose": "The attention layer for one sequence. Week 5 extends it to many sequences at once.", "chunks": [
                ('"""', None, "Imports", ["It builds on yesterday's `apply_rotary` and the config."]),
                ("def repeat_kv(", None, "`repeat_kv`: give every query head a partner", [
                    "Qwen has 2 KV heads for 14 query heads. `repeat_interleave(7, dim=1)` copies each KV head 7 times **in a row**: heads 0–6 use KV head 0, heads 7–13 use KV head 1, as the trained weights expect.",
                    "This copies only in this calculation. The KV cache still stores just the 2 real heads, which is where GQA saves memory."]),
                ("class Qwen2Attention", "self.o_proj = ", "The four projections", [
                    "Names match the checkpoint exactly (`q_proj`, `k_proj`, …), so real weights load by name.",
                    "Q: 896 → 896 (14 × 64). K and V: 896 → 128 (2 × 64). Q, K and V have biases; `o_proj` (896 → 896) doesn't."]),
                ("def core(", None, "`core`: the attention calculation", [
                    "`.view(seq_len, 14, 64)` reshapes each token's 896 numbers into 14 heads of 64, without copying.",
                    "After RoPE and `repeat_kv`, `torch.einsum(\"thd,shd->hts\", q, k)` computes every query·key dot product for every head: a `[14, T, T]` score table. einsum names the dimensions with letters; letters missing from the output (`d`) are summed over.",
                    "`* self.d**-0.5` divides by √64 = 8. The mask and softmax are W1-D3's; softmax runs in float32 for accuracy.",
                    "The second einsum mixes the values with the weights; `reshape` joins the 14 heads back into 896 numbers per token."]),
            ]},
            "tests/model/test_attention.py": {"step": "test", "purpose": "Checks `repeat_kv`, then proves every head equals Week 1's hand-written attention.", "chunks": [
                ("import torch", None, "Imports", ["Your W1-D3 `causal_attention` is the answer key for each head."]),
                ("def test_repeat_kv_grouped", None, "`repeat_kv` groups heads correctly", ["Checks the grouping head by head, then against Hugging Face's own `repeat_kv`."]),
                ("def test_core_matches_reference_per_head", None, "Each head equals the reference", [
                    "Runs the tiny model's attention, then recomputes each head separately with `causal_attention`, using the KV head that query head shares (`h // num_kv_groups`).",
                    "If every head matches, the einsums, mask and grouping are all right."]),
                ("def test_parameter_names", None, "Parameter names match the checkpoint", ["`state_dict()` lists the layer's weights. Exactly seven, named like the real file, so loading works next week."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_attention.py", "3 passed"), CI_CHECKS],
        "notes": "the shapes of q, k, v and the scores at each step of `core`, for a 5-token prompt.",
        "pr_body": "Adds repeat_kv and Qwen2Attention (projections named as in the checkpoint, RoPE, grouped heads, causal mask); every head matches the W1-D3 reference attention.",
        "check": "reuse",
    },
]

# ============================================================ TRACK B
DAYS += [
    {
        "id": "B-W2-D1", "title": "The request lifecycle as a state machine",
        "time": {"learn_min": 19, "build_min": 38},
        "goal": "Give `Sequence` its token counts and make illegal status changes impossible: every move is checked against a table.",
        "before": ["Week 1 is merged and tagged v0.1."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/interfaces.py": {"purpose": "You add a transition table between `SequenceStatus` and `Sequence`, and new methods inside `Sequence`.", "chunks": [
                ("class InvalidTransition", "=}", "The error and the table", [
                    "`class InvalidTransition(Exception)` makes a new kind of error, so tests and callers can catch exactly this mistake.",
                    "`S = SequenceStatus` is just a short alias to keep the table readable.",
                    "`ALLOWED_TRANSITIONS` maps each status to the set of statuses it may move to. A `frozenset` is a set that can't be changed.",
                    "Eight legal moves in total: waiting can start or be aborted; running can be paused (preempted) or finish three ways; preempted can resume or be aborted; finished states go nowhere."]),
                ("def num_prompt_tokens^1", None, "Counting tokens", [
                    "`num_prompt_tokens` and `num_output_tokens` are the two parts of `num_tokens`.",
                    "`all_token_ids` returns prompt + output as a **new** list (`+` creates one), so a caller can't accidentally change the sequence's own lists. After a preemption (Week 7), these are the tokens to process again.",
                    "`is_finished` checks membership in the `FINISHED` set."]),
                ("def set_status", None, "`set_status`: the only way to change status", [
                    "Looks up the allowed next statuses; anything else raises `InvalidTransition` with a message like `WAITING -> FINISHED_LENGTH`. Bugs in the scheduler show up immediately instead of corrupting state."]),
                ("def append_token", "self.output_token_ids.append(token_id)", "`append_token`", ["Only a running sequence can produce tokens; anything else is a bug."]),
            ]},
            "tests/engine/test_sequence.py": {"step": "test", "purpose": "Tests every legal move, a sample of illegal ones, and the counts.", "chunks": [
                ("import pytest", None, "Setup", [
                    "`LEGAL` builds a list of every (from, to) pair in the table with a nested comprehension: 8 pairs."]),
                ("def test_eight_legal_moves", None, "All legal moves work", [
                    "`ids=lambda s: s.name` makes pytest name each case like `RUNNING-PREEMPTED`, so a failure says which move broke.",
                    "Setting `seq.status = src` directly is allowed **only in tests**, to jump straight to a starting state."]),
                ("def test_illegal_transitions^11", None, "Illegal moves raise, and change nothing", [
                    "Five moves that must never happen. After the error, the status must still be the old one."]),
                ("def test_token_counts", None, "Counts, copies and the running rule", [
                    "Prompt of 3 plus 2 generated tokens gives 3 / 2 / 5.",
                    "Appending to `all_token_ids` must not change the sequence: it's a copy.",
                    "A waiting sequence can't generate."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_sequence.py", "16 passed", "The parametrized tests count once per case."), CI_CHECKS],
        "notes": "draw the 8 legal moves, and give one bug the table would catch.",
        "pr_body": "Adds token counts, all_token_ids, is_finished, set_status and append_token to Sequence, with ALLOWED_TRANSITIONS enforcing the 8 legal moves.",
        "check": "reuse",
    },
    {
        "id": "B-W2-D2", "title": "A fake model runner, so the engine can be built before the model exists",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Write `FakeModelRunner`: it behaves like Track A's model (one token per sequence per step) but is predictable and instant.",
        "before": ["Yesterday's state machine is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/engine/fake_runner.py": {"purpose": "A **test double**: same shape as the real model runner, predictable output. The engine is built and tested against it until Week 5.", "chunks": [
                ('"""', None, "Imports", ["`time.sleep` simulates how long a real forward pass would take."]),
                ("class FakeModelRunner", "self.history: list", "The settings", [
                    "Every next token is the previous token + 1, wrapping at the vocabulary size. Tests can predict every output.",
                    "`eos_after` scripts an end-of-sequence token for a request after a given number of outputs, to test stopping.",
                    "`prefill_s_per_token` and `decode_s` add fake delays, so timing behaviour can be tested later.",
                    "`history` records every call, so tests can check what the engine asked for."]),
                ("def execute(", None, "`execute`: one token per sequence", [
                    "Prefill costs time per prompt token; decode costs a fixed time per step. That mirrors the real model's costs.",
                    "For each sequence: emit EOS if `eos_after` says so, otherwise last token + 1. `% self.vocab_size` wraps around."]),
            ]},
            "tests/engine/test_fake_runner.py": {"step": "test", "purpose": "Checks the fake behaves exactly as documented.", "chunks": [
                ("import time", None, "Helpers", [
                    "`running_seq` makes a sequence and moves it to RUNNING (through `set_status`, so the state machine is respected).",
                    "`step` calls the runner once and appends the token, like the engine will."]),
                ("def test_tokens_are_last_plus_one", None, "Five behaviours", [
                    "Prompt [10, 11] gives 12, 13, 14; `eos_after` turns the third into 151645; 99 wraps to 0 with a 100-token vocabulary; `history` has one entry per call.",
                    "The delay test times a call with `time.perf_counter()`: 50 tokens × 1 ms must take at least 50 ms."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_fake_runner.py", "5 passed"), CI_CHECKS],
        "notes": "the difference between a fake and a mock, and why a fake suits the engine.",
        "pr_body": "Adds FakeModelRunner: deterministic (last + 1) tokens, scripted EOS, optional prefill/decode delays and a call history.",
        "check": "reuse",
    },
    {
        "id": "B-W2-D3", "title": "The engine loop: add requests, step, abort",
        "time": {"learn_min": 17, "build_min": 40},
        "goal": "Build `LLMEngine` with a first-in, first-out scheduler: requests queue up, each `step()` runs one forward pass, and aborts work at any time.",
        "before": ["The fake runner is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "Decides which sequences run each step. Today the simplest possible policy: one at a time, in arrival order.", "chunks": [
                ('"""', None, "Imports", ["A `deque` (double-ended queue) removes from the front quickly, unlike a list."]),
                ("class FIFOScheduler", "self.running: list", "Two queues", ["`waiting` holds requests not started yet; `running` the one being generated."]),
                ("def add(", None, "`add`", ["New requests join the back of the queue."]),
                ("def schedule(", None, "`schedule`: what runs this step", [
                    "If something is running, decode it: one new token, so `num_batched_tokens=1`. `self.running[:]` passes a copy of the list.",
                    "Otherwise start the next waiting request: mark it RUNNING and prefill its whole prompt.",
                    "`None` means there's nothing to do."]),
                ("def finish(", None, "`finish`", ["Removes a finished or aborted sequence from whichever queue holds it."]),
            ]},
            "folio/engine/engine.py": {"purpose": "The engine ties the scheduler and the model runner together.", "chunks": [
                ('"""', None, "Imports", ["`Callable` types the optional detokenizer function."]),
                ("def placeholder_detokenize", None, "A placeholder detokenizer", ["Turns ids into text like `<12>` until Week 3 plugs in the real tokenizer."]),
                ("class LLMEngine", "self._aborted:", "The engine's state", [
                    "`seqs` maps request ids to sequences, so `abort(\"r2\")` can find one.",
                    "`_aborted` collects aborted requests whose final output hasn't been reported yet. The leading `_` means private: only the engine touches it."]),
                ("def add_request(", None, "`add_request`", ["Creates the `Sequence`, optionally with a given arrival time (useful for replaying recorded traffic), registers it and queues it."]),
                ("def step(", None, "`step`: one forward pass", [
                    "First, report any aborts since the last step.",
                    "Ask the scheduler what to run, run the model, and stamp the time once with `time.monotonic()`.",
                    "`zip(..., strict=True)` pairs each sequence with its token, and raises if the counts differ: a runner bug.",
                    "Each token is appended; the first one stamps `first_token_time` (Track C's TTFT). Reaching `max_tokens` finishes the request with reason `\"length\"`."]),
                ("def abort(", None, "`abort`", [
                    "Ignores unknown or already-finished requests (aborting twice is harmless). Otherwise it marks the request aborted, removes it from its queue, and reports it on the next step."]),
                ("def has_unfinished", None, "`has_unfinished` and the final output", ["True while anything still needs a step, including unreported aborts."]),
            ]},
            "tests/engine/test_engine.py": {"step": "test", "purpose": "Runs the engine with the fake model and checks order, finishing and aborts.", "chunks": [
                ("from folio.engine.engine", None, "A helper", ["`run_to_end` steps until nothing is left (with a safety limit, so a bug can't loop forever)."]),
                ("def test_engine_satisfies_protocol", None, "It's an `Engine`", ["The protocol from Week 1, checked with `isinstance`."]),
                ("def test_single_request", None, "One request, start to finish", ["The first step is a prefill, the rest decodes; tokens 12, 13, 14; finishes with `length`; both timestamps set."]),
                ("def test_fifo_order", None, "First in, first out", ["Three requests run one after another: r1, r1, r2, r2, r3, r3."]),
                ("def test_abort_waiting", None, "Aborting", [
                    "Aborting a waiting request reports it on the next step, and it never reaches the model (checked through `history`).",
                    "Aborting the running request lets the next one start."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_engine.py", "5 passed"), CI_CHECKS],
        "notes": "trace three requests through five `step()` calls: what each call schedules and returns.",
        "pr_body": "Adds FIFOScheduler and LLMEngine (add_request, step, abort, has_unfinished) with TTFT/finish timestamps, tested with FakeModelRunner.",
        "check": "reuse",
    },
    {
        "id": "B-W2-D4", "title": "Stop conditions: end-of-sequence, max_tokens and stop strings",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Stop requests for the right reason, and never stream text that turns out to be part of a stop string.",
        "before": ["The engine loop is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/stop.py": {"purpose": "One `StopChecker` per request decides when to stop and which text is safe to show.", "chunks": [
                ('"""', None, "End-of-sequence ids", ["Qwen ends a reply with `<|im_end|>` (151645); `<|endoftext|>` (151643) also counts."]),
                ("class StopChecker", "self.hold = ", "The idea: hold back a little text", [
                    "Suppose the stop string is `END` and the model writes ` E`. That might become `END`, so ` E` can't be shown yet. The checker holds back the last (longest stop string − 1) characters: 2 for `END`.",
                    "`text` is everything generated; `emitted` is how much of it was already returned."]),
                ("def update(", None, "`update`: one token in, safe text out", [
                    "End-of-sequence: show everything held back and stop.",
                    "Otherwise add the token's text and look for each stop string. `find` returns −1 when it's absent. If found, show only the text before it, and stop.",
                    "Reaching `max_tokens` shows everything and stops with `FINISHED_LENGTH`.",
                    "Otherwise show all but the held-back characters."]),
                ("def _flush(", None, "`_flush`", ["Returns the text between what was already shown and `upto`, then remembers the new position. `text[a : b]` is a slice."]),
            ]},
            "folio/engine/engine.py": {"purpose": "The engine creates a checker for every request and uses it in `step`.", "chunks": [
                ("from folio.engine.stop import", ".", "Import", ["The new module."]),
                ("REASONS = ", ".", "Statuses to API reasons", ["OpenAI's API says `\"stop\"` or `\"length\"`."]),
                ("self._stops:", ".", "One checker per request", ["Stored by request id."]),
                ("self._stops[request_id] = ", ".", "Created with the request", ["Each request gets its own checker."]),
                ("checker = self._stops", None, "Using it in `step`", [
                    "The checker decides what text to emit and whether to finish. If not finished, `continue` skips to the next sequence.",
                    "When finished, the status changes, the time is stamped and the scheduler forgets the request."]),
            ]},
            "tests/engine/test_stop.py": {"step": "test", "purpose": "The worked example, each way of finishing, and the engine end to end.", "chunks": [
                ("from folio.engine.engine", None, "A helper", ["`feed` sends ordinary tokens with given texts and collects the results."]),
                ("def test_worked_example", None, "The worked example", [
                    "\"Hi\" → nothing yet (held back); \" there\" → \"Hi the\"; \" E\" → \"re\"; \"ND\" completes `END` → only \" \" before it, then stop."]),
                ("def test_eos_flushes_held_text", None, "Every ending flushes held text", ["End-of-sequence and `max_tokens` both release what was held; with no stop strings, nothing is held."]),
                ("def test_engine_reports_reasons", None, "Through the engine", ["One request ends by EOS (`stop`) after 2 tokens, another by length after 3."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_stop.py", "5 passed"), CI_CHECKS],
        "notes": "work through the `END` example by hand, showing `text`, `emitted` and the returned text after each token.",
        "pr_body": "Adds StopChecker (EOS, max_tokens, stop strings with hold-back) and uses it in LLMEngine.step; finish reasons are 'stop' and 'length'.",
        "check": "reuse",
    },
    {
        "id": "B-W2-D5", "title": "Testing every lifecycle path with one table",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Describe seven request scenarios as data and run them all through one test, checking the engine's rules after every step.",
        "before": ["Stop conditions are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 24, "test_min": 10, "ship_min": 6,
        "files": {
            "tests/engine/helpers.py": {"purpose": "Helpers every engine test can import.", "chunks": [
                ('"""', None, "Imports", ["`Callable` types the optional callback."]),
                ("def drain(", None, "`drain`: run until done", [
                    "Calls `step()` until there's no work, collecting outputs. `on_step` lets a test act between steps, such as aborting at step 2.",
                    "If the engine is still busy after 10,000 steps, something is stuck: the test fails instead of hanging."]),
                ("def check_invariants(", None, "`check_invariants`: rules that must always hold", [
                    "An **invariant** is something true after every step, whatever happens. Checking them constantly catches bugs no single scenario would.",
                    "At most one running request (it's the FIFO scheduler), no request finishes twice, a reported finish really is finished, and nothing finished is still queued."]),
            ]},
            "tests/engine/test_lifecycle.py": {"step": "code", "purpose": "Seven scenarios in a table, one test that runs them all, and a randomized test with 20 requests.", "chunks": [
                ("import random", None, "Imports", ["`from helpers import ...` works because pytest puts the test's own folder on the import path."]),
                ("@dataclass", None, "A scenario is data", ["Each `Scenario` says what to send and what to expect. Adding a case is one line."]),
                ("ABORT = ", None, "The seven scenarios", [
                    "`**STOP` unpacks a dict of shared expectations into the call.",
                    "Covered: normal length, `max_tokens=1`, end-of-sequence after 2 and after 1 token, aborting before the start and mid-way, and a stop string (the placeholder detokenizer shows token 13 as `<13>`)."]),
                ("@pytest.mark.parametrize(\"sc\"", None, "One test runs them all", [
                    "`on_step` aborts at the scenario's step. After draining, the invariants, token count, status and finish reason are checked."]),
                ("def test_twenty_requests", None, "Twenty random requests", [
                    "`random.Random(0)` gives the same \"random\" requests every run. Checks invariants after every step, that each request produced exactly `max_tokens`, and that they finished in arrival order."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_lifecycle.py", "8 passed"), CI_CHECKS],
        "notes": "one invariant of your own you'd add, and the bug it would catch.",
        "pr_body": "Adds drain/check_invariants helpers and a parametrized table of seven lifecycle scenarios plus a seeded 20-request test.",
        "check": "reuse",
    },
]

# ============================================================ TRACK C
SERVE_FAKE = {"title": "Start the server", "cmd": "uvicorn folio.server.app:fake_app --factory --reload",
              "explain": "`--factory` tells uvicorn to call `fake_app()` to build the app; `--reload` restarts it whenever you save a file. Leave it running in its own terminal tab.",
              "expect": "Uvicorn running on http://127.0.0.1:8000"}
DAYS += [
    {
        "id": "C-W2-D1", "title": "FastAPI first steps: the app, /health and a fake engine",
        "time": {"learn_min": 19, "build_min": 38},
        "goal": "Start Folio's HTTP server with a `/health` endpoint and a fake engine that streams a fixed reply.",
        "before": ["Week 1 is merged and tagged v0.1."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/server/fake_engine.py": {"purpose": "Implements the `EngineClient` protocol with a fixed reply, so the HTTP layer can be built before the real engine is connected.", "chunks": [
                ('"""', None, "Imports and the reply", [
                    "`asyncio` is Python's toolkit for code that waits without blocking (see today's reading).",
                    "`PIECES` are five pieces of text, as if the model produced five tokens."]),
                ("class FakeEngine", "self.aborted:", "Settings", ["`delay_s` pauses between pieces, so streaming is visible. `aborted` remembers cancelled request ids."]),
                ("async def generate(", None, "`generate`: an async generator", [
                    "`async def` with `yield` inside makes an **async generator**: callers loop over it with `async for`, receiving one output at a time.",
                    "`await asyncio.sleep(...)` pauses this request without blocking others; the server keeps handling other requests meanwhile.",
                    "`PIECES[: params.max_tokens]` cuts the reply short if fewer tokens were requested; then the reason is `length` instead of `stop`.",
                    "An abort ends the stream with one final output whose reason is `abort`."]),
                ("async def abort(", None, "`abort`", ["Just records the id; `generate` checks it before each piece."]),
            ]},
            "folio/server/app.py": {"purpose": "Builds the web app. A factory function (rather than one global app) lets tests create apps with different engines.", "chunks": [
                ('"""', None, "Imports", ["`FastAPI` is the web framework: you write ordinary functions and it turns them into HTTP endpoints."]),
                ("def create_app(", None, "`create_app`", [
                    "Refuses to build an app with no engine, unless `fake=True`.",
                    "`app.state` is FastAPI's place for shared objects; every endpoint reaches the engine through it.",
                    "`@app.get(\"/health\")` makes the function below answer `GET /health`. FastAPI turns the returned dict into JSON. Monitoring tools call `/health` to check the server is up."]),
                ("def fake_app(", None, "`fake_app`", ["A zero-argument factory uvicorn can call from the command line."]),
            ]},
            "tests/server/test_app.py": {"step": "test", "purpose": "Tests the endpoint and the fake engine's three behaviours.", "chunks": [
                ("import asyncio", None, "A helper", [
                    "`collect` runs the async generator to the end. `asyncio.run(...)` runs async code from a normal (non-async) test function.",
                    "It can abort after a given number of outputs."]),
                ("def test_health", None, "The endpoint", [
                    "`TestClient` sends requests straight into the app, without a real network. `with` starts and stops the app cleanly.",
                    "An app with no engine and no `fake=True` must raise."]),
                ("def test_fake_full_reply", None, "The fake's behaviours", ["Full reply ends with `stop`; `max_tokens=2` ends with `length`; aborting after one piece ends with `abort`."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_app.py", "5 passed"), SERVE_FAKE,
                     {"title": "Call it", "cmd": "curl localhost:8000/health", "explain": "In a second terminal. Then open http://localhost:8000/docs in a browser: FastAPI generates interactive documentation automatically.", "expect": '{"status":"ok","engine":"FakeEngine"}'},
                     CI_CHECKS],
        "notes": "what `async def`, `await` and `async for` each do, in one sentence each.",
        "pr_body": "Adds create_app with GET /health and FakeEngine (an EngineClient streaming a fixed reply with stop/length/abort reasons).",
        "check": "reuse",
    },
    {
        "id": "C-W2-D2", "title": "OpenAI-compatible requests and responses",
        "time": {"learn_min": 17, "build_min": 40},
        "goal": "Define the OpenAI request and response formats with Pydantic and serve `POST /v1/completions`.",
        "before": ["Yesterday's app is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/server/schemas.py": {"purpose": "Pydantic models describe the JSON the API accepts and returns. FastAPI uses them to validate requests and document the API.", "chunks": [
                ('"""', None, "Imports", ["`BaseModel` is Pydantic's base class; `Field` adds limits such as \"at least 1\". `Literal` restricts a value to a few strings."]),
                ("def normalize_stop(", None, "`normalize_stop`", ["OpenAI lets `stop` be one string, a list, or missing; the engine wants a tuple."]),
                ("class CompletionRequest", None, "The request", [
                    "Each annotated field is a JSON key. `Field(16, ge=1)` means default 16, must be ≥ 1. A request breaking a rule is answered with HTTP **422** and an explanation, before your code runs.",
                    "`n` is limited to exactly 1: Folio returns one answer per request.",
                    "`to_sampling_params` converts the web request into the engine's `SamplingParams`."]),
                ("class Usage", None, "The response parts", [
                    "`Usage` reports token counts, which OpenAI clients display. `CompletionChoice` holds the text and finish reason; `logprobs` is always `None` (Folio doesn't compute them).",
                    "`CompletionResponse` matches OpenAI's format: an id, the object type, a creation time (`default_factory` computes it when each response is made), the model name, choices and usage."]),
            ]},
            "folio/server/app.py": {"purpose": "You add the completions endpoint and a placeholder token counter.", "chunks": [
                ("import uuid", "from folio.server.schemas import", "New imports", ["`uuid` makes unique ids; `Callable` types the counter function."]),
                ("def count_words(", None, "A stand-in token counter", ["Counts words until the real tokenizer arrives in Week 3. Clearly named so nobody mistakes it for real token counts."]),
                ("def create_app(", "app.state.count_tokens = count_tokens", "The factory takes a counter", ["A parameter with a default, so tests and the real server can plug in different counters."]),
                ("@app.post(\"/v1/completions\")", None, "`POST /v1/completions`", [
                    "Annotating `req: CompletionRequest` makes FastAPI parse and validate the JSON body into that model.",
                    "The id is `cmpl-` plus 12 random hex characters, OpenAI's style.",
                    "It reads the engine's outputs to the end with `async for`, joining the text and counting tokens.",
                    "Returning a `CompletionResponse` makes FastAPI send it as JSON."]),
            ]},
            "tests/server/test_completions.py": {"step": "test", "purpose": "Checks the response shape, the length limit, validation and stop normalization.", "chunks": [
                ("import pytest", None, "A fixture", ["`yield` inside a fixture gives the client to the test, then cleans up after it."]),
                ("def test_completion_shape", None, "The response shape", ["The fields OpenAI clients rely on, and usage adding up."]),
                ("def test_max_tokens_length", None, "Stopping at max_tokens", ["Two tokens: \"Hello from\", reason `length`."]),
                ("@pytest.mark.parametrize", None, "Bad requests get HTTP 422", ["Four invalid bodies, each rejected by Pydantic before reaching the engine."]),
                ("def test_stop_normalization", None, "Stop normalization", ["All three accepted forms become tuples."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_completions.py", "8 passed"), SERVE_FAKE,
                     {"title": "Try it", "cmd": "curl localhost:8000/v1/completions -H 'content-type: application/json' -d '{\"model\":\"folio\",\"prompt\":\"Hi\"}'",
                      "explain": "`-H` sets the content type; `-d` sends the JSON body.", "expect": '{"id":"cmpl-...","object":"text_completion",...,"choices":[{"index":0,"text":"Hello from Folio!",...'},
                     CI_CHECKS],
        "notes": "what happens, step by step, when a request with `max_tokens: 0` arrives.",
        "pr_body": "Adds OpenAI-compatible CompletionRequest/Response schemas (validated with Pydantic) and POST /v1/completions.",
        "check": "reuse",
    },
    {
        "id": "C-W2-D3", "title": "Streaming with Server-Sent Events",
        "time": {"learn_min": 17, "build_min": 40},
        "goal": "Stream completions token by token with Server-Sent Events, exactly as OpenAI's API does.",
        "before": ["The completions endpoint is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/server/sse.py": {"purpose": "Encodes events in the SSE format and turns engine outputs into OpenAI stream chunks.", "chunks": [
                ('"""', None, "Imports", ["`json` encodes each chunk; `time` stamps the creation time."]),
                ("def sse_event(", None, "`sse_event`: one event", [
                    "An SSE event is a line starting with `data: ` followed by a blank line. The blank line tells the client the event is complete.",
                    "`separators=(\",\", \":\")` writes compact JSON with no spaces, as OpenAI does. `.encode()` turns text into bytes for the network."]),
                ("async def completion_stream(", None, "`completion_stream`: engine outputs to chunks", [
                    "For each engine output, it sends a chunk with the new text. `finish_reason` is `null` until the last chunk.",
                    "The stream ends with `data: [DONE]`, which tells OpenAI clients there's nothing more."]),
            ]},
            "folio/server/app.py": {"purpose": "When the request has `\"stream\": true`, the endpoint returns a stream instead of one JSON response.", "chunks": [
                ("from fastapi.responses import", ".", "New import", ["`StreamingResponse` sends a response piece by piece."]),
                ("from folio.server.sse import", ".", "Import the stream", ["Today's function."]),
                ("@app.post(\"/v1/completions\"", "=)", "Streaming when asked", [
                    "`response_model=None` and the `|` return type tell FastAPI the endpoint can return either kind of response.",
                    "`media_type=\"text/event-stream\"` is the SSE content type. `Cache-Control: no-cache` stops proxies from buffering the stream."]),
            ]},
            "tests/server/test_streaming.py": {"step": "test", "purpose": "Checks the event format, that the text reassembles, and where the finish reason appears.", "chunks": [
                ("import json", None, "The event format", ["The exact bytes for a dict and for the `[DONE]` marker."]),
                ("def stream_lines(", None, "Helpers", [
                    "`client.stream(...)` reads the response as it arrives; `iter_lines()` yields it line by line. Empty lines (event separators) are dropped.",
                    "`chunks` parses every line but the last (`[DONE]`) as JSON."]),
                ("def test_stream_reassembles_fake_text", None, "Two checks", ["The pieces join to the full reply; only the last chunk has a finish reason."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_streaming.py", "3 passed"), SERVE_FAKE,
                     {"title": "Watch it stream", "cmd": "curl -N localhost:8000/v1/completions -H 'content-type: application/json' -d '{\"model\":\"folio\",\"prompt\":\"Hi\",\"stream\":true}'",
                      "explain": "`-N` turns off curl's buffering, so each event appears as it arrives.", "expect": 'data: {"id":"cmpl-...","object":"text_completion",...,"text":"Hello",...}\n...\ndata: [DONE]'},
                     CI_CHECKS],
        "notes": "the exact bytes of one SSE event, and why the blank line matters.",
        "pr_body": "Adds SSE encoding and streaming for /v1/completions (OpenAI chunk format, finish_reason on the last chunk, then [DONE]).",
        "check": "reuse",
    },
    {
        "id": "C-W2-D4", "title": "Chat completions and Qwen's chat format",
        "time": {"learn_min": 19, "build_min": 40},
        "goal": "Serve `POST /v1/chat/completions`: turn chat messages into Qwen's prompt format and stream replies in OpenAI's chat format.",
        "before": ["Streaming completions are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/server/schemas.py": {"purpose": "You add the chat request and response models at the end.", "chunks": [
                ("class ChatMessage", None, "One message", ["A role (system, user or assistant) and its text."]),
                ("class ChatCompletionRequest", None, "The chat request", [
                    "`min_length=1`: at least one message.",
                    "`max_tokens` may be missing; then Folio uses 256 (OpenAI's chat API has no small default)."]),
                ("class ChatChoice", None, "The chat response", ["OpenAI's non-streaming chat format: the reply is a `message` with role `assistant`."]),
            ]},
            "folio/server/chat.py": {"purpose": "Turns messages into the exact text Qwen was trained on, and streams OpenAI chat chunks.", "chunks": [
                ('"""', "DEFAULT_SYSTEM = ", "Imports and the default system prompt", ["Qwen's template adds this system message when the conversation has none."]),
                ("class Renderer(Protocol)", None, "The renderer shape", ["Anything with a `render(messages)` method."]),
                ("class PlainRenderer", None, "`PlainRenderer`: the format by hand", [
                    "Each turn becomes `<|im_start|>role` + newline + content + `<|im_end|>` + newline, and the prompt ends with `<|im_start|>assistant` + newline: the model's cue to reply.",
                    "Needs no tokenizer files, so tests run on CI. A test proves it's identical to the real template."]),
                ("class ChatRenderer", None, "`ChatRenderer`: the real template", [
                    "Uses the tokenizer's built-in template via `apply_chat_template`. The import sits inside `__init__`, so importing the module doesn't load `transformers` unless you create one."]),
                ("async def chat_stream(", None, "`chat_stream`: OpenAI's chat stream", [
                    "The order OpenAI clients expect: first a chunk saying the role, then one chunk per piece of text, then an empty chunk carrying the finish reason, then `[DONE]`.",
                    "`chunk` is a small inner function that builds one event."]),
            ]},
            "folio/server/app.py": {"purpose": "You add the chat endpoint, a renderer setting, and a shared `collect` helper.", "chunks": [
                ("from folio.server.chat import", ".", "Import the chat pieces", ["Renderers and the chat stream."]),
                ("from folio.server.schemas import (", ")", "Import the models", ["One name per line, sorted."]),
                ("renderer: Renderer | None = None,", ".", "A renderer setting", ["Which renderer turns messages into a prompt."]),
                ("is_fake = ", "app.state.renderer = ", "The default renderer", ["With the fake engine, use the hand-written format, which needs no downloaded files, so CI can run these tests.", "With a real engine, load the tokenizer's own template."]),
                ("text, usage, reason = await collect(request_id, req.prompt", "=)", "Completions now use `collect`", ["The collecting code moved into `collect` so both endpoints share it."]),
                ("@app.post(\"/v1/chat/completions\"", None, "`POST /v1/chat/completions`", [
                    "Renders the messages into one prompt string, then either streams with `chat_stream` or collects the whole reply into a `ChatCompletionResponse`."]),
                ("async def collect(", None, "`collect`", ["Runs a request to the end and returns its text, usage and finish reason."]),
            ]},
            "tests/server/test_chat.py": {"step": "test", "purpose": "Checks the format, matches the real template, and tests both endpoint modes.", "chunks": [
                ("import json", None, "Setup", ["A fixture builds an app with the plain renderer."]),
                ("def test_plain_render_qwen_format", None, "The format", ["Starts with the system turn, contains the user turn, ends with the assistant cue."]),
                ("@pytest.mark.skipif", None, "Identical to the real template", ["With and without a custom system message. Skipped when the tokenizer files aren't downloaded (as on CI)."]),
                ("def test_chat_stream_order", None, "The endpoint", ["The stream's order; the non-streaming reply; an empty message list gets HTTP 422."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_chat.py", "6 passed", "Includes the template comparison, since you have the tokenizer files."), CI_CHECKS],
        "notes": "the exact prompt text Qwen sees for one user message, and what each special marker means.",
        "pr_body": "Adds /v1/chat/completions (streaming and not), PlainRenderer (proven identical to Qwen's template) and ChatRenderer.",
        "check": "reuse",
    },
    {
        "id": "C-W2-D5", "title": "Testing with the official OpenAI SDK",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Prove compatibility the strongest way: the official OpenAI Python library must work against Folio unchanged.",
        "before": ["Chat completions are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "code_prep": [INSTALL_NOTE],
        "files": {
            "pyproject.toml": {"purpose": "You add `openai` to the developer tools.", "chunks": [
                ("dev = [", ".", "The new dependency", ["The SDK is only needed for tests and the demo, so it goes in `dev`, not the main dependencies. Reinstall after this change."]),
            ]},
            "scripts/demo_client.py": {"purpose": "A script that talks to a running Folio server exactly as any OpenAI app would.", "chunks": [
                ('"""', None, "Usage and imports", ["The docstring says how to start the server first."]),
                ("def main(", None, "Streaming and non-streaming", [
                    "`OpenAI(base_url=...)` points the official client at Folio instead of OpenAI. The key is ignored, but the library requires one.",
                    "With `stream=True` the client yields chunks; `delta.content` is `None` for the role and final chunks, so it's skipped.",
                    "The second call gets the whole reply at once, with usage."]),
                ('if __name__ == "__main__":', None, "Command line", ["Takes an optional question as the first argument."]),
            ]},
            "tests/server/test_openai_sdk.py": {"step": "test", "purpose": "The SDK talks straight into the app, with no real network.", "chunks": [
                ('"""', None, "Fixtures", [
                    "`TestClient` is an httpx client, and the OpenAI SDK accepts any httpx client: so the SDK's requests go straight into the app. `http://testserver` is TestClient's pretend address."]),
                ("def test_chat_streaming", None, "Three SDK tests", ["Chat streaming, chat without streaming, and completions streaming, all through the official library."]),
                ("def test_raw_stream_has_separate_events", None, "Events really arrive separately", ["Eight `data:` lines: role, five pieces, the final empty chunk and `[DONE]`."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_openai_sdk.py", "4 passed"), SERVE_FAKE,
                     {"title": "Run the demo", "cmd": 'python scripts/demo_client.py "Hi there"', "explain": "In a second terminal.",
                      "expect": "streaming: Hello from Folio!\nin one piece: Hello from Folio!\nusage: CompletionUsage(completion_tokens=5, ...)"},
                     CI_CHECKS],
        "notes": "why testing with the official SDK is stronger evidence than testing the JSON by hand.",
        "pr_body": "Adds SDK compatibility tests (chat and completions, streaming and not, through TestClient) and scripts/demo_client.py; openai joins the dev dependencies.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W2_TEACH = """About 6 minutes each, with questions.

- **A:** the config and loader, RMSNorm matching Hugging Face bit for bit, RoPE (why positions become rotations), and grouped-query attention.
- **B:** the state machine, the fake runner, the engine loop, stop strings with hold-back, and the lifecycle table.
- **C:** the app factory, the OpenAI schemas, Server-Sent Events, the chat format, and the SDK tests. Demo it live with `curl -N`."""
W2_REVIEW = "Review one teammate's PR from this week: A reviews C's chat PR, B reviews A's attention PR, C reviews B's stop-conditions PR. Read every file, batch your comments, then approve or request changes."
W2_MILESTONE = "**Week 2 milestone:** A's attention matches the reference head by head; B's engine serves many requests in order with the fake model; C's server streams OpenAI-compatible responses that the official SDK can read."
for _t, _tag in (("A", None), ("B", None), ("C", "v0.2")):
    DAYS.append(integration_day(
        f"{_t}-W2-D6", "Integration: merge the week, demo the stream, tag v0.2",
        "Merge every Week 2 PR, run everything together on `main`, and teach your week to the team." + (" Then tag v0.2." if _tag else ""),
        merge_note="The three tracks touched different folders this week, so the order doesn't matter.",
        teach=W2_TEACH, review=W2_REVIEW, milestone=W2_MILESTONE, tag=_tag))
