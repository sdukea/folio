"""Week 3 day pages: the full model, static batching, and the real engine behind the API."""

from common import integration_day
from week01 import CI_CHECKS
from week02 import INSTALL_NOTE, run_tests

DAYS = [
    # ============================================================ TRACK A
    {
        "id": "A-W3-D1", "title": "Attention II: the output projection, a fast path, and matching Hugging Face",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Finish the attention layer with its output projection and a fast PyTorch path, and prove both match Hugging Face's attention.",
        "before": ["Week 2 is merged and tagged v0.2."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 16, "ship_min": 6,
        "files": {
            "folio/model/attention.py": {"purpose": "You add a choice of implementation, `forward`, and split the calculation into a readable path and a fast path.", "chunks": [
                ("import torch.nn.functional as F", ".", "New import", ["`F` holds PyTorch's ready-made functions, including the fused attention you'll call."]),
                ("def __init__(self, cfg: ModelConfig, impl", "self.impl = impl", "Choosing an implementation", [
                    "`impl` picks how attention is computed: `\"einsum\"` (every step written out, easy to read) or `\"sdpa\"` (PyTorch's fused version, the default, much faster).",
                    "An unknown name raises right away instead of failing later."]),
                ("if self.impl == \"sdpa\":", None, "`core` now dispatches, and `forward` adds the output projection", [
                    "`core` still does the projections, RoPE and head sharing; only the attention maths is delegated.",
                    "`forward` is what the model calls: attention, then `o_proj` mixes the 14 heads' outputs back into one 896-number vector per token."]),
                ("def _einsum(", None, "The readable path", [
                    "Last week's calculation, moved into its own method. Softmax runs in float32 and is cast back, exactly like Hugging Face, so results match closely even in half precision."]),
                ("def _sdpa(", None, "The fast path", [
                    "`F.scaled_dot_product_attention` (SDPA) computes scale, mask, softmax and mixing in one optimized call, without ever storing the whole T × T table. `is_causal=True` applies the mask for you.",
                    "It wants `[heads, T, d]`, so `transpose(0, 1)` swaps the first two dimensions on the way in and out."]),
            ]},
            "tests/model/test_attention.py": {"step": "test", "purpose": "You add the Hugging Face comparison and three small tests.", "chunks": [
                ("import pytest", "from transformers.models.qwen2.modeling_qwen2 import repeat_kv", "New imports", ["Hugging Face's own `Qwen2Attention` (renamed `HFAttention` so the names don't clash) and its config class."]),
                ("attn = Qwen2Attention(cfg, impl=\"einsum\")", ".", "Last week's test pins the readable path", ["The per-head comparison now names the einsum path explicitly."]),
                ("def hf_config(", None, "Helpers", [
                    "`hf_config` builds a Hugging Face config with the tiny model's numbers. `attn_implementation=\"eager\"` makes Hugging Face use its plain, readable attention as the reference.",
                    "`inputs` makes random input and the matching cos/sin for 7 positions."]),
                ("@pytest.mark.parametrize(\"impl\"", None, "Both paths match Hugging Face", [
                    "`ref.load_state_dict(ours.state_dict())` copies our random weights into Hugging Face's layer: the parameter names are identical.",
                    "Hugging Face takes an additive mask (`-inf` above the diagonal, 0 elsewhere) of shape `[1, 1, T, T]`, and returns a tuple whose first item is the output."]),
                ("def test_einsum_equals_sdpa", None, "Three more checks", ["The two paths agree with each other, the output shape is right, and an unknown `impl` is refused."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_attention.py", "8 passed"), CI_CHECKS],
        "notes": "what SDPA does differently from the einsum path, and why their results still match.",
        "pr_body": "Adds o_proj via forward(), an SDPA fast path beside the readable einsum path, and tests matching HF's Qwen2Attention to 1e-5 for both.",
        "check": "reuse",
    },
    {
        "id": "A-W3-D2", "title": "The SwiGLU MLP",
        "time": {"learn_min": 17, "build_min": 34},
        "goal": "Build the feed-forward layer that holds 88% of each block's parameters, and prove it matches Hugging Face's exactly.",
        "before": ["Attention II is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 10, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/model/mlp.py": {"purpose": "The second half of every decoder layer.", "chunks": [
                ('"""', None, "Imports", ["`F.silu` is the activation function."]),
                ("class Qwen2MLP", None, "Three projections and one formula", [
                    "`gate_proj` and `up_proj` both widen 896 → 4,864; `down_proj` narrows back. No biases.",
                    "SwiGLU: `silu(gate(x)) * up(x)`. SiLU (x · sigmoid(x)) is a smooth version of \"keep positives, mostly drop negatives\"; multiplying by `up(x)` lets the gate decide, number by number, how much passes through.",
                    "Three 896 × 4,864 matrices = 13,074,432 parameters per layer."]),
            ]},
            "tests/model/test_mlp.py": {"step": "test", "purpose": "Pins SiLU values, matches Hugging Face, and counts parameters without allocating them.", "chunks": [
                ("import dataclasses", None, "Imports", ["`dataclasses.replace` copies a frozen config with some fields changed."]),
                ("def test_silu_values", None, "SiLU at four points", ["Values you can check with a calculator: SiLU(1) = 1 · sigmoid(1) ≈ 0.7311."]),
                ("@pytest.mark.parametrize(\"dtype\"", None, "Bit-identical to Hugging Face", ["Same weights, same input, `torch.equal` in both float32 and bfloat16."]),
                ("def test_param_count_real_dims", None, "Counting the real layer's parameters for free", [
                    "`with torch.device(\"meta\"):` creates tensors that have shapes but no memory: perfect for counting parameters of a big layer instantly."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_mlp.py", "4 passed"), CI_CHECKS],
        "notes": "the SwiGLU formula, and why the gate makes it more expressive than a single activation.",
        "pr_body": "Adds Qwen2MLP (SwiGLU), bit-identical to HF's Qwen2MLP in float32 and bfloat16; 13,074,432 parameters at real size.",
        "check": "reuse",
    },
    {
        "id": "A-W3-D3", "title": "The decoder block, the 24-layer model and the tied output layer",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Assemble the whole model, load the real checkpoint into it with every name checked, and turn hidden states into scores for every token.",
        "before": ["The MLP is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/model/qwen2.py": {"purpose": "Folio's own Qwen2: everything from token ids to next-token scores.", "chunks": [
                ('"""', None, "Imports", ["Everything you built in Weeks 2 and 3 comes together here."]),
                ("class Qwen2DecoderLayer", None, "One decoder layer", [
                    "Attribute names (`input_layernorm`, `self_attn`, …) match the checkpoint exactly, so weights load by name.",
                    "`h = x + attention(norm(x))`, then `h + mlp(norm(h))`: each sub-layer **adds** a correction (the residual connection) instead of replacing the vector."]),
                ("class Qwen2Model", None, "The stack", [
                    "`nn.Embedding` is a lookup table with a weight named `weight`, so its full name becomes `model.embed_tokens.weight`, as in the checkpoint.",
                    "`nn.ModuleList` holds the 24 layers so PyTorch registers their weights.",
                    "The cos/sin tables are registered as **buffers**: tensors that belong to the model and move with `model.to(device)`, but aren't learned. `persistent=False` keeps them out of `state_dict()`, since the checkpoint doesn't contain them.",
                    "`forward` looks up cos/sin once and passes them to every layer."]),
                ("class Qwen2ForCausalLM", None, "Scores for every token, and loading", [
                    "`hidden @ embed_tokens.weight.T` compares each position's 896 numbers with all 151,936 token vectors: the tied output layer, with no separate `lm_head`.",
                    "`from_pretrained` builds the model from `config.json`, then loads the weights with `strict=True`: any missing or extra name is an error, so a typo can't silently leave a layer random.",
                    "`.eval()` switches to inference mode."]),
            ]},
            "tests/model/test_qwen2.py": {"step": "test", "purpose": "Strict loading, output shape, one layer against Hugging Face, and the real checkpoint.", "chunks": [
                ("from pathlib import Path", None, "A tiny model helper", ["Loads random weights into the tiny model strictly: this is itself a test that every name lines up."]),
                ("def test_tiny_strict_load", None, "Loading and shape", ["Five tokens in, a 5 × 256 table of scores out (256 is the tiny vocabulary)."]),
                ("def test_block_matches_hf", None, "A whole layer matches Hugging Face", ["Hugging Face's decoder layer with copied weights, same cos/sin and causal mask, compared to 10⁻⁵."]),
                ("@pytest.mark.model", None, "The real checkpoint", ["Every name and shape matches (strict load), and the model has exactly 494,032,768 parameters, with the shared embedding counted once."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_qwen2.py", "4 passed"), CI_CHECKS],
        "notes": "trace a token id through the whole model: every step and every shape until the scores.",
        "pr_body": "Adds Qwen2DecoderLayer, Qwen2Model (RoPE tables as buffers) and Qwen2ForCausalLM with the tied head and strict from_pretrained; a layer matches HF to 1e-5.",
        "check": "reuse",
    },
    {
        "id": "A-W3-D4", "title": "The whole model against Hugging Face, layer by layer",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Run the real model and Hugging Face's side by side on the same prompt, and show they agree at every layer and pick the same next token everywhere.",
        "before": ["The full model is merged.", "The weights are downloaded."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 18, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/model/qwen2.py": {"purpose": "You add an optional `capture` list to the forward pass, so each layer's output can be inspected.", "chunks": [
                ("capture: list[torch.Tensor] | None = None,^4", "return self.norm(x)", "Capturing every layer's output", [
                    "If `capture` is a list, the embedding output and every layer's output are appended to it. With `None` (the default) nothing changes.",
                    "That's all a layer-by-layer debugger needs: the first layer whose output differs is where a bug lives."]),
                ("capture: list[torch.Tensor] | None = None,^4", "hidden = self.model(input_ids, positions, capture)", "Passing it through", ["The outer model takes the same optional `capture` and forwards it to the inner one."]),
            ]},
            "scripts/diff_vs_hf.py": {"purpose": "A debugging tool: prints how far our output is from Hugging Face's after every layer.", "chunks": [
                ('"""', None, "Imports", ["Loads both models in float32 on the CPU, so differences come only from the maths, not rounding."]),
                ("def main(", None, "Run both and compare", [
                    "`output_hidden_states=True` makes Hugging Face return every layer's output too.",
                    "Hugging Face's last hidden state already has the final norm applied, so the loop compares layers up to 22 and then compares the normed output separately.",
                    "The last line is the real test: is the predicted token the same at every position?"]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "tests/model/test_vs_hf.py": {"step": "test", "purpose": "Turns the comparison into tests that run nightly.", "chunks": [
                ('"""', None, "One fixture runs both models", ["`scope=\"module\"` runs the slow part once for all tests in the file."]),
                ("def test_logits_match_hf", None, "Scores and predictions", ["All 151,936 scores at every position within 10⁻³, and the predicted token identical everywhere."]),
                ("@pytest.mark.parametrize(\"layer\"", None, "Three layers", ["The first, a middle and the last layer before the final norm, each within 10⁻³."]),
            ]},
        },
        "test_run": [
            {"title": "Run the comparison", "cmd": "python scripts/diff_vs_hf.py", "explain": "Differences around 10⁻⁵ are normal floating-point noise. A sudden jump at one layer means a bug in that layer.",
             "expect": "35 tokens. Max absolute difference per layer:\n  embedding  0.00e+00\n  layer  0   1.10e-05\n  ...\n  layer 22   9.92e-05\n  final norm 1.01e-03\n  logits     2.16e-04\npredicted token identical at every position: True"},
            run_tests("tests/model/test_vs_hf.py", "4 passed"), CI_CHECKS],
        "notes": "paste the per-layer table, and explain why small differences grow slowly through the layers.",
        "pr_body": "Adds capture to the forward pass, scripts/diff_vs_hf.py, and model tests: logits within 1e-3 of HF and identical argmax at every position.",
        "check": "reuse",
    },
    {
        "id": "A-W3-D5", "title": "Generating text, and a model runner for the engine",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Generate text with your own model token for token like Hugging Face, and wrap it as a `ModelRunner` so B's engine and C's server can use it.",
        "before": ["The layer-by-layer comparison is merged.", "C needs this today: open the PR early."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 18, "ship_min": 6,
        "files": {
            "folio/model/generate.py": {"purpose": "The generation loop, the slow way: no KV cache yet.", "chunks": [
                ('"""', None, "Imports and end tokens", ["Generation stops at either end-of-sequence token."]),
                ("@torch.no_grad()", None, "`greedy_generate`", [
                    "`@torch.no_grad()` on the function turns off gradient tracking for everything inside it.",
                    "Each loop runs the **whole** sequence through the model again; only the last position's scores matter. That's why it gets slower as text grows, and why Week 4's KV cache matters.",
                    "`argmax` picks the highest score: greedy decoding."]),
            ]},
            "folio/model/runner.py": {"purpose": "A `ModelRunner` (the protocol from Week 1) that B's engine can call.", "chunks": [
                ('"""', None, "Imports", ["It needs the scheduler's output type and the model."]),
                ("class NoCacheRunner", None, "`NoCacheRunner`", [
                    "`execute` receives the sequences the scheduler picked and returns one new token for each.",
                    "It processes them one at a time, recomputing each from scratch. Correct, slow, and a baseline for Week 4."]),
            ]},
            "tests/model/test_generate.py": {"step": "test", "purpose": "The runner works in the engine, EOS stops generation, and our text equals Hugging Face's token for token.", "chunks": [
                ("from pathlib import Path", None, "A tiny model", ["Random weights are enough to test the plumbing."]),
                ("def test_runner_in_engine", None, "Plugged into B's engine", ["Two requests through `LLMEngine` with the real (tiny) model: each produces exactly 3 tokens."]),
                ("def test_stops_at_eos", None, "Stopping", ["Zeroing the embedding table makes every score 0, so argmax is always token 0; with 0 as the end token, nothing is generated."]),
                ("@pytest.mark.model", None, "Token for token like Hugging Face", [
                    "Qwen's `generation_config.json` adds a repetition penalty even in greedy mode, so it's switched off with `repetition_penalty=1.0`.",
                    "Hugging Face includes the end token in its output; we don't, so it's filtered out before comparing."]),
            ]},
        },
        "test_run": [run_tests("tests/model/test_generate.py", "4 passed", "The two `model` tests take about 30 seconds."), CI_CHECKS],
        "notes": "how many forward passes `greedy_generate` makes for 32 new tokens, and how many tokens each processes.",
        "pr_body": "Adds greedy_generate (matches HF greedy token for token on two prompts) and NoCacheRunner, a ModelRunner for the engine.",
        "after": "Tell C this is ready: today's server work uses it. Then merge when approved.",
        "check": "reuse",
    },
]

# ============================================================ TRACK B
DAYS += [
    {
        "id": "B-W3-D1", "title": "Why batch: measuring what one step costs",
        "time": {"learn_min": 20, "build_min": 34},
        "goal": "Measure how one decode step's time changes as more sequences share it, and write down why that makes batching worth it.",
        "before": ["Week 2 is merged and tagged v0.2.", "The weights are downloaded."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "ship_min": 12,
        "files": {
            "scripts/batch_scaling.py": {"purpose": "Times one decode step for batches of 1, 2, 4, 8 and 16 sequences, using Hugging Face's model and KV cache.", "chunks": [
                ('"""', None, "Imports and settings", ["`copy` duplicates the cache; `statistics.median` ignores the odd slow run."]),
                ("def pick_device(", None, "Device helpers", ["The same two helpers as `hf_baseline.py`: choose the fastest device, and wait for the GPU before reading the clock."]),
                ("@torch.no_grad()", None, "`time_decode_step`", [
                    "First a prefill fills the KV cache with 32 random tokens per sequence. `.cache` is the cache Hugging Face returns.",
                    "Each repeat times **one** decode step: one new token for every sequence in the batch. `copy.deepcopy` gives every repeat the same starting cache, because a step adds to the cache.",
                    "The median of 7 runs is a stable number even if one run is disturbed."]),
                ("def main(", None, "Run every batch size", [
                    "The first call is a warm-up and isn't printed.",
                    "Tokens per second = sequences ÷ step time: the whole batch's speed.",
                    "The last column shows how much slower a step got compared with one sequence."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "docs/design.md": {"purpose": "You add a *Why batch* section with your table.", "chunks": [
                ("### Why batch", None, "Your measurements and what they mean", [
                    "Use **your** numbers; these are from an Apple laptop GPU.",
                    "The key fact: 16 sequences cost only 1.65× one sequence's time, because each step mostly reads the 494 M weights from memory, and that read is shared by the whole batch.",
                    "Note what the CPU does too: step time grows more there, but throughput still rises."]),
            ]},
        },
        "code_run": [{"title": "Measure", "cmd": "python scripts/batch_scaling.py\npython scripts/batch_scaling.py --device cpu",
                      "explain": "Takes about a minute each. Copy both tables into the design document.",
                      "expect": "device: mps\nbatch   step ms   tokens/s  vs batch 1\n    1      14.2         70       1.00x\n    2      18.9        106       1.33x\n  ...\n   16      23.5        681       1.65x"}],
        "notes": "why one decode step costs almost the same for 1 and 16 sequences on a GPU.",
        "pr_body": "Adds scripts/batch_scaling.py and a 'Why batch' section: on an Apple GPU, 16 sequences per step cost 1.65x one sequence, for ~10x throughput.",
        "check": "reuse",
    },
    {
        "id": "B-W3-D2", "title": "Static batching, and measuring its wasted slots",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Run requests in groups of four, measure how many batch slots sit idle, and let the engine take any scheduler.",
        "before": ["Yesterday's measurements are merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/scheduler.py": {"purpose": "You add a `Scheduler` protocol and the `StaticBatchScheduler`.", "chunks": [
                ("from typing import Protocol", ".", "New import", ["For the protocol below."]),
                ("class Scheduler(Protocol)", "def finish(self, seq: Sequence) -> None: ...", "What every scheduler provides", ["`add`, `schedule` and `finish`. The engine works with any class that has these three, so schedulers can be swapped."]),
                ("class StaticBatchScheduler", None, "Settings, counters and `add`", [
                    "A **slot** is one place in the batch. Every step offers `max_batch_size` slots; `useful_slot_steps` counts the ones that produced a token.",
                    "`add` queues a request, like FIFO."]),
                ("def schedule(self) -> SchedulerOutput | None:", "return out", "`schedule`: whole groups at a time", [
                    "While any member of the group is running, everyone left gets a decode step. Finished members leave their slot empty.",
                    "Only when the whole group is done does the next group start, with one prefill for all its prompts together.",
                    "Every step adds `max_batch_size` to capacity and the number of sequences that ran to useful work."]),
                ("def finish(self, seq: Sequence) -> None:", None, "`finish` and utilization", [
                    "`finish` removes a finished or aborted request from whichever queue holds it.",
                    "Utilization = useful ÷ offered: 1.0 would mean no slot was ever idle."]),
            ]},
            "folio/engine/engine.py": {"purpose": "The engine now accepts a scheduler instead of always creating a FIFO one.", "chunks": [
                ("from folio.engine.scheduler import", ".", "Import the protocol", ["The `Scheduler` type for the new parameter."]),
                ("    def __init__(", "self.scheduler = scheduler or FIFOScheduler()", "A scheduler parameter", [
                    "The `*` makes everything after it keyword-only: you must write `scheduler=...`, which keeps calls readable.",
                    "Without a scheduler, the engine still uses FIFO, so every existing test keeps working."]),
            ]},
            "tests/engine/test_static.py": {"step": "test", "purpose": "The worked example from Step 1, plus the behaviours that make static batching wasteful.", "chunks": [
                ("from folio.engine.engine", None, "Helpers", ["`run` steps until done and counts the steps."]),
                ("def test_static_example_utilization", None, "The worked example", ["Requests needing 20, 50, 200 and 30 tokens take 200 steps together: 300 useful slot-steps of 800 offered, 37.5%."]),
                ("def test_late_arrival_waits", None, "Latecomers wait", ["A request arriving after step 1 can't join: its first token comes on step 201."]),
                ("def test_batch_prefill_tokens", None, "Prefill and group order", ["One prefill holds all three prompts (3 + 5 + 7 = 15 tokens); eight requests form groups r0–r3 and r4–r7."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_static.py", "4 passed"), CI_CHECKS],
        "notes": "the utilization of static batching on the worked example, and what causes the waste.",
        "pr_body": "Adds a Scheduler protocol, StaticBatchScheduler with slot utilization, and LLMEngine(scheduler=...); the 20/50/200/30 example is 37.5% utilized.",
        "check": "reuse",
    },
    {
        "id": "B-W3-D3", "title": "Packed inputs for a batch, and a token budget",
        "time": {"learn_min": 20, "build_min": 38},
        "goal": "Define exactly which token ids and positions a batched step sends to the model, and cap how many tokens one step may hold.",
        "before": ["Static batching is merged.", "Ask A to review today's input format: their runner must match it."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/engine/inputs.py": {"purpose": "The contract with Track A for batched steps: all sequences' tokens back to back in one flat list.", "chunks": [
                ('"""', None, "Imports", ["A plain dataclass describes the four lists."]),
                ("@dataclass", None, "`StepInputs`", [
                    "`input_ids` and `positions` have one entry per token processed this step.",
                    "`seq_lens` and `query_lens` have one entry per sequence: how long it is now, and how many tokens it adds this step. Week 5's batched attention needs both."]),
                ("def make_inputs(", None, "`make_inputs`", [
                    "Prefill: every token of every prompt, with positions restarting at 0 for each sequence.",
                    "Decode: one token per sequence (its newest), at position length − 1. The earlier tokens are already in the KV cache.",
                    "A mismatch with the scheduler's count is a bug, so it raises."]),
            ]},
            "folio/engine/scheduler.py": {"purpose": "The static scheduler gets a token budget.", "chunks": [
                ("def __init__(self, max_batch_size: int = 4, max_num_batched_tokens", "self.max_num_batched_tokens = ", "The budget setting", ["`max_num_batched_tokens` caps the tokens in one step. Long prompts make prefill steps huge; the cap keeps any one step from taking too long."]),
                ("group = self._next_group()", ".", "Group building moves into a method", ["The rule got more complex, so it gets its own method."]),
                ("def _next_group(", "return group", "`_next_group`: seats and tokens", [
                    "Take waiting requests in order while there's a seat **and** their prompts fit in the budget.",
                    "The first request is always taken, even if its prompt alone is over budget, so a long prompt can never wait forever."]),
            ]},
            "tests/engine/helpers.py": {"step": "test", "purpose": "You add `check_step`, rules every scheduled step must follow.", "chunks": [
                ("from folio.engine.inputs import make_inputs", "from folio.interfaces import", "Imports", ["The inputs builder and the step type."]),
                ("def check_step(", None, "`check_step`", [
                    "Builds the inputs the model would receive and checks them: the token count matches, prefill positions restart at 0 for every sequence, and every decode step adds exactly one token per sequence at its last position."]),
            ]},
            "tests/engine/test_inputs.py": {"step": "test", "purpose": "The input format, the budget, and the rules checked on every step of a full run.", "chunks": [
                ("from helpers import check_step", None, "A helper", ["`running` makes a sequence that's already RUNNING."]),
                ("def test_prefill_inputs", None, "Prefill and decode inputs", ["Two prompts packed back to back; then their two newest tokens at positions 3 and 2."]),
                ("def test_token_budget", None, "The budget", ["Prompts of 4, 3 and 2 tokens with a budget of 6: the first group holds only the 4-token prompt, the next holds 3 + 2."]),
                ("class CheckingRunner", None, "Checking every step", [
                    "A runner that runs `check_step` on each step **before** producing tokens, when the sequences are exactly as the model would see them.",
                    "The last line checks the step count: the first group lasts 5 steps, the second 6."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_inputs.py", "4 passed"), CI_CHECKS],
        "notes": "write out `input_ids` and `positions` for a prefill of prompts [5, 6, 7] and [8, 9], then the next decode step.",
        "pr_body": "Adds make_inputs/StepInputs (the packed batch format for Track A), a token budget for the static scheduler, and per-step invariant checks.",
        "check": "reuse",
    },
    {
        "id": "B-W3-D4", "title": "Streaming real text without broken characters",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Turn generated tokens into text one token at a time, waiting when a character spans several tokens, and use it in the engine.",
        "before": ["Packed inputs are merged.", "The tokenizer files are downloaded (`bash scripts/download_data.sh`)."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/engine/detok.py": {"purpose": "One `IncrementalDetokenizer` per request.", "chunks": [
                ('"""', "REPLACEMENT = ", "The replacement character", ["Decoding the first byte of a 4-byte emoji gives `\\ufffd` (shown as �): \"not a complete character yet\"."]),
                ("class IncrementalDetokenizer", "self.read_offset = ", "The setup", [
                    "Keeps the last few prompt tokens as context: some tokenizers decode a token differently depending on what's before it (spaces especially).",
                    "Two positions in the token list: `prefix_offset` (start of the text window) and `read_offset` (end of what's been returned)."]),
                ("def _decode(", None, "Decoding", ["`skip_special_tokens=True` drops markers like `<|im_end|>`, so they never reach the user."]),
                ("def add(", None, "`add`: one token in, new text out", [
                    "Decode the window without and with the new token. If the result ends with �, a character is still incomplete: return nothing and wait.",
                    "Otherwise the new text is everything after the old text, and both offsets move forward.",
                    "For the rocket emoji (three tokens), the first two calls return \"\" and the third returns \" 🚀\"."]),
            ]},
            "folio/engine/engine.py": {"purpose": "When given a tokenizer, the engine streams real text.", "chunks": [
                ("from folio.engine.detok import", ".", "Import", ["The new class."]),
                ("tokenizer=None,", ".", "A tokenizer parameter", ["Optional: without one, the placeholder text from Week 2 is used, so the fake-model tests are unchanged."]),
                ("self.tokenizer = tokenizer", ".", "Remember it", ["Stored for creating detokenizers."]),
                ("self._detoks: dict", ".", "One detokenizer per request", ["Kept beside the stop checkers."]),
                ("if self.tokenizer is not None:", "self._detoks[request_id] = ", "Created with each request", ["Given the prompt ids, for context."]),
                ("token_text = self._token_text(seq, token)", "text, finish = ", "Used in every step", ["The stop checker now receives real text."]),
                ("def _token_text(", "return detok.add(token)", "`_token_text`", ["Real text if there's a detokenizer, the placeholder otherwise."]),
            ]},
            "tests/engine/test_detok.py": {"step": "test", "purpose": "Emoji, Chinese, end tokens, context, and the engine end to end, with the real tokenizer.", "chunks": [
                ("from pathlib import Path", None, "Setup", ["The whole file is skipped if the tokenizer files aren't downloaded (as on CI). `SENTENCE` is \"Folio 🚀 serves 多用户\" as Qwen's token ids."]),
                ("def test_emoji_waits_for_complete_bytes", None, "Multi-token characters", ["The emoji arrives in three tokens; nothing is sent until it's complete, and no delta ever contains �."]),
                ("def test_eos_emits_nothing", None, "End tokens and context", ["The end token produces no text; with \"Hello\" as context, token 1879 is \" world\" with its space."]),
                ("def test_engine_streams_real_text", None, "Through the engine", ["A scripted runner emits the sentence's tokens; the engine's deltas join to the exact sentence."]),
            ]},
        },
        "test_run": [run_tests("tests/engine/test_detok.py", "5 passed"), CI_CHECKS],
        "notes": "why decoding tokens one at a time can produce broken characters, and how the offsets fix it.",
        "pr_body": "Adds IncrementalDetokenizer (waits for complete characters, keeps context for spaces) and LLMEngine(tokenizer=...) for real text streaming.",
        "check": "reuse",
    },
    {
        "id": "B-W3-D5", "title": "Shared test fixtures, and static batching's numbers",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Move shared test setup into fixtures, pin static batching's numbers on an eight-request workload, and run every lifecycle test under both schedulers.",
        "before": ["The detokenizer is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "tests/engine/conftest.py": {"step": "code", "purpose": "pytest loads `conftest.py` automatically; its fixtures are available to every test in the folder without importing.", "chunks": [
                ('"""', "MAX_TOKENS_8 = ", "Imports and the workload", ["Eight requests with very different lengths: the situation where static batching wastes the most."]),
                ("SCHEDULERS = {", None, "The schedulers to compare", ["Names mapped to functions that build a fresh scheduler."]),
                ("def fake_runner^1", None, "Fixtures", [
                    "`workload_8` builds the eight requests.",
                    "`params=sorted(SCHEDULERS)` makes `make_scheduler` a **parametrized fixture**: any test that uses it runs once per scheduler, automatically.",
                    "`engine` combines the two for tests that just need an engine."]),
            ]},
            "tests/engine/test_workload8.py": {"step": "test", "purpose": "Pins the numbers you'll compare continuous batching against next week.", "chunks": [
                ("from folio.engine.engine", None, "Measuring a run", ["Records the step on which each request finished; their average is the mean completion time, a stand-in for latency."]),
                ("def test_static_workload8_numbers", None, "Static batching", [
                    "260 steps: the first group lasts 200 (its longest request), the second 60.",
                    "Mean completion 154.375 steps, and only 41.8% of slots did useful work."]),
                ("def test_fifo_workload8_numbers", None, "One at a time", ["435 steps (every token in sequence) and a mean completion of 274.375 steps: much worse."]),
            ]},
            "tests/engine/test_lifecycle.py": {"step": "test", "purpose": "Every Week 2 lifecycle scenario now runs for both schedulers.", "chunks": [
                ("def test_lifecycle(sc: Scenario, make_scheduler):", "engine = LLMEngine(runner, scheduler=make_scheduler())", "Using the fixture", ["Asking for `make_scheduler` is all it takes: 7 scenarios × 2 schedulers = 14 test runs."]),
            ]},
        },
        "test_run": [run_tests("tests/engine", "62 passed", "The whole engine test folder, including both schedulers."), CI_CHECKS],
        "notes": "static batching's numbers on workload_8, and what you expect continuous batching to improve.",
        "pr_body": "Adds engine fixtures (workload_8, parametrized make_scheduler), pins static batching (260 steps, mean 154.375, 41.8% utilization) and runs lifecycle tests for FIFO and static.",
        "check": "reuse",
    },
]

# ============================================================ TRACK C
DAYS += [
    {
        "id": "C-W3-D1", "title": "asyncio essentials, and a channel for each request",
        "time": {"learn_min": 20, "build_min": 36},
        "goal": "Build `RequestStream`, the async queue that carries one request's outputs from the engine loop to its HTTP handler.",
        "before": ["Week 2 is merged and tagged v0.2."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 16, "test_min": 14, "ship_min": 6,
        "code_prep": [INSTALL_NOTE],
        "files": {
            "pyproject.toml": {"purpose": "One line lets you write `async def` tests without decorating each one.", "chunks": [
                ("asyncio_mode = ", ".", "Auto mode", ["pytest-asyncio runs every `async def test_...` in an event loop automatically."]),
            ]},
            "folio/server/streams.py": {"purpose": "The engine puts outputs in; the handler takes them out with `async for`.", "chunks": [
                ('"""', "_END = ", "Imports and the end marker", ["`_END` is a unique object meaning \"no more outputs\". Using `object()` means it can't be confused with any real output."]),
                ("class RequestStream", None, "The producer side", [
                    "An `asyncio.Queue` holds items until someone takes them; `put_nowait` adds without waiting.",
                    "`finish` adds the end marker once; `fail` puts an exception in the queue so the handler raises instead of waiting forever."]),
                ("def __aiter__(", None, "The consumer side", [
                    "`__aiter__` and `__anext__` make the object usable with `async for`.",
                    "`await self._queue.get()` waits, without blocking other requests, until an item arrives. The end marker stops the loop (`StopAsyncIteration`); an exception is raised in the handler."]),
            ]},
            "tests/server/test_streams.py": {"step": "test", "purpose": "Order, errors, a concurrent producer, and finishing twice.", "chunks": [
                ("import asyncio", None, "A helper", ["`out(i)` makes a small output."]),
                ("async def test_in_order_then_stop", None, "In order, then errors", ["An async list comprehension collects the stream; an error after one output arrives after that output."]),
                ("async def test_concurrent_producer", None, "Producer and consumer at the same time", [
                    "`asyncio.create_task` starts the producer running alongside the test. It sleeps between outputs; the consumer receives them as they come, so the whole thing takes at least 50 ms."]),
                ("async def test_finish_twice_is_harmless", None, "Finishing twice", ["Two `finish()` calls must not produce two end markers."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_streams.py", "4 passed"), CI_CHECKS],
        "notes": "what would happen if the producer used `time.sleep(0.01)` instead of `await asyncio.sleep(0.01)`. Try it.",
        "pr_body": "Adds RequestStream (async queue with finish/fail and async iteration) and asyncio_mode = auto for async tests.",
        "check": "reuse",
    },
    {
        "id": "C-W3-D2", "title": "The async bridge: the engine in a background loop",
        "time": {"learn_min": 20, "build_min": 40},
        "goal": "Connect B's synchronous engine to the async server: one background task owns the engine and runs its steps in a worker thread.",
        "before": ["`RequestStream` is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 22, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/server/bridge.py": {"purpose": "`AsyncEngine` implements the `EngineClient` protocol on top of B's engine.", "chunks": [
                ('"""', None, "Imports", ["`contextlib.suppress` ignores chosen exceptions in a `with` block."]),
                ("class AsyncEngine", "self._task: ", "The design", [
                    "**One owner:** only the background loop ever calls the engine. Handlers leave commands in `pending`, and the loop applies them between steps, so the engine is never used by two things at once and needs no locks.",
                    "`wake` is an `asyncio.Event` that lets the loop sleep when there's no work and be woken by a new request."]),
                ("async def start(", None, "Starting and stopping", [
                    "`create_task` starts `_loop` running in the background.",
                    "`stop` cancels it and waits. If the loop crashed, its error was already handed to every stream, so it's ignored here."]),
                ("def _apply_pending(", None, "Applying commands", ["Adds and aborts that arrived since the last step, in order."]),
                ("async def _loop(", None, "The loop", [
                    "With no work, it clears the event and sleeps until woken.",
                    "`await asyncio.to_thread(self.engine.step)` runs a step in a worker thread. A step takes milliseconds of computation; running it here directly would freeze every other request meanwhile.",
                    "Each output goes to its request's stream; a finished request's stream is closed and forgotten.",
                    "If a step raises, every waiting handler gets the error instead of hanging."]),
                ("async def generate(", None, "`generate` and `abort`", [
                    "`generate` creates the stream, leaves an \"add\" command with the tokenized prompt, wakes the loop, and yields outputs as they arrive.",
                    "`abort` leaves an \"abort\" command. Neither touches the engine directly."]),
            ]},
            "tests/server/test_bridge.py": {"step": "test", "purpose": "Concurrency, responsiveness, errors and aborts, with B's real engine and the fake model.", "chunks": [
                ("import asyncio", None, "Helpers", ["`CharTokenizer` turns each character into an id: enough for the bridge, which only needs `encode`."]),
                ("async def test_concurrent_requests", None, "Five requests at once", ["`asyncio.gather` runs five consumers concurrently; each gets exactly its own 4 outputs."]),
                ("async def test_loop_stays_responsive", None, "The server never freezes", ["A ticker increments a counter every millisecond while generation runs. If steps blocked the event loop, it couldn't tick."]),
                ("class BrokenRunner", None, "Errors and aborts", [
                    "A runner that crashes on its second call: the consumer must get the error within 2 seconds (`wait_for`), not hang.",
                    "Aborting after two outputs ends the stream with reason `abort`."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_bridge.py", "4 passed"), CI_CHECKS],
        "notes": "why only the background loop may call the engine, and what `to_thread` protects.",
        "pr_body": "Adds AsyncEngine: one background loop owns the engine, runs step() via to_thread, routes outputs to per-request streams, and fails streams on errors.",
        "check": "reuse",
    },
    {
        "id": "C-W3-D3", "title": "Starting the engine with the server",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Start and stop the engine bridge together with the server using FastAPI's lifespan, and count prompt tokens with the real tokenizer.",
        "before": ["The bridge is merged."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/server/app.py": {"purpose": "You add a lifespan and smarter token counting.", "chunks": [
                ("from collections.abc import AsyncIterator, Callable", "from contextlib import asynccontextmanager", "New imports", ["`asynccontextmanager` turns a function with one `yield` into a start-up/shut-down pair."]),
                ("def count_words(", None, "The fallback counter", ["Now only used by the fake engine, which has no tokenizer."]),
                ("def create_app(", "app.state.count_tokens = count_tokens", "The lifespan and the counter", [
                    "`lifespan` runs code before the server takes requests (before `yield`) and after it stops (after `yield`). `finally` makes sure `stop()` runs even if something fails.",
                    "`hasattr(engine, \"start\")` checks whether the engine has a start method: the bridge does, the fake engine doesn't.",
                    "If the engine has a tokenizer, prompt tokens are counted with it, so `usage` reports real numbers."]),
            ]},
            "tests/server/test_lifespan.py": {"step": "test", "purpose": "The bridge starts and stops with the app, and real-engine requests work end to end.", "chunks": [
                ("import openai", None, "A real-engine app", ["B's `LLMEngine` with the fake model behind the bridge, with the hand-written chat renderer."]),
                ("def test_lifespan_starts_and_stops", None, "Start and stop", ["Inside `with TestClient(app)` the loop task is running; after the block it's done."]),
                ("def test_stream_through_real_engine", None, "Through the SDK", ["Five tokens requested, five content chunks received, reason `length`."]),
                ("def test_prompt_tokens_usage", None, "Real token counts", ["\"Hello\" is 5 tokens with the one-per-character test tokenizer."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_lifespan.py", "3 passed"), CI_CHECKS],
        "notes": "what runs before and after the `yield` in the lifespan, and what would go wrong without it.",
        "pr_body": "Starts/stops engines with start()/stop() via the FastAPI lifespan; prompt token usage comes from the engine's tokenizer when there is one.",
        "check": "reuse",
    },
    {
        "id": "C-W3-D4", "title": "The ShareGPT loader: real requests for benchmarks",
        "time": {"learn_min": 15, "build_min": 40},
        "goal": "Load the processed ShareGPT conversations, filter them like vLLM does, and sample the same requests every time.",
        "before": ["The lifespan work is merged.", "`python scripts/preprocess_data.py` has been run."],
        "understand": "reuse", "understand_min": 7, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/bench/datasets.py": {"purpose": "Turns the processed ShareGPT file into benchmark requests.", "chunks": [
                ('"""', None, "Imports", ["`random` for reproducible sampling, `numpy` for percentiles."]),
                ("@dataclass(frozen=True)", None, "`BenchRequest`", ["`max_tokens` is the length of the real answer: the benchmark asks the server to generate that many tokens, so the workload matches real conversations."]),
                ("def is_valid(", None, "`is_valid`: vLLM's filter", ["Drops conversations with fewer than 4 prompt or answer tokens, prompts over 1,024 tokens, and anything over 2,048 in total. Same rule as vLLM's benchmarks, so results are comparable."]),
                ("def load_sharegpt(", None, "`load_sharegpt`", ["One JSON object per line. If the file is missing, the error says exactly what to run."]),
                ("def sample(", None, "`sample`", ["`random.Random(seed)` is a private random generator: the same seed always picks the same requests, so every benchmark run uses the same workload."]),
                ("def length_stats(", None, "`length_stats`", ["Mean and percentiles of prompt and answer lengths, for describing a workload."]),
                ('if __name__ == "__main__":', None, "Print the real numbers", ["`python -m folio.bench.datasets` prints the stats of the full file."]),
            ]},
            "scripts/preprocess_data.py": {"purpose": "The preprocessing script now uses the same `is_valid`, so there's one definition of a valid request.", "chunks": [
                ("from folio.bench.datasets import is_valid", ".", "Import", ["The shared filter."]),
                ("if is_valid(pl, ol)", ".", "Use it", ["Replaces the old inline conditions."]),
            ]},
            "tests/data/sharegpt_tiny.jsonl": {"step": "test", "purpose": "A five-line sample in the processed format, so tests run without the real data.", "chunks": [
                (None, None, "The whole file", ["One JSON object per line with the four fields the loader reads."]),
            ]},
            "tests/bench/test_datasets.py": {"step": "test", "purpose": "Boundaries of the filter, reproducible sampling, loading and stats.", "chunks": [
                ("from pathlib import Path", None, "The filter's boundaries", ["Each case sits exactly at a limit: 4 tokens is allowed, 3 isn't; 1,024 is allowed, 1,025 isn't; a total of 2,048 is allowed, 2,049 isn't."]),
                ("def make(", None, "Sampling and loading", [
                    "The same seed picks the same requests; a different seed picks different ones.",
                    "`tmp_path` is a pytest fixture giving an empty temporary folder: a sure way to test a missing file."]),
                ("def test_length_stats", None, "Stats", ["Lengths 10 to 50: mean and median 30."]),
            ]},
        },
        "test_run": [run_tests("tests/bench/test_datasets.py", "10 passed"),
                     {"title": "Look at the real data", "cmd": "python -m folio.bench.datasets", "explain": "Statistics of the full processed file.",
                      "expect": '{\n  "count": 52129,\n  "prompt": {"mean": 107.8, "p50": 28.0, "p90": 336.0, "p99": 919.0},\n  "output": {"mean": 281.1, "p50": 251.0, ...}\n}'},
                     CI_CHECKS],
        "notes": "the ShareGPT workload's median and p99 prompt and answer lengths, and why the benchmark uses the real answer length as max_tokens.",
        "pr_body": "Adds folio/bench/datasets.py (BenchRequest, vLLM's is_valid filter, load_sharegpt, seeded sample, length_stats); preprocess_data.py now uses the shared filter.",
        "check": "reuse",
    },
    {
        "id": "C-W3-D5", "title": "The real model behind the API, and handling disconnects",
        "time": {"learn_min": 10, "build_min": 40},
        "goal": "Serve Folio's own model through the API, and stop generating when a client disconnects.",
        "before": ["A's `NoCacheRunner` (A-W3-D5) and B's detokenizer (B-W3-D4) are merged. If A's isn't merged yet: `gh pr checkout <number>`."],
        "understand": "reuse", "understand_min": 6, "read": "reuse",
        "code_min": 20, "test_min": 14, "ship_min": 6,
        "files": {
            "folio/server/__main__.py": {"purpose": "`python -m folio.server` runs this file: it builds the real app and starts the web server.", "chunks": [
                ('"""', None, "Imports", ["Every track's work is imported here: A's model and runner, B's engine, C's bridge and app."]),
                ("def build_real_app(", None, "`build_real_app`: the whole stack", [
                    "Float32 on the CPU, float16 on a GPU.",
                    "Tokenizer → Qwen2 model → `NoCacheRunner` → `LLMEngine` (with real detokenizing) → `AsyncEngine` → `create_app` with the real chat template."]),
                ("def main(", None, "`main`: the command line", ["`uvicorn.run` starts the web server in this process."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python -m`."]),
            ]},
            "folio/server/sse.py": {"purpose": "The completion stream aborts the request if the client goes away.", "chunks": [
                ("import asyncio", ".", "Import", ["For `CancelledError`."]),
                ("from folio.interfaces import", ".", "Import the output type", ["Used in the new helper's signature."]),
                ("try:", "yield sse_event(\"[DONE]\")", "Catching the disconnect", [
                    "When a client disconnects, the server **cancels** the task running this generator, which raises `asyncio.CancelledError` inside it.",
                    "We catch it, tell the engine to abort the request (freeing its work for other users), then `raise` again: cancellation must always continue upwards."]),
                ("def completion_chunk(", None, "The chunk builder", ["The chunk dictionary moved into its own function, so the loop above stays short."]),
            ]},
            "folio/server/chat.py": {"purpose": "The chat stream gets the same disconnect handling.", "chunks": [
                ("import asyncio", ".", "Import", ["For `CancelledError`."]),
                ("    try:", "raise", "Catching the disconnect", ["Same pattern: abort, then re-raise."]),
            ]},
            "tests/server/test_disconnect.py": {"step": "test", "purpose": "A disconnect aborts the request, for both endpoints; and the real model streams.", "chunks": [
                ("import asyncio", None, "Setup", ["The same one-id-per-character tokenizer as before."]),
                ("@pytest.mark.parametrize(\"stream_fn\"", None, "Disconnect means abort", [
                    "Runs the stream like a handler would, waits for two events, then cancels the task: exactly what the server does when a client disconnects.",
                    "Then waits briefly for the engine loop to process the abort, and checks the request is FINISHED_ABORTED long before its 200 tokens."]),
                ("@pytest.mark.model", None, "The real model streams", ["Builds the real app, asks for 8 tokens, and checks real text arrives and the stream ends properly."]),
            ]},
        },
        "test_run": [run_tests("tests/server/test_disconnect.py", "3 passed", "Includes the real-model test (about 10 seconds)."),
                     {"title": "Start the real server", "cmd": "python -m folio.server", "explain": "Loads the real model (a few seconds), then listens on port 8000. Leave it running.", "expect": "Uvicorn running on http://127.0.0.1:8000"},
                     {"title": "Ask it something", "cmd": "curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{\"model\":\"folio\",\"messages\":[{\"role\":\"user\",\"content\":\"Explain in one sentence why the sky is blue.\"}],\"max_tokens\":24,\"stream\":true}'",
                      "explain": "Your own model, end to end. On a laptop CPU, 24 tokens take a few seconds: no KV cache yet.",
                      "expect": "data: {...\"delta\":{\"role\":\"assistant\"}...}\ndata: {...\"delta\":{\"content\":\"The\"}...}\n..."},
                     CI_CHECKS],
        "notes": "the reply your own model gave, how long it took, and what happens inside the server when you press Ctrl-C on curl.",
        "pr_body": "Adds python -m folio.server (real Qwen2 + NoCacheRunner + LLMEngine + AsyncEngine) and aborts requests on client disconnect in both stream generators.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W3_TEACH = """About 6 minutes each.

- **A:** the full model, the layer-by-layer comparison with Hugging Face (show the table), and greedy generation matching token for token.
- **B:** why batching works (show your table), static batching's wasted slots, the packed input format, and the detokenizer.
- **C:** the async bridge (one owner, `to_thread`), the lifespan, the ShareGPT loader, and a live demo: your own model answering through the API."""
W3_REVIEW = "A reviews C's real-model server PR, B reviews A's runner PR, C reviews B's detokenizer PR."
W3_MILESTONE = "**Week 3 milestone:** A's model matches Hugging Face token for token; B's static batching works with pinned numbers; C's server streams the real model's answers through the OpenAI API."
for _t, _tag in (("A", None), ("B", None), ("C", "v0.3")):
    DAYS.append(integration_day(
        f"{_t}-W3-D6", "Integration: your own model through the API, tag v0.3",
        "Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model." + (" Then tag v0.3." if _tag else ""),
        merge_note="Merge A's runner and B's detokenizer before C's real-model server.",
        teach=W3_TEACH, review=W3_REVIEW, milestone=W3_MILESTONE, tag=_tag))
