# Track A, week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Days: A-W3-D1 Attention II: the output projection, a fast path, and matching Hugging Face, A-W3-D2 The SwiGLU MLP, A-W3-D3 The decoder block, the 24-layer model and the tied output layer, A-W3-D4 The whole model against Hugging Face, layer by layer, A-W3-D5 Generating text, and a model runner for the engine, A-W3-D6 Integration: your own model through the API, tag v0.3

## A-W3-D1: Attention II: the output projection, a fast path, and matching Hugging Face

Week 3, day 1 · Must · learn 20 min, build 38 min

**Today's goal:** Finish the attention layer with its output projection and a fast PyTorch path, and prove both match Hugging Face's attention.

### Before you start

- Week 2 is merged and tagged v0.2.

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
git switch -c a/w3d1-work
```

You should see:

```
Switched to a new branch 'a/w3d1-work'
```

### Step 1: Understand the idea (7 min)

**What's missing from yesterday.** `core()` returns the 14 heads' outputs concatenated: `[T, 896]`. Each head saw the tokens through its own 64-number lens, but the heads haven't been combined. `o_proj` (896 × 896, no bias) mixes them back into the residual stream's coordinates:

```
attn_out = o_proj(core(x, cos, sin))          # [T, 896]
```

**HF's eager path, line by line.** Read `eager_attention_forward` in today's resource. It computes `query @ key.T * scaling`, adds a mask, applies softmax **in float32**, casts back, then multiplies by the values. The float32 softmax is the same trick as RMSNorm: in BF16, `exp()` of large scores loses precision. Your einsum path must do the same to match in reduced precision.

**The fused path.** `torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)` does scores, mask, softmax and mixing in one call, without building the `[14, T, T]` score tensor in memory where an efficient kernel is available. It expects `[batch, heads, T, d]`, so you transpose your `[T, heads, d]` to `[heads, T, d]` and back. Keep both paths, selected by a flag (`impl="einsum"` or `"sdpa"`), and test them against each other. The einsum path is your readable reference; SDPA is what runs in benchmarks.

**Matching HF's module.** Build HF's `Qwen2Attention(config, layer_idx=0)` with a tiny `Qwen2Config`, copy your weights into it with `load_state_dict` (the names match), and call it the way `Qwen2DecoderLayer` does: input `[1, T, hidden]`, `position_embeddings=(cos[None], sin[None])` and a causal attention mask. Its output must equal yours to about 1e-5 in float32.

**Why this test matters so much.** Almost every bug a model forward pass can have lives in attention: head order, RoPE layout, scale, mask, bias. A per-module equivalence test turns "the final logits are wrong somewhere" into "attention is wrong" or "attention is right". That's the debugging strategy for the whole week: verify each module before assembling them.

### Step 2: Read (10 min)

Read: [transformers: eager_attention_forward and Qwen2Attention.forward](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/qwen2/modeling_qwen2.py#L142-L229) by Hugging Face (GitHub) (code, checked 2026-11-29)

At commit 5184531: `eager_attention_forward` (lines 142–166) and `Qwen2Attention.__init__` / `forward` (lines 168–229).

Look for:

- The order inside `eager_attention_forward`: repeat_kv, matmul × scaling, add mask, softmax in float32, cast, matmul with values.
- Where `apply_rotary_pos_emb` is called and on which tensors.
- The reshape back to `[*input_shape, -1]` before `o_proj`.

### Step 3: Write the code (16 min)

#### File 1 of 1 (edit this file): `folio/model/attention.py`

You add a choice of implementation, `forward`, and split the calculation into a readable path and a fast path.

**1. New import** (lines 6–6)

```python
import torch.nn.functional as F
```

- `F` holds PyTorch's ready-made functions, including the fused attention you'll call.

**2. Choosing an implementation** (lines 21–25)

```python
    def __init__(self, cfg: ModelConfig, impl: str = "sdpa") -> None:
        super().__init__()
        if impl not in ("einsum", "sdpa"):
            raise ValueError(f"impl must be 'einsum' or 'sdpa', got {impl!r}")
        self.impl = impl
```

- `impl` picks how attention is computed: `"einsum"` (every step written out, easy to read) or `"sdpa"` (PyTorch's fused version, the default, much faster).
- An unknown name raises right away instead of failing later.

**3. `core` now dispatches, and `forward` adds the output projection** (lines 42–50)

```python
        if self.impl == "sdpa":
            out = self._sdpa(q, k, v)
        else:
            out = self._einsum(q, k, v)
        return out.reshape(seq_len, self.hq * self.d)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden] -> [T, hidden]: attention, then the output projection."""
        return self.o_proj(self.core(x, cos, sin))
```

- `core` still does the projections, RoPE and head sharing; only the attention maths is delegated.
- `forward` is what the model calls: attention, then `o_proj` mixes the 14 heads' outputs back into one 896-number vector per token.

**4. The readable path** (lines 52–59)

```python
    def _einsum(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """The readable version: every step written out. [T, Hq, d] in and out."""
        seq_len = q.shape[0]
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, T]
        future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=q.device), 1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # softmax in float32, like HF
        return torch.einsum("hts,shd->thd", weights, v)
```

- Last week's calculation, moved into its own method. Softmax runs in float32 and is cast back, exactly like Hugging Face, so results match closely even in half precision.

**5. The fast path** (lines 61–65)

```python
    def _sdpa(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """PyTorch's fused attention: same maths, much faster. Wants [heads, T, d]."""
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return out.transpose(0, 1)
```

- `F.scaled_dot_product_attention` (SDPA) computes scale, mask, softmax and mixing in one optimized call, without ever storing the whole T × T table. `is_causal=True` applies the mask for you.
- It wants `[heads, T, d]`, so `transpose(0, 1)` swaps the first two dimensions on the way in and out.

### Step 4: Test it (16 min)

#### File 1 of 1 (edit this file): `tests/model/test_attention.py`

You add the Hugging Face comparison and three small tests.

**1. New imports** (lines 1–5)

```python
import pytest
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2Attention as HFAttention
from transformers.models.qwen2.modeling_qwen2 import repeat_kv as hf_repeat_kv
```

- Hugging Face's own `Qwen2Attention` (renamed `HFAttention` so the names don't clash) and its config class.

**2. Last week's test pins the readable path** (lines 26–26)

```python
    attn = Qwen2Attention(cfg, impl="einsum")
```

- The per-head comparison now names the einsum path explicitly.

**3. Helpers** (lines 48–65)

```python
def hf_config(cfg) -> Qwen2Config:
    """A Hugging Face config with the same numbers as ours."""
    return Qwen2Config(
        hidden_size=cfg.hidden_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        intermediate_size=cfg.intermediate_size,
        rope_theta=cfg.rope_theta,
        vocab_size=cfg.vocab_size,
        attn_implementation="eager",
    )


def inputs(cfg, seq_len: int = 7):
    torch.manual_seed(0)
    x = torch.randn(seq_len, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(seq_len))
    return x, cos, sin
```

- `hf_config` builds a Hugging Face config with the tiny model's numbers. `attn_implementation="eager"` makes Hugging Face use its plain, readable attention as the reference.
- `inputs` makes random input and the matching cos/sin for 7 positions.

**4. Both paths match Hugging Face** (lines 68–79)

```python
@pytest.mark.parametrize("impl", ["einsum", "sdpa"])
def test_matches_hf_attention(impl):
    cfg = tiny_config()
    ours = Qwen2Attention(cfg, impl=impl).eval()
    ref = HFAttention(hf_config(cfg), layer_idx=0).eval()
    ref.load_state_dict(ours.state_dict())  # same weights in both
    x, cos, sin = inputs(cfg)
    mask = torch.full((7, 7), float("-inf")).triu(1)[None, None]  # [1, 1, T, T] causal mask
    with torch.no_grad():
        expected, _ = ref(x[None], position_embeddings=(cos[None], sin[None]), attention_mask=mask)
        out = ours(x, cos, sin)
    torch.testing.assert_close(out, expected[0], atol=1e-5, rtol=1e-5)
```

- `ref.load_state_dict(ours.state_dict())` copies our random weights into Hugging Face's layer: the parameter names are identical.
- Hugging Face takes an additive mask (`-inf` above the diagonal, 0 elsewhere) of shape `[1, 1, T, T]`, and returns a tuple whose first item is the output.

**5. Three more checks** (lines 82–100)

```python
def test_einsum_equals_sdpa():
    cfg = tiny_config()
    slow = Qwen2Attention(cfg, impl="einsum")
    fast = Qwen2Attention(cfg, impl="sdpa")
    fast.load_state_dict(slow.state_dict())
    x, cos, sin = inputs(cfg)
    with torch.no_grad():
        torch.testing.assert_close(fast(x, cos, sin), slow(x, cos, sin), atol=1e-5, rtol=1e-5)


def test_output_shape():
    cfg = tiny_config()
    x, cos, sin = inputs(cfg)
    assert Qwen2Attention(cfg)(x, cos, sin).shape == (7, cfg.hidden_size)


def test_rejects_unknown_impl():
    with pytest.raises(ValueError):
        Qwen2Attention(tiny_config(), impl="flash")
```

- The two paths agree with each other, the output shape is right, and an unknown `impl` is refused.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_attention.py -q
```

You should see:

```
8 passed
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

In `notes/a/W3D1.md`: what SDPA does differently from the einsum path, and why their results still match.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/attention.py
  modified:   tests/model/test_attention.py
Untracked files:
  notes/a/W3D1.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py tests/model/test_attention.py notes/a/W3D1.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add the output projection and an SDPA path; match HF attention"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w3d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add the output projection and an SDPA path; match HF attention (A-W3-D1)" --body "Adds o_proj via forward(), an SDPA fast path beside the readable einsum path, and tests matching HF's Qwen2Attention to 1e-5 for both."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which attention projection has no bias in Qwen2?**

o_proj. q_proj, k_proj and v_proj all have biases.

**Q: Why keep the slower einsum path once SDPA works?**

It's a readable reference that mirrors the math line by line. When the fast path (or a future paged or quantized path) disagrees with HF, comparing against the reference tells you whether the bug is in the math or in the optimization.

**Q: What breaks if softmax runs in bfloat16 instead of float32?**

Large scores lose precision in exp(), so attention weights differ slightly from HF's. The equivalence test fails in reduced precision, and over 24 layers the errors compound into different logits and occasionally different greedy tokens.

**Q: What shape does SDPA expect for Folio's q of shape [T, 14, 64]?**

[batch, heads, T, d]: transpose to [14, T, 64] (optionally add a leading batch dimension of 1).

**Q: [Interview] How would you verify a hand-written transformer layer is correct?**

Load identical weights into the reference implementation (e.g. Hugging Face) and yours, feed the same inputs, and compare outputs in float32 with tight tolerances, one module at a time (norm, RoPE, attention, MLP, block), before comparing full-model logits. Keep a slow, readable reference path to test optimized kernels against.

Needs: A-W2-D5 (attention core)

Unblocks: A-W3-D3 (the decoder block calls this attention)

## A-W3-D2: The SwiGLU MLP

Week 3, day 2 · Must · learn 17 min, build 34 min

**Today's goal:** Build the feed-forward layer that holds 88% of each block's parameters, and prove it matches Hugging Face's exactly.

### Before you start

- Attention II is merged.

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
git switch -c a/w3d2-work
```

You should see:

```
Switched to a new branch 'a/w3d2-work'
```

### Step 1: Understand the idea (7 min)

**What the MLP does.** Attention moves information *between* tokens. The MLP then transforms each token's vector *independently*: the same function applied to every row of `[T, 896]`. 3Blue1Brown describes MLPs as where much of a model's stored knowledge lives.

**A plain MLP** widens and narrows: `down(act(up(x)))`. Qwen2 uses a **gated** variant with three matrices:

```
gate = x @ W_gate.T          # [T, 4864]
up   = x @ W_up.T            # [T, 4864]
h    = SiLU(gate) * up       # element-wise: the gate decides how much of each up-feature passes
out  = h @ W_down.T          # [T, 896]
```

**SiLU** (also called Swish) is `x * sigmoid(x)`: smooth, nearly 0 for very negative inputs, nearly x for large positive ones. A few values: SiLU(−2) ≈ −0.238, SiLU(0) = 0, SiLU(1) ≈ 0.731, SiLU(3) ≈ 2.858.

**Why gating?** Shazeer's GLU-variants paper found that multiplying one projection by an activated copy of another gives better quality for the same compute. The cost is a third matrix, so SwiGLU MLPs use a smaller hidden width to compensate. Qwen2.5-0.5B's 4,864 is about 5.4× the model width.

**Parameter count:** 3 × 896 × 4,864 = **13,074,432** per layer, no biases. That's 314 M across the 24 layers: most of the model's weight bytes, and so most of what every decode step must read from memory.

**In Folio.** `folio/model/mlp.py` holds `Qwen2MLP` with `gate_proj`, `up_proj` and `down_proj` (`bias=False`), named to load straight from `model.layers.N.mlp.*`. Use `torch.nn.functional.silu`. Test against HF's `Qwen2MLP` with copied weights.

### Step 2: Read (7 min)

Read: [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) by Umar Jamil (YouTube) (video, checked 2026-11-29)

01:04:07 to the end (~6 min): chapter "SwiGLU Activation function".

Look for:

- The Swish/SiLU formula and its shape.
- How the gated formulation uses three weight matrices instead of two.
- Why the hidden dimension is reduced to keep the parameter count comparable.

### Step 3: Write the code (10 min)

#### File 1 of 1 (new file): `folio/model/mlp.py`

The second half of every decoder layer.

**1. Imports** (lines 1–9)

```python
"""Qwen2's SwiGLU feed-forward layer."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from folio.model.config import ModelConfig
```

- `F.silu` is the activation function.

**2. Three projections and one formula** (lines 12–24)

```python
class Qwen2MLP(nn.Module):
    """Widen each token to 4,864 numbers through a gate, then narrow back to 896."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        h, i = cfg.hidden_size, cfg.intermediate_size
        self.gate_proj = nn.Linear(h, i, bias=False)
        self.up_proj = nn.Linear(h, i, bias=False)
        self.down_proj = nn.Linear(i, h, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[..., hidden] -> [..., hidden]: down(silu(gate(x)) * up(x))."""
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))
```

- `gate_proj` and `up_proj` both widen 896 → 4,864; `down_proj` narrows back. No biases.
- SwiGLU: `silu(gate(x)) * up(x)`. SiLU (x · sigmoid(x)) is a smooth version of "keep positives, mostly drop negatives"; multiplying by `up(x)` lets the gate decide, number by number, how much passes through.
- Three 896 × 4,864 matrices = 13,074,432 parameters per layer.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/model/test_mlp.py`

Pins SiLU values, matches Hugging Face, and counts parameters without allocating them.

**1. Imports** (lines 1–10)

```python
import dataclasses

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2MLP as HFMLP

from folio.model.config import tiny_config
from folio.model.mlp import Qwen2MLP
```

- `dataclasses.replace` copies a frozen config with some fields changed.

**2. SiLU at four points** (lines 13–17)

```python
def test_silu_values():
    x = torch.tensor([-2.0, 0.0, 1.0, 3.0])
    torch.testing.assert_close(
        F.silu(x), torch.tensor([-0.2384, 0.0, 0.7311, 2.8577]), atol=1e-4, rtol=0
    )
```

- Values you can check with a calculator: SiLU(1) = 1 · sigmoid(1) ≈ 0.7311.

**3. Bit-identical to Hugging Face** (lines 20–30)

```python
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_hf_mlp(dtype):
    torch.manual_seed(0)
    cfg = tiny_config()
    ours = Qwen2MLP(cfg)
    ref = HFMLP(Qwen2Config(hidden_size=cfg.hidden_size, intermediate_size=cfg.intermediate_size))
    ref.load_state_dict(ours.state_dict())
    ours, ref = ours.to(dtype), ref.to(dtype)
    x = torch.randn(5, cfg.hidden_size, dtype=dtype)
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))
```

- Same weights, same input, `torch.equal` in both float32 and bfloat16.

**4. Counting the real layer's parameters for free** (lines 33–37)

```python
def test_param_count_real_dims():
    cfg = dataclasses.replace(tiny_config(), hidden_size=896, intermediate_size=4864)
    with torch.device("meta"):  # shapes only: no memory is allocated for the weights
        mlp = Qwen2MLP(cfg)
    assert sum(p.numel() for p in mlp.parameters()) == 13_074_432
```

- `with torch.device("meta"):` creates tensors that have shapes but no memory: perfect for counting parameters of a big layer instantly.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_mlp.py -q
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

In `notes/a/W3D2.md`: the SwiGLU formula, and why the gate makes it more expressive than a single activation.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/mlp.py
  notes/a/W3D2.md
  tests/model/test_mlp.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/mlp.py notes/a/W3D2.md tests/model/test_mlp.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add the SwiGLU MLP"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w3d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add the SwiGLU MLP (A-W3-D2)" --body "Adds Qwen2MLP (SwiGLU), bit-identical to HF's Qwen2MLP in float32 and bfloat16; 13,074,432 parameters at real size."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What are the three projections in Qwen2's MLP and their shapes?**

gate_proj and up_proj: 896 → 4,864; down_proj: 4,864 → 896. No biases.

**Q: Why does the MLP matter so much for decode speed?**

It holds 88% of each block's parameters, so it's most of the bytes every decode step must stream from memory. Decode is memory-bandwidth-bound, so MLP weight bytes dominate step time at small batch sizes.

**Q: What breaks if you swap gate_proj and up_proj when loading?**

SiLU is applied to the wrong projection, so the output is a different function. Shapes match, nothing crashes, but outputs no longer match HF.

**Q: How many MLP parameters are in all 24 layers?**

24 × 13,074,432 = 313,786,368 (≈ 63.5% of the 494 M total).

**Q: [Interview] What is SwiGLU and why is it used in modern LLMs?**

A gated feed-forward layer: out = W_down(SiLU(W_gate x) ⊙ W_up x). The SiLU-activated gate modulates the up projection element-wise. Shazeer showed GLU variants improve quality over ReLU/GELU MLPs at equal compute; models compensate for the third matrix with a smaller hidden width (Qwen2.5-0.5B: 4,864 for a 896-wide model).

Needs: A-W2-D1 (ModelConfig)

Unblocks: A-W3-D3 (the decoder block calls this MLP)

## A-W3-D3: The decoder block, the 24-layer model and the tied output layer

Week 3, day 3 · Must · learn 20 min, build 38 min

**Today's goal:** Assemble the whole model, load the real checkpoint into it with every name checked, and turn hidden states into scores for every token.

### Before you start

- The MLP is merged.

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
git switch -c a/w3d3-work
```

You should see:

```
Switched to a new branch 'a/w3d3-work'
```

### Step 1: Understand the idea (7 min)

**The block, exactly as Qwen2 does it** (pre-norm):

```
h = x + self_attn(input_layernorm(x), cos, sin)
y = h + mlp(post_attention_layernorm(h))
```

The residual adds are the backbone. Each sub-layer reads a normalized copy of the stream and *adds* a correction. Karpathy's segment shows why: with residuals, gradients (in training) and information (in inference) flow straight through the stack. Without them, deep transformers don't train.

**The model:**

```
x = embed(input_ids)                      # [T, 896]
cos, sin = rotary.lookup(positions)       # computed once, shared by all layers
for layer in layers: x = layer(x, cos, sin)
x = norm(x)                               # final RMSNorm
logits = x @ embed_tokens.weight.T        # tied LM head: [T, 151,936]
```

**Tied weights, concretely.** There's no `lm_head.weight` in the checkpoint. In PyTorch you can either compute `x @ self.model.embed_tokens.weight.T` directly, or create `lm_head = nn.Linear(896, 151936, bias=False)` and set `lm_head.weight = model.embed_tokens.weight` so both names point at the same tensor. Either way there's one copy in memory: 272 MB in BF16 instead of 544 MB.

**Naming for one-line loading.** Mirror HF's names: `model.embed_tokens`, `model.layers[N].input_layernorm`, `.self_attn`, `.post_attention_layernorm`, `.mlp`, `model.norm`. Then `Qwen2ForCausalLM.from_pretrained(dir)` is: build from `ModelConfig`, `load_state_dict(load_weights(dir), strict=True)`. `strict=True` turns any name mismatch into an immediate error, not a silently random layer.

**Only the last position, later.** For generation you only need the last row of logits. Computing all T rows costs a 896 × 151,936 matmul per token (136 M multiply-adds each). Today return all rows (tomorrow's test needs them); Week 4 adds a `last_only` option.

**Shapes and memory.** In float32 on CPU the model takes about 1.98 GB (494 M × 4 B); in BF16, 0.99 GB. Tests on the tiny config take milliseconds; the `model`-marked test loads the real thing.

### Step 2: Read (14 min)

Read: [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY) by Andrej Karpathy (YouTube) (video, checked 2026-11-29)

01:24:25–01:37:49: chapters "feedforward layers of transformer block" (01:24:25), "residual connections" (01:26:48) and "layernorm (and its relationship to our previous batchnorm)" (01:32:51). Stop at "scaling up the model!" (01:37:49).

Look for:

- How the feed-forward layer slots in after attention, per token.
- Residual connections as a "gradient superhighway" and why each block adds rather than replaces.
- Pre-norm placement: normalization applied *before* each sub-layer, as in Qwen2.

### Step 3: Write the code (20 min)

#### File 1 of 1 (new file): `folio/model/qwen2.py`

Folio's own Qwen2: everything from token ids to next-token scores.

**1. Imports** (lines 1–15)

```python
"""Folio's own Qwen2 forward pass (no KV cache yet)."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from folio.model.attention import Qwen2Attention
from folio.model.config import ModelConfig
from folio.model.layers import RMSNorm
from folio.model.loader import load_weights
from folio.model.mlp import Qwen2MLP
from folio.model.rope import RotaryCache
```

- Everything you built in Weeks 2 and 3 comes together here.

**2. One decoder layer** (lines 18–30)

```python
class Qwen2DecoderLayer(nn.Module):
    """One of the 24 identical layers: attention, then the MLP, each with a residual add."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Qwen2Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = Qwen2MLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h = x + self.self_attn(self.input_layernorm(x), cos, sin)
        return h + self.mlp(self.post_attention_layernorm(h))
```

- Attribute names (`input_layernorm`, `self_attn`, …) match the checkpoint exactly, so weights load by name.
- `h = x + attention(norm(x))`, then `h + mlp(norm(h))`: each sub-layer **adds** a correction (the residual connection) instead of replacing the vector.

**3. The stack** (lines 33–55)

```python
class Qwen2Model(nn.Module):
    """Embedding table, 24 layers and the final norm. Attribute names match the checkpoint."""

    def __init__(self, cfg: ModelConfig, max_positions: int) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Qwen2DecoderLayer(cfg) for _ in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        rope = RotaryCache(cfg.head_dim, cfg.rope_theta, max_positions)
        # Buffers move with model.to(device). persistent=False keeps them out of state_dict(),
        # because they're computed, not loaded from the checkpoint.
        self.register_buffer("rope_cos", rope.cos, persistent=False)
        self.register_buffer("rope_sin", rope.sin, persistent=False)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """input_ids, positions: int64 [T] -> hidden states [T, hidden], after the final norm."""
        if positions.max().item() >= self.rope_cos.shape[0]:
            raise ValueError("position beyond max_positions")
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]  # looked up once per pass
        for layer in self.layers:
            x = layer(x, cos, sin)
        return self.norm(x)
```

- `nn.Embedding` is a lookup table with a weight named `weight`, so its full name becomes `model.embed_tokens.weight`, as in the checkpoint.
- `nn.ModuleList` holds the 24 layers so PyTorch registers their weights.
- The cos/sin tables are registered as **buffers**: tensors that belong to the model and move with `model.to(device)`, but aren't learned. `persistent=False` keeps them out of `state_dict()`, since the checkpoint doesn't contain them.
- `forward` looks up cos/sin once and passes them to every layer.

**4. Scores for every token, and loading** (lines 58–80)

```python
class Qwen2ForCausalLM(nn.Module):
    """The model plus the output step that turns hidden states into scores for every token."""

    def __init__(self, cfg: ModelConfig, max_positions: int = 4096) -> None:
        super().__init__()
        self.cfg = cfg
        self.model = Qwen2Model(cfg, max_positions)

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """-> logits [T, vocab]. The output layer reuses the embedding table (tied weights)."""
        hidden = self.model(input_ids, positions)
        return hidden @ self.model.embed_tokens.weight.T

    @classmethod
    def from_pretrained(
        cls, model_dir: str | Path, dtype: torch.dtype = torch.float32, device: str = "cpu"
    ) -> Qwen2ForCausalLM:
        """Build the model from config.json and load model.safetensors into it."""
        cfg = ModelConfig.from_json(Path(model_dir) / "config.json")
        model = cls(cfg)
        # strict=True: every checkpoint tensor must find a parameter and vice versa.
        model.load_state_dict(load_weights(model_dir), strict=True)
        return model.to(device=device, dtype=dtype).eval()
```

- `hidden @ embed_tokens.weight.T` compares each position's 896 numbers with all 151,936 token vectors: the tied output layer, with no separate `lm_head`.
- `from_pretrained` builds the model from `config.json`, then loads the weights with `strict=True`: any missing or extra name is an error, so a typo can't silently leave a layer random.
- `.eval()` switches to inference mode.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_qwen2.py`

Strict loading, output shape, one layer against Hugging Face, and the real checkpoint.

**1. A tiny model helper** (lines 1–19)

```python
from pathlib import Path

import pytest
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2DecoderLayer as HFLayer

from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2DecoderLayer, Qwen2ForCausalLM
from folio.model.rope import RotaryCache

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=64)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- Loads random weights into the tiny model strictly: this is itself a test that every name lines up.

**2. Loading and shape** (lines 22–29)

```python
def test_tiny_strict_load():
    tiny_model()  # raises if any name or shape doesn't match


def test_logits_shape():
    with torch.no_grad():
        logits = tiny_model()(torch.tensor([1, 2, 3, 4, 5]), torch.arange(5))
    assert logits.shape == (5, 256)
```

- Five tokens in, a 5 × 256 table of scores out (256 is the tiny vocabulary).

**3. A whole layer matches Hugging Face** (lines 32–51)

```python
def test_block_matches_hf():
    torch.manual_seed(0)
    cfg = tiny_config()
    ours = Qwen2DecoderLayer(cfg).eval()
    hf_cfg = Qwen2Config(
        hidden_size=cfg.hidden_size,
        intermediate_size=cfg.intermediate_size,
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        rms_norm_eps=cfg.rms_norm_eps,
        attn_implementation="eager",
    )
    ref = HFLayer(hf_cfg, layer_idx=0).eval()
    ref.load_state_dict(ours.state_dict())
    x = torch.randn(7, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(7))
    mask = torch.full((7, 7), float("-inf")).triu(1)[None, None]
    with torch.no_grad():
        expected = ref(x[None], attention_mask=mask, position_embeddings=(cos[None], sin[None]))
        torch.testing.assert_close(ours(x, cos, sin), expected[0], atol=1e-5, rtol=1e-5)
```

- Hugging Face's decoder layer with copied weights, same cos/sin and causal mask, compared to 10⁻⁵.

**4. The real checkpoint** (lines 54–59)

```python
@pytest.mark.model
def test_real_from_pretrained():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    assert sum(p.numel() for p in model.parameters()) == 494_032_768  # embedding counted once
```

- Every name and shape matches (strict load), and the model has exactly 494,032,768 parameters, with the shared embedding counted once.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_qwen2.py -q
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

In `notes/a/W3D3.md`: trace a token id through the whole model: every step and every shape until the scores.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/qwen2.py
  notes/a/W3D3.md
  tests/model/test_qwen2.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/qwen2.py notes/a/W3D3.md tests/model/test_qwen2.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add the decoder layer, the 24-layer model and the tied LM head"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w3d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add the decoder layer, the 24-layer model and the tied LM head (A-W3-D3)" --body "Adds Qwen2DecoderLayer, Qwen2Model (RoPE tables as buffers) and Qwen2ForCausalLM with the tied head and strict from_pretrained; a layer matches HF to 1e-5."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the two lines of a Qwen2 decoder block.**

h = x + attn(input_layernorm(x)); y = h + mlp(post_attention_layernorm(h)).

**Q: Why load with `strict=True`?**

Any mismatch between the checkpoint's names and the model's raises immediately. Without it, a misnamed layer silently keeps its random initialization and the model produces garbage that's hard to trace.

**Q: What breaks if you create a separate lm_head and copy the embedding into it (instead of sharing)?**

Numerically nothing at load time, but it uses an extra 272 MB (BF16) or 544 MB (float32) of memory, which counts against Folio's memory budget, and the two copies could diverge if one is modified.

**Q: How many multiply-adds does the LM head cost for one token?**

896 × 151,936 = 136,134,656, the same as the embedding table's size.

**Q: [Interview] What does weight tying mean in a language model?**

The output projection reuses the input embedding matrix (transposed), so logits are dot products between the final hidden state and every token's embedding. It halves the parameters spent on the vocabulary (significant for small models with large vocabularies: 136 M of Qwen2.5-0.5B's 494 M) and often helps quality.

Needs: A-W2-D2 (RMSNorm), A-W3-D1 (attention), A-W3-D2 (MLP)

Unblocks: A-W3-D4 (full-model logits comparison)

## A-W3-D4: The whole model against Hugging Face, layer by layer

Week 3, day 4 · Must · learn 20 min, build 38 min

**Today's goal:** Run the real model and Hugging Face's side by side on the same prompt, and show they agree at every layer and pick the same next token everywhere.

### Before you start

- The full model is merged.
- The weights are downloaded.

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
git switch -c a/w3d4-work
```

You should see:

```
Switched to a new branch 'a/w3d4-work'
```

### Step 1: Understand the idea (7 min)

**The test.** Load Qwen2.5-0.5B into both your `Qwen2ForCausalLM` and HF's `AutoModelForCausalLM`, in **float32 on CPU** (to remove precision noise). Run the same prompt through both. Compare logits with `torch.testing.assert_close`.

**Choosing tolerances.** `assert_close` passes when `|actual − expected| ≤ atol + rtol × |expected|` for every element. Its defaults depend on dtype (for float32, rtol 1.3e-6 and atol 1e-5). Across 24 layers, tiny differences in operation order (e.g. SDPA vs eager attention) accumulate, so for full-model logits use something like `atol=1e-3, rtol=1e-3`. That's still far tighter than any real bug, which shows up as differences of 0.1 or more. Also assert the *argmax* (the greedy token) at every position is identical; that's what users would see.

**Bisecting with hidden states.** Call HF with `output_hidden_states=True`: it returns 25 tensors, the embedding output plus the output after each of the 24 layers. (The last one has the final norm applied.) Capture your own per-layer outputs the same way, with a list your forward fills in or a forward hook. Then:

```
for i, (ours, ref) in enumerate(zip(our_states, hf_states)):
    print(i, (ours - ref).abs().max().item())
```

A correct model shows small numbers that grow slowly (1e-6 … 1e-4). A bug shows a jump at one layer. If layer 0 is already wrong, the problem is in a module you tested only on the tiny config, often something that only the real config exercises (the real rope_theta, 14 heads vs 4).

**Common culprits, in order:** RoPE positions starting at 1 instead of 0; RMSNorm eps; the tied head using a copy that wasn't loaded; attention scale; dtype (comparing BF16 against float32).

**HF's attention implementation.** Ask HF for `attn_implementation="eager"` when debugging, so its attention follows the plain reference path you studied on W3-D1.

**Mark it.** This test needs the real weights (~2 GB of RAM in float32), so it's `@pytest.mark.model`: it runs locally and in the nightly job, not on every PR.

### Step 2: Read (10 min)

Read: [torch.testing.assert_close (docstring)](https://github.com/pytorch/pytorch/blob/49749443067ab9d6bc17e00d102e271dc3378e61/torch/testing/_comparison.py#L1415-L1661) by PyTorch (GitHub source) (code, checked 2026-11-29)

At commit 4974944: the `assert_close` signature and docstring, lines 1415–1661: the closeness rule, the table of default rtol/atol per dtype, and the examples.

Look for:

- The closeness formula and how `rtol` and `atol` combine.
- The default tolerance table for float16, bfloat16 and float32.
- What the error message tells you (greatest absolute and relative difference, and where).

### Step 3: Write the code (18 min)

#### File 1 of 2 (edit this file): `folio/model/qwen2.py`

You add an optional `capture` list to the forward pass, so each layer's output can be inspected.

**1. Capturing every layer's output** (lines 47–68)

```python
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        capture: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """input_ids, positions: int64 [T] -> hidden states [T, hidden], after the final norm.

        If `capture` is a list, the embedding output and every layer's output are appended
        to it, for comparing with Hugging Face layer by layer.
        """
        if positions.max().item() >= self.rope_cos.shape[0]:
            raise ValueError("position beyond max_positions")
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]  # looked up once per pass
        if capture is not None:
            capture.append(x)
        for layer in self.layers:
            x = layer(x, cos, sin)
            if capture is not None:
                capture.append(x)
        return self.norm(x)
```

- If `capture` is a list, the embedding output and every layer's output are appended to it. With `None` (the default) nothing changes.
- That's all a layer-by-layer debugger needs: the first layer whose output differs is where a bug lives.

**2. Passing it through** (lines 79–86)

```python
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        capture: list[torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """-> logits [T, vocab]. The output layer reuses the embedding table (tied weights)."""
        hidden = self.model(input_ids, positions, capture)
```

- The outer model takes the same optional `capture` and forwards it to the inner one.

#### File 2 of 2 (new file): `scripts/diff_vs_hf.py`

A debugging tool: prints how far our output is from Hugging Face's after every layer.

**1. Imports** (lines 1–14)

```python
"""Compare Folio's Qwen2 with Hugging Face's, layer by layer (float32, CPU).

Run: python scripts/diff_vs_hf.py
If a layer's difference jumps, the bug is in that layer.
"""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from folio.model.qwen2 import Qwen2ForCausalLM

MODEL = "models/Qwen2.5-0.5B-Instruct"
```

- Loads both models in float32 on the CPU, so differences come only from the maths, not rounding.

**2. Run both and compare** (lines 17–42)

```python
def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    messages = [{"role": "user", "content": "What is a KV cache?"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = torch.tensor(tok.encode(text))
    positions = torch.arange(len(ids))

    ref = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32, attn_implementation="eager"
    )
    ours = Qwen2ForCausalLM.from_pretrained(MODEL)

    with torch.no_grad():
        hf = ref.eval()(ids[None], output_hidden_states=True)
        states: list[torch.Tensor] = []
        logits = ours(ids, positions, capture=states)

    print(f"{len(ids)} tokens. Max absolute difference per layer:")
    print(f"  embedding  {(states[0] - hf.hidden_states[0][0]).abs().max().item():.2e}")
    for i in range(1, 24):  # HF's last hidden state has the final norm applied, so stop at 23
        print(f"  layer {i - 1:2d}   {(states[i] - hf.hidden_states[i][0]).abs().max().item():.2e}")
    final = ours.model.norm(states[24])
    print(f"  final norm {(final - hf.hidden_states[24][0]).abs().max().item():.2e}")
    print(f"  logits     {(logits - hf.logits[0]).abs().max().item():.2e}")
    same = torch.equal(logits.argmax(-1), hf.logits[0].argmax(-1))
    print(f"predicted token identical at every position: {same}")
```

- `output_hidden_states=True` makes Hugging Face return every layer's output too.
- Hugging Face's last hidden state already has the final norm applied, so the loop compares layers up to 22 and then compares the normed output separately.
- The last line is the real test: is the predicted token the same at every position?

**3. Run `main`** (lines 45–46)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_vs_hf.py`

Turns the comparison into tests that run nightly.

**1. One fixture runs both models** (lines 1–31)

```python
"""Our full model against Hugging Face's, on the real weights."""

from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def outputs():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    messages = [{"role": "user", "content": "What is a KV cache?"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = torch.tensor(tok.encode(text))
    ref = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR, dtype=torch.float32, attn_implementation="eager"
    ).eval()
    ours = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    with torch.no_grad():
        hf = ref(ids[None], output_hidden_states=True)
        states: list[torch.Tensor] = []
        logits = ours(ids, torch.arange(len(ids)), capture=states)
    return hf, logits, states
```

- `scope="module"` runs the slow part once for all tests in the file.

**2. Scores and predictions** (lines 34–37)

```python
def test_logits_match_hf(outputs):
    hf, logits, _ = outputs
    torch.testing.assert_close(logits, hf.logits[0], atol=1e-3, rtol=1e-3)
    assert torch.equal(logits.argmax(-1), hf.logits[0].argmax(-1))
```

- All 151,936 scores at every position within 10⁻³, and the predicted token identical everywhere.

**3. Three layers** (lines 40–44)

```python
@pytest.mark.parametrize("layer", [0, 12, 22])  # HF's layer-23 output already has the final norm
def test_hidden_states_match(outputs, layer):
    hf, _, states = outputs
    diff = (states[layer + 1] - hf.hidden_states[layer + 1][0]).abs().max().item()
    assert diff < 1e-3
```

- The first, a middle and the last layer before the final norm, each within 10⁻³.

**1. Run the comparison**

Differences around 10⁻⁵ are normal floating-point noise. A sudden jump at one layer means a bug in that layer.

```bash
python scripts/diff_vs_hf.py
```

You should see:

```
35 tokens. Max absolute difference per layer:
  embedding  0.00e+00
  layer  0   1.10e-05
  ...
  layer 22   9.92e-05
  final norm 1.01e-03
  logits     2.16e-04
predicted token identical at every position: True
```

**2. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_vs_hf.py -q
```

You should see:

```
4 passed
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

In `notes/a/W3D4.md`: paste the per-layer table, and explain why small differences grow slowly through the layers.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/qwen2.py
Untracked files:
  notes/a/W3D4.md
  scripts/diff_vs_hf.py
  tests/model/test_vs_hf.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/qwen2.py notes/a/W3D4.md scripts/diff_vs_hf.py tests/model/test_vs_hf.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(model): compare the full model with Hugging Face, layer by layer"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w3d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(model): compare the full model with Hugging Face, layer by layer (A-W3-D4)" --body "Adds capture to the forward pass, scripts/diff_vs_hf.py, and model tests: logits within 1e-3 of HF and identical argmax at every position."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How many tensors does HF return in `hidden_states` for Qwen2.5-0.5B, and what is the last one?**

25: the embedding output plus one per layer; the last has the final RMSNorm applied.

**Q: Why compare in float32 rather than bfloat16?**

BF16 has only ~3 significant digits, so harmless differences in operation order produce visible noise that hides real bugs. float32 makes correct implementations agree to ~1e-5 per layer, so any bug stands out.

**Q: Your logits differ by ~0.3 from layer 0 onwards, but the tiny-config tests all passed. What's a likely cause?**

Something only the real config exercises: rope_theta (1e6 vs a tiny-config value), 14 heads with 2 KV heads (group 7 vs 2), or rms_norm_eps. Re-run the module tests with the real config's dimensions and random weights.

**Q: With atol = 1e-3 and rtol = 1e-3, is a logit of 25.000 vs 25.020 close?**

Allowed difference = 1e-3 + 1e-3 × 25.02 ≈ 0.026. The difference is 0.020, so yes.

**Q: [Interview] Your reimplementation's outputs don't match the reference. How do you debug it?**

Remove noise first (float32, CPU, eager reference, same inputs), then bisect: compare intermediate activations (embedding output, then each layer's output) and find the first point of divergence; zoom into that layer's sub-modules. Typical culprits are positional encoding layout or offsets, normalization epsilon or dtype order, attention scaling and masking, and weight loading or tying.

Needs: A-W3-D3 (the full model)

Unblocks: A-W3-D5 (greedy generation on top of correct logits)

## A-W3-D5: Generating text, and a model runner for the engine

Week 3, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Generate text with your own model token for token like Hugging Face, and wrap it as a `ModelRunner` so B's engine and C's server can use it.

### Before you start

- The layer-by-layer comparison is merged.
- C needs this today: open the PR early.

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
git switch -c a/w3d5-work
```

You should see:

```
Switched to a new branch 'a/w3d5-work'
```

### Step 1: Understand the idea (7 min)

**Greedy search.** At each step, take the single most likely next token: `argmax(logits[-1])`. It's deterministic, so it's the right tool for checking correctness. (It also tends to repeat itself on long outputs; Week 4 adds sampling.)

**The loop, without a cache:**

```
ids = prompt_ids
for _ in range(max_new_tokens):
    logits = model(ids, arange(len(ids)))     # the WHOLE sequence, every step
    nxt = logits[-1].argmax()
    if nxt in {151645, 151643}: break         # <|im_end|>, <|endoftext|>
    ids = cat(ids, nxt)
```

Each step recomputes all previous tokens, which is wasteful, but it's correct and simple, and it's the baseline the KV cache must beat next week. With a 30-token prompt and 64 new tokens, the last step processes 93 tokens to produce 1.

**Matching HF.** `model.generate(ids, max_new_tokens=32, do_sample=False)` is HF's greedy decoding. Remember Qwen2.5-Instruct's `generation_config.json` defaults to sampling (temperature 0.7, top-p 0.8, top-k 20) and a repetition penalty of 1.1; you must pass `do_sample=False` *and* `repetition_penalty=1.0`, or HF won't be doing plain greedy and the comparison is meaningless.

**A ModelRunner for the engine.** Track B's engine calls `runner.execute(sched) -> list[int]`: one new token per sequence. `NoCacheRunner` implements it by running the full forward pass for each sequence in `sched.seqs` (on `seq.all_token_ids`) and taking the argmax. One sequence at a time is fine today; Week 5 replaces it with a batched, cached runner behind the same interface. That's the point of the protocol: B's engine and C's server don't change when A's runner gets faster.

**Text out.** Decode the generated ids with the tokenizer (`skip_special_tokens=True`) and you should get a sensible answer to the chat prompt.

### Step 2: Read (7 min)

Read: [How to generate text: using different decoding methods for language generation with Transformers](https://huggingface.co/blog/how-to-generate) by Patrick von Platen (Hugging Face blog) (article, checked 2026-11-29)

Sections "Introduction" and "Greedy Search" (stop at "Beam search").

Look for:

- The auto-regressive factorization of the probability of a sequence.
- The greedy-search tree example: why it can miss a higher-probability sequence.
- The repetition problem shown in the example output.

### Step 3: Write the code (16 min)

#### File 1 of 2 (new file): `folio/model/generate.py`

The generation loop, the slow way: no KV cache yet.

**1. Imports and end tokens** (lines 1–9)

```python
"""Greedy generation with Folio's own model: no KV cache yet, so every step reruns everything."""

from __future__ import annotations

import torch

from folio.model.qwen2 import Qwen2ForCausalLM

EOS_IDS = frozenset({151645, 151643})
```

- Generation stops at either end-of-sequence token.

**2. `greedy_generate`** (lines 12–31)

```python
@torch.no_grad()
def greedy_generate(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: frozenset[int] = EOS_IDS,
) -> list[int]:
    """Append the most likely next token until EOS or max_new_tokens. Returns the new tokens."""
    device = model.model.embed_tokens.weight.device
    ids = list(prompt_ids)
    new: list[int] = []
    for _ in range(max_new_tokens):
        tensor = torch.tensor(ids, device=device)
        logits = model(tensor, torch.arange(len(ids), device=device))  # the whole sequence again
        token = int(logits[-1].argmax())  # only the last position predicts the next token
        if token in eos_ids:
            break
        ids.append(token)
        new.append(token)
    return new
```

- `@torch.no_grad()` on the function turns off gradient tracking for everything inside it.
- Each loop runs the **whole** sequence through the model again; only the last position's scores matter. That's why it gets slower as text grows, and why Week 4's KV cache matters.
- `argmax` picks the highest score: greedy decoding.

#### File 2 of 2 (new file): `folio/model/runner.py`

A `ModelRunner` (the protocol from Week 1) that B's engine can call.

**1. Imports** (lines 1–8)

```python
"""Model runners: they implement folio.interfaces.ModelRunner for B's engine."""

from __future__ import annotations

import torch

from folio.interfaces import SchedulerOutput
from folio.model.qwen2 import Qwen2ForCausalLM
```

- It needs the scheduler's output type and the model.

**2. `NoCacheRunner`** (lines 11–26)

```python
class NoCacheRunner:
    """Recomputes each sequence from scratch every step. Correct but slow: Week 4's baseline."""

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.device = model.model.embed_tokens.weight.device

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        """One greedy token per scheduled sequence, one sequence at a time."""
        tokens = []
        for seq in sched.seqs:
            ids = torch.tensor(seq.all_token_ids, device=self.device)
            logits = self.model(ids, torch.arange(len(ids), device=self.device))
            tokens.append(int(logits[-1].argmax()))
        return tokens
```

- `execute` receives the sequences the scheduler picked and returns one new token for each.
- It processes them one at a time, recomputing each from scratch. Correct, slow, and a baseline for Week 4.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/model/test_generate.py`

The runner works in the engine, EOS stops generation, and our text equals Hugging Face's token for token.

**1. A tiny model** (lines 1–20)

```python
from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.interfaces import ModelRunner, SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, greedy_generate
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import NoCacheRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- Random weights are enough to test the plumbing.

**2. Plugged into B's engine** (lines 23–34)

```python
def test_runner_in_engine():
    runner = NoCacheRunner(tiny_model())
    assert isinstance(runner, ModelRunner)
    engine = LLMEngine(runner)
    engine.add_request("a", [1, 2, 3], SamplingParams(temperature=0, max_tokens=3))
    engine.add_request("b", [4, 5], SamplingParams(temperature=0, max_tokens=3))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    for rid in "ab":
        assert engine.seqs[rid].num_output_tokens == 3
    assert {o.finish_reason for o in outputs if o.finished} == {"length"}
```

- Two requests through `LLMEngine` with the real (tiny) model: each produces exactly 3 tokens.

**3. Stopping** (lines 37–41)

```python
def test_stops_at_eos():
    model = tiny_model()
    with torch.no_grad():
        model.model.embed_tokens.weight.zero_()  # every score becomes 0, so argmax is token 0
    assert greedy_generate(model, [1, 2], max_new_tokens=5, eos_ids=frozenset({0})) == []
```

- Zeroing the embedding table makes every score 0, so argmax is always token 0; with 0 as the end token, nothing is generated.

**4. Token for token like Hugging Face** (lines 44–63)

```python
@pytest.mark.model
@pytest.mark.parametrize("question", ["What is a KV cache?", "Name three prime numbers."])
def test_greedy_matches_hf(question):
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)
    text = tok.apply_chat_template(
        [{"role": "user", "content": question}], tokenize=False, add_generation_prompt=True
    )
    prompt = tok.encode(text)
    ref = AutoModelForCausalLM.from_pretrained(MODEL_DIR, dtype=torch.float32).eval()
    with torch.no_grad():
        # Qwen's generation_config adds a repetition penalty even in greedy mode: switch it off.
        hf = ref.generate(
            torch.tensor([prompt]), max_new_tokens=32, do_sample=False, repetition_penalty=1.0
        )
    expected = [t for t in hf[0, len(prompt) :].tolist() if t not in EOS_IDS]
    assert greedy_generate(Qwen2ForCausalLM.from_pretrained(MODEL_DIR), prompt, 32) == expected
```

- Qwen's `generation_config.json` adds a repetition penalty even in greedy mode, so it's switched off with `repetition_penalty=1.0`.
- Hugging Face includes the end token in its output; we don't, so it's filtered out before comparing.

**1. Run today's tests**

The two `model` tests take about 30 seconds.

```bash
pytest tests/model/test_generate.py -q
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

In `notes/a/W3D5.md`: how many forward passes `greedy_generate` makes for 32 new tokens, and how many tokens each processes.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/generate.py
  folio/model/runner.py
  notes/a/W3D5.md
  tests/model/test_generate.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/generate.py folio/model/runner.py notes/a/W3D5.md tests/model/test_generate.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add greedy generation and a no-cache runner for the engine"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w3d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add greedy generation and a no-cache runner for the engine (A-W3-D5)" --body "Adds greedy_generate (matches HF greedy token for token on two prompts) and NoCacheRunner, a ModelRunner for the engine."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

Tell C this is ready: today's server work uses it. Then merge when approved.

### Step 6: Check yourself

**Q: Which two generate() arguments make HF's Qwen2.5-Instruct decode plain greedy?**

`do_sample=False` and `repetition_penalty=1.0` (the model's generation_config otherwise samples and applies a 1.1 repetition penalty).

**Q: Why build a runner that implements B's ModelRunner protocol now, if it's slow?**

It lets B and C integrate the real model today without waiting for the fast version. When the cached, batched runner arrives (Week 5), it replaces NoCacheRunner behind the same interface with no engine or server changes.

**Q: What breaks if positions restart at 0 for each newly appended token in the no-cache loop?**

Nothing yet: the no-cache loop recomputes the whole sequence with positions 0…n−1 every step. It breaks next week with the KV cache, where the new token must use position n. Getting this right is A-W4-D3's job.

**Q: Prompt 30 tokens, 64 new tokens, no cache: how many token-positions are processed in total?**

Sum of 30 + k for k = 0 … 63 = 64 × 30 + 2,016 = 3,936, versus 30 + 63 = 93 with a KV cache.

**Q: [Interview] What is greedy decoding, and what are its weaknesses?**

At each step pick the argmax token. It's deterministic and cheap, and ideal for correctness checks, but it can miss higher-probability sequences that start with a less likely token, and it tends to produce repetitive, bland text on open-ended prompts. Sampling with temperature, top-k or top-p (or beam search for closed tasks) addresses that.

Needs: A-W3-D4 (logits match HF)

Unblocks: C-W3-D5 (the real model streams through the API with NoCacheRunner), A-W4-D2 (the KV cache replaces full recomputation)

## A-W3-D6: Integration: your own model through the API, tag v0.3

Week 3, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model.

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

Read: [Pro Git, 3.6 Git Branching: Rebasing](https://git-scm.com/book/en/v2/Git-Branching-Rebasing) by Scott Chacon and Ben Straub (git-scm.com) (docs, checked 2026-11-29)

Sections "The Basic Rebase", "The Perils of Rebasing" and "Rebase vs. Merge". Skip "More Interesting Rebases" and "Rebase When You Rebase".

Look for:

- What `git rebase main` does to your branch's commits.
- The one rule: don't rebase commits others have based work on.
- Why the team uses squash-merge and linear history on main.

### Step 2: Merge the week and test it together (20 min)

**Week 3 milestone:** A's model matches Hugging Face token for token; B's static batching works with pinned numbers; C's server streams the real model's answers through the OpenAI API.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's runner and B's detokenizer before C's real-model server.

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

- **A:** the full model, the layer-by-layer comparison with Hugging Face (show the table), and greedy generation matching token for token.
- **B:** why batching works (show your table), static batching's wasted slots, the packed input format, and the detokenizer.
- **C:** the async bridge (one owner, `to_thread`), the lifespan, the ShareGPT loader, and a live demo: your own model answering through the API.

### Step 4: Review a teammate's work (10 min)

A reviews C's real-model server PR, B reviews A's runner PR, C reviews B's detokenizer PR.

### Step 5: Check yourself

**Q: Which three tracks' code runs when a chat request hits the real-model server?**

C (API, bridge), B (engine, scheduler, detokenizer, stop checks) and A (Qwen2 model and NoCacheRunner).

**Q: Why is rebasing a shared branch dangerous, but rebasing your own feature branch fine?**

Rebasing rewrites commits. If others built on the old commits, their history no longer matches and they must untangle it. Your own unpublished (or solo) feature branch has no dependants, so rewriting it before merging is safe.

**Q: What would make this week's integration fail even though every track's own tests pass?**

Mismatched assumptions at the interfaces: e.g. the runner returning tokens in a different order than sched.seqs, the engine expecting a tokenizer method C's code doesn't pass, or C's code expecting RequestOutput fields B doesn't set. The integration run catches these.

**Q: Why is the real-model server so slow this week, and which day fixes it?**

No KV cache: every token recomputes the whole sequence. A-W4-D2 to D4 add the cache; Week 5 adds batching in the real runner.

Needs: A-W3-D5 (NoCacheRunner), B-W3-D5 (static batching), C-W3-D5 (real model via the API)

Unblocks: A-W4-D1 (Week 4 starts from v0.3)
