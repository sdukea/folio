# Track A, week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Days: A-W2-D1 Reading Qwen's code: the config and the weight loader, A-W2-D2 Token embedding and RMSNorm, A-W2-D3 RoPE I: rotation speeds and the cos/sin table, A-W2-D4 RoPE II: rotating queries and keys, A-W2-D5 Grouped-query attention: projections, shared heads and the mask, A-W2-D6 Integration: merge the week, demo the stream, tag v0.2

## A-W2-D1: Reading Qwen's code: the config and the weight loader

Week 2, day 1 · Must · learn 22 min, build 36 min

**Today's goal:** Turn `config.json` into a `ModelConfig`, list every weight the model needs, and load the real weights from disk.

### Before you start

- Week 1 is merged and tagged v0.1.
- The weights are downloaded (`bash scripts/download_data.sh --model`).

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
git switch -c a/w2d1-work
```

You should see:

```
Switched to a new branch 'a/w2d1-work'
```

### Step 1: Understand the idea (7 min)

**Why read the reference first.** For the next three weeks, "correct" means "produces the same numbers as Hugging Face's `modeling_qwen2.py`". Reading it now tells you the exact order of operations you must reproduce, including details that are easy to get wrong: biases on q/k/v but not o_proj, RMSNorm computed in float32, the residual adds, and the final norm before the tied output.

**The structure you'll find:**

```
Qwen2ForCausalLM
└── model: Qwen2Model
    ├── embed_tokens        [151,936, 896]
    ├── layers × 24: Qwen2DecoderLayer
    │   ├── input_layernorm            RMSNorm(896)
    │   ├── self_attn: Qwen2Attention  q/k/v (with bias), o_proj
    │   ├── post_attention_layernorm   RMSNorm(896)
    │   └── mlp: Qwen2MLP              gate, up, down
    ├── norm                RMSNorm(896)
    └── rotary_emb          (computes cos/sin; no weights)
lm_head → tied to embed_tokens
```

**Config.** `config.json` lists what we need, but not `head_dim`: it's derived as hidden_size ÷ num_attention_heads = 64. Your `ModelConfig` dataclass holds the fields and computes `head_dim` and `num_kv_groups` (14 ÷ 2 = 7).

**Weights.** The checkpoint is one safetensors file: a small JSON header (names, shapes, dtypes, byte offsets) followed by raw tensor bytes. `safetensors.torch.load_file` reads it into a `dict[str, Tensor]` without running any code from the file, unlike Python pickles. The 290 names are exactly the module paths above (`model.layers.0.self_attn.q_proj.weight`, …). If Folio names its modules the same way, loading is a single `load_state_dict` call.

**A tiny model for CI.** CI can't download the real checkpoint on every PR. So you also write `tiny_config()` (2 layers, hidden 64, 4 query heads, 2 KV heads, vocab 256) and `random_weights(cfg)` producing the same *names* with smaller shapes. Every layer test runs on the tiny model in milliseconds; only tests marked `model` use the real weights.

**Dtypes.** The checkpoint is BF16. Equivalence tests convert to float32 on CPU, so differences come from your code, not from rounding.

### Step 2: Read (15 min)

Read: [transformers: models/qwen2/modeling_qwen2.py](https://github.com/huggingface/transformers/blob/518453161921c2e908a64913949dbaaafba64e3e/src/transformers/models/qwen2/modeling_qwen2.py#L251-L473) by Hugging Face (GitHub) (code, checked 2026-11-29)

At commit 5184531: `Qwen2DecoderLayer` (lines 251–294), `Qwen2Model` (lines 314–398) and `Qwen2ForCausalLM` (lines 400–473). Skim `Qwen2MLP` (35–49) and `Qwen2RMSNorm` (231–249).

Look for:

- `Qwen2DecoderLayer.forward`: residual → norm → attention → add; residual → norm → MLP → add.
- `Qwen2Model.forward`: embedding lookup, rotary cos/sin computed once and passed to every layer, final norm.
- `Qwen2ForCausalLM`: where `lm_head` is applied and how only the last positions' logits can be kept.
- Which arguments exist only for training or caching, and can be ignored.

### Step 3: Write the code (20 min)

#### File 1 of 2 (new file): `folio/model/config.py`

The model's settings as a typed object, so code writes `cfg.hidden_size` instead of `cfg["hidden_size"]` and typos fail early.

**1. Imports** (lines 1–7)

```python
"""Qwen2 model settings, read from config.json."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
```

- `json` reads the file, `dataclass` builds the class, `Path` handles file paths.

**2. The nine fields** (lines 10–22)

```python
@dataclass(frozen=True)
class ModelConfig:
    """The numbers that decide every tensor's shape."""

    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    rope_theta: float
    rms_norm_eps: float
    tie_word_embeddings: bool
```

- Exactly the nine settings the model's shapes depend on. `frozen=True` because the model's shape never changes after loading.
- `rms_norm_eps` is the tiny number RMSNorm adds to avoid dividing by zero (tomorrow).

**3. Two derived numbers** (lines 24–32)

```python
    @property
    def head_dim(self) -> int:
        """Numbers per attention head: 896 / 14 = 64 for Qwen2.5-0.5B."""
        return self.hidden_size // self.num_attention_heads

    @property
    def num_kv_groups(self) -> int:
        """Query heads that share each key/value head: 14 / 2 = 7."""
        return self.num_attention_heads // self.num_key_value_heads
```

- `head_dim` = 896 ÷ 14 = **64** numbers per head.
- `num_kv_groups` = 14 ÷ 2 = **7** query heads per key/value head.

**4. `from_json`: read a Hugging Face config** (lines 34–38)

```python
    @classmethod
    def from_json(cls, path: str | Path) -> ModelConfig:
        """Read the fields we need from a Hugging Face config.json, ignoring the rest."""
        raw = json.loads(Path(path).read_text())
        return cls(**{name: raw[name] for name in cls.__dataclass_fields__})
```

- A `@classmethod` is called on the class itself: `ModelConfig.from_json(path)`. `cls` is the class.
- `cls.__dataclass_fields__` lists the nine field names; the dict comprehension picks just those from the JSON, ignoring the dozens of other settings in `config.json`.
- `cls(**{...})` passes them as keyword arguments.

**5. `tiny_config`: a miniature model for tests** (lines 41–53)

```python
def tiny_config() -> ModelConfig:
    """A miniature Qwen2 with the same structure, small enough for fast CPU tests."""
    return ModelConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        rope_theta=1_000_000.0,
        rms_norm_eps=1e-6,
        tie_word_embeddings=True,
    )
```

- Same structure as Qwen (grouped heads, tied embeddings, same RoPE settings), but tiny: 2 layers, hidden size 64, 4 query heads sharing 2 KV heads (head_dim 16).
- Tests run in milliseconds on any laptop and in CI, without the 988 MB weights.

#### File 2 of 2 (new file): `folio/model/loader.py`

Knows every weight's name and shape, makes random weights for tests, and loads the real file.

**1. Imports** (lines 1–10)

```python
"""Load Qwen2 weights, or make small random ones for tests."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file

from folio.model.config import ModelConfig
```

- `load_file` from `safetensors.torch` reads a `.safetensors` file straight into PyTorch tensors.

**2. `expected_shapes`: the model's blueprint** (lines 13–33)

```python
def expected_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    """Name -> shape of every tensor a checkpoint for `cfg` must contain."""
    h, i = cfg.hidden_size, cfg.intermediate_size
    q = cfg.num_attention_heads * cfg.head_dim
    kv = cfg.num_key_value_heads * cfg.head_dim
    shapes = {"model.embed_tokens.weight": (cfg.vocab_size, h), "model.norm.weight": (h,)}
    for n in range(cfg.num_hidden_layers):
        p = f"model.layers.{n}."
        shapes[p + "input_layernorm.weight"] = (h,)
        shapes[p + "self_attn.q_proj.weight"] = (q, h)
        shapes[p + "self_attn.q_proj.bias"] = (q,)
        shapes[p + "self_attn.k_proj.weight"] = (kv, h)
        shapes[p + "self_attn.k_proj.bias"] = (kv,)
        shapes[p + "self_attn.v_proj.weight"] = (kv, h)
        shapes[p + "self_attn.v_proj.bias"] = (kv,)
        shapes[p + "self_attn.o_proj.weight"] = (h, q)
        shapes[p + "post_attention_layernorm.weight"] = (h,)
        shapes[p + "mlp.gate_proj.weight"] = (i, h)
        shapes[p + "mlp.up_proj.weight"] = (i, h)
        shapes[p + "mlp.down_proj.weight"] = (h, i)
    return shapes
```

- Short names keep it readable: `h` = hidden size (896), `i` = MLP size (4,864), `q` = 14 × 64 = 896, `kv` = 2 × 64 = 128.
- Starts with the two tensors outside the layers, then loops over the layers. `f"model.layers.{n}."` builds the exact names Hugging Face uses, such as `model.layers.0.self_attn.q_proj.weight`.
- Shapes are `[out, in]`, as PyTorch stores linear layers. Q, K and V have biases; `o_proj` doesn't.
- For Qwen this returns 290 entries, matching your Week 1 checkpoint inspection.

**3. `random_weights`: fake weights with real names** (lines 36–45)

```python
def random_weights(cfg: ModelConfig, seed: int = 0) -> dict[str, torch.Tensor]:
    """Small random weights with the real names and shapes. Norm weights start at 1."""
    gen = torch.Generator().manual_seed(seed)
    weights = {}
    for name, shape in expected_shapes(cfg).items():
        if name.endswith("norm.weight"):
            weights[name] = torch.ones(shape)
        else:
            weights[name] = torch.randn(shape, generator=gen) * 0.02
    return weights
```

- Norm weights start at 1 (so a norm changes nothing yet); everything else is random noise scaled by 0.02, small like real weights.
- A seeded `Generator` gives the same weights every run, so tests are repeatable.

**4. `load_weights`: the real thing** (lines 48–53)

```python
def load_weights(
    model_dir: str | Path, dtype: torch.dtype = torch.float32
) -> dict[str, torch.Tensor]:
    """Read model.safetensors into a name -> tensor dict, converted to `dtype`."""
    raw = load_file(Path(model_dir) / "model.safetensors")
    return {name: t.to(dtype) for name, t in raw.items()}
```

- Reads all 290 tensors. They're stored in bfloat16; `.to(dtype)` converts them, float32 by default, the safest choice for checking our maths against Hugging Face.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/model/test_loader.py`

Checks the config, the blueprint and the real checkpoint agree.

**1. Setup** (lines 1–12)

```python
import math
from pathlib import Path

import pytest

from folio.model.config import ModelConfig, tiny_config
from folio.model.loader import expected_shapes, load_weights, random_weights

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
needs_config = pytest.mark.skipif(
    not (MODEL_DIR / "config.json").exists(), reason="run scripts/download_data.sh first"
)
```

- `needs_config` is a reusable marker: `skipif` skips a test when the condition is true, here when the config file hasn't been downloaded (as on CI).

**2. The derived numbers** (lines 15–19)

```python
@needs_config
def test_qwen_config_derived_fields():
    cfg = ModelConfig.from_json(MODEL_DIR / "config.json")
    assert cfg.hidden_size == 896 and cfg.num_hidden_layers == 24
    assert cfg.head_dim == 64 and cfg.num_kv_groups == 7
```

- Reads the real `config.json` and checks 896, 24, 64 and 7.

**3. Random weights have the right shapes** (lines 22–29)

```python
def test_random_weights_match_expected_shapes():
    cfg = tiny_config()
    weights = random_weights(cfg)
    expected = expected_shapes(cfg)
    assert len(weights) == 2 * 12 + 2
    assert weights.keys() == expected.keys()
    for name, tensor in weights.items():
        assert tuple(tensor.shape) == expected[name], name
```

- The tiny model has 2 layers × 12 tensors + 2 = 26.
- `weights.keys() == expected.keys()` checks no name is missing or extra.

**4. The real checkpoint matches the blueprint** (lines 32–41)

```python
@pytest.mark.model
def test_real_checkpoint_matches_expected_shapes():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    cfg = ModelConfig.from_json(MODEL_DIR / "config.json")
    weights = load_weights(MODEL_DIR)
    expected = expected_shapes(cfg)
    assert len(weights) == 290
    assert {k: tuple(v.shape) for k, v in weights.items()} == expected
    assert sum(math.prod(s) for s in expected.values()) == 494_032_768
```

- Marked `model`: CI skips it. Compares all 290 names and shapes in one dictionary comparison, then the total of 494,032,768.

**1. Run today's tests**

Includes the `model` test, since you have the weights.

```bash
pytest tests/model/test_loader.py -q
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

In `notes/a/W2D1.md`: the nine config fields and which tensor shapes each one controls.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/config.py
  folio/model/loader.py
  notes/a/W2D1.md
  tests/model/test_loader.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/config.py folio/model/loader.py notes/a/W2D1.md tests/model/test_loader.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add ModelConfig and the weight loader"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w2d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add ModelConfig and the weight loader (A-W2-D1)" --body "Adds ModelConfig (from_json, head_dim, num_kv_groups, tiny_config) and the loader (expected_shapes, random_weights, load_weights), tested against the real 290-tensor checkpoint."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which projections in a Qwen2 layer have a bias?**

q_proj, k_proj and v_proj. o_proj and the three MLP projections don't.

**Q: Why build a tiny random-weight model instead of testing every layer with the real checkpoint?**

CI runs on every PR without the 988 MB download, and tests finish in milliseconds. The tiny model has the same names and the same ratios (several query heads per KV head), so it exercises the same code paths. Correctness against real numbers is checked separately by the nightly `model` tests.

**Q: What breaks if your module names differ from HF's (e.g. `attn.q` instead of `self_attn.q_proj`)?**

`load_state_dict` fails with missing and unexpected keys, or you'd need a hand-written name mapping that can silently pair the wrong tensors (e.g. swap k and v of the same shape).

**Q: How many tensors does the tiny 2-layer config produce?**

12 per layer × 2 + embedding + final norm = 26.

**Q: [Interview] Why is safetensors preferred over pickle-based PyTorch checkpoints?**

A pickle can execute arbitrary code when loaded, so a malicious checkpoint is a security risk. Safetensors is a plain header plus raw tensor bytes: loading can't run code, it's fast (memory-mappable), and the header lets tools read names and shapes without loading the data.

Needs: A-W1-D2 (checkpoint inspection)

Unblocks: A-W2-D2 (layers load their weights through this), A-W2-D3 (RoPE reads rope_theta and head_dim from ModelConfig)

## A-W2-D2: Token embedding and RMSNorm

Week 2, day 2 · Must · learn 23 min, build 34 min

**Today's goal:** Write the embedding lookup and RMSNorm, and prove RMSNorm matches Hugging Face's bit for bit.

### Before you start

- Yesterday's config and loader are merged.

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
git switch -c a/w2d2-work
```

You should see:

```
Switched to a new branch 'a/w2d2-work'
```

### Step 1: Understand the idea (7 min)

**Embedding.** The simplest layer: `x = W_embed[input_ids]`. With input ids of shape `[T]` and a table of shape `[151,936, 896]`, the result is `[T, 896]`. There's no arithmetic, just row selection, which is why Folio can pack many sequences' tokens into one long `[T]` vector later.

**Why normalize at all.** Each layer adds its output onto the residual stream. Over 24 layers the vectors' sizes drift, and large or tiny values make the next layer's matrix multiplications badly scaled. A normalization layer rescales each token's vector before it enters attention or the MLP.

**RMSNorm, precisely.** For one token's vector *x* with 896 entries:

```
rms(x) = sqrt( mean(x²) + eps )          eps = 1e-6 (rms_norm_eps)
y      = weight * ( x / rms(x) )          weight: 896 learned numbers
```

Unlike LayerNorm, RMSNorm doesn't subtract the mean and has no bias: one fewer reduction, nearly the same benefit. Worked example with 4 numbers, x = [1, 2, 3, 4]: mean(x²) = 30 / 4 = 7.5, rms ≈ 2.7386, x / rms ≈ [0.365, 0.730, 1.095, 1.461].

**The detail that breaks equivalence.** Hugging Face's `Qwen2RMSNorm` converts the input to **float32**, normalizes, converts back to the input dtype, *then* multiplies by the weight. In BF16, squaring and averaging 896 values loses precision; doing it in float32 avoids that. Your implementation must follow the same order, or BF16/FP16 runs will drift from the reference.

**Where it is in Folio.** `folio/model/layers.py` holds `RMSNorm(hidden_size, eps)` as an `nn.Module` with a `weight` parameter, named so that `model.layers.N.input_layernorm.weight` loads directly. The same class is used for `post_attention_layernorm` and the final `model.norm`.

### Step 2: Read (16 min)

Read: [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) by Umar Jamil (YouTube) (video, checked 2026-11-29)

00:08:52–00:24:31: chapter "Normalization & RMSNorm". Stop at "Rotary Positional Embeddings" (00:24:31).

Look for:

- Why normalization helps (internal covariate shift) and LayerNorm's two statistics.
- The RMSNorm paper's claim: re-centering (mean subtraction) isn't needed, only re-scaling.
- The formula on screen, including the learned gain (weight) and epsilon.

### Step 3: Write the code (14 min)

#### File 1 of 1 (new file): `folio/model/layers.py`

The model's small building blocks. Today: the first two.

**1. Imports** (lines 1–6)

```python
"""Building blocks of the Qwen2 forward pass."""

from __future__ import annotations

import torch
from torch import nn
```

- `nn` is PyTorch's neural-network module: `nn.Module` is the base for layers, `nn.Parameter` marks a tensor as a weight.

**2. `embed`: ids to vectors** (lines 9–11)

```python
def embed(input_ids: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Look up one row of the embedding table per token: int64 [T] -> [T, hidden]."""
    return weight[input_ids]
```

- Indexing a `[151936, 896]` table with a tensor of ids returns those rows: ids `[9707, 11]` give a `[2, 896]` tensor. That's the whole embedding layer.

**3. `RMSNorm`: the setup** (lines 14–20)

```python
class RMSNorm(nn.Module):
    """Root-mean-square normalization, in the exact order Hugging Face's Qwen2RMSNorm uses."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
```

- `super().__init__()` sets up PyTorch's module machinery; always the first line.
- `self.weight` is one learned scale per number (896 of them), starting at 1. Wrapping it in `nn.Parameter` makes it show up in `state_dict()`, so real weights can be loaded into it.

**4. `forward`: the calculation** (lines 22–27)

```python
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: [..., hidden]. Normalize in float32, cast back, then scale by the weight."""
        in_dtype = x.dtype
        x32 = x.to(torch.float32)
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x32.to(in_dtype)
```

- RMS = square root of the mean of the squares. Dividing by it makes every token's vector a similar size, which keeps 24 layers of maths stable.
- `x.pow(2).mean(-1, keepdim=True)` averages over the last dimension; `keepdim` keeps a size-1 dimension so the result divides each row.
- `torch.rsqrt` is 1 ÷ √x in one step. `self.eps` (10⁻⁶) avoids dividing by zero.
- The work happens in float32 even if the input is bfloat16, then is cast back before the weight multiply. This **exact order** matches Hugging Face, which is why our output can be identical, not just close.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_layers.py`

A hand-checked example, an exact match against Hugging Face, and the embedding lookup.

**1. Imports** (lines 1–5)

```python
import pytest
import torch
from transformers.models.qwen2.modeling_qwen2 import Qwen2RMSNorm

from folio.model.layers import RMSNorm, embed
```

- `Qwen2RMSNorm` is Hugging Face's own implementation: our answer key.

**2. An example you can check by hand** (lines 8–11)

```python
def test_rmsnorm_worked_example():
    out = RMSNorm(4)(torch.tensor([1.0, 2.0, 3.0, 4.0]))
    expected = torch.tensor([0.3651, 0.7303, 1.0954, 1.4606])
    torch.testing.assert_close(out, expected, atol=1e-4, rtol=0)
```

- For [1, 2, 3, 4]: mean of squares = (1+4+9+16) ÷ 4 = 7.5, √7.5 ≈ 2.7386, so the output is each number ÷ 2.7386.

**3. Identical to Hugging Face, in two precisions** (lines 14–24)

```python
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_rmsnorm_matches_hf(dtype):
    torch.manual_seed(0)
    ours, ref = RMSNorm(896), Qwen2RMSNorm(896, eps=1e-6)
    weight = torch.randn(896)
    ours.weight.data.copy_(weight)
    ref.weight.data.copy_(weight)
    ours, ref = ours.to(dtype), ref.to(dtype)  # like the real model: weights in the same dtype
    x = torch.randn(7, 896, dtype=dtype) * 3
    with torch.no_grad():
        assert torch.equal(ours(x), ref(x))
```

- Both modules get the same random weight, then both are converted to the test's dtype, like the real model.
- `torch.no_grad()` turns off gradient tracking: we're only running the layer, not training.
- `torch.equal` demands **exactly** the same bits. It passes because the operations happen in the same order.

**4. Embedding picks rows** (lines 27–30)

```python
def test_embed_selects_rows():
    weight = torch.arange(12.0).reshape(4, 3)
    out = embed(torch.tensor([2, 0]), weight)
    assert torch.equal(out, torch.tensor([[6.0, 7.0, 8.0], [0.0, 1.0, 2.0]]))
```

- `torch.arange(12.0).reshape(4, 3)` is a small table [[0,1,2], [3,4,5], ...]; ids [2, 0] must give rows 2 and 0.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_layers.py -q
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

In `notes/a/W2D2.md`: why RMSNorm computes in float32, and why matching Hugging Face's order of operations makes the outputs identical.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/layers.py
  notes/a/W2D2.md
  tests/model/test_layers.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/layers.py notes/a/W2D2.md tests/model/test_layers.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add token embedding and RMSNorm"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w2d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add token embedding and RMSNorm (A-W2-D2)" --body "Adds embed and RMSNorm (float32 internally, HF's exact operation order); RMSNorm is bit-identical to Qwen2RMSNorm in float32 and bfloat16."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What two things does LayerNorm compute that RMSNorm skips?**

The mean subtraction (re-centering) and a learned bias. RMSNorm only divides by the root-mean-square and multiplies by a learned weight.

**Q: Why does HF compute RMSNorm in float32 even when the model runs in bfloat16?**

Squaring 896 values and averaging them in bfloat16 (8 bits of mantissa) loses a lot of precision and can over- or underflow. float32 keeps the statistic accurate; only the result is cast back.

**Q: What breaks if you forget eps?**

A vector of all zeros (or tiny values) divides by zero or by a number close to it, producing inf/NaN that then poison every later layer.

**Q: How many RMSNorm layers does Qwen2.5-0.5B have?**

2 per layer × 24 + 1 final = 49.

**Q: [Interview] What's the difference between LayerNorm and RMSNorm, and why do recent LLMs use RMSNorm?**

LayerNorm subtracts the mean and divides by the standard deviation, then applies a learned scale and bias. RMSNorm only divides by the root-mean-square and applies a learned scale. It's cheaper (one reduction instead of two, no bias) and empirically works as well, so LLaMA, Qwen and most recent models use it.

Needs: A-W2-D1 (ModelConfig (rms_norm_eps) and test weights)

Unblocks: A-W3-D3 (the decoder block uses RMSNorm twice)

## A-W2-D3: RoPE I: rotation speeds and the cos/sin table

Week 2, day 3 · Must · learn 20 min, build 38 min

**Today's goal:** Compute RoPE's rotation speeds and precompute a cos/sin table for every position, matching Hugging Face.

### Before you start

- Your embedding and RMSNorm PR is merged.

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
git switch -c a/w2d3-work
```

You should see:

```
Switched to a new branch 'a/w2d3-work'
```

### Step 1: Understand the idea (7 min)

**Intuition.** Picture a clock hand for every pair of numbers in a query vector. At position 0 the hand is where the model left it. At position 1 it has turned a little, at position 2 a little more. Two tokens that are 5 apart always differ by the same amount of turning, wherever they sit in the text. Attention compares queries and keys with a dot product, and the dot product of two rotated vectors depends only on the *difference* of their angles. So attention ends up seeing *relative* distance for free.

**Mechanics.** A Qwen2 attention head works on vectors of size head_dim = 64 (896 hidden / 14 heads). RoPE splits those 64 numbers into 32 pairs and gives each pair its own rotation speed ω<sub>i</sub>. Pair 0 spins fast, pair 31 barely moves. Fast pairs tell apart neighbouring tokens; slow pairs tell apart tokens thousands of positions apart.

**The math you need.** For pair *i* (0…31) and position *p*:

```
ω_i   = θ^(−2i / 64)          θ = rope_theta = 1,000,000 for Qwen2.5
angle = p · ω_i
```

With real numbers: ω<sub>0</sub> = 1.0 radian per token (a full turn every 6.3 tokens). ω<sub>1</sub> ≈ 0.649. ω<sub>31</sub> = 10<sup>−5.8125</sup> ≈ 1.54 × 10<sup>−6</sup>, which takes about 4 million tokens to turn once. Qwen uses θ = 1,000,000 instead of the original 10,000 so that its slowest pairs still haven't wrapped around at its 32,768-token context.

**The cache.** The angles never change, so we compute them once. Build `freqs = outer(positions, ω)` with shape `[max_positions, 32]`. Then concatenate it with itself to get `[max_positions, 64]`, and store `cos` and `sin` of that. The concatenation (rather than interleaving) matters: Hugging Face's Qwen2 pairs dimension *j* with dimension *j + 32* (the "rotate_half" layout). The pretrained weights were trained with that pairing, so we must copy it exactly.

**In Folio.** `folio/model/rope.py` holds a `RotaryCache` built once per model from `config.rope_theta` and `head_dim`. At every forward step, attention asks it for the rows matching each token's position. That's why positions are an explicit input to `ModelRunner.forward`: in a batch, every sequence has its own positions.

### Step 2: Read (13 min)

Read: [Rotary Positional Embeddings: Combining Absolute and Relative](https://www.youtube.com/watch?v=o29P0Kpobz0) by Efficient NLP (YouTube) (video, checked 2026-11-26)

00:00–10:38: chapters Introduction, Absolute positional embeddings (1:22), Relative positional embeddings (3:19), Rotary positional embeddings (5:51), Matrix formulation (7:56), Implementation (9:31). Stop at "Experiments and conclusion" (10:38).

Look for:

- Why absolute embeddings (added vectors) don't generalize to unseen positions (1:22–3:19).
- The 2D picture at 5:51: rotating a vector by m·θ, and why the angle between two rotated vectors depends only on the position difference.
- The block-diagonal rotation matrix at 7:56: each pair of dimensions gets its own speed.
- The implementation chapter (9:31): you never build the matrix; you multiply by cos and sin element-wise.

### Step 3: Write the code (18 min)

#### File 1 of 1 (new file): `folio/model/rope.py`

Rotary position embeddings, part 1: the angles. Tomorrow you'll use them to rotate queries and keys.

**1. Imports** (lines 1–5)

```python
"""Rotary position embeddings (RoPE) for Qwen2: rotation speeds and the cos/sin tables."""

from __future__ import annotations

import torch
```

- Only `torch` is needed.

**2. `rope_inv_freq`: how fast each pair spins** (lines 8–13)

```python
def rope_inv_freq(head_dim: int, theta: float) -> torch.Tensor:
    """Rotation speed of each pair of dimensions: theta ** (-2i / head_dim), i = 0 .. d/2 - 1."""
    if head_dim % 2:
        raise ValueError("RoPE rotates pairs of numbers, so head_dim must be even")
    exponents = torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim
    return 1.0 / (theta**exponents)
```

- RoPE treats each head's 64 numbers as 32 pairs and rotates each pair by an angle that grows with the token's position.
- `torch.arange(0, 64, 2)` gives 0, 2, 4, …, 62; dividing by 64 gives exponents from 0 to almost 1.
- Speed = θ^(−exponent) with θ = 1,000,000: the first pair turns 1 radian per position, the last only 0.0000015. Fast pairs tell neighbours apart; slow pairs still change over thousands of tokens.
- `theta**exponents` raises one number to many powers at once.

**3. `RotaryCache`: angles for every position, computed once** (lines 16–34)

```python
class RotaryCache:
    """Precomputed cos/sin for every position, in Hugging Face's "rotate_half" layout.

    Dimension j is paired with dimension j + head_dim/2, so both halves of a row are equal.
    """

    def __init__(
        self, head_dim: int, theta: float, max_positions: int, device: torch.device | None = None
    ) -> None:
        self.head_dim = head_dim
        self.max_positions = max_positions
        inv_freq = rope_inv_freq(head_dim, theta).to(device)
        positions = torch.arange(max_positions, dtype=torch.float32, device=device)
        freqs = torch.outer(
            positions, inv_freq
        )  # [max_positions, head_dim / 2]: angle = pos * speed
        emb = torch.cat([freqs, freqs], dim=-1)  # [max_positions, head_dim]
        self.cos = emb.cos()
        self.sin = emb.sin()
```

- `torch.outer(positions, inv_freq)` multiplies every position by every speed: a `[max_positions, 32]` table of angles.
- `torch.cat([freqs, freqs])` repeats it to 64 columns. Hugging Face pairs number j with number j + 32 (the "rotate half" layout), so both halves need the same angles.
- Computing cos and sin once at start-up means each forward pass only looks them up.

**4. `lookup`** (lines 36–40)

```python
    def lookup(self, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """positions: int64 [num_tokens] -> (cos, sin), each float32 [num_tokens, head_dim]."""
        if positions.max().item() >= self.max_positions:
            raise ValueError("position beyond the RoPE cache; raise max_positions")
        return self.cos[positions], self.sin[positions]
```

- Indexing with a tensor of positions returns those rows. A position beyond the table raises a clear error instead of an index error deep inside PyTorch.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_rope.py`

Pins the speeds, two properties of the table, and an exact comparison with Hugging Face.

**1. Imports and constants** (lines 1–7)

```python
import torch
from transformers import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding

from folio.model.rope import RotaryCache, rope_inv_freq

HEAD_DIM, THETA = 64, 1_000_000.0  # Qwen2.5-0.5B: 896 / 14 heads, rope_theta
```

- `Qwen2RotaryEmbedding` is Hugging Face's version.

**2. The speeds** (lines 10–15)

```python
def test_inv_freq_values():
    f = rope_inv_freq(HEAD_DIM, THETA)
    assert f.shape == (32,) and f.dtype == torch.float32
    assert f[0].item() == 1.0
    torch.testing.assert_close(f[1], torch.tensor(1e6 ** (-1 / 32)), rtol=1e-5, atol=0)
    torch.testing.assert_close(f[31], torch.tensor(1.5399e-6), rtol=1e-4, atol=0)
```

- The first speed is exactly 1; the second is 10⁶^(−1/32) ≈ 0.6494; the last ≈ 1.54 × 10⁻⁶.

**3. Position 0 doesn't rotate** (lines 18–21)

```python
def test_position_zero_is_identity():
    cos, sin = RotaryCache(HEAD_DIM, THETA, max_positions=128).lookup(torch.tensor([0]))
    assert torch.equal(cos, torch.ones(1, HEAD_DIM))
    assert torch.equal(sin, torch.zeros(1, HEAD_DIM))
```

- Angle 0 everywhere: cos = 1 and sin = 0, so the first token's vectors are unchanged.

**4. Both halves match** (lines 24–27)

```python
def test_rotate_half_layout():
    cache = RotaryCache(HEAD_DIM, THETA, max_positions=128)
    assert torch.equal(cache.cos[:, :32], cache.cos[:, 32:])
    assert torch.equal(cache.sin[:, :32], cache.sin[:, 32:])
```

- Checks the `cat([freqs, freqs])` layout.

**5. Matches Hugging Face** (lines 30–39)

```python
def test_matches_hf():
    cfg = Qwen2Config(
        hidden_size=896, num_attention_heads=14, num_key_value_heads=2, rope_theta=THETA
    )
    hf = Qwen2RotaryEmbedding(config=cfg)
    pos = torch.tensor([[0, 1, 5, 100, 2047]])
    hf_cos, hf_sin = hf(torch.zeros(1, 5, HEAD_DIM), pos)  # each [1, 5, 64]
    cos, sin = RotaryCache(HEAD_DIM, THETA, max_positions=2048).lookup(pos[0])
    torch.testing.assert_close(cos, hf_cos[0], atol=1e-6, rtol=0)
    torch.testing.assert_close(sin, hf_sin[0], atol=1e-6, rtol=0)
```

- Builds Hugging Face's rotary module from a config with Qwen's numbers, asks it for 5 positions including 2,047, and compares to 10⁻⁶.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_rope.py -q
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

In `notes/a/W2D3.md`: why RoPE uses many different rotation speeds, with the fastest and slowest speed for Qwen.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/rope.py
  notes/a/W2D3.md
  tests/model/test_rope.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/rope.py notes/a/W2D3.md tests/model/test_rope.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add RoPE rotation speeds and the cos/sin cache"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w2d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add RoPE rotation speeds and the cos/sin cache (A-W2-D3)" --body "Adds rope_inv_freq and RotaryCache (cos/sin tables in HF's rotate_half layout), matching Qwen2RotaryEmbedding to 1e-6."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why does `rope_inv_freq(64, θ)` return 32 values, not 64?**

RoPE rotates *pairs* of dimensions, and each pair needs one speed. 64 dimensions make 32 pairs. The cache duplicates the 32 angles (`cat(freqs, freqs)`) so both members of a pair see the same angle.

**Q: Why does Qwen2.5 use θ = 1,000,000 instead of the original 10,000?**

A larger θ makes the slowest pairs turn more slowly (ω₃₁ ≈ 1.5e-6 instead of ≈ 1.3e-4). Their angles stay unique over long distances, so positions far apart in a 32,768-token context don't alias onto each other.

**Q: What would break if you built the table as interleaved `[f0, f0, f1, f1, …]` instead of `cat(freqs, freqs)`?**

Your pairing would differ from the one the pretrained weights were trained with (HF pairs dimension j with j + 32). The cache would still look plausible, but the rotated q and k would be wrong, logits would stop matching HF, and generated text would degrade. `test_matches_hf` catches it.

**Q: What is the angle of pair 0 at position 100? Of pair 31?**

Pair 0: 100 × 1.0 = 100 rad (about 15.9 full turns). Pair 31: 100 × 1.54e-6 ≈ 1.5e-4 rad, almost no rotation at all.

**Q: [Interview] How does RoPE encode relative position, and why is that better than learned absolute position embeddings?**

RoPE rotates each pair of q and k dimensions by an angle proportional to the token's position. The dot product of a query rotated by mθ and a key rotated by nθ equals the unrotated dot product rotated by (m − n)θ, so attention scores depend on relative distance, not absolute index. Unlike learned absolute embeddings, there's no table to outgrow, nothing is added to the residual stream, and it applies inside every attention layer. Different pairs rotate at geometrically spaced speeds, so the model can resolve both nearby and distant offsets.

Needs: A-W2-D1 (the config loader provides rope_theta and head_dim)

Unblocks: A-W2-D4 (applying the rotation to q and k reads this cache)

## A-W2-D4: RoPE II: rotating queries and keys

Week 2, day 4 · Must · learn 22 min, build 36 min

**Today's goal:** Apply the rotation to queries and keys, and prove the attention score then depends only on the distance between tokens.

### Before you start

- Yesterday's RoPE table is merged.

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
git switch -c a/w2d4-work
```

You should see:

```
Switched to a new branch 'a/w2d4-work'
```

### Step 1: Understand the idea (7 min)

**From the table to the rotation.** For a vector *x* of 64 numbers at position *p*, with the cache rows `cos[p]` and `sin[p]` (each 64 numbers, built as `cat(freqs, freqs)`):

```
rotate_half(x) = cat(−x[32:], x[:32])
x_rot          = x * cos[p] + rotate_half(x) * sin[p]
```

Look at one pair: dimensions *j* and *j + 32* share the angle θ = p·ω_j. The formula gives

```
x_rot[j]      = x[j]·cos θ − x[j+32]·sin θ
x_rot[j+32]   = x[j+32]·cos θ + x[j]·sin θ
```

which is exactly a 2D rotation of the point (x[j], x[j+32]) by θ. All 32 pairs rotate at once, each at its own speed, with two element-wise multiplications. No rotation matrix is ever built.

**Shapes in Folio.** Folio keeps tokens first, because later it packs many sequences into one long row: `q` is `[T, 14, 64]`, `k` is `[T, 2, 64]`, and `cos`/`sin` from `RotaryCache.lookup(positions)` are `[T, 64]`. Insert a head axis, `cos[:, None, :]`, so one row of angles broadcasts over all heads of that token. HF's layout is `[batch, heads, T, 64]` with `unsqueeze_dim=1`; same math, different axes. Your test transposes between the two.

**Only q and k.** Values aren't rotated. Position only needs to influence *which* tokens attend to each other (the q·k scores), not the information passed along.

**The property to test.** Rotations preserve dot products up to the angle difference: if q is rotated for position m and k for position n, then q_rot · k_rot depends only on m − n. So (m, n) = (5, 3) and (12, 10) must give the same score. That test catches most layout bugs on its own.

### Step 2: Read (15 min)

Read: [Rotary Embeddings: A Relative Revolution](https://blog.eleuther.ai/rotary-embeddings/) by EleutherAI blog (Biderman, Black, et al.) (article, checked 2026-11-29)

Sections "What's the Problem?", "What's the Solution?", "Intuition", "Visual Intuition" and "Implementation". Skip "Derivation", "Extension to multiple dimensions" and "Experiments".

Look for:

- "Intuition": rotating by angles proportional to position makes the inner product depend on the offset.
- "Visual Intuition": the 2D picture of a vector rotating as it moves along the sequence.
- "Implementation": rotating pairs with cos/sin instead of a matrix. Compare its pairing with HF's rotate_half.
- Why only queries and keys are rotated.

### Step 3: Write the code (12 min)

#### File 1 of 1 (edit this file): `folio/model/rope.py`

You add two functions at the end of the file.

**1. `rotate_half`: the trick behind the rotation** (lines 43–46)

```python
def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """[..., d] -> [-x2, x1], where x1 and x2 are the first and second halves of the last dim."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)
```

- Splits the last dimension into halves x1 and x2 and returns [−x2, x1].
- Rotating a pair (a, b) by angle θ gives (a·cos θ − b·sin θ, b·cos θ + a·sin θ). Writing it as `x·cos + rotate_half(x)·sin` rotates all 32 pairs at once, with no loop.

**2. `apply_rotary`: rotate queries and keys** (lines 49–56)

```python
def apply_rotary(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Rotate queries [T, Hq, d] and keys [T, Hkv, d] by each token's angles (cos/sin: [T, d])."""
    cos, sin = cos[:, None, :], sin[:, None, :]  # [T, 1, d]: the same angle for every head
    q_rot = q * cos + rotate_half(q) * sin
    k_rot = k * cos + rotate_half(k) * sin
    return q_rot, k_rot
```

- `cos[:, None, :]` adds a heads dimension of size 1: `[T, 1, 64]`. PyTorch then **broadcasts** it over all heads, because every head at a position uses the same angles.
- Only queries and keys are rotated, never values: the rotation exists to make the query·key score position-aware.

### Step 4: Test it (18 min)

#### File 1 of 1 (edit this file): `tests/model/test_rope.py`

You add an import and three tests.

**1. New import** (lines 3–3)

```python
from transformers.models.qwen2.modeling_qwen2 import Qwen2RotaryEmbedding, apply_rotary_pos_emb
```

- Hugging Face's `apply_rotary_pos_emb`.

**2. Import your function** (lines 5–5)

```python
from folio.model.rope import RotaryCache, apply_rotary, rope_inv_freq
```

- `apply_rotary` joins the import.

**3. Matches Hugging Face** (lines 42–53)

```python
def test_apply_rotary_matches_hf():
    torch.manual_seed(0)
    seq_len = 6
    q, k = torch.randn(seq_len, 14, 64), torch.randn(seq_len, 2, 64)
    cos, sin = RotaryCache(64, THETA, 128).lookup(torch.arange(seq_len))
    q_ours, k_ours = apply_rotary(q, k, cos, sin)
    # HF works on [batch, heads, T, d]; ours on [T, heads, d]. Transpose to compare.
    q_hf, k_hf = apply_rotary_pos_emb(
        q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos[None], sin[None]
    )
    torch.testing.assert_close(q_ours, q_hf[0].transpose(0, 1), atol=1e-6, rtol=0)
    torch.testing.assert_close(k_ours, k_hf[0].transpose(0, 1), atol=1e-6, rtol=0)
```

- Hugging Face's tensors are `[batch, heads, T, d]` while ours are `[T, heads, d]`, so `transpose(0, 1)` swaps the first two dimensions and `[None]` adds a batch dimension.

**4. The property that makes RoPE work** (lines 56–81)

```python
def score(q, k, m: int, n: int, cache: RotaryCache) -> torch.Tensor:
    """Attention score between a query at position m and a key at position n."""
    cos_m, sin_m = cache.lookup(torch.tensor([m]))
    cos_n, sin_n = cache.lookup(torch.tensor([n]))
    q_rot, _ = apply_rotary(q, q, cos_m, sin_m)
    k_rot, _ = apply_rotary(k, k, cos_n, sin_n)
    return (q_rot * k_rot).sum()


def test_score_depends_only_on_distance():
    torch.manual_seed(1)
    cache = RotaryCache(64, THETA, 64)
    q, k = torch.randn(1, 1, 64), torch.randn(1, 1, 64)
    torch.testing.assert_close(
        score(q, k, 5, 3, cache), score(q, k, 12, 10, cache), atol=1e-4, rtol=0
    )
    assert not torch.allclose(score(q, k, 5, 3, cache), score(q, k, 5, 0, cache), atol=1e-4)


def test_rotation_preserves_length():
    torch.manual_seed(2)
    cache = RotaryCache(64, THETA, 2048)
    q = torch.randn(3, 14, 64)
    cos, sin = cache.lookup(torch.tensor([0, 7, 1000]))
    q_rot, _ = apply_rotary(q, q[:, :2], cos, sin)
    torch.testing.assert_close(q_rot.norm(dim=-1), q.norm(dim=-1), atol=1e-5, rtol=0)
```

- `score` rotates a query to position m and a key to position n, then takes their dot product.
- Positions (5, 3) and (12, 10) are both 2 apart, so the scores must be equal; (5, 0) is 5 apart, so it differs. Attention sees *how far apart* tokens are, not where they are.
- A rotation never changes a vector's length, so `norm` (length) is the same before and after.

**1. Run today's tests**

Yesterday's 4 plus today's 3.

```bash
pytest tests/model/test_rope.py -q
```

You should see:

```
7 passed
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

In `notes/a/W2D4.md`: why the attention score depends only on the distance between two tokens after RoPE.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/rope.py
  modified:   tests/model/test_rope.py
Untracked files:
  notes/a/W2D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/rope.py tests/model/test_rope.py notes/a/W2D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): rotate queries and keys with RoPE"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w2d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): rotate queries and keys with RoPE (A-W2-D4)" --body "Adds rotate_half and apply_rotary; matches HF's apply_rotary_pos_emb, and tests that scores depend only on relative position and that rotation preserves length."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `rotate_half([a, b, c, d])` return?**

`[-c, -d, a, b]`: the negated second half, then the first half.

**Q: Why are values not rotated?**

Position should influence which tokens attend to each other, through the q·k scores. The values are the information being mixed; rotating them would scramble that content without helping attention find the right tokens.

**Q: What breaks if you broadcast cos as `cos[None, :, :]` instead of `cos[:, None, :]` for q of shape [T, 14, 64]?**

With T ≠ 14 the shapes don't broadcast and you get an error. With T == 14 it silently applies token i's angles to head i instead of to token i, which is a wrong rotation that only the HF comparison catches.

**Q: Why must score(5, 3) equal score(12, 10)?**

Both pairs are 2 positions apart. The rotation angles differ by the same amount (2·ω_j for each pair j), and the dot product of rotated vectors depends only on that difference.

**Q: [Interview] How is RoPE implemented efficiently?**

Instead of multiplying by a block-diagonal rotation matrix, precompute cos and sin of position × frequency for every position, then compute x·cos + rotate_half(x)·sin, where rotate_half swaps and negates the two halves of each head's vector. That's two element-wise multiplies and an add per query/key, applied only to q and k, typically right after the projections.

Needs: A-W2-D3 (RotaryCache)

Unblocks: A-W2-D5 (attention rotates q and k with apply_rotary)

## A-W2-D5: Grouped-query attention: projections, shared heads and the mask

Week 2, day 5 · Must · learn 17 min, build 40 min

**Today's goal:** Build Qwen2's attention layer: project, rotate, share K and V across heads, mask the future, and mix the values.

### Before you start

- RoPE II is merged.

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
git switch -c a/w2d5-work
```

You should see:

```
Switched to a new branch 'a/w2d5-work'
```

### Step 1: Understand the idea (7 min)

**The pipeline for one sequence of T tokens** (hidden size 896):

```
q = x @ Wq.T + bq      [T, 896] → view [T, 14, 64]
k = x @ Wk.T + bk      [T, 128] → view [T,  2, 64]
v = x @ Wv.T + bv      [T, 128] → view [T,  2, 64]
q, k = apply_rotary(q, k, cos, sin)
k, v = repeat_kv(k, 7), repeat_kv(v, 7)     → [T, 14, 64]
scores = einsum("thd,shd->hts", q, k) * 64**-0.5    [14, T, T]
scores += causal mask;  weights = softmax(scores, -1)
out = einsum("hts,shd->thd", weights, v)            [T, 14, 64] → [T, 896]
```

**repeat_kv: grouped, not interleaved.** Query heads 0–6 use KV head 0, heads 7–13 use KV head 1. `k.repeat_interleave(7, dim=1)` on `[T, 2, 64]` produces exactly that order: [kv0 × 7, kv1 × 7]. (`k.repeat(1, 7, 1)` would give kv0, kv1, kv0, kv1, …, which is wrong.) HF does the same with `expand` + `reshape` on its `[batch, heads, T, d]` layout.

**Why repeat at all?** It makes the math look like ordinary multi-head attention, so the same einsum works. Memory-wise it's only temporary: what Folio *stores* in the KV cache later is the un-repeated `[T, 2, 64]`, which is the whole point of GQA.

**einsum, briefly.** `"thd,shd->hts"` reads: for every head h, query position t and key position s, sum over d. That's 14 separate q·kᵀ products in one call, with no transposes to get wrong. You'll replace it with PyTorch's fused `scaled_dot_product_attention` on W3-D1, testing the two against each other.

**Biases matter.** Qwen2 is unusual in having biases on q, k and v. Use `nn.Linear(..., bias=True)` for those three and `bias=False` for o_proj, so the names `self_attn.q_proj.bias` etc. load straight from the checkpoint.

**Today's test oracle.** Your W1-D3 `causal_attention` reference, applied head by head with the matching KV head, must reproduce each head's output.

### Step 2: Read (10 min)

Read: [LLaMA explained: KV-Cache, Rotary Positional Embedding, RMS Norm, Grouped Query Attention, SwiGLU](https://www.youtube.com/watch?v=Mn_9W1nCFLo) by Umar Jamil (YouTube) (video, checked 2026-11-29)

00:54:00–01:04:07: chapter "Grouped Multi-Query Attention". Stop at "SwiGLU Activation function" (01:04:07).

Look for:

- Why memory bandwidth, not compute, motivated multi-query attention.
- The picture of query heads grouped onto shared key/value heads.
- The trade-off: MQA saves most memory but can lose quality; GQA sits in between.

### Step 3: Write the code (20 min)

#### File 1 of 1 (new file): `folio/model/attention.py`

The attention layer for one sequence. Week 5 extends it to many sequences at once.

**1. Imports** (lines 1–9)

```python
"""Grouped-query attention for Qwen2 (one sequence at a time for now)."""

from __future__ import annotations

import torch
from torch import nn

from folio.model.config import ModelConfig
from folio.model.rope import apply_rotary
```

- It builds on yesterday's `apply_rotary` and the config.

**2. `repeat_kv`: give every query head a partner** (lines 12–14)

```python
def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """[T, Hkv, d] -> [T, Hkv * n_rep, d], grouped: KV head i serves n_rep query heads in a row."""
    return x if n_rep == 1 else x.repeat_interleave(n_rep, dim=1)
```

- Qwen has 2 KV heads for 14 query heads. `repeat_interleave(7, dim=1)` copies each KV head 7 times **in a row**: heads 0–6 use KV head 0, heads 7–13 use KV head 1, as the trained weights expect.
- This copies only in this calculation. The KV cache still stores just the 2 real heads, which is where GQA saves memory.

**3. The four projections** (lines 17–27)

```python
class Qwen2Attention(nn.Module):
    """Q, K and V projections, RoPE, grouped heads and the causal mask."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.hq, self.hkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.hq * self.d, bias=True)
        self.k_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.v_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.o_proj = nn.Linear(self.hq * self.d, h, bias=False)
```

- Names match the checkpoint exactly (`q_proj`, `k_proj`, …), so real weights load by name.
- Q: 896 → 896 (14 × 64). K and V: 896 → 128 (2 × 64). Q, K and V have biases; `o_proj` (896 → 896) doesn't.

**4. `core`: the attention calculation** (lines 29–43)

```python
    def core(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        """x: [T, hidden] -> every head's output side by side, [T, Hq * d], before o_proj."""
        seq_len = x.shape[0]
        q = self.q_proj(x).view(seq_len, self.hq, self.d)
        k = self.k_proj(x).view(seq_len, self.hkv, self.d)
        v = self.v_proj(x).view(seq_len, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)
        k = repeat_kv(k, self.hq // self.hkv)  # now one K and V per query head
        v = repeat_kv(v, self.hq // self.hkv)
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, T]
        future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device), 1)
        scores = scores.masked_fill(future, float("-inf"))
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        out = torch.einsum("hts,shd->thd", weights, v)  # [T, Hq, d]
        return out.reshape(seq_len, self.hq * self.d)
```

- `.view(seq_len, 14, 64)` reshapes each token's 896 numbers into 14 heads of 64, without copying.
- After RoPE and `repeat_kv`, `torch.einsum("thd,shd->hts", q, k)` computes every query·key dot product for every head: a `[14, T, T]` score table. einsum names the dimensions with letters; letters missing from the output (`d`) are summed over.
- `* self.d**-0.5` divides by √64 = 8. The mask and softmax are W1-D3's; softmax runs in float32 for accuracy.
- The second einsum mixes the values with the weights; `reshape` joins the 14 heads back into 896 numbers per token.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_attention.py`

Checks `repeat_kv`, then proves every head equals Week 1's hand-written attention.

**1. Imports** (lines 1–7)

```python
import torch
from transformers.models.qwen2.modeling_qwen2 import repeat_kv as hf_repeat_kv

from folio.model.attention import Qwen2Attention, repeat_kv
from folio.model.config import tiny_config
from folio.model.reference import causal_attention
from folio.model.rope import RotaryCache, apply_rotary
```

- Your W1-D3 `causal_attention` is the answer key for each head.

**2. `repeat_kv` groups heads correctly** (lines 10–17)

```python
def test_repeat_kv_grouped():
    x = torch.randn(3, 2, 4)  # [T, Hkv, d]
    out = repeat_kv(x, 3)
    assert out.shape == (3, 6, 4)
    for h in range(6):
        assert torch.equal(out[:, h], x[:, h // 3])  # heads 0-2 use KV head 0, heads 3-5 head 1
    hf = hf_repeat_kv(x.transpose(0, 1)[None], 3)[0].transpose(0, 1)  # HF: [B, H, T, d]
    assert torch.equal(out, hf)
```

- Checks the grouping head by head, then against Hugging Face's own `repeat_kv`.

**3. Each head equals the reference** (lines 20–36)

```python
def test_core_matches_reference_per_head():
    torch.manual_seed(0)
    cfg = tiny_config()
    attn = Qwen2Attention(cfg)
    seq_len = 5
    x = torch.randn(seq_len, cfg.hidden_size)
    cos, sin = RotaryCache(cfg.head_dim, cfg.rope_theta, 64).lookup(torch.arange(seq_len))
    with torch.no_grad():
        out = attn.core(x, cos, sin).view(seq_len, cfg.num_attention_heads, cfg.head_dim)
        q = attn.q_proj(x).view(seq_len, cfg.num_attention_heads, cfg.head_dim)
        k = attn.k_proj(x).view(seq_len, cfg.num_key_value_heads, cfg.head_dim)
        v = attn.v_proj(x).view(seq_len, cfg.num_key_value_heads, cfg.head_dim)
        q, k = apply_rotary(q, k, cos, sin)
        for h in range(cfg.num_attention_heads):
            kv = h // cfg.num_kv_groups
            expected = causal_attention(q[:, h], k[:, kv], v[:, kv])
            torch.testing.assert_close(out[:, h], expected, atol=1e-5, rtol=1e-5)
```

- Runs the tiny model's attention, then recomputes each head separately with `causal_attention`, using the KV head that query head shares (`h // num_kv_groups`).
- If every head matches, the einsums, mask and grouping are all right.

**4. Parameter names match the checkpoint** (lines 39–42)

```python
def test_parameter_names():
    names = set(Qwen2Attention(tiny_config()).state_dict())
    expected = {f"{p}_proj.{t}" for p in "qkv" for t in ("weight", "bias")} | {"o_proj.weight"}
    assert names == expected
```

- `state_dict()` lists the layer's weights. Exactly seven, named like the real file, so loading works next week.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_attention.py -q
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

In `notes/a/W2D5.md`: the shapes of q, k, v and the scores at each step of `core`, for a 5-token prompt.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/attention.py
  notes/a/W2D5.md
  tests/model/test_attention.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py notes/a/W2D5.md tests/model/test_attention.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add grouped-query attention with repeat_kv and the causal mask"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w2d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add grouped-query attention with repeat_kv and the causal mask (A-W2-D5)" --body "Adds repeat_kv and Qwen2Attention (projections named as in the checkpoint, RoPE, grouped heads, causal mask); every head matches the W1-D3 reference attention."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which KV head does query head 9 use in Qwen2.5-0.5B?**

KV head 1 (9 // 7 = 1). Heads 0–6 use KV head 0, heads 7–13 use KV head 1.

**Q: If repeat_kv makes 14 copies anyway, where is GQA's memory saving?**

In what's stored. The KV cache keeps the un-repeated [T, 2, 64] keys and values; repeating happens on the fly during attention and is discarded. The cache is 7× smaller than with 14 KV heads.

**Q: What breaks if you use `k.repeat(1, 7, 1)` instead of `repeat_interleave(7, dim=1)`?**

The order becomes kv0, kv1, kv0, kv1, …, so query head 1 is paired with KV head 1 instead of 0. Shapes are right and nothing crashes, but outputs no longer match the pretrained model.

**Q: What is the shape of the score tensor for T = 31 tokens?**

[14, 31, 31]: one T×T pattern per query head.

**Q: [Interview] How do you implement GQA on top of a standard attention kernel?**

Project to Hq query heads and Hkv key/value heads, apply RoPE, then expand each KV head to Hq/Hkv query heads (repeat_interleave along the head axis, in grouped order) so standard multi-head attention math applies. Only the un-expanded K and V are cached. Optimized kernels skip the explicit copy and index the shared KV head directly.

Needs: A-W1-D3 (the reference attention), A-W2-D4 (apply_rotary)

Unblocks: A-W3-D1 (o_proj, SDPA and the full HF equivalence test)

## A-W2-D6: Integration: merge the week, demo the stream, tag v0.2

Week 2, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 2 PR, run everything together on `main`, and teach your week to the team.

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

### Step 1: Read (8 min)

Read: [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) by conventionalcommits.org (docs, checked 2026-11-29)

Sections "Summary" and "Examples" (stop at "Specification").

Look for:

- The `type(scope): description` structure.
- How breaking changes are marked (`!` or a `BREAKING CHANGE:` footer).
- The examples: compare them with your own commit messages from this week.

### Step 2: Merge the week and test it together (20 min)

**Week 2 milestone:** A's attention matches the reference head by head; B's engine serves many requests in order with the fake model; C's server streams OpenAI-compatible responses that the official SDK can read.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. The three tracks touched different folders this week, so the order doesn't matter.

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

About 6 minutes each, with questions.

- **A:** the config and loader, RMSNorm matching Hugging Face bit for bit, RoPE (why positions become rotations), and grouped-query attention.
- **B:** the state machine, the fake runner, the engine loop, stop strings with hold-back, and the lifecycle table.
- **C:** the app factory, the OpenAI schemas, Server-Sent Events, the chat format, and the SDK tests. Demo it live with `curl -N`.

### Step 4: Review a teammate's work (10 min)

Review one teammate's PR from this week: A reviews C's chat PR, B reviews A's attention PR, C reviews B's stop-conditions PR. Read every file, batch your comments, then approve or request changes.

### Step 5: Check yourself

**Q: Why can all three tracks finish Week 2 without depending on each other?**

Each builds against a fake that implements the shared protocol: B against FakeModelRunner (ModelRunner), C against FakeEngine (EngineClient), and A against HF's reference modules.

**Q: Why is a `feat(engine): …` commit message more useful than "update stuff"?**

The type and scope say what changed and where at a glance, make the history searchable, and let release notes be generated per type. With squash-merges, the PR title becomes that message, so it matters even more.

**Q: What breaks at integration if C's FakeEngine yields a different RequestOutput shape than B's engine will?**

The server code works against the fake but fails with the real engine (missing fields, different finish_reason values). Both must follow `interfaces.py` exactly; reviewing each other's fakes against it today prevents that.

**Q: Which Week 3 day first connects two tracks for real?**

C-W3-D3: the server is wired to A's real (no-cache) model through the async bridge.

Needs: A-W2-D5 (attention core), B-W2-D5 (lifecycle tests), C-W2-D5 (SDK tests)

Unblocks: A-W3-D1 (Week 3 starts from v0.2)
