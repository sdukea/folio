# Track A, week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Days: A-W8-D1 Perplexity through the paged KV cache: FP16 vs INT8, A-W8-D2 INT4 nibble packing and calibrated key scales, A-W8-D3 The quality table: perplexity, bytes and users for each precision, A-W8-D4 design.md: the KV quantization section, and resume bullets, A-W8-D5 Track A's questions and answers, and a rehearsal, A-W8-D6 Final integration: v1.0

## A-W8-D1: Perplexity through the paged KV cache: FP16 vs INT8

Week 8, day 1 · Must · learn 20 min, build 38 min

**Today's goal:** Measure what a KV precision costs in quality: WikiText-2 perplexity, with every scored token read back from the paged pool.

### Before you start

- Week 7 is merged and tagged v0.7, including the INT8 pool (A-W7-D5).
- `data/processed/wikitext2_test.txt` exists (`python scripts/preprocess_data.py`).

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
git switch -c a/w8d1-work
```

You should see:

```
Switched to a new branch 'a/w8d1-work'
```

### Step 1: Understand the idea (10 min)

**What quality means here.** A quantized KV cache stores slightly wrong keys and values. The question is how much that hurts the model's predictions. **Perplexity** answers it with one number: run real text through the model and ask how surprised it is by each next token.

```
perplexity = exp( mean over scored tokens of  −log p(true next token | everything before it) )
```

Lower is better. A model that guessed uniformly over Qwen's 151,936-token vocabulary would score 151,936; Qwen2.5-0.5B scores about 18 on WikiText-2.

**Measure it through the cache, not around it.** The quantized pool only matters when the model reads keys and values *back*. So each window is scored like serving:

1. The first `prefill` tokens (64) go in as one prefill step, like a prompt. Their keys and values are written into the pool.
2. Every later token is fed in by a **decode step with the true token** (teacher forcing), not the model's own choice. Each step reads all earlier keys and values back from the pool, quantized or not.
3. The logits of step *i* score token *i + 1*: `−log_softmax(logits)[token]`.

So every scored prediction has gone through the pool's `write` and `gather`, exactly as when serving users.

**Why the runner needs a new method.** `PagedRunner.execute` samples a token; perplexity needs the scores. Today `execute` is split: `logits(sched)` runs the step and returns `[num_seqs, vocab]`, and `execute` calls it and samples. Serving is unchanged.

**Windows.** WikiText-2's test split is 299,078 tokens: too long for one sequence. It is cut into consecutive 512-token windows; each window starts fresh (its own blocks, freed afterwards). The first 64 tokens of each window are context only, so every scored token has at least 64 tokens of context. Today's command scores 4 windows (1,792 tokens) to keep a laptop run to a few minutes.

**What to expect.** The tiny-model test checks the method itself: decoding through the cache must give the same log-likelihoods as one forward pass over the whole sequence (atol 1e-4). On real Qwen, INT8 costs several percent, more than 8-bit rounding should. Tomorrow finds out why.

### Step 2: Read (10 min)

Read: [Perplexity of fixed-length models](https://huggingface.co/docs/transformers/en/perplexity) by Hugging Face Transformers documentation (docs, checked 2026-11-29)

Sections "Calculating PPL with fixed-length models" and "Example: Calculating perplexity with GPT-2 in 🤗 Transformers".

Look for:

- The definition of perplexity from token log-likelihoods.
- Why disjoint chunks overestimate perplexity and how the sliding window fixes it.
- The stride/target-length logic in the example code (labels set to −100 for context-only tokens).

### Step 3: Write the code (18 min)

**1. Create the quality package**

A new folder for quality measurements. The empty `__init__.py` makes it a Python package, so `from folio.quality.perplexity import ...` works.

```bash
mkdir -p folio/quality
touch folio/quality/__init__.py
```

#### File 1 of 3 (edit this file): `folio/model/runner.py`

Split one step into scores and sampling.

**1. `execute` and `logits`** (lines 150–157)

```python
        logits = self.logits(sched)
        with record_function("folio.sample"):
            params = [s.sampling_params for s in sched.seqs]
            return self.sampler.sample(logits, params, [s.request_id for s in sched.seqs])

    @torch.no_grad()
    def logits(self, sched: SchedulerOutput) -> torch.Tensor:
        """One step without sampling -> logits [num_seqs, vocab]. Perplexity needs the scores."""
```

- `execute` now calls `logits` and samples, exactly as before: serving is unchanged.
- `logits` is everything `execute` did up to the forward pass. Perplexity calls it directly, because it needs the scores, not a sampled token.

**2. Return the logits** (lines 172–172)

```python
            return self.model.forward_packed(batch, self.store, request_ids)
```

- The forward pass's result is returned instead of being sampled here.

#### File 2 of 3 (new file): `folio/quality/perplexity.py`

Perplexity, decoded through the paged pool.

**1. The idea and the imports** (lines 1–20)

```python
"""Perplexity through the KV cache: what does a KV precision cost in quality?

    perplexity = exp(mean negative log-likelihood of each next token)

Every scored token is fed in by a decode step that reads the keys and values of all earlier
tokens back from the paged pool, so the pool's precision affects every prediction, exactly as
when serving. Lower is better; a model that guessed uniformly over Qwen's vocabulary would
score 151,936.
"""

from __future__ import annotations

import math

import torch

from folio.engine.blocks import num_blocks_for
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
```

- The docstring says the one thing that matters: every scored token is fed in by a decode step that reads earlier keys and values back from the pool.
- 151,936 is what a uniform guess over Qwen's vocabulary would score.

**2. `window_nll`: one window** (lines 23–42)

```python
def window_nll(runner: PagedRunner, token_ids: list[int], prefill: int) -> list[float]:
    """Negative log-likelihood of each token after the first `prefill`, from everything before it.

    The first `prefill` tokens go in as one prefill step, like a prompt. Every later token is
    fed in by a decode step with the true token (teacher forcing), not the model's own choice.
    """
    seq = Sequence("ppl", list(token_ids[:prefill]), SamplingParams(max_tokens=len(token_ids)))
    seq.set_status(SequenceStatus.RUNNING)
    logits = runner.logits(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=prefill))
    nll = []
    targets = token_ids[prefill:]
    for i, token in enumerate(targets):
        log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        nll.append(-log_probs[token].item())
        if i + 1 < len(targets):  # the last token's own prediction isn't needed
            seq.append_token(token)
            step = SchedulerOutput([seq], is_prefill=False, num_batched_tokens=1)
            logits = runner.logits(step)
    runner.free(seq)  # gives the blocks back for the next window
    return nll
```

- The first `prefill` tokens go in as one prefill step; `set_status(RUNNING)` because no scheduler is involved.
- Each loop: score the true next token with `log_softmax` (in float32), then feed that true token in with a decode step (teacher forcing).
- The last target's own prediction isn't needed, so the loop skips that final step.
- `runner.free(seq)` gives the blocks back for the next window.

**3. `kv_perplexity`: all windows** (lines 45–71)

```python
def kv_perplexity(
    model: Qwen2ForCausalLM,
    token_ids: list[int],
    kv_dtype: str = "auto",
    window: int = 512,
    prefill: int = 64,
    max_windows: int | None = None,
) -> dict:
    """Perplexity over consecutive, non-overlapping windows of token_ids."""
    if not 0 < prefill < window:
        raise ValueError(f"need 0 < prefill < window, got prefill={prefill}, window={window}")
    starts = range(0, len(token_ids) - window + 1, window)
    windows = [token_ids[s : s + window] for s in starts][:max_windows]
    if not windows:
        raise ValueError(f"{len(token_ids)} tokens is less than one window of {window}")
    runner = PagedRunner(model, num_blocks=num_blocks_for(window) + 1, kv_dtype=kv_dtype)
    nll = [x for w in windows for x in window_nll(runner, w, prefill)]
    mean = sum(nll) / len(nll)
    return {
        "kv_dtype": kv_dtype,
        "perplexity": math.exp(mean),
        "mean_nll": mean,
        "tokens_scored": len(nll),
        "windows": len(windows),
        "window": window,
        "prefill": prefill,
    }
```

- Refuses a prefill of 0 or one that fills the whole window: there would be no context or nothing to score.
- Consecutive, non-overlapping windows; `max_windows` keeps laptop runs short.
- One runner with just enough blocks for one window (`num_blocks_for(window) + 1`), reused for every window.
- The result records every setting, so a number is never separated from how it was measured.

#### File 3 of 3 (new file): `scripts/perplexity.py`

The command that runs it on WikiText-2.

**1. Usage and imports** (lines 1–17)

```python
"""WikiText-2 perplexity with each KV precision.

    python scripts/perplexity.py --device cpu --windows 4

Needs the weights (scripts/download_data.sh --model) and data/processed/wikitext2_test.txt
(scripts/preprocess_data.py). On a T4 use --device cuda (FP16 weights).
"""

from __future__ import annotations

import argparse
import json

import torch

from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.perplexity import kv_perplexity
```

- Needs the weights and the preprocessed test text.

**2. Arguments** (lines 20–29)

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--text", default="data/processed/wikitext2_test.txt")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--kv-dtypes", nargs="+", default=["auto", "int8"])
    ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--prefill", type=int, default=64)
    ap.add_argument("--windows", type=int, default=4, help="windows to score (None: all)")
    return ap.parse_args(argv)
```

- Defaults: both precisions, 512-token windows, 64 tokens of prefill, 4 windows.

**3. `main`** (lines 32–51)

```python
def main(argv: list[str] | None = None) -> list[dict]:
    from transformers import AutoTokenizer

    args = parse_args(argv)
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model = Qwen2ForCausalLM.from_pretrained(args.model, dtype=dtype, device=args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    with open(args.text) as f:
        ids = tokenizer(f.read())["input_ids"]
    rows = []
    for kv_dtype in args.kv_dtypes:
        row = kv_perplexity(model, ids, kv_dtype, args.window, args.prefill, args.windows)
        row["weights"] = str(dtype).removeprefix("torch.")
        rows.append(row)
        print(json.dumps(row))
    return rows


if __name__ == "__main__":
    main()
```

- FP16 weights on CUDA, float32 on a CPU; the result records which.
- The whole test split is tokenized once; each precision is scored on the same windows.
- One JSON line per precision, so the output can be saved and fed to tomorrow's report.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/quality/test_perplexity.py`

The method first, then the real model.

**1. Helpers** (lines 1–25)

```python
import math
from pathlib import Path

import pytest
import torch

from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
from folio.quality.perplexity import kv_perplexity, window_nll

QWEN = Path("models/Qwen2.5-0.5B-Instruct")
TEXT = Path("data/processed/wikitext2_test.txt")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def token_ids(n: int, seed: int = 0) -> list[int]:
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, tiny_config().vocab_size, (n,), generator=g).tolist()
```

- A tiny random model and reproducible random token ids.

**2. The method is right** (lines 28–37)

```python
def test_decode_through_cache_equals_full_forward():
    model, ids = tiny_model(), token_ids(40)
    nll = window_nll(PagedRunner(model, num_blocks=8), ids, prefill=5)
    with torch.no_grad():  # the whole sequence in one forward pass, no cache at all
        logits = model(torch.tensor(ids), torch.arange(len(ids)))
    expected = torch.nn.functional.cross_entropy(
        logits[4:-1].float(), torch.tensor(ids[5:]), reduction="none"
    )
    assert len(nll) == 35
    torch.testing.assert_close(torch.tensor(nll), expected, atol=1e-4, rtol=1e-4)
```

- Prefill 5, then decode 35 tokens through the cache, versus one forward pass over all 40 with no cache.
- `logits[4:-1]` predicts tokens 5…39: the same 35 targets. They must match to 1e-4.

**3. Windows** (lines 40–44)

```python
def test_window_arithmetic():
    result = kv_perplexity(tiny_model(), token_ids(150), window=64, prefill=16)
    assert result["windows"] == 2  # 150 tokens hold two full windows of 64
    assert result["tokens_scored"] == 2 * (64 - 16)
    assert result["perplexity"] == pytest.approx(math.exp(result["mean_nll"]))
```

- 150 tokens hold two windows of 64; each scores 64 − 16 = 48 tokens.

**4. INT8 on the tiny model** (lines 47–52)

```python
def test_int8_close_to_full_precision():
    model, ids = tiny_model(), token_ids(130)
    full = kv_perplexity(model, ids, "auto", window=64, prefill=8)
    int8 = kv_perplexity(model, ids, "int8", window=64, prefill=8)
    assert int8["perplexity"] != full["perplexity"]  # the cache really is quantized
    assert int8["perplexity"] == pytest.approx(full["perplexity"], rel=0.02)
```

- Different (the cache really is quantized) but within 2%.

**5. Bad settings** (lines 55–58)

```python
@pytest.mark.parametrize("prefill, window", [(0, 64), (64, 64)])
def test_bad_prefill(prefill, window):
    with pytest.raises(ValueError, match="prefill"):
        kv_perplexity(tiny_model(), token_ids(100), window=window, prefill=prefill)
```

- A prefill of 0, or as long as the window, is refused.

**6. Real Qwen on real text** (lines 61–73)

```python
@pytest.mark.model
def test_qwen_wikitext_int8():
    from transformers import AutoTokenizer

    model = Qwen2ForCausalLM.from_pretrained(QWEN)
    ids = AutoTokenizer.from_pretrained(QWEN)(TEXT.read_text()[:20_000])["input_ids"]
    full = kv_perplexity(model, ids, "auto", window=256, prefill=32, max_windows=1)
    int8 = kv_perplexity(model, ids, "int8", window=256, prefill=32, max_windows=1)
    assert 3 < full["perplexity"] < 40  # a real language model on real English text
    # One scale per 64 values costs Qwen several percent: its keys have a few huge channels
    # (A-W8-D2 measures why and fixes it). This bound catches a broken pool, not a small loss.
    assert int8["perplexity"] != full["perplexity"]
    assert int8["perplexity"] < full["perplexity"] * 1.10
```

- A plausible perplexity (between 3 and 40) for real English.
- INT8 must differ and stay under 1.10×: the bound catches a broken pool, not today's few-percent loss, which tomorrow explains.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/quality/test_perplexity.py -q -m 'not model'
```

You should see:

```
5 passed, 1 deselected
```

**2. Run today's real-model test**

Loads the downloaded Qwen weights and real WikiText-2 text. A minute or two on a laptop CPU.

```bash
pytest tests/quality/test_perplexity.py -q -m model
```

You should see:

```
1 passed
```

**3. Measure it**

Four 512-token windows of WikiText-2 test, FP16 (float32 on a laptop) then INT8. A few minutes on a laptop CPU. Write both numbers in your notes.

```bash
python scripts/perplexity.py --windows 4
```

You should see:

```
{"kv_dtype": "auto", "perplexity": 17.7..., ...}
{"kv_dtype": "int8", "perplexity": 18.4..., ...}
```

**4. Run every check CI runs**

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

In `notes/a/W8D1.md`: your FP16 and INT8 perplexities, and one sentence on why the measurement must go through the cache.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/runner.py
Untracked files:
  folio/quality/
  notes/a/W8D1.md
  scripts/perplexity.py
  tests/quality/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/runner.py folio/quality notes/a/W8D1.md scripts/perplexity.py tests/quality
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(quality): WikiText-2 perplexity decoded through the paged KV cache, FP16 vs INT8"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w8d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(quality): WikiText-2 perplexity decoded through the paged KV cache, FP16 vs INT8 (A-W8-D1)" --body "Adds folio/quality/perplexity.py (WikiText-2 perplexity scored by teacher-forced decode steps through the paged pool), PagedRunner.logits, and scripts/perplexity.py. INT8 costs a few percent on Qwen; A-W8-D2 explains it."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the perplexity formula.**

exp of the mean negative log-likelihood of each true next token given everything before it.

**Q: Why score tokens with decode steps instead of one forward pass over the window?**

A forward pass never reads keys and values back from the pool, so it can't see the pool's precision. Decode steps gather every earlier token's K/V from the (possibly quantized) pool, as serving does.

**Q: What is teacher forcing, and why use it here?**

Feeding the true next token instead of the model's own choice. Perplexity scores the model on the real text, so every step must condition on the real tokens.

**Q: A uniform guess over Qwen's vocabulary: what perplexity?**

151,936, the vocabulary size: each token gets probability 1/151,936.

**Q: What does the tiny-model test compare, and why is it the important one?**

Log-likelihoods from prefill + decode through the paged cache vs one full forward pass, within 1e-4. It proves the measurement method itself is right, so any quantized difference is the pool's, not a bug in scoring.

**Q: [Interview] How would you measure what KV-cache quantization costs in quality?**

Perplexity on held-out text, computed through the real cache path: prefill a prompt, then teacher-forced decode steps that read K/V back from the quantized pool, scoring each true next token. Same windows and tokens for every precision, so only the cache differs.

Needs: A-W7-D5 (INT8 pool)

Unblocks: A-W8-D2 (the INT8 loss to explain)

## A-W8-D2: INT4 nibble packing and calibrated key scales

Week 8, day 2 · Must · learn 22 min, build 38 min

**Today's goal:** Find out why INT8 loses quality, fix it with calibrated per-channel key scales, and add an INT4 pool with two codes per byte.

### Before you start

- Perplexity through the cache is merged (A-W8-D1).
- `data/raw/wikitext2/train.parquet` exists (`bash scripts/download_data.sh`).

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
git switch -c a/w8d2-work
```

You should see:

```
Switched to a new branch 'a/w8d2-work'
```

### Step 1: Understand the idea (10 min)

**Yesterday's surprise.** Plain INT8 raised perplexity by several percent. 8-bit rounding of well-behaved numbers costs far less. An experiment that quantized only the keys, or only the values, put **all of the loss in the keys**: values alone were free.

**The cause: outlier channels.** In every layer, a few of the 64 key channels are 30–40× larger than the median channel (today's reading finds the same in other models). With one absmax scale per token and head, those channels set the scale, and every ordinary channel lands on a handful of codes near zero. Attention scores are dot products with those keys, so the error goes straight into which tokens get attention.

**The fix: per-channel key smoothing, calibrated offline.**

```
calibration (once):  s[layer, head, c] = max |key| seen on calibration text, per channel c
write:   k' = k / s[layer]          then quantize k' as before
read:    k  = dequantize(k') * s[layer]
```

Dividing by each channel's own size makes every channel span about the same range, so the shared scale fits all of them. The scales are fixed numbers (`[24, 2, 64]` for Qwen, 13 KB): nothing is computed per request.

- `calibrate_key_scales` runs 1,024 tokens of WikiText-2 **train** through the model. It wraps this runner's `pool.write` with a function that records each channel's largest |key| on its way in, then calls the real `write`.
- Calibrate on *train*, measure on *test*: the scales never see the text they are judged on.
- `--kv-calibration results/kv-calibration.pt` loads them in the server; `set_key_scales` refuses the wrong shape or a non-positive scale.

**INT4: two codes per byte.** Codes are −7…7 (`scale = max|x| / 7`). Each is stored as `code + 8` (1…15) in a 4-bit **nibble**:

```
byte  = low | (high << 4)          # two codes in one uint8
low   = (byte & 0x0F) - 8
high  = (byte >> 4)   - 8
```

Worked through: codes −7 and 7 are stored as 1 and 15, so the byte is `1 | 15 << 4` = 0xF1. Shifts are done on `uint8`, so no sign bits leak.

**Groups of 32.** With only 15 levels, one outlier hurts more, so INT4 keeps one FP16 scale per 32 values instead of per 64. Per token for Qwen: 3,072 bytes of codes + 192 scales × 2 B = **3,456 B**, 3.56× fewer than FP16. The tiny test model has head_dim 16, so its group is `min(32, head_dim)`.

**One pool, two precisions.** `Int4PagedKVPool` inherits `write`, `gather` and the key scales from the INT8 pool; only `_allocate`, `_quantize` and `_dequantize` differ. That is why today first moves the INT8 pool's quantization into those three methods.

### Step 2: Read (12 min)

Read: [KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (ICML '24)](https://arxiv.org/abs/2402.02750) by Zirui Liu et al. (paper, checked 2026-11-29)

Sections 3.1 "Preliminary Study of KV Cache Quantization" and 3.2 "Why Key and Value Cache Should Quantize Along Different Dimensions?".

Look for:

- The visualization of key and value magnitudes per channel and per token.
- Why per-channel key quantization reduces error.
- Why values are better quantized per token (their role in the attention output).

### Step 3: Write the code (22 min)

#### File 1 of 8 (edit this file): `folio/cache/paged.py`

Key scales, a refactored INT8 pool, and the INT4 pool.

**1. The docstring** (lines 96–98)

```python
    key_scales (A-W8-D2): one number per layer, KV head and channel. Keys are divided by it
    before quantizing and multiplied back after, so a few huge channels (Qwen's keys have
    some ~30x the rest) no longer set the scale for the whole head. All ones: no effect.
```

- What the key scales are and why: a few huge channels no longer set the scale for the whole head.

**2. The constructor** (lines 112–115)

```python
        self._allocate(shape, device)
        self.key_scales = torch.ones(num_layers, num_kv_heads, head_dim, device=device)
        self.num_blocks, self.block_size = num_blocks, block_size
        self.dtype = dtype  # what reads return: the model computes in this
```

- Storage moves into `_allocate`, so the INT4 pool can store something different.
- `key_scales` start as all ones: no effect until calibrated scales are set.

**3. `_allocate`** (lines 117–121)

```python
    def _allocate(self, shape: tuple[int, ...], device) -> None:
        self.k = torch.zeros(shape, dtype=torch.int8, device=device)
        self.v = torch.zeros(shape, dtype=torch.int8, device=device)
        self.k_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)
        self.v_scale = torch.zeros(shape[:-1], dtype=torch.float16, device=device)
```

- The INT8 layout, unchanged: int8 codes and one FP16 scale per token and head.

**4. `_quantize` and `_dequantize`** (lines 123–127)

```python
    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return quantize_int8(x)

    def _dequantize(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return dequantize_int8(q, scale, torch.float32)
```

- The two steps a subclass replaces. INT8 keeps using Week 7's functions.

**5. `set_key_scales`** (lines 129–138)

```python
    def set_key_scales(self, key_scales: torch.Tensor) -> None:
        """From folio/quality/calibrate.py: [layers, kv_heads, head_dim], all positive."""
        if key_scales.shape != self.key_scales.shape or not bool((key_scales > 0).all()):
            raise ValueError(
                f"key_scales must be positive with shape {tuple(self.key_scales.shape)}"
            )
        self.key_scales = key_scales.to(self.key_scales.device, torch.float32)

    @property
    def bytes_per_block(self) -> int:
```

- Refuses the wrong shape or a scale ≤ 0 (dividing by it would give infinities).

**6. `bytes_per_block`** (lines 139–142)

```python
        """Codes plus FP16 scales, keys and values, every layer: 101,376 B for Qwen in INT8."""
        codes = self.k[:, 0].numel() * self.k.element_size()  # one block in every layer
        scales = self.k_scale[:, 0].numel() * self.k_scale.element_size()
        return 2 * (codes + scales)  # K and V
```

- Uses each store's own element size, so the same code gives 101,376 B for INT8 and 55,296 for INT4.

**7. `write`** (lines 145–149)

```python
        k = k.float() / self.key_scales[layer]  # channels evened out before quantizing
        for x, store, scales in ((k, self.k, self.k_scale), (v, self.v, self.v_scale)):
            q, scale = self._quantize(x)
            store[layer].flatten(0, 1)[slot_mapping] = q  # [blocks * block_size, heads, ...]
            scales[layer].flatten(0, 1)[slot_mapping] = scale
```

- Keys are divided by their channel scales before quantizing; values are left alone.
- `flatten(0, 1)` turns `[blocks, 16, …]` into one row per slot, whatever the last dimensions are (INT4's codes are half as wide).

**8. `gather`** (lines 154–157)

```python
            q = store[layer][block_table].flatten(0, 1)[:seq_len]
            s = scales[layer][block_table].flatten(0, 1)[:seq_len]
            out.append(self._dequantize(q, s))
        return (out[0] * self.key_scales[layer]).to(self.dtype), out[1].to(self.dtype)
```

- Dequantize, then multiply the keys back by their channel scales, then cast to the model's dtype.

**9. `gather_batch`** (lines 162–165)

```python
            q = store[layer][tables].flatten(1, 2)[:, :max_len]
            s = scales[layer][tables].flatten(1, 2)[:, :max_len]
            out.append(self._dequantize(q, s))
        return (out[0] * self.key_scales[layer]).to(self.dtype), out[1].to(self.dtype)
```

- The same for every sequence at once (Week 7's batched decode), keys multiplied back.

**10. `Int4PagedKVPool`** (lines 168–176)

```python
class Int4PagedKVPool(Int8PagedKVPool):
    """4-bit codes, two per byte, with one FP16 scale per group of 32 values.

    Codes are -7..7 (scale = max |x| / 7), stored as code + 8 (1..15) in one 4-bit nibble:
    byte = low | high << 4. Groups of 32 instead of 64 halve how far one outlier reaches.
    Qwen: 3,072 bytes of codes + 192 scales x 2 B = 3,456 B per token (3.56x fewer than FP16).
    """

    GROUP = 32
```

- Everything but storage and (de)quantization is inherited, key scales included.

**11. INT4 storage** (lines 178–187)

```python
    def _allocate(self, shape: tuple[int, ...], device) -> None:
        *lead, head_dim = shape
        self.group = min(self.GROUP, head_dim)  # tiny test models have head_dim 16
        if head_dim % self.group or head_dim % 2:
            raise ValueError(f"head_dim {head_dim} must be even and a multiple of {self.group}")
        codes, groups = (*lead, head_dim // 2), (*lead, head_dim // self.group)
        self.k = torch.zeros(codes, dtype=torch.uint8, device=device)
        self.v = torch.zeros(codes, dtype=torch.uint8, device=device)
        self.k_scale = torch.zeros(groups, dtype=torch.float16, device=device)
        self.v_scale = torch.zeros(groups, dtype=torch.float16, device=device)
```

- `min(32, head_dim)`: the tiny test model has head_dim 16, so its group is 16.
- Codes: `uint8` with half the width. Scales: one per group.

**12. INT4 (de)quantization** (lines 189–196)

```python
    def _quantize(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        groups = x.float().unflatten(-1, (-1, self.group))  # [..., d] -> [..., d / 32, 32]
        q, scale = quantize_symmetric(groups, levels=7)
        return pack_int4(q.flatten(-2)), scale

    def _dequantize(self, q: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        groups = unpack_int4(q).unflatten(-1, (-1, self.group)).float()
        return (groups * scale.float().unsqueeze(-1)).flatten(-2)
```

- `unflatten` splits the last dimension into groups of 32; each group gets its own scale (levels 7).
- Codes are packed two per byte; reading unpacks, multiplies each group by its scale and flattens back.

**13. `quantize_symmetric`** (lines 199–204)

```python
def quantize_symmetric(x: torch.Tensor, levels: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Absmax over the last dim onto -levels..levels: int8 codes and FP16 scales."""
    scale = (x.abs().amax(dim=-1).float() / levels).clamp(min=1e-5)  # all-zero group: no 0/0
    scale = scale.to(torch.float16).float()  # quantize with the scale exactly as it is stored
    q = torch.round(x.float() / scale.unsqueeze(-1)).clamp(-levels, levels).to(torch.int8)
    return q, scale.to(torch.float16)
```

- Week 7's INT8 function with the number of levels as a parameter: 127 for INT8, 7 for INT4.
- The scale is rounded to FP16 before computing codes, so writer and reader use the same number.

**14. `pack_int4`** (lines 207–210)

```python
def pack_int4(q: torch.Tensor) -> torch.Tensor:
    """int8 codes -7..7 [..., d] -> uint8 [..., d / 2]: two codes per byte, +8 so both fit 0..15."""
    u = (q + 8).to(torch.uint8)
    return u[..., 0::2] | (u[..., 1::2] << 4)
```

- +8 makes every code 1…15. Even positions go in the low nibble, odd in the high one.

**15. `unpack_int4`** (lines 213–216)

```python
def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """The inverse of pack_int4: uint8 [..., d / 2] -> int8 codes [..., d]."""
    low, high = (packed & 0x0F).to(torch.int8) - 8, (packed >> 4).to(torch.int8) - 8
    return torch.stack((low, high), dim=-1).flatten(-2)  # interleave back: low, high, low, ...
```

- Masks and shifts back, −8, then interleaves low, high, low, … into the original order.

**16. `quantize_int8`** (lines 219–221)

```python
def quantize_int8(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric absmax quantization over the last dim: [..., d] -> int8 [..., d], scale [...]."""
    return quantize_symmetric(x, levels=127)
```

- Now one line: symmetric quantization with 127 levels.

#### File 2 of 8 (edit this file): `folio/engine/factory.py`

INT4 in the block arithmetic and the factory.

**1. Import** (lines 5–5)

```python
import torch
```

- For the type of `key_scales`.

**2. The docstring** (lines 21–21)

```python
    kv_dtype="int4": half a byte per value plus a 2-byte scale per 32 values: 3,456 B for Qwen.
```

- The INT4 bytes per token for Qwen.

**3. INT4 bytes per token** (lines 27–29)

```python
    if kv_dtype == "int4":
        group = min(32, c.head_dim)  # as Int4PagedKVPool chooses it
        return heads * (c.head_dim // 2 + 2 * (c.head_dim // group))
```

- Half a byte per value plus 2 bytes per group, with the group chosen as the pool chooses it.

**4. The parameter** (lines 47–47)

```python
    key_scales: torch.Tensor | None = None,
```

- Passed straight to the runner.

**5. The runner** (lines 58–60)

```python
    runner = PagedRunner(
        model, num_blocks, block_size, allocate=False, kv_dtype=kv_dtype, key_scales=key_scales
    )
```

- Gets the scales.

#### File 3 of 8 (edit this file): `folio/model/runner.py`

The runner chooses among three pools.

**1. Import** (lines 9–9)

```python
from folio.cache.paged import Int4PagedKVPool, Int8PagedKVPool, PagedKVPool
```

- The new pool.

**2. The parameter** (lines 128–128)

```python
        key_scales: torch.Tensor | None = None,
```

- Calibrated scales, or none.

**3. Choosing the pool** (lines 135–140)

```python
        pools = {"auto": PagedKVPool, "int8": Int8PagedKVPool, "int4": Int4PagedKVPool}
        if kv_dtype not in pools:
            raise ValueError(
                f"kv_dtype must be 'auto' (the model's dtype), 'int8' or 'int4', got {kv_dtype!r}"
            )
        pool_class = pools[kv_dtype]
```

- A dict from name to class; an unknown name is refused with the three choices.

**4. Setting the scales** (lines 145–146)

```python
        if key_scales is not None:  # calibrated per-channel key scales (quantized pools only)
            self.pool.set_key_scales(key_scales)
```

- Only quantized pools have `set_key_scales`.

#### File 4 of 8 (new file): `folio/quality/calibrate.py`

Measure the key scales once.

**1. Why, and the commands** (lines 1–24)

```python
"""Per-channel key scales for the INT8 and INT4 KV pools (A-W8-D2).

Qwen's keys have a few channels about 30x larger than the rest. With one scale per head (or
group), those channels set the scale and every ordinary key gets only a few levels: INT8
cost 8% perplexity (A-W8-D1). The fix: measure each channel's largest |key| on calibration
text once, divide keys by it before quantizing and multiply back after. Then every channel
spans about the same range.

    python scripts/calibrate_kv.py      # writes results/kv-calibration.pt
    python -m folio.server --runner paged --kv-dtype int4 --kv-calibration results/kv-calibration.pt

Calibrate on text the evaluation never sees (WikiText-2 *train*; perplexity uses *test*).
"""

from __future__ import annotations

from pathlib import Path

import torch

from folio.engine.blocks import num_blocks_for
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner
```

- Calibrate on text the evaluation never sees.

**2. `calibrate_key_scales`** (lines 27–48)

```python
@torch.no_grad()
def calibrate_key_scales(
    model: Qwen2ForCausalLM, token_ids: list[int], chunk: int = 512
) -> torch.Tensor:
    """The largest |key| per layer, KV head and channel: [layers, kv_heads, head_dim]."""
    c = model.cfg
    amax = torch.zeros(c.num_hidden_layers, c.num_key_value_heads, c.head_dim)
    runner = PagedRunner(model, num_blocks=num_blocks_for(chunk), kv_dtype="auto")
    write = runner.pool.write

    def observe(layer, k, v, slot_mapping, check=False):  # watch every key on its way in
        amax[layer] = torch.maximum(amax[layer], k.abs().amax(dim=0).float().cpu())
        write(layer, k, v, slot_mapping, check)

    runner.pool.write = observe  # this runner only; the class is untouched
    for i, start in enumerate(range(0, len(token_ids), chunk)):
        piece = list(token_ids[start : start + chunk])
        seq = Sequence(f"cal{i}", piece, SamplingParams(max_tokens=1))
        seq.set_status(SequenceStatus.RUNNING)
        runner.logits(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=len(piece)))
        runner.free(seq)
    return amax.clamp(min=1e-3)  # a channel that never moved still divides safely
```

- `observe` wraps this runner's `pool.write`: it updates each channel's largest |key| and then calls the real `write`. The class is untouched.
- Prefill steps only: every key of every token passes through `write` once.
- `clamp(min=1e-3)`: a channel that never moved still divides safely.

**3. Saving** (lines 51–53)

```python
def save_key_scales(scales: torch.Tensor, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(scales, path)
```

- A plain tensor file.

**4. Loading** (lines 56–57)

```python
def load_key_scales(path: str | Path) -> torch.Tensor:
    return torch.load(path, weights_only=True)  # weights_only: a plain tensor, no pickled code
```

- `weights_only=True`: loads a plain tensor and refuses pickled code.

#### File 5 of 8 (edit this file): `folio/quality/perplexity.py`

Perplexity with calibrated scales.

**1. The parameter** (lines 52–52)

```python
    key_scales: torch.Tensor | None = None,
```

- Passed to the runner.

**2. The runner** (lines 61–63)

```python
    runner = PagedRunner(
        model, num_blocks=num_blocks_for(window) + 1, kv_dtype=kv_dtype, key_scales=key_scales
    )
```

- Gets the scales.

**3. In the result** (lines 68–68)

```python
        "calibrated": key_scales is not None,
```

- So every row says whether it was calibrated.

#### File 6 of 8 (edit this file): `folio/server/__main__.py`

`--kv-dtype int4` and `--kv-calibration`.

**1. Import** (lines 26–26)

```python
from folio.quality.calibrate import load_key_scales
```

- To load the scales file.

**2. Flags** (lines 62–65)

```python
    ap.add_argument(
        "--kv-dtype", default="auto", choices=["auto", "int8", "int4"], help="KV precision"
    )
    ap.add_argument("--kv-calibration", help="key scales from scripts/calibrate_kv.py (int8/int4)")
```

- `int4` joins the choices. `--kv-calibration` takes the file from `scripts/calibrate_kv.py`.

**3. In the config** (lines 99–99)

```python
        "kv_calibration": args.kv_calibration,
```

- Every results file records whether the server used calibrated scales.

**4. Loading** (lines 131–131)

```python
            key_scales=load_key_scales(args.kv_calibration) if args.kv_calibration else None,
```

- Only when the flag is given.

#### File 7 of 8 (new file): `scripts/calibrate_kv.py`

The calibration command.

**1. Usage and imports** (lines 1–13)

```python
"""Measure per-channel key scales on WikiText-2 train and save them for --kv-calibration.

python scripts/calibrate_kv.py --tokens 1024
"""

from __future__ import annotations

import argparse

import pyarrow.parquet as pq

from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.calibrate import calibrate_key_scales, save_key_scales
```

- Reads the train split straight from the Parquet file the download script saved.

**2. `main`** (lines 16–35)

```python
def main(argv: list[str] | None = None) -> None:
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--train", default="data/raw/wikitext2/train.parquet")
    ap.add_argument("--tokens", type=int, default=1024)
    ap.add_argument("--out", default="results/kv-calibration.pt")
    args = ap.parse_args(argv)
    model = Qwen2ForCausalLM.from_pretrained(args.model)
    lines = pq.read_table(args.train).column("text").to_pylist()
    ids = AutoTokenizer.from_pretrained(args.model)("".join(lines[:2_000]))["input_ids"]
    scales = calibrate_key_scales(model, ids[: args.tokens])
    save_key_scales(scales, args.out)
    ratio = (scales.amax(dim=-1) / scales.median(dim=-1).values).max()
    print(f"wrote {args.out}: {tuple(scales.shape)}, largest channel / median = {ratio:.0f}x")


if __name__ == "__main__":
    main()
```

- 1,024 tokens from the start of WikiText-2 train.
- Prints the largest channel ÷ median channel: about 44× for Qwen.

#### File 8 of 8 (edit this file): `scripts/perplexity.py`

Calibrated perplexity from the command line.

**1. Import** (lines 17–17)

```python
from folio.quality.calibrate import load_key_scales
```

- To load the scales file.

**2. Arguments** (lines 26–27)

```python
    ap.add_argument("--kv-dtypes", nargs="+", default=["auto", "int8", "int4"])
    ap.add_argument("--kv-calibration", help="key scales from scripts/calibrate_kv.py")
```

- INT4 is measured by default now; `--kv-calibration` is optional.

**3. Loading** (lines 43–43)

```python
    scales = load_key_scales(args.kv_calibration) if args.kv_calibration else None
```

- Once, before the loop.

**4. Each precision** (lines 46–49)

```python
        key_scales = scales if kv_dtype != "auto" else None  # FP16 has nothing to calibrate
        row = kv_perplexity(
            model, ids, kv_dtype, args.window, args.prefill, args.windows, key_scales
        )
```

- The unquantized cache has nothing to calibrate, so it never gets scales.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/cache/test_int4_pool.py`

Packing, the pool, calibration and the engine.

**1. Imports** (lines 1–21)

```python
from pathlib import Path

import pytest
import torch

from folio.cache.paged import (
    Int4PagedKVPool,
    Int8PagedKVPool,
    PagedKVPool,
    pack_int4,
    unpack_int4,
)
from folio.engine.factory import build_paged_engine, kv_bytes_per_token
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.quality.calibrate import calibrate_key_scales, load_key_scales, save_key_scales
from folio.quality.perplexity import kv_perplexity

QWEN = Path("models/Qwen2.5-0.5B-Instruct")
```

- The pools, packing, the factory and calibration.

**2. Round trip** (lines 24–28)

```python
def test_pack_unpack_round_trip():
    codes = torch.arange(-7, 8, dtype=torch.int8).repeat(2)[:30].reshape(3, 10)
    packed = pack_int4(codes)
    assert packed.dtype == torch.uint8 and packed.shape == (3, 5)
    assert torch.equal(unpack_int4(packed), codes)
```

- Every code −7…7 survives packing and unpacking.

**3. The layout** (lines 31–33)

```python
def test_pack_layout():
    # codes -7 (stored 1) then 7 (stored 15): one byte, low nibble first: 0xF1
    assert pack_int4(torch.tensor([-7, 7], dtype=torch.int8)).item() == 0xF1
```

- −7 then 7: stored 1 and 15, so one byte 0xF1 (low nibble first).

**4. Rounding error** (lines 36–42)

```python
def test_round_trip_error_within_half_a_step():
    pool = Int4PagedKVPool(1, 4, 16, 2, 64, torch.float32)
    x = torch.randn(10, 2, 64)
    q, scale = pool._quantize(x)
    back = pool._dequantize(q, scale)
    step = scale.float().repeat_interleave(32, dim=-1)  # each value's own group scale
    assert ((back - x).abs() <= 0.51 * step + 1e-6).all()
```

- Every value within half a step of its own group's scale.

**5. Qwen's bytes** (lines 45–51)

```python
def test_qwen_bytes_per_block():
    def pool(cls):
        return cls(24, 1, 16, 2, 64, torch.float16)

    assert pool(Int4PagedKVPool).bytes_per_block == 16 * 3_456 == 55_296
    assert pool(Int8PagedKVPool).bytes_per_block == 101_376
    assert pool(PagedKVPool).bytes_per_block == 196_608
```

- 55,296 (INT4), 101,376 (INT8), 196,608 (FP16) per 16-token block.

**6. Write and gather** (lines 54–63)

```python
def test_write_then_gather():
    pool = Int4PagedKVPool(2, 4, 16, 2, 64, torch.float32)
    k, v = torch.randn(6, 2, 64), torch.randn(6, 2, 64)
    slots = torch.tensor([16, 17, 18, 48, 49, 50])  # blocks 1 and 3
    pool.write(1, k, v, slots)
    gk, gv = pool.gather(1, torch.tensor([1, 3]), 19)
    keep = [0, 1, 2, 16, 17, 18]
    assert (gk[keep] - k).abs().max() < 0.35 and (gv[keep] - v).abs().max() < 0.35
    bk, bv = pool.gather_batch(1, torch.tensor([[1, 3]]), 19)
    torch.testing.assert_close(bk[0], gk)
```

- Slots in blocks 1 and 3; both gathers agree.

**7. The fix, in miniature** (lines 66–80)

```python
def test_key_scales_tame_outlier_channels():
    k = torch.randn(32, 2, 64, generator=torch.Generator().manual_seed(0))
    k[..., 5] *= 40  # one huge channel, like Qwen's
    v = torch.zeros_like(k)
    slots = torch.arange(32)
    errors = []
    for scales in (None, k.abs().amax(dim=0)):
        pool = Int4PagedKVPool(1, 2, 16, 2, 64, torch.float32)
        if scales is not None:
            pool.set_key_scales(scales.unsqueeze(0))
        pool.write(0, k, v, slots)
        gk, _ = pool.gather(0, torch.tensor([0, 1]), 32)
        ordinary = [c for c in range(64) if c != 5]
        errors.append((gk - k)[..., ordinary].abs().mean().item())
    assert errors[1] < errors[0] / 3  # ordinary channels get their levels back (~4.5x here)
```

- Channel 5 is 40× the rest, like Qwen's keys. With its own scale, the other channels' error drops more than 3× (about 4.5× here).
- A fixed seed: the margin is checked on the same data every run.

**8. Bad scales** (lines 83–88)

```python
def test_bad_key_scales():
    pool = Int8PagedKVPool(1, 2, 16, 2, 64)
    with pytest.raises(ValueError, match="positive"):
        pool.set_key_scales(torch.zeros(1, 2, 64))
    with pytest.raises(ValueError):
        pool.set_key_scales(torch.ones(2, 2, 64))
```

- Zeros, or the wrong shape, are refused.

**9. ** (lines 91–94)

```python
def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=256)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- The tiny random model.

**10. Calibration** (lines 97–104)

```python
def test_calibration_shape_and_file(tmp_path):
    model = tiny_model()
    scales = calibrate_key_scales(model, list(range(1, 100)), chunk=40)
    c = tiny_config()
    assert scales.shape == (c.num_hidden_layers, c.num_key_value_heads, c.head_dim)
    assert (scales > 0).all()
    save_key_scales(scales, tmp_path / "k.pt")
    assert torch.equal(load_key_scales(tmp_path / "k.pt"), scales)
```

- One positive scale per layer, head and channel; saved and loaded unchanged.

**11. INT4 in the engine** (lines 107–120)

```python
def test_int4_engine_holds_more_and_finishes():
    model = tiny_model()
    budget = 64 * 16 * kv_bytes_per_token(model)  # 64 full-precision blocks
    engine = build_paged_engine(model, kv_budget_bytes=budget, kv_dtype="int4")
    assert engine.scheduler.block_manager.allocator.num_blocks > 64 * 3
    for i in range(3):
        engine.add_request(f"r{i}", [i + 1] * 20, SamplingParams(temperature=0, max_tokens=12))
    while engine.has_unfinished():
        engine.step()
    assert all(s.num_output_tokens == 12 for s in engine.seqs.values())
    assert (
        engine.scheduler.block_manager.num_free_blocks
        == engine.scheduler.block_manager.allocator.num_blocks
    )
```

- More than 3× the blocks of FP16 in the same budget; three requests finish and every block comes back.

**12. Tiny perplexity** (lines 123–132)

```python
def test_tiny_perplexity_order():
    model = tiny_model()
    ids = torch.randint(
        0, tiny_config().vocab_size, (130,), generator=torch.Generator().manual_seed(0)
    ).tolist()
    ppl = {
        d: kv_perplexity(model, ids, d, window=64, prefill=8)["perplexity"]
        for d in ("auto", "int4")
    }
    assert ppl["int4"] == pytest.approx(ppl["auto"], rel=0.1)
```

- INT4 within 10% on the tiny random model.

**13. Real Qwen, calibrated** (lines 135–153)

```python
@pytest.mark.model
def test_qwen_calibrated_quality():
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    model = Qwen2ForCausalLM.from_pretrained(QWEN)
    tok = AutoTokenizer.from_pretrained(QWEN)
    train = "".join(
        pq.read_table("data/raw/wikitext2/train.parquet").column("text").to_pylist()[:2_000]
    )
    scales = calibrate_key_scales(model, tok(train)["input_ids"][:1_024])
    ids = tok(Path("data/processed/wikitext2_test.txt").read_text()[:20_000])["input_ids"]

    def ppl(kv_dtype, key_scales=None):
        return kv_perplexity(model, ids, kv_dtype, 256, 32, 1, key_scales)["perplexity"]

    full = ppl("auto")
    assert ppl("int8", scales) < full * 1.01  # calibrated INT8: within 1%
    assert ppl("int4", scales) < ppl("int4")  # calibration helps INT4 a lot
```

- Calibrated INT8 within 1% of unquantized; calibration helps INT4.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/cache/test_int4_pool.py -q -m 'not model'
```

You should see:

```
10 passed, 1 deselected
```

**2. Run today's real-model test**

Loads the downloaded Qwen weights and real WikiText-2 text. A minute or two on a laptop CPU.

```bash
pytest tests/cache/test_int4_pool.py -q -m model
```

You should see:

```
1 passed
```

**3. Calibrate and measure**

Writes the 13 KB scales file, then measures all three precisions with it. Compare with yesterday's INT8 number.

```bash
python scripts/calibrate_kv.py
python scripts/perplexity.py --windows 4 --kv-calibration results/kv-calibration.pt
```

You should see:

```
wrote results/kv-calibration.pt: (24, 2, 64), largest channel / median = 44x
{"kv_dtype": "auto", ...}
{"kv_dtype": "int8", "calibrated": true, "perplexity": 17.7..., ...}
{"kv_dtype": "int4", "calibrated": true, "perplexity": 19.8..., ...}
```

**4. Run every check CI runs**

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

In `notes/a/W8D2.md`: your calibrated INT8 and INT4 perplexities, and the outlier finding in two sentences.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/cache/paged.py
  modified:   folio/engine/factory.py
  modified:   folio/model/runner.py
  modified:   folio/quality/perplexity.py
  modified:   folio/server/__main__.py
  modified:   scripts/perplexity.py
Untracked files:
  folio/quality/calibrate.py
  notes/a/W8D2.md
  scripts/calibrate_kv.py
  tests/cache/test_int4_pool.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/paged.py folio/engine/factory.py folio/model/runner.py folio/quality/perplexity.py folio/server/__main__.py scripts/perplexity.py folio/quality/calibrate.py notes/a/W8D2.md scripts/calibrate_kv.py tests/cache/test_int4_pool.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): an INT4 KV pool (two codes per byte, groups of 32) and calibrated per-channel key scales"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w8d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): an INT4 KV pool (two codes per byte, groups of 32) and calibrated per-channel key scales (A-W8-D2)" --body "Adds Int4PagedKVPool (two codes per byte, a scale per 32 values), calibrated per-channel key scales (folio/quality/calibrate.py, scripts/calibrate_kv.py, --kv-calibration), and INT4 in the factory and server."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why did INT8 lose quality in the keys but not the values?**

A few key channels are 30–40× larger than the rest. One absmax scale per head is set by them, so ordinary key channels get very few codes. Values have no such outliers.

**Q: Write what happens to a key on write and on read once calibrated scales are set.**

Write: k / s (per layer, head, channel), then quantize. Read: dequantize, then multiply by s.

**Q: Why calibrate on WikiText-2 train and not on test?**

Perplexity is measured on test. Tuning anything on the evaluation text would flatter the result.

**Q: Codes 3 and −2 → which byte?**

Stored as 11 and 6: 11 | 6 << 4 = 11 + 96 = 107 (0x6B).

**Q: Bytes per token for Qwen with INT4 in groups of 32?**

96 heads (2 × 24 × 2) × (32 code bytes + 2 scales × 2 B) = 96 × 36 = 3,456.

**Q: [Interview] Your INT8 KV cache costs 4% perplexity. How do you find and fix the cause?**

Quantize keys and values separately to find which side loses. Look at per-channel magnitudes: outlier key channels set the per-head scale. Fix with per-channel smoothing (scales calibrated offline on held-out text, divided out before quantizing and multiplied back after) or finer groups, then re-measure.

Needs: A-W8-D1 (perplexity through the cache)

Unblocks: A-W8-D3 (calibrated scales), C-W8-D2 (INT8 for the energy runs)

## A-W8-D3: The quality table: perplexity, bytes and users for each precision

Week 8, day 3 · Must · learn 18 min, build 38 min

**Today's goal:** Put both sides of the trade in one generated table: what each KV precision costs in perplexity and buys in users per GiB.

### Before you start

- INT4 and calibrated key scales are merged (A-W8-D2).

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
git switch -c a/w8d3-work
```

You should see:

```
Switched to a new branch 'a/w8d3-work'
```

### Step 1: Understand the idea (8 min)

**One table, both sides of the trade.** Track A's research question is: what does each KV precision cost in quality, and what does it buy in users? Today's table answers both in one place:

| Column | Where it comes from |
|---|---|
| Perplexity | `scripts/perplexity.py --kv-calibration ...`, one JSON line per precision |
| Change | perplexity ÷ the unquantized row's − 1 |
| Bytes / token | the same arithmetic as the server (`folio/utils/memory.py`, Week 1) |
| Users in 1 GiB | whole 16-token blocks in the budget ÷ blocks per user |

**Users, the careful way.** A user of 1,024 tokens needs `ceil(1024 / 16)` = 64 blocks. 1 GiB holds `1,073,741,824 // (16 × 12,288)` = 5,461 FP16 blocks, so 85 users. A user of 1,025 tokens needs a 65th block, so 84. Counting whole blocks is what the block manager does, so the table predicts what the server will admit.

**Generate, never edit.** `python -m folio.quality.report` reads the perplexity lines, writes `results/quality.json` (schema `folio.quality/v1`) and rewrites the README between `<!-- quality-table:start -->` and `<!-- quality-table:end -->`. Week 7's `update_readme` gains `start` and `end` parameters, so the same function fills both tables.

**Label what you measured.** Today's numbers come from a laptop CPU in float32 weights: informal. The row is called "Unquantized", not "FP16", because on a laptop that cache is float32; the footnote says the bytes assume an FP16 cache, as on the T4.

**Today's numbers** (4 windows, 1,792 tokens): unquantized 17.76; INT8 +3.9% → **+0.1%** with calibrated keys; INT4 +189% → **+11.7%** with calibrated keys. INT8 fits 1.94× the users, INT4 3.56×.

**The calibration file is committed.** `results/kv-calibration.pt` is 13 KB and generated by a command, so it goes in the repository: anyone can serve with `--kv-calibration` without recalibrating.

### Step 2: Read (10 min)

Read: [Unlocking Longer Generation with Key-Value Cache Quantization](https://huggingface.co/blog/kv-cache-quantization) by Hugging Face blog (Raushan Turganbay) (article, checked 2026-11-29)

Sections "Implementation Details" and "Comparing performance of fp16 and quantized cache".

Look for:

- Why keys and values are quantized per token here, and the residual full-precision window.
- The perplexity comparison on PG-19.
- Memory saved vs speed cost.

### Step 3: Write the code (18 min)

#### File 1 of 5 (edit this file): `README.md`

The quality section.

**1. Quality** (lines 97–114)

```markdown
### Quality: what each KV precision costs

WikiText-2 perplexity decoded through the paged KV cache (`folio/quality/perplexity.py`).
Keys are smoothed with per-channel scales calibrated offline on WikiText-2 *train*
(`scripts/calibrate_kv.py`), because a few of Qwen's key channels are about 40× larger than the
rest. Generated by `python -m folio.quality.report`:

<!-- quality-table:start -->
| KV cache | Perplexity | Change | Bytes / token | Users in 1 GiB |
|---|---:|---:|---:|---:|
| Unquantized | 17.76 | — | 12,288 | 85 |
| INT8 | 18.45 | +3.9% | 6,336 | 165 |
| INT8, calibrated keys | 17.78 | +0.1% | 6,336 | 165 |
| INT4 | 51.31 | +188.9% | 3,456 | 303 |
| INT4, calibrated keys | 19.83 | +11.7% | 3,456 | 303 |

*WikiText-2 test, 1,792 tokens scored in 512-token windows; Apple laptop CPU, float32 weights, informal. Bytes assume an FP16 cache, as on the T4; users: 1,024-token requests.*
<!-- quality-table:end -->
```

- Two sentences of method and why keys are calibrated, then the generated table between its markers.

#### File 2 of 5 (edit this file): `folio/bench/table.py`

One README updater for every table.

**1. `start` and `end`** (lines 48–58)

```python
def update_readme(readme: str | Path, table: str, start: str = START, end: str = END) -> None:
    """Replace whatever is between the two markers with the new table."""
    path = Path(readme)
    text = path.read_text()
    if start not in text or end not in text:
        raise ValueError(f"{readme} has no {start} ... {end} markers")
    new = re.sub(
        re.escape(start) + ".*?" + re.escape(end),
        lambda _: f"{start}\n{table}\n{end}",
        text,
        flags=re.DOTALL,
```

- Default to the progression table's markers, so Week 7's callers don't change.

#### File 3 of 5 (new file): `folio/quality/report.py`

The table, its JSON and the README update.

**1. Usage, imports, constants** (lines 1–23)

```python
"""The quality table: what each KV precision costs in perplexity and buys in users.

    python scripts/perplexity.py --kv-calibration results/kv-calibration.pt > ppl.jsonl
    python -m folio.quality.report ppl.jsonl --device "T4, FP16 weights" --readme README.md

Perplexity rows come from scripts/perplexity.py (one JSON object per line). Users come from
the same bytes-per-token arithmetic as the server (folio/utils/memory.py), so the two agree.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from folio.bench.table import update_readme
from folio.engine.blocks import BLOCK_SIZE
from folio.utils.memory import FP16, INT4, INT8, blocks_for_budget, head_dim, kv_bytes_per_token

QUALITY_SCHEMA = "folio.quality/v1"
GIB = 1024**3
START, END = "<!-- quality-table:start -->", "<!-- quality-table:end -->"
```

- The two commands: measure, then report.
- Bytes come from Week 1's `folio/utils/memory.py`, the same arithmetic the server uses.

**2. `bytes_per_token`** (lines 26–33)

```python
def bytes_per_token(cfg: dict, kv_dtype: str) -> int:
    """KV bytes per token, scales included: 12,288 / 6,336 / 3,456 B for Qwen2.5-0.5B."""
    if kv_dtype == "int8":  # one FP16 scale per head
        return kv_bytes_per_token(cfg, INT8, scale_bytes=2)
    if kv_dtype == "int4":  # one FP16 scale per group of 32 values
        group = min(32, head_dim(cfg))
        return kv_bytes_per_token(cfg, INT4, scale_bytes=2 * (head_dim(cfg) // group))
    return kv_bytes_per_token(cfg, FP16)
```

- INT8: one 2-byte scale per head. INT4: one per group of 32 (as the pool chooses it). Otherwise FP16.

**3. `users_that_fit`** (lines 36–38)

```python
def users_that_fit(kv_budget: int, bpt: int, tokens_per_user: int) -> int:
    """Whole users of tokens_per_user tokens (prompt + output) in a KV budget, in blocks."""
    return blocks_for_budget(kv_budget, bpt, BLOCK_SIZE) // math.ceil(tokens_per_user / BLOCK_SIZE)
```

- Whole blocks in the budget ÷ whole blocks per user, as the block manager counts.

**4. `build_quality`** (lines 41–71)

```python
def build_quality(
    runs: list[dict], cfg: dict, kv_budget: int, tokens_per_user: int, device: str
) -> dict:
    """One row per (kv_dtype, calibrated): perplexity, change vs FP16, bytes and users."""
    base = [r for r in runs if r["kv_dtype"] == "auto"]
    if not base:
        raise ValueError("the runs need an FP16 ('auto') row to compare against")
    fp = base[0]["perplexity"]
    rows = []
    for r in runs:
        bpt = bytes_per_token(cfg, r["kv_dtype"])
        rows.append(
            {
                "kv_dtype": "fp16" if r["kv_dtype"] == "auto" else r["kv_dtype"],
                "calibrated": bool(r.get("calibrated")),
                "perplexity": r["perplexity"],
                "change_pct": 100 * (r["perplexity"] / fp - 1),
                "bytes_per_token": bpt,
                "users": users_that_fit(kv_budget, bpt, tokens_per_user),
            }
        )
    return {
        "schema": QUALITY_SCHEMA,
        "device": device,
        "text": "WikiText-2 test",
        "tokens_scored": base[0]["tokens_scored"],
        "window": base[0]["window"],
        "kv_budget_bytes": kv_budget,
        "tokens_per_user": tokens_per_user,
        "rows": rows,
    }
```

- Refuses runs without an unquantized row: nothing to compare against.
- One row per run: perplexity, the change in %, bytes and users. `auto` is renamed `fp16` in the file.

**5. `quality_table`** (lines 74–94)

```python
def quality_table(doc: dict) -> str:
    """Markdown: one line per precision, the unquantized cache first."""
    budget = doc["kv_budget_bytes"] / GIB
    lines = [
        f"| KV cache | Perplexity | Change | Bytes / token | Users in {budget:g} GiB |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in doc["rows"]:
        name = "Unquantized" if r["kv_dtype"] == "fp16" else r["kv_dtype"].upper()
        name += ", calibrated keys" if r["calibrated"] else ""
        change = "—" if r["kv_dtype"] == "fp16" else f"{r['change_pct']:+.1f}%"
        lines.append(
            f"| {name} | {r['perplexity']:.2f} | {change} | {r['bytes_per_token']:,} | "
            f"{r['users']} |"
        )
    lines.append(
        f"\n*{doc['text']}, {doc['tokens_scored']:,} tokens scored in {doc['window']}-token "
        f"windows; {doc['device']}. Bytes assume an FP16 cache, as on the T4; users: "
        f"{doc['tokens_per_user']:,}-token requests.*"
    )
    return "\n".join(lines)
```

- "Unquantized" for the first row; precision names upper-cased, plus ", calibrated keys".
- The footnote states the text, tokens, window, device and the FP16 assumption.

**6. Command line** (lines 97–120)

```python
def main(argv: list[str] | None = None) -> str:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", help="JSON lines from scripts/perplexity.py")
    ap.add_argument("--config", default="models/Qwen2.5-0.5B-Instruct/config.json")
    ap.add_argument("--device", required=True, help='where it ran, e.g. "T4, FP16 weights"')
    ap.add_argument("--kv-budget-gib", type=float, default=1.0)
    ap.add_argument("--tokens-per-user", type=int, default=1024)
    ap.add_argument("--out", default="results/quality.json")
    ap.add_argument("--readme", help="also fill the README's quality-table markers")
    args = ap.parse_args(argv)
    runs = [json.loads(line) for line in Path(args.runs).read_text().splitlines() if line.strip()]
    cfg = json.loads(Path(args.config).read_text())
    budget = int(args.kv_budget_gib * GIB)
    doc = build_quality(runs, cfg, budget, args.tokens_per_user, args.device)
    Path(args.out).write_text(json.dumps(doc, indent=2) + "\n")
    table = quality_table(doc)
    if args.readme:
        update_readme(args.readme, table, START, END)
    print(table)
    return table


if __name__ == "__main__":
    main()
```

- `--device` is required: a table must say where it was measured.

#### File 4 of 5 (generated): `results/kv-calibration.pt`

Yesterday's key scales, committed so anyone can serve with `--kv-calibration`.

```bash
python scripts/calibrate_kv.py
```

#### File 5 of 5 (generated): `results/quality.json`

The table as data, written by the report.

```bash
python scripts/perplexity.py --windows 4 --kv-calibration results/kv-calibration.pt > ppl.jsonl
python -m folio.quality.report ppl.jsonl --device "Apple laptop CPU, float32 weights, informal" --readme README.md
```

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/quality/test_report.py`

The arithmetic and the files.

**1. Qwen's config** (lines 1–20)

```python
import json

import pytest

from folio.model.config import tiny_config
from folio.quality.report import (
    GIB,
    build_quality,
    bytes_per_token,
    main,
    quality_table,
    users_that_fit,
)

QWEN = {  # the fields bytes_per_token reads, from models/Qwen2.5-0.5B-Instruct/config.json
    "hidden_size": 896,
    "num_attention_heads": 14,
    "num_hidden_layers": 24,
    "num_key_value_heads": 2,
}
```

- Only the four fields the arithmetic reads.

**2. `run`** (lines 23–25)

```python
def run(kv_dtype: str, ppl: float, calibrated: bool = False) -> dict:
    return {"kv_dtype": kv_dtype, "calibrated": calibrated, "perplexity": ppl,
            "tokens_scored": 1792, "window": 512}  # fmt: skip
```

- A perplexity line, as the script prints it.

**3. Qwen** (lines 28–29)

```python
def test_qwen_bytes_per_token():
    assert [bytes_per_token(QWEN, d) for d in ("auto", "int8", "int4")] == [12_288, 6_336, 3_456]
```

- 12,288 / 6,336 / 3,456.

**4. Tiny model** (lines 32–36)

```python
def test_tiny_int4_uses_one_group_per_head():
    cfg = tiny_config()  # head_dim 16: one group of 16, as Int4PagedKVPool chooses
    tiny = {k: getattr(cfg, k) for k in QWEN}
    heads = 2 * cfg.num_hidden_layers * cfg.num_key_value_heads
    assert bytes_per_token(tiny, "int4") == heads * (16 // 2 + 2)
```

- head_dim 16: one group per head, as the pool chooses.

**5. Whole blocks** (lines 39–42)

```python
def test_users_count_whole_blocks():
    # 1 GiB / (16 x 12,288 B) = 5,461 blocks; a 1,024-token user needs 64 of them
    assert users_that_fit(GIB, 12_288, 1024) == 85
    assert users_that_fit(GIB, 12_288, 1025) == 84  # 65 blocks: the 1,025th token needs a block
```

- 1,024 tokens: 85 users; 1,025 tokens need a 65th block: 84.

**6. Rows** (lines 45–50)

```python
def test_build_quality_rows():
    doc = build_quality([run("auto", 20.0), run("int8", 21.0, True)], QWEN, GIB, 1024, "test")
    fp, q = doc["rows"]
    assert fp["kv_dtype"] == "fp16" and fp["change_pct"] == 0
    assert q["change_pct"] == pytest.approx(5.0) and q["calibrated"]
    assert q["users"] > fp["users"]
```

- The change is relative to the unquantized row; INT8 fits more users.

**7. No baseline** (lines 53–55)

```python
def test_needs_an_unquantized_row():
    with pytest.raises(ValueError, match="FP16"):
        build_quality([run("int8", 21.0)], QWEN, GIB, 1024, "test")
```

- A clear error.

**8. The text** (lines 58–62)

```python
def test_table_text():
    doc = build_quality([run("auto", 20.0), run("int4", 25.0, True)], QWEN, GIB, 1024, "T4")
    table = quality_table(doc)
    assert "| Unquantized | 20.00 | — | 12,288 | 85 |" in table
    assert "| INT4, calibrated keys | 25.00 | +25.0% | 3,456 |" in table
```

- Exact lines, so a format change is a deliberate one.

**9. End to end** (lines 65–76)

```python
def test_main_writes_json_and_readme(tmp_path):
    runs = tmp_path / "ppl.jsonl"
    runs.write_text("\n".join(json.dumps(r) for r in (run("auto", 20.0), run("int8", 20.2))))
    cfg = tmp_path / "config.json"
    cfg.write_text(json.dumps(QWEN))
    readme = tmp_path / "README.md"
    readme.write_text("x\n<!-- quality-table:start -->\nold\n<!-- quality-table:end -->\n")
    out = tmp_path / "quality.json"
    main([str(runs), "--config", str(cfg), "--device", "T4", "--out", str(out),
          "--readme", str(readme)])  # fmt: skip
    assert json.loads(out.read_text())["schema"] == "folio.quality/v1"
    assert "old" not in readme.read_text() and "| INT8 | 20.20 | +1.0%" in readme.read_text()
```

- Writes the JSON and replaces only what's between the markers.

**1. Run today's tests**

Runs only today's tests. `-m 'not model'` skips the ones that load the real weights.

```bash
pytest tests/quality/test_report.py -q -m 'not model'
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

In `notes/a/W8D3.md`: the table, and which row you'd make the default and why.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   README.md
  modified:   folio/bench/table.py
Untracked files:
  folio/quality/report.py
  notes/a/W8D3.md
  results/kv-calibration.pt
  results/quality.json
  tests/quality/test_report.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add README.md folio/bench/table.py folio/quality/report.py notes/a/W8D3.md results/kv-calibration.pt results/quality.json tests/quality/test_report.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(quality): the quality table: perplexity, bytes per token and users per GiB for each KV precision"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w8d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(quality): the quality table: perplexity, bytes per token and users per GiB for each KV precision (A-W8-D3)" --body "Adds folio/quality/report.py: results/quality.json and a README table with perplexity, change, bytes per token and users per GiB for each KV precision. Commits results/kv-calibration.pt."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: 1 GiB of KV at 6,336 B/token: how many 1,024-token users?**

1,073,741,824 // (16 × 6,336) = 10,592 blocks; ÷ 64 = 165 users.

**Q: Why count whole blocks instead of dividing bytes by tokens?**

The block manager allocates whole 16-token blocks, so a user's last partly filled block still takes a full block. Whole blocks predict what the server admits.

**Q: Why is the first row called "Unquantized" and not "FP16"?**

On the laptop the weights and cache are float32. The bytes column assumes an FP16 cache, as on the T4, and the footnote says so.

**Q: What does the report refuse, and why?**

Runs without an unquantized ('auto') row: there would be nothing to compute the change against.

**Q: Why commit results/kv-calibration.pt but generate the README table?**

Both are generated. The table is rewritten by a command from the results; the calibration file is small and needed to serve, so it's committed rather than recomputed by everyone.

**Q: [Interview] INT4 fits 3.6× the users for +11.7% perplexity. Would you ship it?**

Depends on the use: for capacity-bound chat on an edge box, maybe, after checking real tasks, not just perplexity. INT8 with calibrated keys is the safe default: twice the users for no measurable change. I'd offer INT4 as a flag and measure task quality before making it the default.

Needs: A-W8-D2 (INT4 and calibration)

Unblocks: A-W8-D4 (the numbers), C-W8-D3 (the quality table)

## A-W8-D4: design.md: the KV quantization section, and resume bullets

Week 8, day 4 · Must · learn 16 min, build 30 min

**Today's goal:** Write down what the quantized caches store, the outlier finding, the fix, the rejected alternatives and the limits, then four resume bullets with real numbers.

### Before you start

- The quality table is merged (A-W8-D3).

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
git switch -c a/w8d4-work
```

You should see:

```
Switched to a new branch 'a/w8d4-work'
```

### Step 1: Understand the idea (8 min)

**Two documents, two readers.** `docs/design.md` is for an engineer who will change the code: what is stored, why, what we tried and rejected, and what it doesn't buy. `docs/resume.md` is for someone deciding whether to interview you: one line per achievement, each with a number and where it was measured.

**A design section that survives questions.** Today's reading says: state the scope, know the reader, lead with the point. For Track A's section that means:

- **What is stored**, as a table: bytes per token for each pool, so the capacity claims can be checked by hand.
- **The finding**, stated plainly: Qwen's keys have outlier channels; plain INT8 lost 3.9%, INT4 collapsed.
- **The fix**, with the before/after numbers and where they come from.
- **Alternatives we rejected**, each with the reason. This is the part reviewers and interviewers read most: it shows the choice was made, not stumbled into.
- **What it does not buy**: no speed claim, because `gather` expands codes to float before attention and nobody measured a speed-up.

**Honest numbers only.** Every number in both files must trace to a results file, a test or a measured experiment, with its setup (laptop or T4, how many tokens). Two drafting mistakes to avoid, both caught in review of this very page: quoting an experiment's number from memory (the INT4 group-of-64 result has to say which calibration text it used), and claiming something that wasn't measured ("not faster on a laptop").

**Resume bullets.** Verb, what you built, the number, where it's measured:

> Found that Qwen's key outlier channels caused all of INT8's quality loss, and fixed it with offline per-channel key calibration: perplexity change +3.9% → +0.1% (INT8) … (`results/quality.json`; laptop CPU, informal).

Four bullets for Track A. B and C add theirs to the same file later this week.

### Step 2: Read (8 min)

Read: [Technical Writing One: Documents](https://developers.google.com/tech-writing/one/documents) by Google for Developers (docs, checked 2026-11-29)

Sections "State your document's scope", "State your audience", "Summarize key points at the start", "Write for your audience" and "Organize the document to meet your audience's needs".

Look for:

- Scope and audience statements.
- Leading with a summary.
- Organizing around readers' needs.

### Step 3: Write the documents (22 min)

#### File 1 of 2 (edit this file): `docs/design.md`

Track A's design section.

**1. What is stored** (lines 224–237)

```markdown
## KV quantization (Track A)

### What is stored

| Pool | Codes per token and head | Scales | Bytes per token (Qwen) |
|---|---|---|---|
| `PagedKVPool` (FP16) | 64 × 2 B | none | 12,288 |
| `Int8PagedKVPool` | 64 × 1 B, codes −127..127 | one FP16 per token and head | 6,336 (1.94× fewer) |
| `Int4PagedKVPool` | 32 B, two codes −7..7 per byte | one FP16 per 32 values | 3,456 (3.56× fewer) |

Quantization is symmetric absmax: `scale = max |x| / levels`, `code = round(x / scale)`. The
scale is rounded to FP16 *before* the codes are computed, so writer and reader use the same
number. The pool quantizes on `write` and dequantizes on `gather`; attention never sees codes.
INT4 packs codes as `code + 8` (1..15) into nibbles: `byte = low | high << 4`.
```

- Bytes per token for each pool, so every capacity claim can be checked by hand.
- How quantization works, in two sentences: absmax, the FP16-rounded scale, quantize on write and dequantize on gather.

**2. The finding** (lines 239–245)

```markdown
### The finding: Qwen's keys have outlier channels

Plain INT8 raised perplexity by 3.9%, far more than 8-bit rounding should. A one-off
experiment that quantized only keys or only values (2 windows of 256 tokens) put **all of the
loss in the keys**: values alone were free. A few key channels in every layer are 30–40× larger
than the median channel, so they set the scale for the whole head and every other channel
is rounded to a handful of codes. INT4, with only 7 levels each side, collapsed (+189%).
```

- Plain INT8's loss, where it was (keys only) and why (outlier channels).

**3. The fix** (lines 247–260)

```markdown
### The fix: calibrated per-channel key scales

`scripts/calibrate_kv.py` runs 1,024 tokens of WikiText-2 *train* through the model and
records each key channel's largest |value| per layer and KV head (`folio/quality/calibrate.py`).
The pool divides keys by those numbers before quantizing and multiplies them back after
dequantizing, so every channel uses the full code range. The scales are fixed (13 KB,
`results/kv-calibration.pt`) and loaded with `--kv-calibration`; nothing is computed per request.

| KV cache | Perplexity change vs unquantized |
|---|---:|
| INT8 | +3.9% → **+0.1%** with calibrated keys |
| INT4 | +189% → **+11.7%** with calibrated keys |

(The quality table in the README: 1,792 tokens of WikiText-2 *test*, laptop CPU, informal.)
```

- How the scales are made and used, and the before/after numbers with their source.

**4. Rejected** (lines 262–275)

```markdown
### Alternatives we rejected

- **Per-channel key scales computed online (as in KIVI).** KIVI quantizes keys per channel
  over groups of tokens and keeps the newest tokens in full precision until a group fills. That
  needs a full-precision buffer and scales per token group; Folio's pool writes each token once,
  into a fixed block layout. Offline smoothing gets most of the benefit with no layout change.
- **Calibrating on the test text.** It would flatter the numbers: the scales come from the
  train split, and the quality table is measured on the test split.
- **INT4 groups of 64** (one scale per head). In our experiments (2 windows of 256 tokens)
  they were close to groups of 32 when calibrated on 1,024 tokens, but fell behind with a short
  120-token calibration text (perplexity 25.8 vs 22.1). Groups of 32 cost 96 B more per token
  and are less sensitive to the calibration text, so we kept them.
- **Keeping values in FP16 and quantizing only keys** (values were free in INT8). It saves
  only half the bytes, and the point of the cache is users per GiB.
```

- Each alternative with its reason. The INT4 groups-of-64 entry says exactly which experiment and which calibration text the numbers came from.

**5. Limits** (lines 277–283)

```markdown
### What it does not buy

Speed. `gather` expands codes back to float before attention, so a quantized step does
extra work and we claim no speed-up (we did not measure one). The win is
capacity: under the same 1 GiB of KV, 165 users (INT8) or 303 (INT4) instead of 85, with
1,024-token requests. Dequantizing inside attention is on the backlog
([future-work.md](future-work.md)).
```

- No speed claim, and why. The capacity win in users, and the backlog item for a fused kernel.

#### File 2 of 2 (new file): `docs/resume.md`

Resume bullets, every number traceable.

**1. The rule** (lines 1–4)

```markdown
# Resume bullets

Every number links back to a results file or a test, so each bullet survives "how did you
measure that?". Laptop numbers are labelled informal; official ones come from the T4.
```

- Every number links back to a results file or a test.

**2. Track A** (lines 6–17)

```markdown
## Model & Quantization (Track A)

- Implemented Qwen2.5-0.5B's forward pass from scratch in PyTorch (RMSNorm, RoPE, grouped-query
  attention, SwiGLU); greedy output matches Hugging Face token for token (`tests/model/`).
- Built a paged KV cache (16-token blocks, block tables, slot mapping) and replaced 288
  per-sequence attention calls per step with one batched call per layer: decode step
  114.8 → 72.7 ms, 37% faster (laptop CPU, informal; `docs/design.md`).
- Designed INT8 and INT4 KV caches (INT4: two codes per byte, a scale per 32 values) that fit
  1.94× and 3.56× more tokens per GiB (`folio/cache/paged.py`).
- Found that Qwen's key outlier channels caused all of INT8's quality loss, and fixed it with
  offline per-channel key calibration: perplexity change +3.9% → +0.1% (INT8) and
  +189% → +11.7% (INT4) on WikiText-2 (`results/quality.json`; laptop CPU, informal).
```

- Four bullets: the forward pass, the paged cache and its speedup, the quantized pools, and the outlier fix.

### Step 4: Test it (2 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/a/W8D4.md`: which rejected alternative you'd defend first in an interview, and how.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   docs/design.md
Untracked files:
  docs/resume.md
  notes/a/W8D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md docs/resume.md notes/a/W8D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: KV quantization in design.md (outlier keys, calibration, rejected options) and Track A resume bullets"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w8d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: KV quantization in design.md (outlier keys, calibration, rejected options) and Track A resume bullets (A-W8-D4)" --body "Adds Track A's section to docs/design.md (what is stored, outlier keys, calibration, rejected alternatives, what it does not buy) and docs/resume.md with Track A's bullets."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Name the five parts of Track A's design section.**

What is stored; the finding (outlier key channels); the fix (calibrated per-channel scales) with numbers; alternatives rejected; what it does not buy.

**Q: Why does the section claim no speed-up?**

Codes are dequantized to float in gather before attention, so a step does extra work, and no speed-up was measured. Only measured claims go in.

**Q: Why was KIVI-style per-channel quantization rejected?**

It needs a full-precision buffer of recent tokens and scales per token group; Folio's pool writes each token once into a fixed block layout. Offline smoothing gets most of the benefit with no layout change.

**Q: What four things does a good resume bullet contain?**

An action verb, what you built or found, a number, and where it is measured (with laptop/T4 labelled).

**Q: [Interview] Tell me about a design decision you'd make differently.**

Pick one from the rejected list with its trade-off, e.g. groups of 32 vs 64 for INT4: 64 saves 96 B per token but depended more on the calibration text in our experiments; with more time I'd measure both on the full test split on the T4 before choosing.

Needs: A-W8-D3 (quality table)

Unblocks: B-W8-D4 (design.md and resume.md exist)

## A-W8-D5: Track A's questions and answers, and a rehearsal

Week 8, day 5 · Must · learn 14 min, build 40 min

**Today's goal:** Write the questions a sceptical engineer would ask about the model and the caches, with answers that point at evidence, then rehearse them with a teammate.

### Before you start

- Track A's design section is merged (A-W8-D4).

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
git switch -c a/w8d5-work
```

You should see:

```
Switched to a new branch 'a/w8d5-work'
```

### Step 1: Understand the idea (8 min)

**Why rehearse with questions.** Today's reading: recalling an answer strengthens memory far more than re-reading it. So the Q&A file isn't a script to memorize; it's a list of prompts someone else asks you, in random order, until you can answer each in under a minute and point at the evidence.

**What makes a good question.** The ones a sceptical engineer would actually ask:

- **How do you know it's correct?** (token match against Hugging Face, paged = contiguous)
- **What does it cost, and what does it buy?** (KV bytes, users, perplexity)
- **Why this design, not that one?** (groups of 32, calibration, no KIVI)
- **How reliable is the number?** (1,792 tokens on a laptop, one run, no error bars)

**Every answer names a place to look** (a test, a results file, a section of `design.md`), so in the final review you can show the evidence instead of asserting it.

**Admit the limits first.** "Is it faster?" — "We claim no speed-up; here's why." "How reliable is the table?" — "One informal run; read +0.1% as no measurable change." Saying it before you're asked is what makes the rest believable.

**The rehearsal (after you push).** 15 minutes with a teammate from another track: they pick questions at random from Track A's section, you answer without looking, they mark any answer that didn't point at evidence. Fix those answers in the file, then swap: you ask theirs tomorrow.

### Step 2: Read (6 min)

Read: [Why retrieval practice works](https://www.retrievalpractice.org/why-it-works) by retrievalpractice.org (Pooja K. Agarwal) (article, checked 2026-11-29)

The page's introduction ("What is retrieval practice?") and its summary of the research.

Look for:

- What retrieval practice is.
- Why recalling beats re-reading.
- How to use it in a rehearsal.

### Step 3: Write the questions (18 min)

#### File 1 of 1 (new file): `docs/qa.md`

Questions every developer must answer.

**1. How to use it** (lines 1–5)

```markdown
# Questions we expect, and our answers

Every developer must be able to answer every question here, not only their own track's.
Each answer names where to look, so it can be shown, not just said. Rehearse by having
someone from another track ask them in random order.
```

- Everyone answers everything; rehearse by being asked.

**2. Correctness and the cache** (lines 7–27)

```markdown
## Model & Quantization (Track A)

**How do you know your model is correct?**
Greedy output matches Hugging Face token for token on the real weights, and every module
(RMSNorm, RoPE, attention, MLP) matches its Hugging Face counterpart (`tests/model/`).
`scripts/diff_vs_hf.py` compares layer by layer, so a bug shows up in the layer that has it.

**What does the KV cache save, and what does it cost?**
Without it, each new token recomputes attention over the whole sequence. With it, each step
processes one token and reads the stored keys and values. The cost is memory: 12,288 B per
token for Qwen in FP16 (2 × 24 layers × 2 KV heads × 64 × 2 B).

**Why grouped-query attention matters for memory.**
Qwen has 14 query heads but only 2 KV heads, so the cache is 7× smaller than with full
multi-head attention. Batched decode shares each KV head with its 7 query heads without
copying (`enable_gqa=True`).

**Why is paged attention exactly equal to the contiguous cache?**
It stores the same keys and values; only where they live changes. `gather` reassembles a
sequence's blocks in order before attention. Tested: paged = contiguous, and the paged engine
matches Hugging Face (`tests/e2e/test_paged_token_match.py`).
```

- Correctness, what the cache saves, GQA, and why paged = contiguous.

**3. Quantization** (lines 29–49)

```markdown
**Why did plain INT8 lose 3.9% perplexity?**
A few key channels in every layer are 30–40× larger than the median, so one absmax scale per
head leaves the ordinary channels with very few codes. Values quantize almost for free.

**How does calibration fix it, and isn't it cheating?**
Keys are divided by fixed per-channel scales before quantizing and multiplied back after.
The scales come from WikiText-2 *train*; perplexity is measured on *test*. Nothing is tuned on
the evaluation text.

**Why groups of 32 for INT4?**
Smaller groups mean an outlier affects fewer values. 32 cost 96 B more per token than 64 and
were less sensitive to the calibration text in our experiments (`docs/design.md`).

**Is the quantized cache faster?**
We claim no speed-up: codes are expanded to float before attention. The win is capacity:
1.94× (INT8) and 3.56× (INT4) the tokens per GiB. A fused kernel is on the backlog.

**How reliable is the quality table?**
1,792 scored tokens of WikiText-2 test on a laptop CPU in float32: informal, and one run with
no error bars. Read +0.1% as "no measurable change", not "slightly worse"; the large gaps
(+3.9%, +189%) are what the table shows. The T4 run with all windows is backlog item 7.
```

- The finding, calibration, groups of 32, speed and how reliable the table is.

### Step 4: Rehearse (15 min)

**1. Check the links and the formatting**

Nothing in today's change is Python, but CI still runs everything. Then read your page on GitHub's preview (the **Preview** tab when you edit the file there): tables and links render as readers will see them.

```bash
pytest -q
ruff check .
```

**2. Rehearse with a teammate**

15 minutes on a call with a developer from another track. They ask Track A's questions in random order; you answer without looking and name the evidence. Fix every answer they flag, then commit.

### Step 5: Save and share your work (7 min)

**1. Write your notes**

In `notes/a/W8D5.md`: the question you answered worst, and the improved answer.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  docs/qa.md
  notes/a/W8D5.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/qa.md notes/a/W8D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs: Track A's questions and answers for the final review"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w8d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs: Track A's questions and answers for the final review (A-W8-D5)" --body "Adds docs/qa.md with Track A's questions and evidence-backed answers for the final review."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Why rehearse by being asked, not by re-reading?**

Retrieval practice: recalling an answer strengthens memory and exposes gaps far better than re-reading.

**Q: What must every answer in docs/qa.md include?**

Where to look: a test, a results file or a section of design.md, so the answer can be shown, not just said.

**Q: How do you answer "is the quantized cache faster?"**

We claim no speed-up: gather dequantizes to float before attention. The win is capacity, 1.94× (INT8) and 3.56× (INT4) the tokens per GiB.

**Q: How do you answer "how reliable is the quality table?"**

1,792 tokens on a laptop CPU in float32, one run, no error bars: informal. +0.1% means no measurable change; the large gaps are what the table shows. The full T4 run is on the backlog.

Needs: A-W8-D4 (design section)

Unblocks: B-W8-D5 (docs/qa.md exists)

## A-W8-D6: Final integration: v1.0

Week 8, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built.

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

### Step 1: Read (6 min)

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release" (web UI and GitHub CLI).

Look for:

- How a release relates to a tag.
- Release notes and attached assets.
- Creating a release with `gh release create`.

### Step 2: Merge the week and test it together (20 min)

**Project complete: v1.0.** Folio serves OpenAI-compatible requests from a from-scratch Qwen2.5-0.5B with a paged, quantized KV cache (INT8 and INT4 with calibrated keys) and a memory-aware continuous-batching scheduler with two queue policies. The README, design notes, demo and Q&A tell the story, every table regenerates from results/, and all three developers can answer questions about every part. C creates the **v1.0** release.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge in day order within each track; A's quality table before C's README (C quotes it), B's simulation before C's README, and the three docs/qa.md PRs A, then B, then C.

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

About 6 minutes each, as you'd tell an interviewer.

- **A:** perplexity through the cache, the outlier key channels, calibration (+3.9% → +0.1%), INT4 in nibbles and the quality table.
- **B:** FCFS vs SJF with aging, the simulation on the real scheduler (0.27 → 0.71 at 3 requests/s, and what it costs), and the designs for chunked prefill and prefix caching.
- **C:** energy from the NVML counter (total vs net), the energy runs, the v1.0 README and the demo.

### Step 4: Review a teammate's work (10 min)

A reviews C's README numbers against results/, B reviews A's design section, C reviews B's future-work design. Then run the demo once, all together.

### Step 5: Check yourself

**Q: Which three numbers answer Folio's research question?**

Users that fit under the cap per precision (4,531 / 8,788 / 16,112 blocks in 2 GiB for FP16 / INT8 / INT4), the perplexity change (+0.1% INT8, +11.7% INT4 with calibrated keys), and the latency under load from the T4 sweeps.

**Q: Why is this release 1.0 and not 0.8?**

Semantic versioning reserves 0.y.z for development where anything may change. v1.0 marks the finished project: its interfaces, results and documents are what the team will present and stand behind.

**Q: Which numbers in the README are not T4 measurements, and how are they labelled?**

The policy comparison (simulated on the real scheduler) and the laptop perplexity numbers (Apple laptop CPU, informal). Energy stays a placeholder until cell 12 runs.

**Q: What would you build next, and where is it designed?**

Chunked prefill, then prefix caching, which share the prefill-from-position-k groundwork; docs/future-work.md has the designs, first tests and the ordered backlog.

Needs: A-W8-D5 (every Week 8 PR), B-W8-D5 (every Week 8 PR), C-W8-D5 (every Week 8 PR)
