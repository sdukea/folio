# Track A, week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Days: A-W4-D1 The sampler: temperature, top-k, top-p and seeds, A-W4-D2 The KV cache, built as one buffer per request, A-W4-D3 Prefill and decode through the cache, A-W4-D4 Token-identical to Hugging Face with the cache, and a CachedRunner, A-W4-D5 Measuring what the cache buys, A-W4-D6 Integration: the cache, continuous batching and first numbers, tag v0.4

## A-W4-D1: The sampler: temperature, top-k, top-p and seeds

Week 4, day 1 · Must · learn 20 min, build 36 min

**Today's goal:** Turn the model's scores into a chosen token the way OpenAI's API does: greedy, or random but controlled by temperature, top-k, top-p and a seed.

### Before you start

- Week 3 is merged and tagged v0.3.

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
git switch -c a/w4d1-work
```

You should see:

```
Switched to a new branch 'a/w4d1-work'
```

### Step 1: Understand the idea (7 min)

**Three knobs, applied in this order** (the same order as Hugging Face):

1. **Temperature**: divide logits by T. T = 0 means greedy (argmax); skip the rest.
2. **Top-k**: keep only the k highest logits, set the rest to −∞. (k = −1 disables it.)
3. **Top-p (nucleus)**: sort probabilities from high to low and keep the smallest set whose total reaches p; drop the rest.

Then softmax the surviving logits and draw one token with `torch.multinomial`.

**Top-p, worked through.** Probabilities [0.50, 0.30, 0.15, 0.05], p = 0.8. Sorted ascending, the cumulative sums are 0.05, 0.20, 0.50, 1.00. HF removes tokens whose cumulative (ascending) probability is ≤ 1 − p = 0.2: that drops 0.05 and 0.15. The survivors 0.50 and 0.30 are renormalized to **0.625 and 0.375**. The nucleus adapts: when the model is confident, it may keep one token; when unsure, many.

**Why these knobs exist.** Pure sampling (T = 1, no filtering) occasionally picks a very unlikely token and derails the text. Top-k and top-p cut off that long tail; temperature trades predictability for variety. Qwen2.5-Instruct's defaults are T = 0.7, top-p 0.8, top-k 20.

**Batches with different settings.** In a batch, every sequence may have its own temperature, top-k and top-p. The sampler takes logits `[N, V]` (one row per sequence) and a list of N `SamplingParams`. A simple per-row loop is fine at Folio's batch sizes; vectorizing comes later if profiling says so.

**Reproducibility.** `torch.multinomial` accepts a `torch.Generator`. Give each request its own generator seeded from `SamplingParams.seed`; then the same request with the same seed produces the same text, whatever else is in the batch. Without a seed, use a generator seeded from the system's randomness.

### Step 2: Read (12 min)

Read: [How to generate text: using different decoding methods for language generation with Transformers](https://huggingface.co/blog/how-to-generate) by Patrick von Platen (Hugging Face blog) (article, checked 2026-11-29)

Sections "Sampling", "Top-K Sampling" and "Top-p (nucleus) sampling" (to the end of the top-p section).

Look for:

- Why pure sampling produces incoherent text, and how temperature sharpens the distribution.
- Top-K's weakness: a fixed k is too many for peaked distributions and too few for flat ones.
- How top-p adapts the candidate set size to the distribution's shape.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/model/sampler.py`

Used by the cached runner from Thursday to pick each next token.

**1. Imports** (lines 1–7)

```python
"""Turn logits into next tokens: greedy, temperature, top-k and top-p, with per-request seeds."""

from __future__ import annotations

import torch

from folio.interfaces import SamplingParams
```

- Only `torch` and `SamplingParams`.

**2. `apply_top_k`** (lines 10–15)

```python
def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the k highest scores; the rest become -inf (probability 0)."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth_best = torch.topk(logits, k).values[..., -1, None]
    return logits.masked_fill(logits < kth_best, float("-inf"))
```

- `torch.topk(logits, k).values[..., -1, None]` is the k-th highest score; anything below it becomes −∞, which softmax turns into probability 0.
- k ≤ 0 means "off".

**3. `apply_top_p`: the nucleus** (lines 18–27)

```python
def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose probabilities add up to at least p (nucleus)."""
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=False)  # least likely first
    cumulative = sorted_logits.softmax(-1).cumsum(-1)
    remove = cumulative <= (1 - p)  # the unlikely tail that together has at most 1 - p
    remove[..., -1] = False  # always keep the most likely token
    remove = remove.scatter(-1, order, remove)  # back to the original token order
    return logits.masked_fill(remove, float("-inf"))
```

- Sorts from least to most likely and adds up probabilities. Tokens whose running total is ≤ 1 − p together form the unlikely tail; they're removed.
- The most likely token is always kept, even if p is tiny.
- `scatter` puts the removal flags back in the original token order. Hugging Face uses exactly this rule.

**4. One random generator per request** (lines 30–44)

```python
class Sampler:
    """Picks one token per row of logits. Each request gets its own random generator."""

    def __init__(self) -> None:
        self.generators: dict[str, torch.Generator] = {}

    def _generator(self, request_id: str, seed: int | None) -> torch.Generator:
        if request_id not in self.generators:
            gen = torch.Generator()
            if seed is None:
                gen.seed()  # a fresh random seed
            else:
                gen.manual_seed(seed)  # the same seed always gives the same choices
            self.generators[request_id] = gen
        return self.generators[request_id]
```

- Each request gets its own `torch.Generator`. With a seed, the same request always gets the same tokens, even when it shares a batch with others.

**5. `sample`** (lines 46–61)

```python
    @torch.no_grad()
    def sample(
        self, logits: torch.Tensor, params: list[SamplingParams], request_ids: list[str]
    ) -> list[int]:
        """logits: [N, vocab]. Returns N token ids, one per request."""
        tokens = []
        for row, sp, rid in zip(logits.float().cpu(), params, request_ids, strict=True):
            if sp.is_greedy:
                tokens.append(int(row.argmax()))
                continue
            row = row / sp.temperature
            row = apply_top_p(apply_top_k(row, sp.top_k), sp.top_p)
            probs = row.softmax(-1)
            gen = self._generator(rid, sp.seed)
            tokens.append(int(torch.multinomial(probs, 1, generator=gen)))
        return tokens
```

- Greedy (temperature 0): just `argmax`.
- Otherwise: divide by temperature, apply top-k then top-p, turn into probabilities, and draw one token with `torch.multinomial` using the request's generator.
- `zip(..., strict=True)` pairs each row with its request and raises if the counts differ.

**6. `free`** (lines 63–65)

```python
    def free(self, request_id: str) -> None:
        """Forget a finished request's generator."""
        self.generators.pop(request_id, None)
```

- Called when a request ends, so generators don't pile up.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_sampler.py`

Worked examples, reproducibility, and that the probabilities really are followed.

**1. A helper** (lines 1–10)

```python
import math

import torch

from folio.interfaces import SamplingParams
from folio.model.sampler import Sampler, apply_top_k, apply_top_p


def log(probs: list[float]) -> torch.Tensor:
    return torch.tensor([math.log(p) for p in probs])
```

- `log(probs)` gives scores whose softmax is exactly those probabilities.

**2. Greedy and top-k** (lines 13–21)

```python
def test_greedy_is_argmax():
    logits = torch.randn(4, 50, generator=torch.Generator().manual_seed(0))
    tokens = Sampler().sample(logits, [SamplingParams(temperature=0)] * 4, list("abcd"))
    assert tokens == logits.argmax(-1).tolist()


def test_top_k_keeps_k():
    out = apply_top_k(torch.tensor([1.0, 4.0, 3.0, 2.0]), 2)
    assert torch.isinf(out).tolist() == [True, False, False, True]
```

- Temperature 0 picks the highest score; top-k keeps exactly k scores.

**3. The worked example** (lines 24–26)

```python
def test_top_p_worked_example():
    out = apply_top_p(log([0.5, 0.3, 0.15, 0.05]), 0.8)
    torch.testing.assert_close(out.softmax(-1), torch.tensor([0.625, 0.375, 0.0, 0.0]))
```

- Probabilities 0.5, 0.3, 0.15, 0.05 with p = 0.8 keep the top two and renormalize them to 0.625 and 0.375.

**4. Two equivalences** (lines 29–43)

```python
def test_top_k_one_is_greedy():
    logits = torch.randn(1, 50, generator=torch.Generator().manual_seed(1))
    sampler, params = Sampler(), [SamplingParams(temperature=1.0, top_k=1)]
    assert all(sampler.sample(logits, params, ["r"]) == [int(logits.argmax())] for _ in range(10))


def test_seed_reproducible():
    logits = log([0.4, 0.3, 0.2, 0.1])[None]
    params = [SamplingParams(seed=42)]

    def draws():
        sampler = Sampler()
        return [sampler.sample(logits, params, ["r"])[0] for _ in range(20)]

    assert draws() == draws()
```

- top_k = 1 always picks the best token; the same seed gives the same 20 draws.

**5. The odds are right** (lines 46–52)

```python
def test_frequencies():
    sampler, params = Sampler(), [SamplingParams(seed=0)]
    logits = log([0.5, 0.3, 0.2])[None]
    counts = torch.zeros(3)
    for _ in range(10_000):
        counts[sampler.sample(logits, params, ["r"])[0]] += 1
    torch.testing.assert_close(counts / 10_000, torch.tensor([0.5, 0.3, 0.2]), atol=0.02, rtol=0)
```

- 10,000 draws from 0.5 / 0.3 / 0.2 land within 2 points of those numbers.

**6. Freeing** (lines 55–59)

```python
def test_free_forgets_generator():
    sampler = Sampler()
    sampler.sample(log([0.5, 0.5])[None], [SamplingParams(seed=1)], ["r"])
    sampler.free("r")
    assert "r" not in sampler.generators
```

- `free` removes the request's generator.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_sampler.py -q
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

In `notes/a/W4D1.md`: work through top-p = 0.8 on the four-token example by hand.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/model/sampler.py
  notes/a/W4D1.md
  tests/model/test_sampler.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/sampler.py notes/a/W4D1.md tests/model/test_sampler.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add the sampler: temperature, top-k, top-p and seeds"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w4d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add the sampler: temperature, top-k, top-p and seeds (A-W4-D1)" --body "Adds the Sampler: greedy, temperature, top-k, HF's top-p rule and per-request seeded generators."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: In which order does the sampler apply temperature, top-k and top-p?**

Temperature first, then top-k, then top-p, then softmax and a multinomial draw.

**Q: Why give each request its own random generator instead of one global generator?**

With one shared generator, a request's random draws depend on which other requests were sampled before it in the same steps, so the same seed gives different text under different load. Per-request generators make seeded output independent of batching.

**Q: What breaks if top-p removes every token (e.g. p very small and no safeguard)?**

All logits become −inf, softmax returns NaN, and multinomial errors. That's why the most likely token is always kept.

**Q: Probabilities [0.7, 0.2, 0.1], top-p 0.75. Which tokens survive and with what probabilities?**

Ascending cumsum: 0.1, 0.3, 1.0; remove cum ≤ 0.25 → drop 0.1. Survivors 0.7 and 0.2 → renormalized 0.778 and 0.222.

**Q: [Interview] Explain top-p (nucleus) sampling and why it's often preferred to top-k.**

Sort tokens by probability and sample only from the smallest set whose cumulative probability reaches p, after renormalizing. Unlike a fixed k, the candidate set adapts: a confident prediction keeps few tokens, an uncertain one keeps many. That avoids both sampling junk from long tails and over-truncating genuinely open choices.

Needs: A-W3-D5 (greedy generation)

Unblocks: B-W4-D2 (requests with sampling params flow through the engine), A-W4-D4 (the cached runner samples with this)

## A-W4-D2: The KV cache, built as one buffer per request

Week 4, day 2 · Must · learn 20 min, build 36 min

**Today's goal:** Build the simplest KV cache: two pre-allocated tensors per request that keys and values are written into and read back from.

### Before you start

- The sampler is merged.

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
git switch -c a/w4d2-work
```

You should see:

```
Switched to a new branch 'a/w4d2-work'
```

### Step 1: Understand the idea (7 min)

**What's recomputed for nothing.** In decode step *n*, the new token needs every earlier token's K and V, in every layer. Without a cache, the model recomputes them from scratch. They don't change, because earlier tokens never attend to later ones (the causal mask). So compute them once and keep them.

**What exactly is stored.** For every layer: K and V for every token so far, *after* RoPE (K) and *before* repeat_kv (only the 2 real KV heads). Per token: 2 × 24 × 2 × 64 = 6,144 numbers = **12,288 bytes** in FP16 (24,576 in float32).

**A contiguous cache.** Pre-allocate, for one sequence, two tensors per layer sized for the longest allowed sequence:

```
k_cache: [num_layers, max_len, num_kv_heads, head_dim]     # [24, max_len, 2, 64]
v_cache: same
```

Writing tokens `start … start+T−1` for layer *l* is a slice assignment: `k_cache[l, start:start+T] = k_new`. Reading everything up to `end` is a view: `k_cache[l, :end]`. No copies, no allocation during generation.

**The cost of "contiguous".** A sequence that might reach 2,048 tokens reserves 2,048 × 12,288 B = **24 MiB** at FP16 the moment it starts, even if it stops after 50 tokens. With many users, that reservation is mostly wasted. That's exactly the problem paged memory solves in Week 6, and why Track C measures "contiguous vs paged" in Week 7. For now: one sequence, correctness first.

**Pre-allocate, don't concatenate.** Growing a cache with `torch.cat` every step copies the whole cache each time (quadratic work) and fragments memory. Raschka's article shows both styles; Folio pre-allocates.

**Interface.** `ContiguousKVCache.write(layer, k, v, start)` and `.read(layer, end) -> (k, v)`, plus `bytes` (allocated size) and `length` (tokens actually stored). Tomorrow the attention layer calls these.

### Step 2: Read (10 min)

Read: [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) by Sebastian Raschka (Ahead of AI) (article, checked 2026-11-29)

Sections "Overview", "What Is a KV Cache?" and "How LLMs Generate Text (Without and With a KV Cache)". Stop at "Implementing a KV Cache from Scratch" (that's tomorrow).

Look for:

- The figure showing which K/V rows are new each step and which are reused.
- Why the cache is valid only because of causal masking.
- The trade-off: compute saved vs memory spent.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/cache/contiguous.py`

One request's cache. Week 6 replaces it with paged memory shared by everyone.

**1. Imports** (lines 1–5)

```python
"""One pre-allocated KV buffer per sequence: the simple baseline. Paged memory comes in Week 6."""

from __future__ import annotations

import torch
```

- Just `torch`.

**2. Two big tensors, reserved up front** (lines 8–24)

```python
class ContiguousKVCache:
    """Keys and values for one sequence, for every layer, in two big pre-allocated tensors."""

    def __init__(
        self,
        num_layers: int,
        max_len: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: torch.dtype = torch.float16,
        device: str | torch.device = "cpu",
    ) -> None:
        shape = (num_layers, max_len, num_kv_heads, head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.max_len = max_len
        self.length = 0  # tokens stored so far
```

- Shape `[layers, max_len, kv_heads, head_dim]`: every layer's keys for every position. Qwen with 2,048 positions in FP16 reserves 24 MiB per request, used or not.
- `length` counts how many positions hold real data.

**3. `write`** (lines 26–33)

```python
    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, start: int) -> None:
        """Store k, v ([T, Hkv, d]) for positions start .. start + T - 1 of one layer."""
        end = start + k.shape[0]
        if end > self.max_len:
            raise ValueError(f"cache holds {self.max_len} tokens; writing up to {end}")
        self.k[layer, start:end] = k
        self.v[layer, start:end] = v
        self.length = max(self.length, end)
```

- Copies new keys and values into positions `start` to `end − 1` with slice assignment. Writing past `max_len` is an error, not a silent overflow.

**4. `read`** (lines 35–39)

```python
    def read(self, layer: int, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Keys and values for positions 0 .. end - 1 of one layer: views, not copies."""
        if end > self.length:
            raise ValueError(f"only {self.length} tokens stored; asked for {end}")
        return self.k[layer, :end], self.v[layer, :end]
```

- Returns positions 0 to `end − 1` as **views**: no copying, just a window onto the same memory. Reading beyond what was written is an error.

**5. `bytes`** (lines 41–44)

```python
    @property
    def bytes(self) -> int:
        """Memory reserved, used or not."""
        return 2 * self.k.numel() * self.k.element_size()
```

- The memory reserved: the whole buffer, not just the part used. That waste is what paging fixes.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/cache/test_contiguous.py`

Round trips, views, the memory formula and the guards.

**1. A small cache** (lines 1–11)

```python
import pytest
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.utils.memory import kv_bytes_per_token


def small_cache(max_len: int = 8) -> ContiguousKVCache:
    return ContiguousKVCache(
        num_layers=2, max_len=max_len, num_kv_heads=2, head_dim=4, dtype=torch.float32
    )
```

- 2 layers, 8 positions, 2 heads of 4: small enough to check by eye.

**2. Writes then reads** (lines 14–21)

```python
def test_write_read_roundtrip():
    cache = small_cache()
    k, v = torch.randn(5, 2, 4), torch.randn(5, 2, 4)
    cache.write(1, k[:3], v[:3], start=0)  # a 3-token prompt
    cache.write(1, k[3:], v[3:], start=3)  # then 2 more tokens
    k_read, v_read = cache.read(1, 5)
    assert torch.equal(k_read, k) and torch.equal(v_read, v)
    assert cache.length == 5
```

- A 3-token prompt, then 2 more tokens; reading 5 returns all of them in order.

**3. Reads are views** (lines 24–28)

```python
def test_read_is_view():
    cache = small_cache()
    cache.write(0, torch.ones(2, 2, 4), torch.ones(2, 2, 4), start=0)
    k_read, _ = cache.read(0, 2)
    assert k_read.untyped_storage().data_ptr() == cache.k.untyped_storage().data_ptr()
```

- The read tensor shares memory with the cache: same storage address.

**4. The 24 MiB figure** (lines 31–40)

```python
def test_bytes_match_formula():
    cfg = {
        "hidden_size": 896,
        "num_attention_heads": 14,
        "num_key_value_heads": 2,
        "num_hidden_layers": 24,
    }
    with torch.device("meta"):
        cache = ContiguousKVCache(24, 2048, 2, 64, dtype=torch.float16, device="meta")
    assert cache.bytes == 25_165_824 == kv_bytes_per_token(cfg) * 2048  # 24 MiB
```

- Built on the `meta` device (no memory used), a real-size cache reserves exactly 12,288 bytes × 2,048 positions, matching Week 1's formula.

**5. Guards** (lines 43–48)

```python
def test_overflow_and_overread_raise():
    cache = small_cache(max_len=4)
    with pytest.raises(ValueError):
        cache.write(0, torch.zeros(5, 2, 4), torch.zeros(5, 2, 4), start=0)
    with pytest.raises(ValueError):
        cache.read(0, 1)
```

- Writing too much and reading what isn't there both raise.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/cache/test_contiguous.py -q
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

In `notes/a/W4D2.md`: why reserving max_len for every request wastes memory when many users share a GPU.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/cache/contiguous.py
  notes/a/W4D2.md
  tests/cache/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/cache/contiguous.py notes/a/W4D2.md tests/cache
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(cache): add a contiguous KV cache"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w4d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(cache): add a contiguous KV cache (A-W4-D2)" --body "Adds ContiguousKVCache (pre-allocated K/V buffers per request, guarded writes, view reads, 24 MiB at 2,048 tokens)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which tensors does the KV cache store, and in what form?**

Each layer's keys (after RoPE) and values (before repeat_kv), for every token processed so far: [tokens, 2 KV heads, 64] per layer.

**Q: Why is it valid to reuse cached keys and values in later steps?**

Because of causal masking, an earlier token's hidden states, and therefore its K and V, never depend on later tokens. Once computed, they never change.

**Q: What breaks if the cache stores K before applying RoPE, and the decode step rotates only the new token?**

Cached keys would be unrotated while queries are rotated, so q·k scores lose their positional information. Outputs diverge from the no-cache model. Either always store rotated keys, or rotate consistently on read.

**Q: How much FP16 KV cache do 30 users reserve if each gets a contiguous 2,048-token buffer?**

30 × 24 MiB = 720 MiB, regardless of how many tokens they actually use.

**Q: [Interview] What is the KV cache and what does it cost?**

During autoregressive decoding, each layer's keys and values for past tokens are stored so each step only computes K/V for the new token, turning quadratic recomputation into constant work per step. The cost is memory: 2 × layers × KV heads × head_dim × bytes per element per token (12,288 bytes for Qwen2.5-0.5B in FP16), times every token of every concurrent sequence, which is why KV memory, not weights, usually limits batch size.

Needs: A-W1-D4 (kv_bytes_per_token)

Unblocks: A-W4-D3 (attention reads and writes this cache)

## A-W4-D3: Prefill and decode through the cache

Week 4, day 3 · Must · learn 20 min, build 38 min

**Today's goal:** Make the forward pass write each token's keys and values into the cache, and let a decode step process only the newest token.

### Before you start

- The contiguous cache is merged.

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
git switch -c a/w4d3-work
```

You should see:

```
Switched to a new branch 'a/w4d3-work'
```

### Step 1: Understand the idea (7 min)

**One code path for both phases.** Give the model the new tokens and their positions: prefill passes the whole prompt at positions 0…T−1; decode passes one token at position n. In each attention layer:

```
q, k, v = project(x_new)                          # T_new tokens
q, k = rope(q, k, positions)                      # rotate at their TRUE positions
cache.write(layer, k, v, start=positions[0])      # store new K/V
K, V = cache.read(layer, end=positions[-1] + 1)   # all keys so far
K, V = repeat_kv(K), repeat_kv(V)
scores = q @ K.T * 0.125                          # [heads, T_new, T_total]
```

**Positions.** A decode token at index 47 must be rotated by position 47, not 0. Passing `positions` explicitly (instead of assuming `arange(T)`) is what makes this right, and it's why `ModelRunner.forward` takes positions as an input.

**The mask, generalized.** With a cache, queries are the T_new new tokens, but keys are all T_total tokens. Query *t* sits at position `p_t = positions[t]` and may see key *s* only if `s ≤ p_t`:

```
mask[t, s] = s > positions[t]          # True = blocked
```

- Prefill (positions 0…T−1, T_total = T): this is the usual upper-triangular causal mask.
- Decode (one query at position n, T_total = n + 1): nothing is blocked.

So `is_causal=True` is only correct for prefill. With SDPA, pass the boolean mask as `attn_mask` instead (SDPA's boolean convention is True = *allowed*, so pass `~mask`).

**The test that proves it.** For a random prompt of 10 tokens on the tiny model: run prefill (10 tokens), then 5 decode steps feeding the argmax each time. Collect the logits of each step. Then run the no-cache model once on all 15 tokens. Row by row, the logits must match (atol 1e-4). If they drift, it's almost always positions or the mask.

**Last-position logits only.** Add `last_only=True` to the LM head: for generation you only need the final row, which saves a 896 × 151,936 matmul per prompt token in prefill.

### Step 2: Read (12 min)

Read: [Understanding and Coding the KV Cache in LLMs from Scratch](https://magazine.sebastianraschka.com/p/coding-the-kv-cache-in-llms) by Sebastian Raschka (Ahead of AI) (article, checked 2026-11-29)

Section "Implementing a KV Cache from Scratch": steps "1. Registering the Cache Buffers" through "5. Using the Cache in Generation".

Look for:

- Step 2: how the forward pass appends new keys/values when `use_cache` is set.
- Step 4: propagating the cache flag and a position offset through the whole model.
- Step 5: the generation loop that feeds only the newest token after the first pass.

### Step 3: Write the code (20 min)

#### File 1 of 2 (edit this file): `folio/model/attention.py`

Attention learns to use a cache, and a general mask built from positions.

**1. Import** (lines 9–9)

```python
from folio.cache.contiguous import ContiguousKVCache
```

- The cache type, for annotations.

**2. A mask from positions** (lines 19–42)

```python
def causal_mask_from_positions(positions: torch.Tensor, total: int) -> torch.Tensor:
    """[T_new, total] bool: True where key s comes after query t's position (blocked).

    A prefill (positions 0..T-1) gives the usual upper triangle; a single decode token at the
    last position may see every key, so its row is all False.
    """
    keys = torch.arange(total, device=positions.device)
    return keys[None, :] > positions[:, None]


class Qwen2Attention(nn.Module):
    """Q, K and V projections, RoPE, grouped heads and the causal mask."""

    def __init__(self, cfg: ModelConfig, impl: str = "sdpa") -> None:
        super().__init__()
        if impl not in ("einsum", "sdpa"):
            raise ValueError(f"impl must be 'einsum' or 'sdpa', got {impl!r}")
        self.impl = impl
        self.hq, self.hkv, self.d = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        h = cfg.hidden_size
        self.q_proj = nn.Linear(h, self.hq * self.d, bias=True)
        self.k_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.v_proj = nn.Linear(h, self.hkv * self.d, bias=True)
        self.o_proj = nn.Linear(self.hq * self.d, h, bias=False)
```

- Compares every key position with every query position: True (blocked) where the key comes later.
- For a prefill this is the usual upper triangle. For one decode token at the newest position, every key is earlier, so nothing is blocked.

**3. Using the cache in `core`** (lines 44–74)

```python
    def core(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] -> every head's output side by side, [T, Hq * d], before o_proj.

        With a cache, the new keys and values are stored at their positions, and attention
        reads every key from position 0 to the newest one.
        """
        seq_len = x.shape[0]
        q = self.q_proj(x).view(seq_len, self.hq, self.d)
        k = self.k_proj(x).view(seq_len, self.hkv, self.d)
        v = self.v_proj(x).view(seq_len, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)
        mask = None  # None means the plain causal triangle
        if cache is not None:
            cache.write(layer_idx, k, v, start=int(positions[0]))
            total = int(positions[-1]) + 1
            k, v = cache.read(layer_idx, total)  # every key and value so far
            mask = causal_mask_from_positions(positions, total)
        k = repeat_kv(k, self.hq // self.hkv)  # now one K and V per query head
        v = repeat_kv(v, self.hq // self.hkv)
        if self.impl == "sdpa":
            out = self._sdpa(q, k, v, mask)
        else:
            out = self._einsum(q, k, v, mask)
```

- With a cache: write the new keys and values at their positions, then read **all** keys and values from position 0 to the newest. A decode step's query (1 token) attends to the whole history.
- Keys are stored after RoPE, so they never need rotating again.
- Without a cache, `mask` stays `None`, meaning the plain causal triangle, as before.

**4. `forward` passes the cache along** (lines 77–87)

```python
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] -> [T, hidden]: attention, then the output projection."""
        return self.o_proj(self.core(x, cos, sin, cache, layer_idx, positions))
```

- `layer_idx` says which layer's slots to use.

**5. Both paths take the mask** (lines 89–109)

```python
    def _einsum(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """The readable version: every step written out. q: [T, Hq, d], k and v: [S, Hq, d]."""
        if mask is None:
            mask = causal_mask_from_positions(torch.arange(q.shape[0], device=q.device), k.shape[0])
        scores = torch.einsum("thd,shd->hts", q, k) * self.d**-0.5  # [Hq, T, S]
        scores = scores.masked_fill(mask, float("-inf"))  # mask [T, S] applies to every head
        weights = torch.softmax(scores.float(), dim=-1).to(q.dtype)  # softmax in float32, like HF
        return torch.einsum("hts,shd->thd", weights, v)

    def _sdpa(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor | None
    ) -> torch.Tensor:
        """PyTorch's fused attention: same maths, much faster. Wants [heads, T, d]."""
        q, k, v = (t.transpose(0, 1) for t in (q, k, v))
        if mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:  # SDPA's boolean mask means "may attend", the opposite of ours
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=~mask)
        return out.transpose(0, 1)
```

- Queries and keys can now differ in length (1 query vs S keys), so scores are `[heads, T, S]` and the mask is `[T, S]`.
- SDPA's boolean mask means "may attend", the opposite of ours, hence `~mask`.

#### File 2 of 2 (edit this file): `folio/model/qwen2.py`

The cache and positions flow from the model through every layer to attention.

**1. Import** (lines 10–10)

```python
from folio.cache.contiguous import ContiguousKVCache
```

- The cache type.

**2. The layer forwards them** (lines 29–40)

```python
    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cache: ContiguousKVCache | None = None,
        layer_idx: int = 0,
        positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        attn = self.self_attn(self.input_layernorm(x), cos, sin, cache, layer_idx, positions)
        h = x + attn
        return h + self.mlp(self.post_attention_layernorm(h))
```

- Same maths as before, with the cache, layer index and positions handed to attention.

**3. The model takes a cache** (lines 62–62)

```python
        cache: ContiguousKVCache | None = None,
```

- Optional: without it nothing changes.

**4. Each layer gets its index** (lines 75–76)

```python
        for i, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, i, positions)
```

- `enumerate` counts layers, so layer i writes to slot i of the cache.

**5. `last_only`** (lines 94–106)

```python
        capture: list[torch.Tensor] | None = None,
        cache: ContiguousKVCache | None = None,
        last_only: bool = False,
    ) -> torch.Tensor:
        """-> logits [T, vocab]. The output layer reuses the embedding table (tied weights).

        last_only=True scores only the last position, all generation needs, which skips most
        of the work of the 151,936-wide output layer.
        """
        hidden = self.model(input_ids, positions, capture, cache)
        if last_only:
            hidden = hidden[-1:]
        return hidden @ self.model.embed_tokens.weight.T
```

- Generation only needs the last position's scores. `hidden[-1:]` skips the other positions before the big 151,936-wide output layer: for a 500-token prompt, 500× less work there.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_cached_forward.py`

The cache changes speed, never results.

**1. Helpers** (lines 1–20)

```python
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.model.attention import Qwen2Attention, causal_mask_from_positions
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def make_model():
    cfg = tiny_config()
    model = Qwen2ForCausalLM(cfg, max_positions=64).eval()
    model.load_state_dict(random_weights(cfg), strict=True)
    return model, cfg


def make_cache(cfg, max_len: int = 64) -> ContiguousKVCache:
    return ContiguousKVCache(
        cfg.num_hidden_layers, max_len, cfg.num_key_value_heads, cfg.head_dim, dtype=torch.float32
    )
```

- A tiny model with random weights and a float32 cache.

**2. The mask** (lines 23–27)

```python
def test_mask_prefill_and_decode():
    prefill = causal_mask_from_positions(torch.tensor([0, 1, 2]), 3)
    assert torch.equal(prefill, torch.ones(3, 3, dtype=torch.bool).triu(1))
    decode = causal_mask_from_positions(torch.tensor([7]), 8)
    assert not decode.any()
```

- Prefill gives the triangle; a decode token at position 7 sees all 8 keys.

**3. Cached equals uncached** (lines 30–44)

```python
@torch.no_grad()
def test_cached_equals_uncached():
    torch.manual_seed(0)
    model, cfg = make_model()
    cache = make_cache(cfg)
    ids = torch.randint(0, cfg.vocab_size, (10,))
    step_logits = [model(ids, torch.arange(10), cache=cache, last_only=True)[-1]]  # prefill
    for _ in range(5):  # five decode steps: one new token each
        nxt = step_logits[-1].argmax().reshape(1)
        position = torch.tensor([len(ids)])
        ids = torch.cat([ids, nxt])
        step_logits.append(model(nxt, position, cache=cache, last_only=True)[-1])
    full = model(ids, torch.arange(len(ids)))  # no cache: all 15 tokens at once
    for i, logits in enumerate(step_logits):
        torch.testing.assert_close(logits, full[9 + i], atol=1e-4, rtol=1e-4)
```

- A 10-token prefill, then 5 decode steps feeding back the predicted token, compared with one 15-token pass without a cache. Each step's scores must match to 10⁻⁴.

**4. Both paths agree with a cache** (lines 47–60)

```python
@torch.no_grad()
def test_sdpa_and_einsum_agree_with_cache():
    cfg = tiny_config()
    slow, fast = Qwen2Attention(cfg, impl="einsum"), Qwen2Attention(cfg, impl="sdpa")
    fast.load_state_dict(slow.state_dict())
    model, _ = make_model()
    cos, sin = model.model.rope_cos[:6], model.model.rope_sin[:6]
    x = torch.randn(6, cfg.hidden_size)
    outs = []
    for attn in (slow, fast):
        cache = make_cache(cfg)
        attn(x[:5], cos[:5], sin[:5], cache, 0, torch.arange(5))  # prefill 5 tokens
        outs.append(attn(x[5:], cos[5:], sin[5:], cache, 0, torch.tensor([5])))  # decode 1
    torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-5)
```

- The same prefill and decode through both attention paths.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_cached_forward.py -q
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

In `notes/a/W4D3.md`: the shapes of q, the cached k and the scores during a prefill of 10 tokens and the decode step after it.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/attention.py
  modified:   folio/model/qwen2.py
Untracked files:
  notes/a/W4D3.md
  tests/model/test_cached_forward.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py folio/model/qwen2.py notes/a/W4D3.md tests/model/test_cached_forward.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): run prefill and decode through the KV cache"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w4d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): run prefill and decode through the KV cache (A-W4-D3)" --body "Threads a KV cache and positions through the model: causal_mask_from_positions, cache writes/reads in attention, last_only; cached decode equals the uncached pass."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What attention mask does a single decode token need?**

None: the new token may attend to every earlier token and itself, so nothing is blocked.

**Q: Why must positions be passed into the model explicitly once there's a cache?**

Decode steps feed only the new token, so the model can't infer its position from the input length. RoPE needs the true position (e.g. 47), and in batched serving every sequence is at a different position.

**Q: What breaks if you keep `is_causal=True` for decode steps?**

SDPA builds a causal mask aligned to the top-left of the [1, T_total] score matrix, so the single query may only see key 0. Decode outputs become wrong while prefill still looks fine.

**Q: Prompt of 31 tokens, 10th generated token. What position does it have, and how many keys does it attend to?**

Position 31 + 9 = 40 (0-based: the first generated token is at 31). It attends to 41 keys (positions 0–40).

**Q: [Interview] How does attention change between prefill and decode when using a KV cache?**

Prefill processes the whole prompt: queries and keys are the same T tokens with a standard causal mask, and all K/V are written to the cache. Decode processes one new token: its query attends over all cached keys plus its own (no masking needed), and its K/V are appended. Positions must be passed explicitly so RoPE uses the token's true index.

Needs: A-W4-D2 (ContiguousKVCache)

Unblocks: A-W4-D4 (token-identical generation with the cache)

## A-W4-D4: Token-identical to Hugging Face with the cache, and a CachedRunner

Week 4, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Generate with the cache, prove it matches Hugging Face token for token, and give B's engine a runner that keeps one cache per request.

### Before you start

- Cached forward is merged.
- C needs the runner tomorrow: open the PR early.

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
git switch -c a/w4d4-work
```

You should see:

```
Switched to a new branch 'a/w4d4-work'
```

### Step 1: Understand the idea (7 min)

**The bar: token-identical.** Logits that are "close" aren't enough for a demo. The claim on your resume is that Folio generates *exactly* the same tokens as Hugging Face. Greedy decoding makes that testable: same model, same prompt, same tokens, every time.

**Why it can fail even when the code is right.** Floating-point addition isn't associative: `(a + b) + c` can differ from `a + (b + c)` in the last bit. Different kernels (your SDPA call vs HF's eager attention, CPU vs GPU, batched vs not) add numbers in different orders. Usually that changes nothing visible. But when the top two logits are nearly tied, a 1e-6 difference can flip the argmax, and every token after that diverges.

**How Folio makes the test robust:**
- compare in **float32 on CPU**, where differences are smallest;
- use the same attention implementation as HF (`attn_implementation="eager"`) for the reference;
- pass `do_sample=False` and `repetition_penalty=1.0`;
- on a mismatch, report the **first divergence index** and the top-2 logit gap there. A gap below ~1e-4 is a numerical tie, not a bug; a large gap is a bug.

PyTorch's reproducibility notes (today's reading) explain which operations are nondeterministic and how to control random sources, which matters for sampling and for GPU runs later.

**CachedRunner.** Implements `ModelRunner.execute(sched)` with one `ContiguousKVCache` per request id:
- prefill step: create the cache (max_len = prompt length + max_tokens), run the prompt, sample the first token;
- decode step: run the sequence's last token at position `num_tokens − 1`, sample.

It samples with yesterday's `Sampler`, so non-greedy requests work too. When a sequence finishes, its cache must be released: the engine calls `runner.free(seq)` if the runner has that method (Track B adds the call on B-W4-D3). One sequence per forward pass for now; Week 5 packs several into one pass.

### Step 2: Read (10 min)

Read: [Reproducibility](https://docs.pytorch.org/docs/stable/notes/randomness.html) by PyTorch documentation (notes) (docs, checked 2026-11-29)

Sections "Controlling sources of randomness" (PyTorch random number generator, Python, other libraries) and "Avoiding nondeterministic algorithms" (including "CUDA Scaled Dot Product Attention").

Look for:

- `torch.manual_seed` and separate generators.
- Which operations are nondeterministic on GPU and how `torch.use_deterministic_algorithms` helps.
- The SDPA section: deterministic vs fast backends.

### Step 3: Write the code (20 min)

#### File 1 of 2 (edit this file): `folio/model/generate.py`

You add cached generation and a helper for comparing token lists.

**1. Import** (lines 7–7)

```python
from folio.cache.contiguous import ContiguousKVCache
```

- The cache.

**2. `generate_cached`** (lines 35–64)

```python
@torch.no_grad()
def generate_cached(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: frozenset[int] = EOS_IDS,
) -> list[int]:
    """Greedy generation with a KV cache: one prefill, then one token per forward pass."""
    weight = model.model.embed_tokens.weight
    cfg = model.cfg
    cache = ContiguousKVCache(
        cfg.num_hidden_layers,
        len(prompt_ids) + max_new_tokens,
        cfg.num_key_value_heads,
        cfg.head_dim,
        dtype=weight.dtype,
        device=weight.device,
    )
    ids = torch.tensor(prompt_ids, device=weight.device)
    positions = torch.arange(len(prompt_ids), device=weight.device)
    new: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ids, positions, cache=cache, last_only=True)
        token = int(logits[-1].argmax())
        if token in eos_ids:
            break
        new.append(token)
        ids = torch.tensor([token], device=weight.device)  # from now on, only the new token
        positions = positions[-1:] + 1
    return new
```

- Makes a cache big enough for the prompt plus every new token, on the model's device and dtype.
- The first pass is the whole prompt (prefill). After that, `ids` is just the new token and `positions` moves on by one: each step processes one token.

**3. `first_divergence`** (lines 67–72)

```python
def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first position where two token lists differ, or None if they match."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
```

- Where two token lists first differ, or `None` if they're identical. On a failed test it points at the exact token.

#### File 2 of 2 (edit this file): `folio/model/runner.py`

You add `CachedRunner` next to `NoCacheRunner`.

**1. Imports** (lines 7–10)

```python
from folio.cache.contiguous import ContiguousKVCache
from folio.interfaces import SchedulerOutput, Sequence
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.sampler import Sampler
```

- The cache, the `Sequence` type and the sampler.

**2. `CachedRunner`** (lines 31–74)

```python
class CachedRunner:
    """One contiguous KV cache per request; one sequence per forward pass (batching: Week 5)."""

    def __init__(self, model: Qwen2ForCausalLM, sampler: Sampler | None = None) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        self.caches: dict[str, ContiguousKVCache] = {}
        weight = model.model.embed_tokens.weight
        self.device, self.dtype = weight.device, weight.dtype

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        tokens = []
        for seq in sched.seqs:
            if sched.is_prefill:  # a new request: make its cache and process the whole prompt
                cache = self._new_cache(seq)
                ids = torch.tensor(seq.all_token_ids, device=self.device)
                positions = torch.arange(len(ids), device=self.device)
            else:  # decode: only the newest token; everything before it is in the cache
                cache = self.caches[seq.request_id]
                ids = torch.tensor([seq.all_token_ids[-1]], device=self.device)
                positions = torch.tensor([seq.num_tokens - 1], device=self.device)
            logits = self.model(ids, positions, cache=cache, last_only=True)
            tokens += self.sampler.sample(logits, [seq.sampling_params], [seq.request_id])
        return tokens

    def _new_cache(self, seq: Sequence) -> ContiguousKVCache:
        cfg = self.model.cfg
        max_len = seq.num_tokens + seq.sampling_params.max_tokens  # reserve the worst case
        cache = ContiguousKVCache(
            cfg.num_hidden_layers,
            max_len,
            cfg.num_key_value_heads,
            cfg.head_dim,
            dtype=self.dtype,
            device=self.device,
        )
        self.caches[seq.request_id] = cache
        return cache

    def free(self, seq: Sequence) -> None:
        """Called by the engine when a request ends: give its memory back."""
        self.caches.pop(seq.request_id, None)
        self.sampler.free(seq.request_id)
```

- A prefill step creates the request's cache and runs the whole prompt; a decode step runs just the newest token against the stored history.
- The sampler picks the token, so temperature and seeds work through the engine.
- `_new_cache` reserves prompt + `max_tokens` positions: the worst case, reserved up front.
- `free` is the hook B's engine calls when a request ends.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_token_match.py`

Cached generation against uncached, against the engine, and against Hugging Face.

**1. Setup** (lines 1–21)

```python
from pathlib import Path

import pytest
import torch

from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.generate import EOS_IDS, first_divergence, generate_cached, greedy_generate
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import CachedRunner

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()
```

- A tiny model for the fast tests.

**2. The helper and a fast equivalence** (lines 24–35)

```python
def test_first_divergence():
    assert first_divergence([1, 2, 3], [1, 2, 4]) == 2
    assert first_divergence([1, 2], [1, 2]) is None
    assert first_divergence([1, 2], [1, 2, 3]) == 2


def test_cached_equals_uncached_tiny():
    model = tiny_model()
    prompt = [5, 9, 13, 2]
    assert generate_cached(model, prompt, 12, eos_ids=frozenset()) == greedy_generate(
        model, prompt, 12, eos_ids=frozenset()
    )
```

- Cached and uncached generation give the same 12 tokens on the tiny model.

**3. In B's engine** (lines 38–47)

```python
def test_cached_runner_in_engine():
    runner = CachedRunner(tiny_model())
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    engine.add_request("a", [1, 2, 3], SamplingParams(temperature=0, max_tokens=3))
    engine.add_request("b", [4, 5], SamplingParams(temperature=0, max_tokens=5))
    while engine.has_unfinished():
        engine.step()
    assert engine.seqs["a"].num_output_tokens == 3
    assert engine.seqs["b"].num_output_tokens == 5
    assert runner.caches == {}  # the engine called free() for both
```

- Two requests with different lengths finish correctly, and afterwards the engine has freed both caches.

**4. Token for token with Hugging Face** (lines 50–73)

```python
@pytest.mark.model
@pytest.mark.parametrize(
    "question",
    ["What is a KV cache?", "Name three prime numbers.", "Write a haiku about memory."],
)
def test_token_identical_vs_hf(question):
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
        hf = ref.generate(
            torch.tensor([prompt]), max_new_tokens=64, do_sample=False, repetition_penalty=1.0
        )
    expected = [t for t in hf[0, len(prompt) :].tolist() if t not in EOS_IDS]
    ours = generate_cached(Qwen2ForCausalLM.from_pretrained(MODEL_DIR), prompt, 64)
    index = first_divergence(ours, expected)
    assert index is None, f"first difference at token {index}"
```

- Three chat prompts, 64 tokens each. If anything differs, the message names the first differing token.

**1. Run today's tests**

The three model tests take about 25 seconds.

```bash
pytest tests/model/test_token_match.py -q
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

In `notes/a/W4D4.md`: why matching Hugging Face token for token over 64 tokens is a strong correctness check.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/generate.py
  modified:   folio/model/runner.py
Untracked files:
  notes/a/W4D4.md
  tests/model/test_token_match.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/generate.py folio/model/runner.py notes/a/W4D4.md tests/model/test_token_match.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add cached generation and a CachedRunner; match HF token for token"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w4d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add cached generation and a CachedRunner; match HF token for token (A-W4-D4)" --body "Adds generate_cached, first_divergence and CachedRunner (per-request caches, sampler, free hook); 64 tokens identical to HF greedy on three prompts."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

Tell C the cached runner is merged: tomorrow's benchmark uses it.

### Step 6: Check yourself

**Q: Which HF generate() arguments make the comparison valid for Qwen2.5-Instruct?**

do_sample=False and repetition_penalty=1.0, plus an attention mask; compare in float32 with attn_implementation="eager".

**Q: Why can two correct implementations produce different greedy tokens?**

Floating-point addition isn't associative, so different kernels sum in different orders and get slightly different logits. When the top two logits are nearly tied, that tiny difference can flip the argmax, and the sequences diverge from there.

**Q: What breaks if CachedRunner never frees caches?**

Every finished request's cache stays allocated (up to 24 MiB each at FP16 for 2,048 tokens), so memory grows with every request until the process runs out.

**Q: Divergence at token 51 with a top-2 logit gap of 3e-6. Bug or tie?**

A numerical tie: the gap is far below float32 noise across 24 layers. A real bug shows gaps of 0.1 or more, usually from the first tokens.

**Q: [Interview] How do you test an inference engine for correctness against a reference?**

Use greedy decoding on the same weights and prompts, in float32 with a matching attention implementation, and require token-identical output for N tokens. On mismatch, report the first divergent position and the top-2 logit gap there to distinguish real bugs (large gaps, early) from floating-point ties (tiny gaps).

Needs: A-W4-D1 (Sampler), A-W4-D3 (cached forward), B-W4-D3 (CachedRunner caches are freed by this hook)

Unblocks: B-W4-D3 (engine calls runner.free on finish), C-W4-D5 (KV-cache baseline numbers through the API), B-W5-D3 (CachedRunner)

## A-W4-D5: Measuring what the cache buys

Week 4, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Time generation with and without the cache at two lengths, and estimate how close decode is to the memory-bandwidth limit.

### Before you start

- The cached runner is merged.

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
git switch -c a/w4d5-work
```

You should see:

```
Switched to a new branch 'a/w4d5-work'
```

### Step 1: Understand the idea (7 min)

**What to measure.** Time per output token (TPOT) with `NoCacheRunner` vs `CachedRunner`, at 64 and 256 new tokens, same prompt, same hardware. Without a cache, TPOT grows with length (each step recomputes more); with a cache it stays roughly flat.

**Why decode is memory-bound.** Each decode step multiplies one token's vectors by every weight matrix. Every weight is read once and used for just one multiply-add per token: about 2 FLOPs per 2 bytes (BF16), so roughly 1 FLOP per byte. A T4 can do ~65 TFLOPS but read only ~320 GB/s, so it needs ~200 FLOPs per byte to be compute-bound. Decode at batch 1 is ~200× short: the GPU waits on memory, and the step time is set by bytes moved.

**Bytes per decode step:**

```
bytes ≈ weight bytes + KV bytes read
      ≈ 988,065,536 (BF16 weights) + context_tokens × 12,288 (FP16 KV)
```

At 512 tokens of context, that's 0.988 GB + 6.3 MB. The weights dominate at batch 1.

**Model Bandwidth Utilization (MBU)**, from the Databricks post:

```
achieved bandwidth = bytes per step / TPOT
MBU                = achieved bandwidth / peak bandwidth
```

Example: on a T4 with TPOT 25 ms, achieved = 0.994 GB / 0.025 s ≈ 39.8 GB/s, so MBU ≈ 39.8 / 320 ≈ **12%**. Low MBU means time goes elsewhere: Python overhead, kernel launches, small inefficient kernels. For a 0.5 B model in eager PyTorch, overhead is a big share, and A-W7-D3's profiling finds where.

**On CPU / MPS** use your device's memory bandwidth if you can find it (laptop memory: tens to ~100 GB/s); otherwise report achieved bandwidth only. In float32 on CPU, weight bytes double (1.98 GB).

**Output.** `scripts/bench_cache.py` writes `results/cache_speedup/<host>.json` with TPOT for both runners at both lengths, the speedup, bytes per step, achieved bandwidth and, if peak is given (`--peak-gbps`), MBU. It records the environment with C's `folio.bench.env.environment()`.

### Step 2: Read (10 min)

Read: [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) by Databricks (Megha Agarwal et al.) (article, checked 2026-11-29)

Sections "Why is memory bandwidth the main bottleneck for LLM inference speed?" and "What is Model Bandwidth Utilization (MBU)?".

Look for:

- The argument that decode time ≈ bytes moved / memory bandwidth.
- The MBU formula and its worked example.
- Why MBU drops at small batch sizes and how batching raises it.

### Step 3: Write the code (16 min)

#### File 1 of 3 (edit this file): `folio/utils/memory.py`

One more memory formula.

**1. Bytes one decode step reads** (lines 52–54)

```python
def bytes_per_decode_step(weight_bytes: int, context_tokens: int, kv_bytes_per_tok: int) -> int:
    """Bytes one decode step must read: every weight once, plus the whole KV cache so far."""
    return weight_bytes + context_tokens * kv_bytes_per_tok
```

- Every weight once (988 MB in FP16), plus the KV cache so far. Dividing by the step time gives the memory bandwidth actually achieved.

#### File 2 of 3 (new file): `results/cache_speedup/README.md`

What the numbers mean.

**1. The whole file** (lines 1–16)

```markdown
# KV cache speedup

`scripts/bench_cache.py` times generation with Folio's own model, without and with the KV
cache. One file per machine: `<hostname>-<device>.json`. Example, Apple laptop GPU (MPS), FP16:

| Runner | 64 new tokens | 256 new tokens |
|---|---|---|
| No cache | 36.8 ms/token | 61.1 ms/token |
| KV cache | 23.4 ms/token | 27.4 ms/token |

Without the cache every step recomputes the whole text, so it slows down as the text grows.
With the cache each step does the same small amount of work, so its time stays nearly flat.

A cached decode step reads every weight once (988 MB in FP16) plus the cache so far. Bytes read
÷ step time is the achieved memory bandwidth (about 40 GB/s here). On a T4, run with
`--peak-gbps 320` to also get the memory-bandwidth utilization (MBU).
```

- Use your own numbers. The key observation: without the cache the time per token grows with the text; with it, it stays nearly flat.

#### File 3 of 3 (new file): `scripts/bench_cache.py`

The measurement.

**1. Imports and the prompt** (lines 1–24)

```python
"""How much does the KV cache buy, and how close is decode to the memory-bandwidth limit?

Run: python scripts/bench_cache.py [--device cpu|mps|cuda] [--peak-gbps 320]
Writes results/cache_speedup/<hostname>.json.
"""

from __future__ import annotations

import argparse
import json
import socket
import statistics
import time
from pathlib import Path

import torch

from folio.bench.env import environment
from folio.model.generate import generate_cached, greedy_generate
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.utils.memory import bytes_per_decode_step

MODEL = "models/Qwen2.5-0.5B-Instruct"
PROMPT = list(range(1000, 1032))  # 32 arbitrary token ids: the content doesn't matter for timing
```

- The prompt is 32 arbitrary token ids: content doesn't affect timing.

**2. Timing helpers** (lines 27–47)

```python
def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def timed(fn, new_tokens: int, device: str) -> float:
    sync(device)
    start = time.perf_counter()
    fn(PROMPT, new_tokens)
    sync(device)
    return time.perf_counter() - start


def measure_tpot(fn, new_tokens: int, device: str, repeats: int = 3) -> float:
    """Seconds per output token after the first, as in hf_baseline.py."""
    timed(fn, 4, device)  # warm-up
    first = statistics.median(timed(fn, 1, device) for _ in range(repeats))
    total = statistics.median(timed(fn, new_tokens, device) for _ in range(repeats))
    return (total - first) / (new_tokens - 1)
```

- `timed` runs one generation between GPU synchronizations; `measure_tpot` uses the same trick as `hf_baseline.py`: time 1 token and N tokens, subtract, divide by N − 1.

**3. Run and report** (lines 50–84)

```python
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cpu")
    ap.add_argument(
        "--peak-gbps", type=float, help="the device's memory bandwidth, e.g. 320 for a T4"
    )
    args = ap.parse_args()
    dtype = torch.float32 if args.device == "cpu" else torch.float16
    model = Qwen2ForCausalLM.from_pretrained(MODEL, dtype=dtype, device=args.device)
    weight_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    kv_per_token = 2 * 24 * 2 * 64 * model.model.embed_tokens.weight.element_size()
    no_eos = frozenset()  # never stop early: we want exactly new_tokens tokens
    runners = {
        "no cache": lambda prompt, n: greedy_generate(model, prompt, n, eos_ids=no_eos),
        "kv cache": lambda prompt, n: generate_cached(model, prompt, n, eos_ids=no_eos),
    }

    rows = []
    for new_tokens in (64, 256):
        for name, fn in runners.items():
            tpot = measure_tpot(fn, new_tokens, args.device)
            row = {"runner": name, "new_tokens": new_tokens, "tpot_ms": round(tpot * 1000, 2)}
            if name == "kv cache":  # bytes read per step, at the average context length
                context = len(PROMPT) + new_tokens // 2
                gbps = bytes_per_decode_step(weight_bytes, context, kv_per_token) / tpot / 1e9
                row["achieved_gbps"] = round(gbps, 1)
                if args.peak_gbps:
                    row["mbu"] = round(gbps / args.peak_gbps, 3)  # memory-bandwidth utilization
            rows.append(row)
            print(row)

    out = Path("results/cache_speedup") / f"{socket.gethostname()}-{args.device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"environment": environment(), "results": rows}, indent=2) + "\n")
    print(f"wrote {out}")
```

- Both runners generate exactly N tokens (`eos_ids=frozenset()` never stops early).
- For the cached runner it also computes the bandwidth achieved at the average context length, and the utilization if you give the device's peak bandwidth.

**4. Run `main`** (lines 87–88)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

### Step 4: Test it (18 min)

#### File 1 of 1 (edit this file): `tests/test_memory_math.py`

You import the new function and pin one example.

**1. The import** (lines 5–13)

```python
from folio.utils.memory import (
    FP16,
    INT4,
    INT8,
    blocks_for_budget,
    bytes_per_decode_step,
    head_dim,
    kv_bytes_per_token,
)
```

- Now one name per line.

**2. An example** (lines 59–61)

```python
def test_bytes_per_decode_step():
    weights = 988_065_536  # 494,032,768 parameters x 2 bytes
    assert bytes_per_decode_step(weights, 512, 12_288) == weights + 6_291_456 == 994_356_992
```

- 988,065,536 bytes of weights plus 512 tokens × 12,288 bytes of cache.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/test_memory_math.py -q
```

You should see:

```
8 passed
```

**2. Measure**

Use `cuda` on Colab (add `--peak-gbps 320` on a T4) or `cpu` on other laptops. Takes a few minutes on a GPU; on a CPU it can take more than 10, so start it and read on.

Mac:

```bash
python scripts/bench_cache.py --device mps
```

Windows (Git Bash):

```bash
python scripts/bench_cache.py --device cpu
```

You should see:

```
{'runner': 'no cache', 'new_tokens': 64, 'tpot_ms': 36.79}
{'runner': 'kv cache', 'new_tokens': 64, 'tpot_ms': 23.35, 'achieved_gbps': 42.3}
{'runner': 'no cache', 'new_tokens': 256, 'tpot_ms': 61.08}
{'runner': 'kv cache', 'new_tokens': 256, 'tpot_ms': 27.43, 'achieved_gbps': 36.1}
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

In `notes/a/W4D5.md`: your speedup at 64 and 256 tokens, and why decode is limited by memory bandwidth rather than arithmetic.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/utils/memory.py
  modified:   tests/test_memory_math.py
Untracked files:
  notes/a/W4D5.md
  results/cache_speedup/
  scripts/bench_cache.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/utils/memory.py tests/test_memory_math.py scripts/bench_cache.py results/cache_speedup notes/a/W4D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(scripts): measure the KV cache speedup and achieved memory bandwidth"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w4d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(scripts): measure the KV cache speedup and achieved memory bandwidth (A-W4-D5)" --body "Adds bytes_per_decode_step and scripts/bench_cache.py (TPOT with/without cache, achieved bandwidth, optional MBU), with my laptop's results."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the MBU formula.**

MBU = (bytes moved per decode step / TPOT) / peak memory bandwidth, where bytes per step ≈ weight bytes + KV bytes read.

**Q: Why does the uncached TPOT grow with output length while the cached TPOT stays flat?**

Without a cache, step n recomputes all n tokens, so work grows linearly per step. With a cache, each step computes one token and reads the cache. At these lengths the weight reads dominate, so step time barely changes.

**Q: What would make the MBU calculation misleading on CPU in float32?**

Using BF16 weight bytes (0.99 GB) when the model actually runs in float32 (1.98 GB) halves the bytes and understates achieved bandwidth. Always compute weight bytes from the actual parameter dtype.

**Q: TPOT 40 ms on a 100 GB/s laptop, float32 weights (1.98 GB), 300-token context. Achieved bandwidth and MBU?**

Bytes ≈ 1.976 GB + 300 × 24,576 B (FP32 KV) ≈ 1.983 GB; / 0.040 s ≈ 49.6 GB/s; MBU ≈ 50%.

**Q: [Interview] How do you tell whether LLM decode is limited by compute or by memory?**

Estimate bytes moved per step (weights plus KV cache read) and divide by measured time per token to get achieved bandwidth, then compare with the hardware's peak (MBU). Decode at small batch has arithmetic intensity near 1 FLOP/byte, far below the roofline ridge, so it's memory-bound; low MBU then points to software overhead rather than hardware limits.

Needs: A-W4-D4 (CachedRunner and generate_cached)

Unblocks: A-W7-D3 (profiling explains the gap between achieved and peak bandwidth)

## A-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4

Week 4, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 4 PR, run everything on `main`, and compare numbers as a team.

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

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release". Skip "Editing a release" and "Deleting a release".

Look for:

- How a release relates to a git tag.
- Writing release notes (and the auto-generate option).
- Attaching files (e.g. results JSON) to a release.

### Step 2: Merge the week and test it together (20 min)

**Week 4 milestone:** greedy output with the KV cache is token-identical to Hugging Face; continuous batching matches the simulator; the first benchmark numbers are in `results/`.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's cached runner and B's free hook before C's benchmark PR.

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

- **A:** the sampler, the cache-aware forward pass, and the evidence: token-identical to Hugging Face, and the speedup table.
- **B:** the simulator, continuous batching, the step timeline (show a few lines), and the comparison table.
- **C:** the metrics, open-loop arrivals, the results file, and the cache vs no-cache numbers through the API.

### Step 4: Review a teammate's work (10 min)

A reviews B's continuous scheduler, B reviews C's load generator, C reviews A's cached runner.

### Step 5: Check yourself

**Q: Which three numbers would you quote from Week 4?**

The KV-cache speedup (TPOT naive vs cached), continuous vs static on workload_8 (204 vs 260 steps; mean completion 74.0 vs 154.4), and the baseline TTFT/TPOT percentiles from the results files.

**Q: Why attach results files to a release instead of only pasting numbers in the notes?**

The files carry the full configuration and environment, so anyone can check how numbers were produced, recompute summaries or plot them later. Pasted numbers lose that context.

**Q: The real server still runs one sequence per forward pass even with the continuous scheduler. What does that limit, and which week fixes it?**

Decode steps don't share weight reads across sequences, so throughput barely improves with more concurrent users. Week 5's packed runner (A) runs all scheduled sequences in one forward pass.

**Q: Where in the code does a finished request's KV cache get freed?**

The engine calls runner.free(seq) on finish or abort (B-W4-D3); CachedRunner.free drops the request's ContiguousKVCache and sampler state (A-W4-D4).

Needs: A-W4-D5 (cache speedup), B-W4-D5 (timing and aborts), C-W4-D5 (baseline numbers)

Unblocks: A-W5-D1 (Week 5 starts from v0.4)
