# Track A, week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Days: A-W5-D1 Packed batches: one row of tokens, many sequences, A-W5-D2 The per-sequence causal mask for packed prefill, A-W5-D3 Packed prefill through the full model, writing per-sequence caches, A-W5-D4 Packed decode: one new token per sequence, many caches, A-W5-D5 BatchedRunner: one forward pass per step, A-W5-D6 Integration: real continuous batching end to end, progression chart, tag v0.5

## A-W5-D1: Packed batches: one row of tokens, many sequences

Week 5, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Turn a scheduler step into one row of token ids, plus the offsets that say where each sequence starts and ends, so a whole batch can go through the model in one pass.

### Before you start

- Week 4 is merged and tagged v0.4.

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
git switch -c a/w5d1-work
```

You should see:

```
Switched to a new branch 'a/w5d1-work'
```

### Step 1: Understand the idea (8 min)

**Two ways to batch sequences of different lengths.**
- **Padding:** stack sequences into a `[B, max_len]` tensor, fill short rows with pad tokens, and mask them out. Simple, but every pad token costs compute, and with chat-length variance most of the tensor can be padding.
- **Packing:** concatenate all real tokens into one row of length T = Σ lengths, and remember where each sequence starts. No waste. Hugging Face's continuous batching post calls this *ragged batching*, and Track B's `make_inputs` already produces it.

**What the model needs to know about a packed batch** (Folio's `AttnMetadata`, from `interfaces.py`):

```
prompts: [5, 6, 7] and [8, 9]       (T = 5 tokens)
input_ids      = [5, 6, 7, 8, 9]
positions      = [0, 1, 2, 0, 1]     # each sequence counts from its own start
query_lens     = [3, 2]              # new tokens per sequence this step
seq_lens       = [3, 2]              # total tokens per sequence after this step
cu_query_lens  = [0, 3, 5]           # prefix sums: sequence i's tokens are [cu[i], cu[i+1])
is_prefill     = True
```

`cu_` means *cumulative*: the same convention FlashAttention and nano-vllm use (`cu_seqlens_q`). With it, slicing sequence *i* out of any `[T, …]` tensor is `x[cu[i]:cu[i+1]]`.

**Which layers care?** Almost none. Embedding, the q/k/v/o projections, RMSNorm, the MLP and the LM head all treat every token independently, so they run on the whole packed row unchanged. That's Orca's selective batching from Track B's Week 4. **Only attention** must keep sequences apart: a token may attend only to earlier tokens *of its own sequence*.

**Where the LM head looks.** For sampling you need one logit row per sequence: the last token of each. Their indices in the packed row are `cu_query_lens[1:] − 1` (here `[2, 4]`).

**Today's build.** `build_attn_metadata(sched)` turns a `SchedulerOutput` into tensors: it calls B's `make_inputs` (so A and B can never disagree about the layout) and adds `cu_query_lens` and `last_token_index`.

### Step 2: Read (10 min)

Read: [Continuous batching from first principles](https://huggingface.co/blog/continuous_batching) by Hugging Face blog (ror, ArthurZ, mcpotato) (article, checked 2026-11-29)

Section "Attention" (from its start to "KV-cache"): attention masks, and what changes when several sequences share a batch.

Look for:

- How the attention mask encodes which tokens may see which.
- What padding does to the mask and why it wastes work.
- The mask picture for two sequences side by side.

### Step 3: Write the code (16 min)

#### File 1 of 2 (edit this file): `folio/interfaces.py`

The shared description of a packed batch's layout, which B's and C's code also see.

**1. Import** (lines 14–14)

```python
import torch
```

- The new dataclass holds tensors.

**2. `AttnMetadata`** (lines 149–156)

```python
@dataclass
class AttnMetadata:
    """How one packed batch is laid out, for Track A's batched attention (Week 5)."""

    is_prefill: bool
    seq_lens: torch.Tensor  # int32 [num_seqs]: each sequence's length after this step
    query_lens: torch.Tensor  # int32 [num_seqs]: tokens each sequence adds this step
    cu_query_lens: torch.Tensor  # int32 [num_seqs + 1]: where each sequence starts in the row
```

- `is_prefill`: whether this step processes prompts or one new token per sequence.
- `query_lens`: how many tokens each sequence adds this step (its prompt length in a prefill, 1 in a decode).
- `seq_lens`: each sequence's total length after this step, which is what attention reads from the cache.
- `cu_query_lens`: running totals with a 0 in front, so sequence i's tokens are `row[cu[i]:cu[i+1]]`. "cu" stands for cumulative; FlashAttention and vLLM use the same name.

#### File 2 of 2 (new file): `folio/model/batch.py`

Builds the packed batch the model will read from Wednesday.

**1. Imports** (lines 1–10)

```python
"""Packed (ragged) batches: every sequence's new tokens side by side in one row."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from folio.engine.inputs import make_inputs
from folio.interfaces import AttnMetadata, SchedulerOutput
```

- B's `make_inputs` already lists every token and position in order; this file only turns them into tensors.

**2. `PackedBatch`** (lines 13–18)

```python
@dataclass
class PackedBatch:
    input_ids: torch.Tensor  # int64 [T]: all new tokens of all sequences, back to back
    positions: torch.Tensor  # int64 [T]: each token's position in its own sequence
    meta: AttnMetadata
    last_token_index: torch.Tensor  # int64 [num_seqs]: where each sequence's last token sits
```

- `input_ids` and `positions` are one flat row each: no padding, so a 1-token sequence costs 1 slot, not as many as the longest prompt.
- `last_token_index` says where each sequence's last token sits in the row. Only that token's scores are needed to choose the next token.

**3. `build_packed_batch`** (lines 21–38)

```python
def build_packed_batch(sched: SchedulerOutput, device: str | torch.device = "cpu") -> PackedBatch:
    """Track B's make_inputs layout, as tensors plus the offsets attention needs."""
    step = make_inputs(sched)
    query_lens = torch.tensor(step.query_lens, dtype=torch.int32)
    cu = torch.zeros(len(query_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(query_lens, 0)  # [0, 3, 5] for query lengths [3, 2]
    meta = AttnMetadata(
        is_prefill=sched.is_prefill,
        seq_lens=torch.tensor(step.seq_lens, dtype=torch.int32, device=device),
        query_lens=query_lens.to(device),
        cu_query_lens=cu.to(device),
    )
    return PackedBatch(
        input_ids=torch.tensor(step.input_ids, dtype=torch.int64, device=device),
        positions=torch.tensor(step.positions, dtype=torch.int64, device=device),
        meta=meta,
        last_token_index=(cu[1:] - 1).to(dtype=torch.int64, device=device),
    )
```

- `torch.cumsum` turns query lengths [3, 2] into [3, 5]; putting 0 in front gives `cu = [0, 3, 5]`.
- `cu[1:] - 1` is each sequence's last index: [2, 4].
- `device` lets the runner build the batch straight on the GPU.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_batch.py`

Worked examples you can check by hand.

**1. A helper** (lines 1–11)

```python
import random

from folio.engine.inputs import make_inputs
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams())
    seq.set_status(SequenceStatus.RUNNING)
    return seq
```

- A running sequence with a given prompt.

**2. Prefill** (lines 14–20)

```python
def test_prefill_packing():
    a, b = running("a", [5, 6, 7]), running("b", [8, 9])
    batch = build_packed_batch(SchedulerOutput([a, b], is_prefill=True, num_batched_tokens=5))
    assert batch.input_ids.tolist() == [5, 6, 7, 8, 9]
    assert batch.positions.tolist() == [0, 1, 2, 0, 1]
    assert batch.meta.cu_query_lens.tolist() == [0, 3, 5]
    assert batch.last_token_index.tolist() == [2, 4]
```

- Prompts [5, 6, 7] and [8, 9]: one row of 5 ids, positions restart at 0 for the second sequence, `cu = [0, 3, 5]`.

**3. Decode** (lines 23–31)

```python
def test_decode_packing():
    a, b = running("a", [5, 6, 7]), running("b", [8, 9])
    a.append_token(11)
    b.append_token(12)
    batch = build_packed_batch(SchedulerOutput([a, b], is_prefill=False, num_batched_tokens=2))
    assert batch.input_ids.tolist() == [11, 12]
    assert batch.positions.tolist() == [3, 2]
    assert batch.meta.cu_query_lens.tolist() == [0, 1, 2]
    assert batch.meta.seq_lens.tolist() == [4, 3]
```

- After each sequence has one output token, the row is just the two new tokens, at positions 3 and 2.

**4. Agrees with B** (lines 34–44)

```python
def test_matches_make_inputs():
    rng = random.Random(0)
    seqs = [
        running(f"r{i}", [rng.randrange(100) for _ in range(rng.randint(1, 9))]) for i in range(5)
    ]
    sched = SchedulerOutput(
        seqs, is_prefill=True, num_batched_tokens=sum(s.num_tokens for s in seqs)
    )
    step, batch = make_inputs(sched), build_packed_batch(sched)
    assert batch.input_ids.tolist() == step.input_ids
    assert batch.positions.tolist() == step.positions
```

- Five random prompts give exactly the lists `make_inputs` gives.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_batch.py -q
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

In `notes/a/W5D1.md`: draw the packed row, the positions and cu_query_lens for prompts of lengths 4, 1 and 3.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/interfaces.py
Untracked files:
  folio/model/batch.py
  notes/a/W5D1.md
  tests/model/test_batch.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py folio/model/batch.py notes/a/W5D1.md tests/model/test_batch.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): build packed batches and add AttnMetadata to the interfaces"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w5d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): build packed batches and add AttnMetadata to the interfaces (A-W5-D1)" --body "Adds AttnMetadata to folio/interfaces.py and build_packed_batch (flat ids/positions, cu_query_lens, last_token_index)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does cu_query_lens = [0, 3, 5, 9] tell you?**

Three sequences: tokens 0–2 belong to the first, 3–4 to the second, 5–8 to the third.

**Q: Why build the packed batch on top of Track B's make_inputs instead of writing your own?**

Two independent implementations of the same layout can drift (e.g. different decode positions). Reusing one reference function guarantees the scheduler's idea of a step and the model's inputs never disagree.

**Q: What breaks if positions in a packed prefill run 0…T−1 across the whole row instead of restarting per sequence?**

RoPE rotates the second sequence's tokens as if they came after the first sequence's, so its attention scores and outputs differ from running it alone: wrong outputs that depend on batch composition.

**Q: Prompts of lengths 4, 1, 3: cu_query_lens and last_token_index?**

cu = [0, 4, 5, 8]; last_token_index = [3, 4, 7].

**Q: [Interview] How do inference engines batch variable-length sequences efficiently?**

They pack all tokens of all sequences into one flat batch with cumulative sequence offsets (cu_seqlens) and per-sequence positions. Token-wise layers run on the flat batch directly; attention uses the offsets to restrict each token to its own sequence (varlen attention). No padding is computed, unlike [B, max_len] padded batches.

Needs: B-W3-D3 (make_inputs), B-W4-D4 (packed attention implements the per-sequence part of selective batching)

Unblocks: A-W5-D2 (the per-sequence attention mask uses this metadata)

## A-W5-D2: The per-sequence causal mask for packed prefill

Week 5, day 2 · Must · learn 20 min, build 36 min

**Today's goal:** Let several prompts share one attention call without seeing each other: each token attends only to earlier tokens of its own sequence.

### Before you start

- Packed batches are merged.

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
git switch -c a/w5d2-work
```

You should see:

```
Switched to a new branch 'a/w5d2-work'
```

### Step 1: Understand the idea (8 min)

**The rule.** For tokens *t* and *s* in the packed row:

```
allowed[t, s] = (seq_id[t] == seq_id[s]) and (positions[s] <= positions[t])
```

For prompts [5, 6, 7] and [8, 9] (T = 5) the allowed pattern is two lower-triangular blocks on the diagonal:

```
      s: 0 1 2 3 4
t=0      1 0 0 0 0
t=1      1 1 0 0 0
t=2      1 1 1 0 0
t=3      0 0 0 1 0
t=4      0 0 0 1 1
```

Everything off the diagonal blocks is blocked: sequence 2 can never see sequence 1's tokens.

**Building `seq_id`.** From `cu_query_lens = [0, 3, 5]`: `seq_id = repeat_interleave(arange(num_seqs), query_lens)` → `[0, 0, 0, 1, 1]`.

**How it's used.** In the packed (no-cache) prefill path, compute scores for all T × T pairs per head (`[14, T, T]`), apply the mask, softmax, mix values. That's O(T²) memory: fine for a few prompts of a few hundred tokens on Folio's scale. Real engines (nano-vllm's `flash_attn_varlen_func`) skip the off-diagonal blocks entirely using `cu_seqlens`. Today's reading shows how nano-vllm builds those arguments.

**Alternative: loop over sequences.** `for i in range(num_seqs): attend(q[cu[i]:cu[i+1]], k[...], v[...])` gives identical results with no wasted work, at the cost of a Python loop. Implement both, test them against each other, and keep the mask version as the reference; it's also what you'd hand to SDPA as `attn_mask`.

**The test that matters.** Pack 3 random prompts, run the packed attention, then run each prompt alone through yesterday's single-sequence attention. Each slice of the packed output must equal the solo output (atol 1e-5). Then shuffle the order of the prompts in the pack: each sequence's output must not change. If it does, information is leaking between sequences.

### Step 2: Read (10 min)

Read: [nano-vllm: utils/context.py and ModelRunner.prepare_prefill](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L129-L170) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `utils/context.py` (all 27 lines: the `Context` fields) and `engine/model_runner.py` lines 129–170 (`prepare_prefill`).

Look for:

- The fields in `Context`: cu_seqlens_q/k, max_seqlen_q/k, slot_mapping, context_lens, block_tables.
- How prepare_prefill builds cu_seqlens_q by appending running sums.
- That positions restart at each sequence's start (`range(start, end)`).

### Step 3: Write the code (18 min)

#### File 1 of 2 (edit this file): `folio/model/attention.py`

Attention gains a packed path next to the one-sequence path.

**1. Import** (lines 10–10)

```python
from folio.interfaces import AttnMetadata
```

- The batch layout.

**2. Import** (lines 12–12)

```python
from folio.model.masks import packed_causal_mask
```

- The new mask.

**3. `forward_packed`** (lines 91–107)

```python
    def forward_packed(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, meta: AttnMetadata
    ) -> torch.Tensor:
        """Prefill several prompts packed in one row, x: [T, hidden] -> [T, hidden].

        One set of projections for the whole row; the mask keeps each sequence to itself.
        """
        total = x.shape[0]
        q = self.q_proj(x).view(total, self.hq, self.d)
        k = self.k_proj(x).view(total, self.hkv, self.d)
        v = self.v_proj(x).view(total, self.hkv, self.d)
        q, k = apply_rotary(q, k, cos, sin)  # cos/sin follow each token's own position
        k = repeat_kv(k, self.hq // self.hkv)
        v = repeat_kv(v, self.hq // self.hkv)
        allowed = packed_causal_mask(meta.query_lens, self._positions(meta, x.device))
        out = self._sdpa(q, k, v, ~allowed)  # our masks mark blocked positions with True
        return self.o_proj(out.reshape(total, self.hq * self.d))
```

- The projections and RoPE are the same as before but run once over the whole row of `T` tokens.
- `cos` and `sin` were looked up at each token's own position, so the second prompt's first token is rotated as position 0.
- `repeat_kv` expands the 2 key/value heads to the 14 query heads, as in Week 2.
- The mask does the rest: SDPA computes a [T, T] score grid, and everything outside a token's own triangle is ignored.

**4. `_positions`** (lines 109–113)

```python
    @staticmethod
    def _positions(meta: AttnMetadata, device: torch.device) -> torch.Tensor:
        """Each token's position in its own sequence, rebuilt from the query lengths."""
        lens = meta.query_lens.long().tolist()
        return torch.cat([torch.arange(n, device=device) for n in lens])
```

- Rebuilds positions 0, 1, 2… for each sequence from the query lengths. That is right for prompts; decode (Thursday) won't need it.

#### File 2 of 2 (new file): `folio/model/masks.py`

The mask that keeps packed sequences apart.

**1. Imports and the convention** (lines 1–5)

```python
"""Attention masks for packed batches. Convention here: True means "may attend"."""

from __future__ import annotations

import torch
```

- In this file True means "may attend". Week 4's masks used True for "blocked", so attention flips it with `~`.

**2. `seq_ids`** (lines 8–12)

```python
def seq_ids(query_lens: torch.Tensor) -> torch.Tensor:
    """Which sequence each token of the packed row belongs to: [3, 2] -> [0, 0, 0, 1, 1]."""
    return torch.repeat_interleave(
        torch.arange(len(query_lens), device=query_lens.device), query_lens.long()
    )
```

- `repeat_interleave` repeats sequence number i `query_lens[i]` times: lengths [3, 2] give [0, 0, 0, 1, 1].

**3. `packed_causal_mask`** (lines 15–20)

```python
def packed_causal_mask(query_lens: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    """[T, T]: token i may attend to token j if both are in the same sequence and j isn't later."""
    sid = seq_ids(query_lens)
    same_seq = sid[:, None] == sid[None, :]
    not_later = positions[None, :] <= positions[:, None]
    return same_seq & not_later
```

- `sid[:, None] == sid[None, :]` compares every token with every token: a [T, T] grid that is True only inside each sequence's own square.
- `positions[None, :] <= positions[:, None]` is the usual causal rule: a key may not come after the query.
- Both must hold, so the result is a staircase of small triangles down the diagonal.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_packed_attention.py`

Packing changes nothing about each sequence's result.

**1. Helpers** (lines 1–31)

```python
import torch

from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
from folio.model.config import tiny_config
from folio.model.masks import packed_causal_mask, seq_ids
from folio.model.rope import RotaryCache

CFG = tiny_config()
ROPE = RotaryCache(CFG.head_dim, CFG.rope_theta, 64)


def meta_for(lengths: list[int]) -> AttnMetadata:
    q = torch.tensor(lengths, dtype=torch.int32)
    cu = torch.zeros(len(lengths) + 1, dtype=torch.int32)
    cu[1:] = torch.cumsum(q, 0)
    return AttnMetadata(is_prefill=True, seq_lens=q, query_lens=q, cu_query_lens=cu)


def packed_run(attn, prompts: list[torch.Tensor]) -> list[torch.Tensor]:
    """Run prompts packed together; split the output back per prompt."""
    x = torch.cat(prompts)
    positions = torch.cat([torch.arange(len(p)) for p in prompts])
    cos, sin = ROPE.lookup(positions)
    out = attn.forward_packed(x, cos, sin, meta_for([len(p) for p in prompts]))
    return list(out.split([len(p) for p in prompts]))


def solo_run(attn, prompt: torch.Tensor) -> torch.Tensor:
    cos, sin = ROPE.lookup(torch.arange(len(prompt)))
    return attn(prompt, cos, sin)
```

- `meta_for` builds the layout for given prompt lengths.
- `packed_run` concatenates prompts, runs them together and splits the output; `solo_run` runs one prompt the Week 2 way.

**2. The mask by hand** (lines 34–47)

```python
def test_mask_example():
    assert seq_ids(torch.tensor([3, 2])).tolist() == [0, 0, 0, 1, 1]
    allowed = packed_causal_mask(torch.tensor([3, 2]), torch.tensor([0, 1, 2, 0, 1]))
    expected = torch.tensor(
        [
            [1, 0, 0, 0, 0],
            [1, 1, 0, 0, 0],
            [1, 1, 1, 0, 0],
            [0, 0, 0, 1, 0],
            [0, 0, 0, 1, 1],
        ],
        dtype=torch.bool,
    )
    assert torch.equal(allowed, expected)
```

- Lengths [3, 2] give a 3×3 triangle and a 2×2 triangle, with nothing between them.

**3. Packed equals solo** (lines 50–56)

```python
@torch.no_grad()
def test_packed_equals_solo():
    torch.manual_seed(0)
    attn = Qwen2Attention(CFG).eval()
    prompts = [torch.randn(n, CFG.hidden_size) for n in (4, 1, 6)]
    for packed, prompt in zip(packed_run(attn, prompts), prompts, strict=True):
        torch.testing.assert_close(packed, solo_run(attn, prompt), atol=1e-5, rtol=1e-5)
```

- Prompts of 4, 1 and 6 tokens packed together give the same output as each run alone, to 10⁻⁵.

**4. Order doesn't matter** (lines 59–67)

```python
@torch.no_grad()
def test_order_invariance():
    torch.manual_seed(1)
    attn = Qwen2Attention(CFG).eval()
    a, b, c = (torch.randn(n, CFG.hidden_size) for n in (3, 5, 2))
    out_abc = packed_run(attn, [a, b, c])
    out_cab = packed_run(attn, [c, a, b])
    for x, y in ((out_abc[0], out_cab[1]), (out_abc[1], out_cab[2]), (out_abc[2], out_cab[0])):
        torch.testing.assert_close(x, y, atol=1e-6, rtol=1e-6)
```

- Packing a, b, c or c, a, b gives each sequence the same output.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_packed_attention.py -q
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

In `notes/a/W5D2.md`: draw the 5×5 mask for lengths [3, 2], and explain what would go wrong without the same-sequence check.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/attention.py
Untracked files:
  folio/model/masks.py
  notes/a/W5D2.md
  tests/model/test_packed_attention.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py folio/model/masks.py notes/a/W5D2.md tests/model/test_packed_attention.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): attend over packed prompts with a per-sequence causal mask"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w5d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): attend over packed prompts with a per-sequence causal mask (A-W5-D2)" --body "Adds packed_causal_mask (per-sequence causal staircase) and Qwen2Attention.forward_packed; packed output equals solo and doesn't depend on order."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the condition for token t attending to token s in a packed prefill.**

Same sequence (seq_id[t] == seq_id[s]) and positions[s] ≤ positions[t].

**Q: Why is the order-invariance test a privacy test as well as a correctness test?**

If a sequence's output changes when other sequences are reordered around it, information is flowing between sequences, meaning one user's prompt influences another user's answer. Order invariance shows the mask fully isolates them.

**Q: What happens if a sequence's row in the mask has no allowed entries?**

All its scores are −inf, softmax divides 0 by 0 and returns NaN, and NaN spreads through every later layer for that token.

**Q: Packed prompts of lengths 3 and 2. How many allowed entries does the mask have?**

Triangle sizes 3·4/2 + 2·3/2 = 6 + 3 = 9.

**Q: [Interview] How does attention keep sequences separate in a packed batch?**

With a block-diagonal causal structure: a token may attend only to tokens of the same sequence at earlier or equal positions. Reference code builds an explicit [T, T] mask from sequence ids and positions; production kernels (varlen flash attention) use cumulative sequence offsets to skip cross-sequence blocks entirely. Tests should check packed outputs equal solo outputs and are invariant to batch order.

Needs: A-W5-D1 (PackedBatch)

Unblocks: A-W5-D3 (packed prefill through the whole model)

## A-W5-D3: Packed prefill through the full model, writing per-sequence caches

Week 5, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Run a packed prefill through all 24 layers, saving each sequence's keys and values in its own cache, and score only each sequence's last token.

### Before you start

- The packed mask is merged.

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
git switch -c a/w5d3-work
```

You should see:

```
Switched to a new branch 'a/w5d3-work'
```

### Step 1: Understand the idea (7 min)

**What changes in the model.** Nearly nothing outside attention: `embed(input_ids)`, every norm, projection and MLP runs on the `[T, 896]` packed row as before. The model forward now takes the `PackedBatch` (input_ids, positions, meta) and a **cache store** that knows which sequence each token belongs to.

**A cache store for many sequences.** This week, each sequence still has its own `ContiguousKVCache`. A small `SeqCacheStore` maps request ids to caches and offers the interface attention needs:

```
store.write(layer, k, v, meta)    # split k, v by cu_query_lens; write each slice to its
                                  # sequence's cache at that sequence's start position
store.read(layer, i)              # sequence i's K, V up to its seq_len
```

In Week 6 the same interface is implemented by the paged pool, so the model code won't change again.

**Attention during a packed prefill.** With no earlier tokens cached, a sequence's keys are exactly its new tokens, so yesterday's block-diagonal mask over the packed row is all you need. Write K/V to the store, then attend within the packed row. (Positions start at 0 for prompts; after a preemption in Week 7, a re-prefill starts at 0 too, since everything is recomputed.)

**Logits for sampling.** Apply the final norm and LM head only at `last_token_index`: N rows instead of T. For three 200-token prompts that skips 597 × 136 M multiply-adds.

**Why "equals one by one" can be exact here.** On CPU in float32, the same operations on the same values give the same results whether rows are processed together or separately, *for most kernels*. Matrix multiplication libraries may use different blocking for different row counts, which can change the last bits. Today's reading shows how FlashAttention aligns the causal mask when queries and keys have different lengths, which is the convention Folio's position-based mask follows. Test with atol 1e-4 and check greedy tokens are identical.

### Step 2: Read (5 min)

Read: [FlashAttention README: "2.1: Change behavior of causal flag" and "2.2: Optimize for inference"](https://github.com/Dao-AILab/flash-attention/blob/6de69f35f73de320fb4340a408755a6a14fb1f06/README.md#21-change-behavior-of-causal-flag) by Tri Dao et al. (GitHub: Dao-AILab/flash-attention) (docs, checked 2026-11-29)

At commit 6de69f3: README sections "2.1: Change behavior of causal flag" and "2.2: Optimize for inference" (lines 435–476).

Look for:

- The 2 × 5 mask example: with fewer queries than keys, the causal mask aligns to the bottom-right corner.
- Why that alignment is what decoding needs (the new queries are the *last* positions).
- 2.2: the inference-oriented kernel that reads from a KV cache.

### Step 3: Write the code (22 min)

#### File 1 of 3 (new file): `folio/cache/store.py`

Holds every running request's cache. Week 6 replaces it with one shared paged pool behind the same methods.

**1. Imports** (lines 1–9)

```python
"""Every running request's KV cache behind one interface (the paged pool replaces it in Week 6)."""

from __future__ import annotations

import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.interfaces import AttnMetadata
from folio.model.config import ModelConfig
```

- The Week 4 cache, the batch layout and the model config.

**2. A dictionary of caches** (lines 12–22)

```python
class SeqCacheStore:
    """One ContiguousKVCache per request id. Packed batches write into all of them at once."""

    def __init__(
        self,
        cfg: ModelConfig,
        dtype: torch.dtype = torch.float32,
        device: str | torch.device = "cpu",
    ) -> None:
        self.cfg, self.dtype, self.device = cfg, dtype, device
        self.caches: dict[str, ContiguousKVCache] = {}
```

- One `ContiguousKVCache` per request id. dtype and device match the model's weights.

**3. `add` and `free`** (lines 24–31)

```python
    def add(self, request_id: str, max_len: int) -> None:
        c = self.cfg
        self.caches[request_id] = ContiguousKVCache(
            c.num_hidden_layers, max_len, c.num_key_value_heads, c.head_dim, self.dtype, self.device
        )

    def free(self, request_id: str) -> None:
        self.caches.pop(request_id, None)
```

- `add` makes a cache for a new request; `free` drops it. `pop(..., None)` makes freeing twice harmless.

**4. `write`: splitting the row** (lines 33–45)

```python
    def write(
        self,
        layer: int,
        k: torch.Tensor,
        v: torch.Tensor,
        meta: AttnMetadata,
        request_ids: list[str],
    ) -> None:
        """Split a packed row's keys and values ([T, Hkv, d]) into each request's own cache."""
        cu = meta.cu_query_lens.tolist()
        for i, rid in enumerate(request_ids):
            start = int(meta.seq_lens[i] - meta.query_lens[i])  # where this step's tokens begin
            self.caches[rid].write(layer, k[cu[i] : cu[i + 1]], v[cu[i] : cu[i + 1]], start)
```

- The packed keys and values `[T, kv_heads, head_dim]` are cut with `cu_query_lens`: rows `cu[i]` to `cu[i+1]` belong to request i.
- `seq_lens − query_lens` is where this step's tokens start in that request's cache: 0 for a prompt, the old length for a decode token.

**5. `read`** (lines 47–48)

```python
    def read(self, layer: int, request_id: str, end: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.caches[request_id].read(layer, end)
```

- Passes through to the request's own cache.

#### File 2 of 3 (edit this file): `folio/model/attention.py`

Packed attention can now save keys and values.

**1. Import** (lines 10–10)

```python
from folio.cache.store import SeqCacheStore
```

- The store.

**2. New parameters** (lines 92–101)

```python
    def forward_packed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore | None = None,
        request_ids: list[str] | None = None,
        layer_idx: int = 0,
    ) -> torch.Tensor:
```

- A store, the request ids in batch order and the layer number. Without a store nothing is saved, so Tuesday's tests still pass.

**3. Docstring** (lines 105–105)

```python
        With a store, each sequence's keys and values are also saved in its own cache.
```

- One more sentence.

**4. Saving** (lines 112–113)

```python
        if store is not None:
            store.write(layer_idx, k, v, meta, request_ids)
```

- Keys are saved after RoPE and before `repeat_kv`: the cache keeps 2 heads, not 14, as in Week 4.

#### File 3 of 3 (edit this file): `folio/model/qwen2.py`

The layer, the model and the language-model head each get a packed path.

**1. Imports** (lines 11–13)

```python
from folio.cache.store import SeqCacheStore
from folio.interfaces import AttnMetadata
from folio.model.attention import Qwen2Attention
```

- The store, the layout and the batch.

**2. Import** (lines 14–14)

```python
from folio.model.batch import PackedBatch
```

- The packed batch type.

**3. The layer** (lines 45–58)

```python
    def forward_packed(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """The same layer for a packed batch: attention writes every sequence's cache."""
        normed = self.input_layernorm(x)
        h = x + self.self_attn.forward_packed(normed, cos, sin, meta, store, request_ids, layer_idx)
        return h + self.mlp(self.post_attention_layernorm(h))
```

- Exactly the Week 2 layer (norm, attention, add; norm, MLP, add), with the packed attention call.

**4. The model** (lines 99–112)

```python
    def forward_packed(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
    ) -> torch.Tensor:
        """A packed batch through all layers -> hidden states [T, hidden]."""
        x = self.embed_tokens(input_ids)
        cos, sin = self.rope_cos[positions], self.rope_sin[positions]
        for i, layer in enumerate(self.layers):
            x = layer.forward_packed(x, cos, sin, meta, store, request_ids, i)
        return self.norm(x)
```

- Embeds the row, looks up cos and sin at each token's position, runs every layer (layer i writes slot i of each cache) and applies the final norm.
- The MLP and norms work token by token, so packing doesn't affect them at all.

**5. The head** (lines 141–151)

```python
    def forward_packed(
        self, batch: PackedBatch, store: SeqCacheStore, request_ids: list[str]
    ) -> torch.Tensor:
        """One forward pass for every scheduled sequence -> logits [num_seqs, vocab].

        Only each sequence's last token is scored: that's all choosing the next token needs.
        """
        hidden = self.model.forward_packed(
            batch.input_ids, batch.positions, batch.meta, store, request_ids
        )
        return hidden[batch.last_token_index] @ self.model.embed_tokens.weight.T
```

- `hidden[batch.last_token_index]` picks each sequence's last token: `[num_seqs, hidden]`.
- Only those rows go through the 151,936-wide output layer, giving one row of scores per sequence.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/model/test_packed_model.py`

Packed prefill gives the same scores and the same cache contents as one prompt at a time.

**1. Setup** (lines 1–26)

```python
from pathlib import Path

import pytest
import torch

from folio.cache.contiguous import ContiguousKVCache
from folio.cache.store import SeqCacheStore
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams(temperature=0))
    seq.set_status(SequenceStatus.RUNNING)
    return seq
```

- A tiny model with seeded random weights, and running sequences with greedy sampling.

**2. `packed_prefill`** (lines 29–36)

```python
def packed_prefill(model, prompts: list[list[int]]):
    seqs = [running(f"r{i}", p) for i, p in enumerate(prompts)]
    store = SeqCacheStore(model.cfg, dtype=model.model.embed_tokens.weight.dtype)
    for seq in seqs:
        store.add(seq.request_id, seq.num_tokens + 8)
    sched = SchedulerOutput(seqs, is_prefill=True, num_batched_tokens=sum(len(p) for p in prompts))
    logits = model.forward_packed(build_packed_batch(sched), store, [s.request_id for s in seqs])
    return logits, store
```

- Builds the sequences, a store with a cache for each, and one prefill step, then calls `forward_packed`.

**3. `solo_prefill`** (lines 39–47)

```python
def solo_prefill(model, prompt: list[int]):
    """The Week 4 way: one prompt, one contiguous cache."""
    c = model.cfg
    max_len = len(prompt) + 8
    cache = ContiguousKVCache(
        c.num_hidden_layers, max_len, c.num_key_value_heads, c.head_dim, torch.float32
    )
    logits = model(torch.tensor(prompt), torch.arange(len(prompt)), cache=cache, last_only=True)
    return logits[0], cache
```

- One prompt the Week 4 way, with its own contiguous cache: the answer to compare against.

**4. Three prompts** (lines 50–50)

```python
PROMPTS = [[5, 6, 7, 8, 9], [10, 11], [12, 13, 14, 15, 16, 17, 18, 19, 20]]
```

- Lengths 5, 2 and 9.

**5. Same scores** (lines 53–60)

```python
@torch.no_grad()
def test_packed_prefill_equals_solo():
    model = tiny_model()
    logits, _ = packed_prefill(model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        expected, _ = solo_prefill(model, prompt)
        torch.testing.assert_close(logits[i], expected, atol=1e-4, rtol=1e-4)
        assert logits[i].argmax() == expected.argmax()
```

- Each sequence's scores match the solo run to 10⁻⁴, and the chosen token is the same.

**6. Same cache** (lines 63–73)

```python
@torch.no_grad()
def test_cache_contents_match():
    model = tiny_model()
    _, store = packed_prefill(model, PROMPTS)
    for i, prompt in enumerate(PROMPTS):
        _, cache = solo_prefill(model, prompt)
        for layer in range(model.cfg.num_hidden_layers):
            packed_k, packed_v = store.read(layer, f"r{i}", len(prompt))
            solo_k, solo_v = cache.read(layer, len(prompt))
            torch.testing.assert_close(packed_k, solo_k, atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(packed_v, solo_v, atol=1e-5, rtol=1e-5)
```

- Every layer's saved keys and values match what the solo run saved.

**7. The real model** (lines 76–96)

```python
@pytest.mark.model
@torch.no_grad()
def test_real_packed_prefill():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_DIR)

    def chat(question: str) -> list[int]:
        messages = [{"role": "user", "content": question}]
        return tok.encode(
            tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        )

    prompts = [chat("What is a KV cache?"), chat("Name three prime numbers.")]
    model = Qwen2ForCausalLM.from_pretrained(MODEL_DIR)
    logits, _ = packed_prefill(model, prompts)
    for i, prompt in enumerate(prompts):
        expected, _ = solo_prefill(model, prompt)
        assert logits[i].argmax() == expected.argmax()
```

- Two chat prompts through Qwen pick the same next token packed as alone. Skipped if the weights aren't downloaded.

**1. Run today's tests**

The real-model test takes about 15 seconds.

```bash
pytest tests/model/test_packed_model.py -q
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

In `notes/a/W5D3.md`: why scoring only last_token_index saves work, and roughly how much for three 500-token prompts.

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
  folio/cache/store.py
  notes/a/W5D3.md
  tests/model/test_packed_model.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py folio/model/qwen2.py folio/cache/store.py notes/a/W5D3.md tests/model/test_packed_model.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): packed prefill through the whole model into per-sequence caches"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w5d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): packed prefill through the whole model into per-sequence caches (A-W5-D3)" --body "Adds SeqCacheStore and forward_packed through layer, model and LM head; packed prefill equals solo prefill in scores and cache contents (tiny and real model)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which tensors in the model need per-sequence handling in a packed batch?**

Only attention's scores (masking) and the cache reads/writes; everything else runs on the flat [T, hidden] row.

**Q: Why compute logits only at the last token of each sequence?**

Only the last position's logits are used to sample the next token. Computing all T rows wastes a 896 × 151,936 matmul for every other token, which dominates prefill cost for long prompts.

**Q: What breaks if store.write uses start position 0 for every step?**

Decode tokens would overwrite position 0 of each cache, destroying the first token's K/V and making later attention read the wrong keys.

**Q: Three 200-token prompts: how many LM-head rows with last_token_index vs without?**

3 vs 600.

**Q: [Interview] What's the difference between running prompts in a packed batch and one by one?**

Mathematically nothing: token-wise ops are independent and attention is masked per sequence, so outputs should match. Practically, one pass shares weight reads across all tokens (much higher throughput), and floating-point kernels may sum in different orders for different batch shapes, so results can differ in the last bits; tests compare with tolerances and greedy-token identity.

Needs: A-W5-D2 (packed attention)

Unblocks: A-W5-D4 (packed decode reads these caches)

## A-W5-D4: Packed decode: one new token per sequence, many caches

Week 5, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Handle decode steps in the packed path: each sequence's single new token attends to that sequence's whole cached history.

### Before you start

- Packed prefill is merged.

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
git switch -c a/w5d4-work
```

You should see:

```
Switched to a new branch 'a/w5d4-work'
```

### Step 1: Understand the idea (7 min)

**A decode batch.** N sequences, one new token each, so T = N. Each token sits at a different position: sequence *i*'s token is at `positions[i] = seq_lens[i] − 1`, and its keys are its whole history (`seq_lens[i]` of them).

**Per layer:**
1. Project the N tokens together: `q [N, 14, 64]`, `k, v [N, 2, 64]`. One matmul for all sequences: this is where batching saves time.
2. RoPE with each token's own position.
3. Write each new K/V into its sequence's cache at `positions[i]`.
4. For each sequence *i*: read its K/V `[seq_lens[i], 2, 64]`, repeat to 14 heads, attend with its single query. No mask needed: a decode query may see every earlier key and itself.
5. Concatenate the N outputs → `[N, 896]` → o_proj on all of them together.

Step 4 is a Python loop over sequences in Folio's reference implementation. nano-vllm (today's reading) instead calls `flash_attn_with_kvcache` with `cache_seqlens` (the per-sequence lengths) and the block tables, so one kernel handles every sequence's different history length. Folio's loop does the same work less efficiently. A-W7's profiling measures whether it matters at Folio's batch sizes.

**Context lengths differ wildly.** In one decode batch, one sequence may have 30 tokens of history and another 1,500. That's why decode attention can't be one rectangular tensor without padding, and why vLLM's paged attention kernels exist.

**The test.** Start 3 sequences with different prompt lengths, run a packed prefill, then 5 packed decode steps (greedy). Compare against running each sequence alone with `CachedRunner`: identical tokens, logits within 1e-4.

**Mixed lengths at different stages.** Sequences in a decode batch may have been admitted at different times. Since each carries its own positions and caches, that just works. It's what continuous batching produces every step.

### Step 2: Read (10 min)

Read: [nano-vllm: ModelRunner.prepare_decode and Attention.forward](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L172-L188) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `engine/model_runner.py` lines 172–188 (`prepare_decode`) and `layers/attention.py` lines 59–75 (`Attention.forward`, both branches).

Look for:

- prepare_decode: one input token, position len(seq) − 1 and one slot per sequence.
- context_lens: each sequence's history length.
- Attention.forward's decode branch: flash_attn_with_kvcache with cache_seqlens and block_table.

### Step 3: Write the code (18 min)

#### File 1 of 1 (edit this file): `folio/model/attention.py`

`forward_packed` now handles both kinds of step.

**1. Docstring** (lines 102–106)

```python
        """Attention for a packed batch, x: [T, hidden] -> [T, hidden].

        Prefill: several prompts in one row; the mask keeps each sequence to itself.
        Decode: one new token per sequence, each attending to its own cached history.
        With a store, every sequence's new keys and values are saved in its own cache.
```

- Describes both kinds of step.

**2. Two branches** (lines 115–122)

```python
        if meta.is_prefill:
            k = repeat_kv(k, self.hq // self.hkv)
            v = repeat_kv(v, self.hq // self.hkv)
            allowed = packed_causal_mask(meta.query_lens, self._positions(meta, x.device))
            out = self._sdpa(q, k, v, ~allowed)  # our masks mark blocked positions with True
        else:
            out = self._decode_packed(q, meta, store, request_ids, layer_idx)
        return self.o_proj(out.reshape(total, self.hq * self.d))
```

- Prefill: unchanged from Tuesday.
- Decode: each row of `q` is one sequence's newest token, and it needs that sequence's cache, so the work moves to `_decode_packed`.

**3. `_decode_packed`** (lines 124–141)

```python
    def _decode_packed(
        self,
        q: torch.Tensor,
        meta: AttnMetadata,
        store: SeqCacheStore,
        request_ids: list[str],
        layer_idx: int,
    ) -> torch.Tensor:
        """Each sequence's one query attends to that sequence's whole cache. q: [N, Hq, d]."""
        outs = []
        for i, rid in enumerate(request_ids):
            length = int(meta.seq_lens[i])
            k, v = store.read(layer_idx, rid, length)  # every key so far, including the new one
            k = repeat_kv(k, self.hq // self.hkv)
            v = repeat_kv(v, self.hq // self.hkv)
            see_all = torch.zeros(1, length, dtype=torch.bool, device=q.device)  # nothing blocked
            outs.append(self._sdpa(q[i : i + 1], k, v, see_all))
        return torch.cat(outs)
```

- For each sequence: read its keys and values up to `seq_lens[i]`, which already include the token just written.
- The query is the newest token, so every key is earlier and nothing is blocked: an all-False mask.
- This loops over sequences, one small attention call each. Week 6's paged attention reads every cache in one call; the projections and MLP, most of the work, are already batched.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/model/test_packed_decode.py`

Packed decoding gives exactly the tokens one-at-a-time generation gives.

**1. Helpers** (lines 1–21)

```python
import torch

from folio.cache.store import SeqCacheStore
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch
from folio.model.config import tiny_config
from folio.model.generate import generate_cached
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams(temperature=0))
    seq.set_status(SequenceStatus.RUNNING)
    return seq
```

- A tiny model and running sequences.

**2. `PackedLoop`** (lines 24–41)

```python
class PackedLoop:
    """Drives forward_packed by hand: prefill some sequences, decode the rest, greedily."""

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.store = SeqCacheStore(model.cfg)

    def step(self, seqs: list[Sequence], prefill: bool) -> SchedulerOutput:
        if prefill:
            for seq in seqs:
                self.store.add(seq.request_id, seq.num_tokens + 16)
        tokens = sum(s.num_tokens for s in seqs) if prefill else len(seqs)
        sched = SchedulerOutput(seqs, is_prefill=prefill, num_batched_tokens=tokens)
        batch = build_packed_batch(sched)
        logits = self.model.forward_packed(batch, self.store, [s.request_id for s in seqs])
        for seq, row in zip(seqs, logits, strict=True):
            seq.append_token(int(row.argmax()))
        return sched
```

- Plays the engine by hand: on a prefill it adds caches, then it builds the batch, runs `forward_packed` and appends each sequence's greedy token.

**3. Three prompts** (lines 44–44)

```python
PROMPTS = [[3, 4, 5, 6], [7], [8, 9, 10]]
```

- Lengths 4, 1 and 3.

**4. Equal to solo generation** (lines 47–55)

```python
@torch.no_grad()
def test_packed_decode_equals_solo():
    model = tiny_model()
    loop, seqs = PackedLoop(model), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    for _ in range(5):
        loop.step(seqs, prefill=False)
    for seq, prompt in zip(seqs, PROMPTS, strict=True):
        assert seq.output_token_ids == generate_cached(model, prompt, 6, eos_ids=frozenset())
```

- One prefill and five decode steps give each sequence exactly the 6 tokens `generate_cached` gives.

**5. A late joiner** (lines 58–72)

```python
@torch.no_grad()
def test_staggered_join():
    model = tiny_model()
    loop, seqs = PackedLoop(model), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    loop.step(seqs, prefill=False)
    late = running("late", [11, 12])
    loop.step([late], prefill=True)  # its own prefill while the others wait
    for _ in range(3):
        loop.step([*seqs, late], prefill=False)  # then everyone decodes together
    for seq in [*seqs, late]:
        expected = generate_cached(
            model, seq.prompt_token_ids, seq.num_output_tokens, eos_ids=frozenset()
        )
        assert seq.output_token_ids == expected
```

- A fourth request is prefilled alone after the others have started, then all four decode together. Every sequence still matches.

**6. Positions** (lines 75–80)

```python
@torch.no_grad()
def test_decode_positions():
    loop, seqs = PackedLoop(tiny_model()), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    batch = build_packed_batch(SchedulerOutput(seqs, is_prefill=False, num_batched_tokens=3))
    assert batch.positions.tolist() == (batch.meta.seq_lens - 1).tolist()
```

- In a decode step each token's position is its sequence's length minus 1.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/model/test_packed_decode.py -q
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

In `notes/a/W5D4.md`: which parts of a decode step are batched now and which still loop per sequence.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/attention.py
Untracked files:
  notes/a/W5D4.md
  tests/model/test_packed_decode.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/attention.py notes/a/W5D4.md tests/model/test_packed_decode.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): packed decode: one new token per sequence against its own cache"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w5d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): packed decode: one new token per sequence against its own cache (A-W5-D4)" --body "forward_packed handles decode: each sequence's new token attends to its own cache; packed decode equals generate_cached, including a staggered join."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: In a decode batch of 8 sequences, how many query tokens does each layer process?**

8: one per sequence.

**Q: Why does packed decode save time even though attention still loops over sequences?**

The projections and MLP (most of the weights and FLOPs) run once on all N tokens, so the weights are read once per step instead of N times. Attention over each cache is comparatively small at these lengths.

**Q: What breaks if every sequence in a decode batch reads max(seq_lens) keys from its cache?**

Shorter sequences read beyond their history: stale or zero rows become keys, attention weights spread onto them and outputs go wrong.

**Q: Decode batch with seq_lens [31, 120, 7]. Positions of the new tokens?**

[30, 119, 6].

**Q: [Interview] Why can't decode attention for a batch be one simple batched matmul?**

Each sequence has a different number of cached keys, so the score matrices are ragged ([1, len_i] per sequence). Options are padding to the longest (wasteful), looping per sequence, or kernels like flash_attn_with_kvcache/PagedAttention that take per-sequence lengths (and block tables) and handle the raggedness inside one launch.

Needs: A-W5-D3 (packed prefill and SeqCacheStore)

Unblocks: A-W5-D5 (BatchedRunner wraps both paths)

## A-W5-D5: BatchedRunner: one forward pass per step

Week 5, day 5 · Must · learn 15 min, build 38 min

**Today's goal:** Wrap the packed model in a ModelRunner, so B's engine runs every scheduled sequence in one forward pass, and make it selectable in the server.

### Before you start

- Packed decode is merged.
- B's conformance suite (B-W5-D3) is merged: you add your runner to it.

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
git switch -c a/w5d5-work
```

You should see:

```
Switched to a new branch 'a/w5d5-work'
```

### Step 1: Understand the idea (7 min)

**The protocol, both methods.**
- `forward(input_ids, positions, kv_cache, attn_metadata) -> logits [num_seqs, vocab]`: the pure model call on a packed batch.
- `execute(sched) -> list[int]`: build the packed batch from the `SchedulerOutput`, call `forward`, sample one token per sequence (with A-W4-D1's Sampler), return them in `sched.seqs` order.

**Cache lifecycle in the runner.**
- On a prefill step, create each new sequence's cache (`store.add(rid, prompt_len + max_tokens)`).
- On every step, attention writes and reads through the store.
- `free(seq)` (called by B's engine on finish or abort) releases the cache and the sampler state.

**nano-vllm's version** (today's reading) is the same shape: `run(seqs, is_prefill)` calls `prepare_prefill` or `prepare_decode`, then `run_model`, then the sampler. Its extra machinery (CUDA graphs for small decode batches, tensor parallelism, shared memory between processes) is performance engineering Folio doesn't need.

**What changes for the system.** Until now, B's continuous scheduler batched sequences, but the runner looped over them with one forward pass each, so a step's time grew linearly with the batch. Now a decode step of 8 sequences costs about one forward pass. That's the throughput win the whole batching design was for, and Track C will see it in the progression chart.

**The conformance suite.** Track B's `tests/conformance/` (B-W5-D3) runs every runner through the same contract: one token per sequence in order, prefill then decode, staggered joins, `free`. Adding `BatchedRunner` to its runner list is your acceptance test. Plus one direct check: greedy tokens from `BatchedRunner` equal `CachedRunner`'s for the same requests.

**Plumbing.** `python -m folio.server --runner batched` selects it (Track C added `--runner` in Week 4). Make `batched` the default once the conformance suite passes.

### Step 2: Read (8 min)

Read: [nano-vllm: ModelRunner.run_model and ModelRunner.run](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/model_runner.py#L196-L221) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `engine/model_runner.py` lines 190–221 (`prepare_sample`, `run_model`, `run`).

Look for:

- `run`: prepare → run_model → sample → reset_context, returning one token per sequence.
- Where logits are computed (`compute_logits`) and on which rows.
- Which branch is taken for prefill vs decode, and why decode can use CUDA graphs.

### Step 3: Write the code (16 min)

#### File 1 of 2 (edit this file): `folio/model/runner.py`

The third runner, next to `NoCacheRunner` and `CachedRunner`.

**1. Import** (lines 8–8)

```python
from folio.cache.store import SeqCacheStore
```

- The store.

**2. Import** (lines 10–10)

```python
from folio.model.batch import build_packed_batch
```

- The batch builder.

**3. Setup** (lines 79–87)

```python
class BatchedRunner:
    """One forward pass per engine step, for every scheduled sequence at once (packed)."""

    def __init__(self, model: Qwen2ForCausalLM, sampler: Sampler | None = None) -> None:
        self.model = model
        self.sampler = sampler or Sampler()
        weight = model.model.embed_tokens.weight
        self.device = weight.device
        self.store = SeqCacheStore(model.cfg, dtype=weight.dtype, device=weight.device)
```

- One store for all requests, on the model's device and dtype.

**4. `execute`** (lines 89–97)

```python
    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        request_ids = [s.request_id for s in sched.seqs]
        if sched.is_prefill:  # newcomers get a cache sized for their prompt plus every new token
            for seq in sched.seqs:
                self.store.add(seq.request_id, seq.num_tokens + seq.sampling_params.max_tokens)
        batch = build_packed_batch(sched, self.device)
        logits = self.model.forward_packed(batch, self.store, request_ids)
        return self.sampler.sample(logits, [s.sampling_params for s in sched.seqs], request_ids)
```

- On a prefill, each newcomer gets a cache sized for its prompt plus `max_tokens`, so it can never overflow.
- Then: build the batch, one `forward_packed` call, and the Week 4 sampler picks one token per sequence. `CachedRunner` called the model once per sequence; this calls it once per step.

**5. `free`** (lines 99–101)

```python
    def free(self, seq: Sequence) -> None:
        self.store.free(seq.request_id)
        self.sampler.free(seq.request_id)
```

- Frees the request's cache and its random generator.

#### File 2 of 2 (edit this file): `folio/server/__main__.py`

The server can run the new runner.

**1. Import** (lines 20–20)

```python
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner
```

- All three runners.

**2. `--runner batched`** (lines 25–25)

```python
RUNNERS = {"nocache": NoCacheRunner, "cached": CachedRunner, "batched": BatchedRunner}
```

- One more entry in the table.

### Step 4: Test it (16 min)

#### File 1 of 2 (edit this file): `tests/conformance/test_runner_contract.py`

Your runner joins B's conformance suite.

**1. Import** (lines 15–15)

```python
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner
```

- Adds `BatchedRunner`.

**2. One line** (lines 30–30)

```python
    "batched": lambda: BatchedRunner(tiny_model()),
```

- Every contract test now also runs against the batched runner.

#### File 2 of 2 (new file): `tests/model/test_batched_runner.py`

Through the real engine.

**1. Serving a workload** (lines 1–25)

```python
from folio.engine.engine import LLMEngine
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, CachedRunner

PROMPTS = [[1, 2, 3], [4, 5, 6, 7, 8], [9], [10, 11]]
MAX_TOKENS = [5, 3, 8, 6]


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def serve(runner) -> dict[str, list[int]]:
    engine = LLMEngine(runner, scheduler=ContinuousScheduler(max_num_seqs=4))
    for i, (prompt, m) in enumerate(zip(PROMPTS, MAX_TOKENS, strict=True)):
        engine.add_request(f"r{i}", prompt, SamplingParams(temperature=0, max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    return {rid: seq.output_token_ids for rid, seq in engine.seqs.items()}
```

- Four requests of different lengths through `LLMEngine` with continuous batching; returns every request's tokens.

**2. Same tokens** (lines 28–29)

```python
def test_batched_equals_cached():
    assert serve(BatchedRunner(tiny_model())) == serve(CachedRunner(tiny_model()))
```

- The batched runner gives exactly the cached runner's tokens for every request.

**3. Nothing left behind** (lines 32–35)

```python
def test_free_releases_cache():
    runner = BatchedRunner(tiny_model())
    serve(runner)
    assert runner.store.caches == {}
```

- After everything finishes, the store is empty.

**1. Run today's tests**

Your 2 tests plus the conformance suite, now 17 tests with the batched runner.

```bash
pytest tests/model/test_batched_runner.py tests/conformance -q
```

You should see:

```
19 passed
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

In `notes/a/W5D5.md`: how many model calls a step with 8 running sequences makes with CachedRunner and with BatchedRunner.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/model/runner.py
  modified:   folio/server/__main__.py
  modified:   tests/conformance/test_runner_contract.py
Untracked files:
  notes/a/W5D5.md
  tests/model/test_batched_runner.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/model/runner.py folio/server/__main__.py tests/conformance/test_runner_contract.py notes/a/W5D5.md tests/model/test_batched_runner.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): BatchedRunner, one forward pass per step for every sequence"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w5d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): BatchedRunner, one forward pass per step for every sequence (A-W5-D5)" --body "Adds BatchedRunner (one forward_packed call per engine step), --runner batched on the server, and the runner to the conformance suite."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does BatchedRunner.execute return?**

One sampled token id per sequence, in the same order as sched.seqs.

**Q: Why does replacing CachedRunner with BatchedRunner change throughput so much more than latency for a single user?**

With one user, both do one forward pass per step. With many users, CachedRunner does one pass per sequence per step while BatchedRunner does one pass for all, sharing weight reads, so throughput scales with the batch while single-request latency barely changes.

**Q: What breaks if execute returns tokens sorted by request id instead of in sched.seqs order?**

The engine appends each token to the sequence at the same index in sched.seqs, so tokens go to the wrong requests: users receive each other's text.

**Q: Engine runs 100 decode steps with 6 sequences each. Forward passes with CachedRunner vs BatchedRunner?**

600 vs 100.

**Q: [Interview] What does the model runner in an LLM engine do?**

It turns the scheduler's decision into tensors (packed input ids, positions, sequence offsets, cache slot information), runs one forward pass for all scheduled sequences, computes logits only at each sequence's last token, samples one token per sequence and manages per-sequence state like KV caches and RNGs. A fixed interface lets the engine swap simple and optimized runners freely.

Needs: B-W5-D3 (conformance suite), A-W5-D4 (packed decode)

Unblocks: C-W5-D3 (static vs continuous benchmark on the real batched model), B-W5-D5 (end-to-end equality test with the batched runner), C-W5-D5 (batched runner for --tiny)

## A-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5

Week 5, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart.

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

Read: [git-bisect: use binary search to find the commit that introduced a bug](https://git-scm.com/docs/git-bisect) by Git documentation (docs, checked 2026-11-29)

Sections "DESCRIPTION" with "Basic bisect commands: start, bad, good", "Bisect reset" and "Bisect run".

Look for:

- How bisect halves the range of commits each step.
- `git bisect run <script>`: automating it with a test command.
- `git bisect reset` to return to where you started.

### Step 2: Merge the week and test it together (20 min)

**Week 5 milestone:** every scheduled sequence runs in one forward pass; batched output equals sequential output on the real model; the static vs continuous sweep and the progression chart are in `results/`.

**Batched runner sweep.** With everything merged, run the real comparison as a team:

```bash
python -m folio.server --device mps --runner batched --max-num-seqs 8
python -m folio.bench.sweep --tag batched --rates 0.5,1,2 --n 12
```

On an Apple laptop GPU this gave 40.0 output tokens/s at 2 req/s, against 32.4 for the cached runner, with p99 TTFT falling from 7.6 s to 4.5 s. Add `["batched", "results/sweep-batched/rate-2.json"]` to the progression chart's entries and rebuild the charts.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge B's conformance suite before A's BatchedRunner, and A's BatchedRunner before B's end-to-end test and C's smoke job.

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

- **A:** draw a packed row with `cu_query_lens`, show the staircase mask, and explain why decode still loops per sequence until Week 6.
- **B:** the stall measurement, the policy comparison (and why prefill-first stayed), and the four conformance rules.
- **C:** BurstGPT scaling, the sweep and its stopping rules, the static vs continuous table and the two charts.

### Step 4: Review a teammate's work (10 min)

A reviews B's batch-invariance test, B reviews C's sweep, C reviews A's BatchedRunner.

### Step 5: Check yourself

**Q: Which four variants appear on the progression chart so far?**

naive (no cache), KV cache, static batching (batched runner), continuous batching (batched runner).

**Q: Why is git bisect especially useful in a three-track project?**

Many small PRs from three people land each week; when an integration test breaks, bisect finds the exact commit automatically (with `bisect run` and the failing test), without anyone needing to guess whose change caused it.

**Q: Which test would fail first if a change made BatchedRunner return tokens in the wrong order?**

The conformance suite (tokens per sequence) and the e2e batched == sequential test (outputs mixed between requests).

**Q: What does Week 6 add to the system, and which chart does it eventually change?**

Paged KV memory (A's tensor side, B's block allocator) and a reproducible benchmark protocol (C); it feeds the memory chart (paged vs contiguous) and the paged point on the progression chart in Week 7.

Needs: C-W5-D4 (progression chart), A-W5-D5 (BatchedRunner), B-W5-D5 (e2e equality)

Unblocks: A-W6-D1 (Week 6 starts from v0.5)
