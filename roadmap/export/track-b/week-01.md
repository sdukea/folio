# Track B, week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Days: B-W1-D1 Tokens: how big real requests are, B-W1-D2 Sampling parameters: the knobs every request carries, B-W1-D3 The Sequence: one request inside the engine, B-W1-D4 The contracts: how the three tracks plug together, B-W1-D5 Prefill, decode and the KV cache: why one-at-a-time serving fails, B-W1-D6 Integration: merge the week, compare laptops, tag v0.1

## B-W1-D1: Tokens: how big real requests are

Week 1, day 1 · Must · learn 23 min, build 30 min

**Today's goal:** Measure how many tokens real chat requests use, and how much KV-cache memory each one needs.

### Before you start

- Nothing from the other tracks today.

**1. Install the tools (once per laptop)**

Git, the GitHub CLI (`gh`) and [uv](https://docs.astral.sh/uv/), a fast Python installer. Skip any you already have. The Mac command needs [Homebrew](https://brew.sh). On Windows, the fourth line installs the Microsoft C++ libraries PyTorch needs, and the last makes Python read and write files as UTF-8, as it does on a Mac. This is the only step that uses PowerShell.

Mac:

```bash
brew install git gh uv
```

Windows (PowerShell):

```bash
winget install --id Git.Git -e
winget install --id GitHub.cli -e
winget install --id astral-sh.uv -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
setx PYTHONUTF8 1
```

**2. Windows only: use Git Bash as your terminal**

Git Bash comes with Git and runs the same commands as a Mac terminal, so every page works for all three of you. Close and reopen VS Code, then: **Command Palette → Terminal: Select Default Profile → Git Bash**, and open a new terminal. In Settings, search for `files.eol` and choose `\n`, so new files get the same line endings as on a Mac. Use Git Bash for every command from here on.

**3. Log in to GitHub (once per laptop)**

Choose GitHub.com, HTTPS and **Login with a web browser**. This lets `git push` and `gh pr create` work from your terminal.

```bash
gh auth login
```

**4. Clone the repository**

Downloads the project and moves into its folder. In VS Code you can also use **Command Palette → Git: Clone**.

```bash
git clone https://github.com/sdukea/folio.git
cd folio
```

You should see:

```
Cloning into 'folio'...
```

**5. Tell Git who you are (once per laptop)**

Every commit records an author. Use the email of your GitHub account, so GitHub links commits to you.

```bash
git config --global user.name "Your Name"
git config --global user.email "you@example.com"
```

**6. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c b/w1d1-request-sizes
```

You should see:

```
Switched to a new branch 'b/w1d1-request-sizes'
```

### Step 1: Understand the idea (8 min)

**What the model actually reads.** A language model can't read letters. It reads a list of integers. A tokenizer chops text into pieces it has seen often (common words, pieces of rare words, punctuation, single digits) and looks each piece up in a fixed vocabulary of **151,936** entries.

**Real examples from Qwen2.5's tokenizer** (you'll print these yourself today):

| Text | Pieces | Ids |
|---|---|---|
| `Hello, world!` | `Hello` `,` ` world` `!` | 9707, 11, 1879, 0 |
| `unbelievably` | `un` `belie` `vably` | 359, 31798, 88134 |
| `12345678` | one piece per digit | 16 … 23 |
| `hello` vs ` hello` | two different pieces | 14990 vs 23811 |

Three things to notice: the space belongs to the piece (` world`), numbers split digit by digit, and one word can become several tokens.

**Special tokens.** Some ids aren't text. `<|im_start|>` (151644) and `<|im_end|>` (151645) mark the start and end of each chat turn, and `<|endoftext|>` is 151643. The chat template wraps a conversation in these markers plus a default system prompt, so the one-word message `Hello!` becomes **31 tokens**.

**Why Folio cares.** A request's size is its token count. Memory grows by 12,288 bytes per token, the scheduler admits requests by tokens, and every benchmark reports tokens per second.

### Step 2: Read (15 min)

Read: [Let's build the GPT Tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) by Andrej Karpathy (YouTube) (video, checked 2026-11-29)

00:00:00–00:14:56: chapters "intro: Tokenization, GPT-2 paper, tokenization-related issues" and "tokenization by example in a Web UI (tiktokenizer)" (from 00:05:50). Stop at "strings in Python, Unicode code points" (00:14:56).

Look for:

- The list of LLM quirks that trace back to tokenization (spelling, arithmetic, non-English text).
- In the tiktokenizer demo (05:50 onwards): how spaces, numbers and capitalization change the tokens.
- Why non-English text and code cost more tokens per character.
- That different tokenizers (GPT-2 vs GPT-4) split the same text differently. Qwen has its own.

### Step 3: Write the code (18 min)

**1. Create a Python environment**

Makes a private Python 3.12 environment in `.venv` and installs what today's script needs. `activate` applies to one terminal: run that line again in every new one. From tomorrow, C's `pyproject.toml` installs everything with one command.

Mac:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install torch transformers numpy pyarrow
```

Windows (Git Bash):

```bash
uv venv --python 3.12 .venv
source .venv/Scripts/activate
uv pip install torch transformers numpy pyarrow
```

You should see:

```
Installed ... packages
```

**2. Download the data and tokenizer**

Fetches the datasets and Qwen's tokenizer files into `data/` and `models/` (both are gitignored, so they're never committed), then prepares them. It's resumable: if it stops, run it again.

```bash
bash scripts/download_data.sh
python scripts/preprocess_data.py
```

You should see:

```
Done. Next: python scripts/preprocess_data.py
```

#### File 1 of 1 (new file): `scripts/request_sizes.py`

Reads a real trace of chat requests from Microsoft Azure and prints their sizes and memory cost.

**1. What the script is for** (lines 1–5)

```python
"""How big are real requests, in tokens and in KV-cache bytes?

Run: python scripts/request_sizes.py
Reads the Azure conversation trace prepared by scripts/preprocess_data.py.
"""
```

- The docstring names the input file. `preprocess_data.py` created it from the Azure trace you downloaded.

**2. Imports and constants** (lines 7–13)

```python
import numpy as np
import pyarrow.parquet as pq

TRACE = "data/processed/azure_conv.parquet"
BYTES_PER_TOKEN = 12_288  # 2 (K, V) x 24 layers x 2 KV heads x 64 head_dim x 2 bytes (FP16)
MIB = 2**20
GIB = 2**30
```

- NumPy does the statistics; `pyarrow.parquet` reads `.parquet` files, a compact table format.
- `BYTES_PER_TOKEN` is the KV-cache cost of one token: 2 × 24 × 2 × 64 × 2 = 12,288 bytes. Track A turns this formula into a tested function on Thursday.
- `MIB` and `GIB` are 2²⁰ and 2³⁰ bytes, for printing sizes.

**3. `kv_bytes`: tokens to bytes** (lines 16–18)

```python
def kv_bytes(num_tokens: int, bytes_per_token: int = BYTES_PER_TOKEN) -> int:
    """FP16 KV-cache bytes for a sequence of `num_tokens` tokens (Qwen2.5-0.5B)."""
    return num_tokens * bytes_per_token
```

- Memory grows linearly with tokens: a request with n tokens needs n × 12,288 bytes. `kv_bytes(2048)` is 25,165,824 bytes, exactly 24 MiB.

**4. `main`: read the trace and print percentiles** (lines 21–32)

```python
def main() -> None:
    table = pq.read_table(TRACE)
    prompt = np.asarray(table.column("context_tokens"))
    output = np.asarray(table.column("generated_tokens"))
    total = prompt + output
    print(f"{len(total):,} requests in {TRACE}\n")
    print(f"{'':6}{'prompt':>8}{'output':>8}{'total':>8}{'KV cache':>13}{'fit in 1 GiB':>14}")
    for p in (50, 90, 99):
        size = int(np.percentile(total, p))
        kv = kv_bytes(size)
        row = f"p{p:<5}{np.percentile(prompt, p):>8,.0f}{np.percentile(output, p):>8,.0f}{size:>8,}"
        print(f"{row}{kv / MIB:>9.1f} MiB{GIB // kv:>14,}")
```

- `pq.read_table` loads the file; `.column(...)` picks one column; `np.asarray` turns it into a NumPy array.
- `context_tokens` is the prompt length, `generated_tokens` the answer length. Their sum is what the KV cache must hold at the end.
- `np.percentile(total, 50)` is the median (p50): half the requests are smaller. p99 means only 1 in 100 is bigger. Servers plan for the big ones, not the average.
- Percentiles don't add up: the p50 total (1,412) isn't p50 prompt + p50 output (1,020 + 129), because the median prompt and the median answer come from different requests.
- `GIB // kv` is how many requests of that size fit in 1 GiB of KV cache.

**5. Run `main` only when executed** (lines 35–36)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when you start the file with `python`.

### Step 4: Test it (6 min)

**1. Run the script**

Prints three rows: the median, p90 and p99 request.

```bash
python scripts/request_sizes.py
```

You should see:

```
19,366 requests in data/processed/azure_conv.parquet

        prompt  output   total     KV cache  fit in 1 GiB
p50      1,020     129   1,412     16.5 MiB            61
p90      2,734     424   2,819     33.0 MiB            30
p99      4,142     601   4,259     49.9 MiB            20
```

**2. Check the function by hand**

One token is 12,288 bytes; 2,048 tokens are exactly 24 MiB.

```bash
python -c "import sys; sys.path.insert(0, 'scripts'); from request_sizes import kv_bytes; print(kv_bytes(1), kv_bytes(2048))"
```

You should see:

```
12288 25165824
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/b/W1D1.md`: how many median requests fit in 1 GiB of FP16 KV cache, and how many p99 requests. What does that mean for a server with limited memory?

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/
  scripts/request_sizes.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes scripts/request_sizes.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(scripts): measure request sizes and their KV-cache bytes"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w1d1-request-sizes
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(scripts): measure request sizes and their KV-cache bytes (B-W1-D1)" --body "Adds scripts/request_sizes.py: p50/p90/p99 request sizes from the Azure conversation trace and their FP16 KV-cache bytes (61 median or 20 p99 requests per GiB)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

There's no CI yet, so wait for your reviewer's approval, then **Squash and merge**. Data files are gitignored, so `git status` shows only your script.

### Step 6: Check yourself

**Q: How many tokens is `Hello, world!` for Qwen2.5, and why isn't it 2?**

4: `Hello`, `,`, ` world` and `!`. Punctuation gets its own tokens, and the space attaches to the following word.

**Q: Why does Folio size memory and admission decisions in tokens rather than characters?**

The model computes and caches per token: every token costs one row of K and V in every layer (12,288 bytes for Qwen2.5-0.5B at FP16) and one position of attention work. Characters per token vary a lot (digits are 1 per token, common words several characters per token), so characters would be a poor predictor.

**Q: What would go wrong if a benchmark measured prompt length in characters to pick 'short' and 'long' requests?**

Requests with many digits, code or non-English text would be classified as short while actually being token-heavy. The scheduler's memory estimates and the benchmark's 'long vs short' comparison would both be wrong.

**Q: A user sends the single word "Hello!" through the chat API. Roughly how much FP16 KV cache does its prompt occupy?**

About 31 tokens with the default system prompt and chat markers, so 31 × 12,288 ≈ 381 KB, nearly all of it template overhead.

**Q: [Interview] Why do LLMs struggle with tasks like counting letters or reversing strings?**

They never see letters. Text is converted to tokens (sub-word chunks) before the model sees it, so 'strawberry' might be one or a few tokens with no explicit character boundaries. Character-level tasks require the model to have memorized each token's spelling, which it does only imperfectly.

Unblocks: B-W1-D2 (you'll start the shared interfaces with these sizes in mind)

## B-W1-D2: Sampling parameters: the knobs every request carries

Week 1, day 2 · Must · learn 22 min, build 36 min

**Today's goal:** Start `folio/interfaces.py`, the file all three tracks share, with `SamplingParams` and `SequenceStatus`.

### Before you start

- C's Day 1 PR is merged, so the project installs with one command.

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
git switch -c b/w1d2-sampling-params
```

You should see:

```
Switched to a new branch 'b/w1d2-sampling-params'
```

### Step 1: Understand the idea (8 min)

**Ids become vectors.** The model's first layer is a lookup table with one row per token: shape **[151,936, 896]**. Token id 9707 picks row 9707, a list of 896 numbers. A prompt of T tokens becomes a `[T, 896]` table of numbers. The lookup table alone is 136,134,656 parameters, **27.6% of the whole model**.

**Vectors become scores.** After 24 layers, each position still holds 896 numbers. To predict the next token, the model compares them with every row of the same lookup table, giving **151,936 scores** called logits. Reusing the table for both ends is called tied embeddings, which is why the checkpoint has no separate `lm_head` weight.

**Scores become probabilities.** Softmax turns scores into probabilities: it makes them all positive and makes them add up to 1. Bigger scores win by a lot.

**Temperature.** Dividing the scores by a temperature T before softmax makes the choice sharper or flatter. For three tokens with scores [2.0, 1.0, 0.1]:

| T | probabilities |
|---|---|
| 1.0 | 0.659, 0.242, 0.099 |
| 0.5 | 0.864, 0.117, 0.019 (sharper) |
| 2.0 | 0.502, 0.304, 0.194 (flatter) |

As T gets close to 0, the model always picks the top token: greedy decoding. Folio's correctness tests use greedy, so the same prompt always gives the same answer.

### Step 2: Read (14 min)

Read: [Transformers, the tech behind LLMs | Deep Learning Chapter 5](https://www.youtube.com/watch?v=wjZofJX0v4M) by 3Blue1Brown (YouTube) (video, checked 2026-11-29)

12:27–26:03: chapters "Word embeddings" (12:27), "Embeddings beyond words" (18:25), "Unembedding" (20:22) and "Softmax with temperature" (22:22). Stop at "Up next" (26:03).

Look for:

- Embeddings as directions in a high-dimensional space (the famous king − man + woman example).
- "Embeddings beyond words": after a few layers, a token's vector absorbs context from the text around it.
- Unembedding: the last vector times a matrix gives a score for every vocabulary token.
- The temperature demo: watch how T changes the probability bars.

### Step 3: Write the code (18 min)

**1. Install the project**

Installs Folio and its tools from `pyproject.toml`. `-e` (editable) means your code changes take effect without reinstalling. The `activate` line is needed in every new terminal. Run the install again whenever `pyproject.toml` changes.

Mac:

```bash
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Windows (Git Bash):

```bash
source .venv/Scripts/activate
uv pip install -e ".[dev]"
```

You should see:

```
Installed ... packages
```

#### File 1 of 1 (new file): `folio/interfaces.py`

The contract between the three tracks: the shapes of the objects they pass to each other. Today: what a request asks for, and the states it can be in.

**1. Why this file is special** (lines 1–4)

```python
"""Shared contracts between Track A (model), Track B (engine) and Track C (serving).

Changing anything here needs a PR approved by all three developers.
"""
```

- Every track imports it, so changing it can break someone else's code. That's why any change needs all three developers' approval.

**2. Imports** (lines 6–9)

```python
from __future__ import annotations

import enum
from dataclasses import dataclass
```

- `enum` makes a fixed set of named values. `dataclass` writes the boring parts of a class for you (the constructor, printing, comparing).

**3. `SamplingParams`: the fields** (lines 12–21)

```python
@dataclass(frozen=True)
class SamplingParams:
    """How to pick tokens and when to stop. Mirrors the OpenAI request fields."""

    temperature: float = 1.0  # 0.0 means greedy: always pick the most likely token
    top_p: float = 1.0  # 1.0 disables nucleus sampling
    top_k: int = -1  # -1 disables top-k
    max_tokens: int = 256
    stop: tuple[str, ...] = ()
    seed: int | None = None
```

- `@dataclass` turns the annotated fields into constructor arguments: `SamplingParams(temperature=0.7)`.
- `frozen=True` makes objects read-only after creation. A request's settings shouldn't change halfway through generation.
- The defaults mirror OpenAI's API: temperature 1.0, nucleus sampling and top-k off, up to 256 new tokens, no stop strings, no fixed random seed. `-1` and `1.0` mean "off".
- `stop` is a **tuple**, not a list, because frozen objects should only hold values that can't be changed.

**4. Rejecting bad values** (lines 23–31)

```python
    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError(f"top_k must be -1 (off) or >= 1, got {self.top_k}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")
```

- A dataclass calls `__post_init__` right after setting the fields. It's the place to validate.
- Each `if` rejects one impossible value with a `ValueError` and a message saying what was wrong. Track C turns these into HTTP 400 errors in Week 2.
- `not 0 < self.top_p <= 1` is a chained comparison: top_p must be above 0 and at most 1.

**5. `is_greedy`** (lines 33–35)

```python
    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0
```

- `@property` lets you write `params.is_greedy` without brackets, like a field, though it's computed.
- Temperature 0 means always picking the most likely token: greedy decoding.

**6. `SequenceStatus`: the six states of a request** (lines 38–50)

```python
class SequenceStatus(enum.Enum):
    """Where a request is in its life. See the state diagram in docs/design.md."""

    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH = enum.auto()
    FINISHED_ABORTED = enum.auto()

    @property
    def is_finished(self) -> bool:
        return self.name.startswith("FINISHED_")
```

- `enum.auto()` gives each member a unique value; only the names matter.
- A request starts `WAITING`, runs (`RUNNING`), may be paused to free memory (`PREEMPTED`, Week 7), and ends in one of three ways: stopped naturally, hit `max_tokens`, or aborted.
- `is_finished` uses the naming convention: every final state starts with `FINISHED_`.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/test_interfaces.py`

Checks the defaults, the validation and the enum.

**1. Imports** (lines 1–5)

```python
import dataclasses

import pytest

from folio.interfaces import SamplingParams, SequenceStatus
```

- `dataclasses` is imported for its `FrozenInstanceError`.

**2. The defaults** (lines 8–12)

```python
def test_sampling_defaults():
    p = SamplingParams()
    assert (p.temperature, p.top_p, p.top_k, p.max_tokens) == (1.0, 1.0, -1, 256)
    assert not p.is_greedy
    assert SamplingParams(temperature=0).is_greedy
```

- Comparing a tuple of four fields checks them all in one line.

**3. Every invalid value, in one test** (lines 15–28)

```python
@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": -0.1},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": 0},
        {"top_k": -2},
        {"max_tokens": 0},
    ],
)
def test_sampling_validation(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)
```

- `@pytest.mark.parametrize` runs the same test once per item in the list: six bad values, six test runs.
- `SamplingParams(**bad)` unpacks the dictionary into keyword arguments, so `{"top_p": 0}` becomes `SamplingParams(top_p=0)`.

**4. Frozen really means frozen** (lines 31–34)

```python
def test_sampling_params_are_frozen():
    p = SamplingParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.temperature = 0.5
```

- Assigning to a field must raise `FrozenInstanceError`.

**5. Exactly three finished states** (lines 37–43)

```python
def test_status_finished():
    finished = {s for s in SequenceStatus if s.is_finished}
    assert finished == {
        SequenceStatus.FINISHED_STOPPED,
        SequenceStatus.FINISHED_LENGTH,
        SequenceStatus.FINISHED_ABORTED,
    }
```

- A **set comprehension** collects every status whose `is_finished` is true, then compares it with the expected set. Order doesn't matter in a set.

**1. Run today's tests**

The parametrized test counts as six.

```bash
pytest tests/test_interfaces.py -q
```

You should see:

```
9 passed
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

In `notes/b/W1D2.md`: why `SamplingParams` is frozen, and which status a request is in while it waits for memory.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/interfaces.py
  notes/b/W1D2.md
  tests/test_interfaces.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py notes/b/W1D2.md tests/test_interfaces.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(interfaces): add SamplingParams and SequenceStatus"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w1d2-sampling-params
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(interfaces): add SamplingParams and SequenceStatus (B-W1-D2)" --body "Starts folio/interfaces.py with SamplingParams (validated, frozen) and SequenceStatus (six states, is_finished), with tests."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What is the shape of Qwen2.5-0.5B's embedding table, and what fraction of the model is it?**

[151,936, 896] = 136,134,656 parameters, about 27.6% of the 494,032,768 total.

**Q: Why does the Qwen2.5-0.5B checkpoint have no `lm_head.weight` tensor?**

It uses tied embeddings: the output projection reuses the input embedding table (transposed). The config says `tie_word_embeddings: true`. This saves 136 M parameters, a big share for a small model.

**Q: What happens to sampling if temperature is set to 0 and the code divides logits by it naively?**

Division by zero gives inf/NaN logits and softmax breaks. Samplers special-case T = 0 as greedy (argmax). Folio's SamplingParams treats 0.0 as greedy for exactly this reason.

**Q: With logits [2.0, 1.0, 0.1], which temperature makes the top token about 86% likely: 0.5, 1 or 2?**

0.5 gives 0.864. Temperature 1 gives 0.659 and 2 gives 0.502.

**Q: [Interview] What does temperature do in LLM sampling, mathematically?**

It divides the logits by T before softmax: p_i = exp(z_i/T) / Σ_j exp(z_j/T). T < 1 exaggerates differences between logits, so the distribution concentrates on the top tokens (more deterministic). T > 1 compresses them, so the distribution flattens (more diverse). T → 0 approaches argmax (greedy).

Needs: C-W1-D1 (the folio package)

Unblocks: B-W1-D3 (Sequence uses these types), C-W2-D2 (the API maps request fields onto SamplingParams)

## B-W1-D3: The Sequence: one request inside the engine

Week 1, day 3 · Must · learn 22 min, build 36 min

**Today's goal:** Add the `Sequence` class every track uses, and draw the request lifecycle in `docs/design.md`.

### Before you start

- Your `interfaces.py` PR from yesterday is merged.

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
git switch -c b/w1d3-sequence
```

You should see:

```
Switched to a new branch 'b/w1d3-sequence'
```

### Step 1: Understand the idea (8 min)

**The idea.** In "the fluffy blue creature", understanding "creature" is easier if you look back at "fluffy" and "blue". Attention lets each token look back at earlier tokens and pull in information from the ones that matter.

**Three vectors per token.** Each token's 896 numbers are multiplied by three learned matrices, giving three 64-number vectors (Q, K and V):
- the **query**: what this token is looking for;
- the **key**: what this token offers;
- the **value**: the information it passes on.

**The calculation, for a 5-token prompt** (each of q, k, v has shape `[5, 64]`):

```
scores  = q @ k.T / sqrt(64)     # [5, 5]: how well each query matches each key
scores  = add the causal mask    # -inf above the diagonal: no looking ahead
weights = softmax(scores)        # each row adds up to 1
out     = weights @ v            # [5, 64]: a weighted mix of the values
```

Dividing by √64 = 8 keeps the scores from growing with the vector size.

**The causal mask.** Token i may only look at tokens 0 to i, because later tokens don't exist yet when it's generated. Setting future scores to −∞ makes softmax give them exactly 0 weight.

**Why this matters for Folio.** A new token needs its own query plus the keys and values of **every earlier token**, and those never change. Keeping them in memory instead of recomputing them is the KV cache. Fitting many users' KV caches into limited memory is what Folio is about.

### Step 2: Read (14 min)

Read: [Attention in transformers, step-by-step | Deep Learning Chapter 6](https://www.youtube.com/watch?v=eMlx5fFNoYc) by 3Blue1Brown (YouTube) (video, checked 2026-11-29)

1:39–15:44: chapters "Motivating examples" (1:39), "The attention pattern" (4:29), "Masking" (11:08), "Context size" (12:42) and "Values" (13:10). Stop at "Counting parameters" (15:44).

Look for:

- The attention pattern grid (4:29): queries down one side, keys along the other.
- Why scores are divided by the square root of the key dimension.
- Masking (11:08): setting future entries to −∞ before softmax.
- Context size (12:42): the pattern grows with the square of the context length.

### Step 3: Write the code (18 min)

#### File 1 of 2 (new file): `docs/design.md`

The design document you'll grow all project. Today: the request lifecycle as a diagram.

**1. The lifecycle diagram** (lines 1–23)

````markdown
# Folio design notes

## Engine (Track B)

### Request lifecycle

Every request is a `Sequence` (in `folio/interfaces.py`) with one of six statuses.

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (memory available)
    RUNNING --> PREEMPTED: memory needed by others
    PREEMPTED --> RUNNING: re-admitted (prefill again)
    RUNNING --> FINISHED_STOPPED: end-of-sequence or stop string
    RUNNING --> FINISHED_LENGTH: reached max_tokens
    WAITING --> FINISHED_ABORTED: client disconnected
    RUNNING --> FINISHED_ABORTED: client disconnected
    PREEMPTED --> FINISHED_ABORTED: client disconnected
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH --> [*]
    FINISHED_ABORTED --> [*]
```
````

- A ```` ```mermaid ```` code block is drawn as a diagram on GitHub. `stateDiagram-v2` draws states and arrows.
- `[*]` is the start or end point. Each line `A --> B: label` is an arrow labelled with what causes it.
- Aborts can happen in three states (waiting, running, preempted), because a user can disconnect at any time.

#### File 2 of 2 (edit this file): `folio/interfaces.py`

You add `Sequence` at the end, and two imports at the top.

**1. New imports** (lines 8–10)

```python
import enum
import time
from dataclasses import dataclass, field
```

- `time` gives `time.monotonic()`, a clock that never jumps backwards (unlike the wall clock, which can change for daylight saving). Good for measuring durations.
- `field` customizes a dataclass field; you need it for default lists.

**2. `Sequence`: the fields** (lines 54–69)

```python
@dataclass
class Sequence:
    """One request in flight. Owned by Track B; read by A (token ids) and C (status, timing)."""

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list[int] = field(default_factory=list)  # physical KV block ids (Week 6)
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None
    finish_time: float | None = None
    num_preemptions: int = 0
    ttft_slo_s: float | None = None  # latency targets used by Week 9's scheduling policies
    tpot_slo_s: float | None = None
```

- Not frozen: the engine updates a sequence every step (new tokens, new status).
- The first three fields are required: an id, the prompt as token ids, and the sampling settings.
- `field(default_factory=list)` gives **each** sequence its own new empty list. Writing `= []` would make every sequence share one list, a classic Python bug (and dataclasses refuse it).
- `block_table` will hold which memory blocks store this sequence's KV cache (Week 6).
- `arrival_time` is stamped automatically when the sequence is created; `first_token_time` and `finish_time` are filled in by the engine. Track C computes TTFT and latency from these.
- `num_preemptions` counts how often it was paused for memory; the two SLO fields are latency targets used for SLO attainment (C-W6-D5, B-W8-D2).

**3. `num_tokens`** (lines 71–74)

```python
    @property
    def num_tokens(self) -> int:
        """Prompt plus everything generated so far."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)
```

- The current length: prompt plus everything generated so far. The KV cache grows with it.

### Step 4: Test it (10 min)

#### File 1 of 1 (edit this file): `tests/test_interfaces.py`

You add three tests for `Sequence`, and import it at the top.

**1. The new import** (lines 5–5)

```python
from folio.interfaces import SamplingParams, Sequence, SequenceStatus
```

- `Sequence` joins the import line.

**2. A helper and three tests** (lines 46–67)

```python
def make_seq(request_id: str = "r") -> Sequence:
    return Sequence(request_id, prompt_token_ids=[1, 2], sampling_params=SamplingParams())


def test_sequence_defaults():
    s = make_seq()
    assert s.status is SequenceStatus.WAITING
    assert s.output_token_ids == [] and s.block_table == []
    assert s.first_token_time is None
    assert s.num_tokens == 2


def test_default_lists_are_independent():
    a, b = make_seq("a"), make_seq("b")
    a.output_token_ids.append(7)
    assert b.output_token_ids == []
    assert a.num_tokens == 3


def test_arrival_time_monotonic():
    first, second = make_seq("1"), make_seq("2")
    assert second.arrival_time >= first.arrival_time
```

- `make_seq` builds a small sequence so each test doesn't repeat the constructor.
- `test_sequence_defaults` checks the starting state: waiting, empty lists, no timings, 2 tokens.
- `test_default_lists_are_independent` appends to one sequence's list and checks the other's is still empty: the `default_factory` bug check.
- `test_arrival_time_monotonic`: a sequence created later never has an earlier arrival time.

**1. Run today's tests**

Yesterday's 9 plus today's 3.

```bash
pytest tests/test_interfaces.py -q
```

You should see:

```
12 passed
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

**3. Look at the diagram**

After pushing, open `docs/design.md` on GitHub (in your branch). The diagram should show all six states.

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/b/W1D3.md`: which fields of `Sequence` Track C will use, and why `default_factory` matters.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/interfaces.py
  modified:   tests/test_interfaces.py
Untracked files:
  docs/design.md
  notes/b/W1D3.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py tests/test_interfaces.py docs/design.md notes/b/W1D3.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(interfaces): add Sequence and the request lifecycle diagram"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w1d3-sequence
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(interfaces): add Sequence and the request lifecycle diagram (B-W1-D3)" --body "Adds Sequence to folio/interfaces.py (independent default lists, monotonic arrival time) and the request lifecycle diagram in docs/design.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: For a 5-token prompt and one head of size 64, what are the shapes of q, the score matrix and the output?**

q is [5, 64]; scores are [5, 5]; the output is [5, 64].

**Q: Why are the scores divided by √64 before softmax?**

Dot products of 64-dimensional vectors grow in magnitude with the dimension. Without scaling, softmax would saturate (one weight near 1, the rest near 0), which hurts learning and makes attention brittle. Dividing by √d keeps the variance of the scores roughly constant.

**Q: What would happen at inference if the causal mask were left out?**

During prefill, each prompt token would attend to tokens after it, which the model never saw in training, so its hidden states (and its cached K/V) would be wrong. Outputs would degrade and stop matching the reference implementation.

**Q: When generating token number 101, which keys and values does attention need?**

The new token's own K and V plus those of all 100 earlier tokens, in every layer and every KV head. The earlier 100 are unchanged since they were computed, so they can come from a cache.

**Q: [Interview] Walk me through scaled dot-product attention.**

Project each token to a query, key and value. Compute scores QKᵀ/√d_k, add a causal mask (−∞ above the diagonal) for autoregressive models, apply softmax row-wise to get attention weights, and multiply by V to get a weighted mix of values. The cost is quadratic in sequence length for prefill; during decode, each new query attends over all cached keys, so cost is linear in context per step.

Needs: B-W1-D2 (SamplingParams, SequenceStatus), C-W1-D2 (from now on every PR is checked by CI)

Unblocks: B-W1-D4 (SchedulerOutput holds Sequences), B-W2-D1 (adds methods and the transition table)

## B-W1-D4: The contracts: how the three tracks plug together

Week 1, day 4 · Must · learn 18 min, build 38 min

**Today's goal:** Finish `interfaces.py` with the step result types and the three protocols each track implements.

### Before you start

- Your `Sequence` PR is merged.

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
git switch -c b/w1d4-protocols
```

You should see:

```
Switched to a new branch 'b/w1d4-protocols'
```

### Step 1: Understand the idea (8 min)

**Today's question:** how much memory does one token cost? That number decides how many users Folio can serve at once.

**What gets stored.** When the model reads a token, every layer turns it into a **key** and a **value** for each KV head. Every later token looks back at them, so Folio keeps them in memory instead of recomputing them. That memory is the KV cache.

**Count the numbers for one token:**

| | |
|---|---|
| K and V | × 2 |
| layers | × 24 |
| KV heads | × 2 |
| numbers per head | × 64 |
| **total** | **6,144 numbers** |

At FP16, each number takes 2 bytes: **12,288 bytes per token**.

**Why only 2 KV heads?** Qwen has 14 query heads, but they share 2 sets of keys and values, 7 query heads each. This is grouped-query attention (GQA). Each query head still does its own attention; only K and V are shared, and only K and V are stored. If every head had its own K and V (multi-head attention), each token would need **86,016 bytes**, 7× more.

**Smaller numbers.** Later you'll store K and V in 8 or 4 bits: 1 byte (INT8) or half a byte (INT4) per number, plus one small 2-byte scale per head per layer, which adds 192 bytes per token:

| Precision | Bytes per token |
|---|---|
| FP16 | 6,144 × 2 = **12,288** |
| INT8 | 6,144 × 1 + 192 = **6,336** |
| INT4 | 6,144 × 0.5 + 192 = **3,264** |

**From bytes to users.** Folio stores the cache in blocks of 16 tokens. Under a 2 GiB cap, 890,982,656 bytes are left for the KV cache: 4,531 FP16 blocks. A user with a 1,024-token conversation needs 64 blocks, so about **70 users** fit. At INT4, about 266 do. That gap is what this project measures.

### Step 2: Read (10 min)

Read: [Grouped-Query Attention (GQA): bonus material for Build a Large Language Model (From Scratch)](https://github.com/rasbt/LLMs-from-scratch/blob/main/ch04/04_gqa/README.md) by Sebastian Raschka (GitHub: LLMs-from-scratch) (article, checked 2026-11-29)

Sections "Introduction" and "GQA Memory Savings" (including the memory-estimator output and the plot). Stop at "GQA Code Examples".

Look for:

- The figure: 6 query heads grouped onto 3 KV heads.
- The KV storage formula. Plug in Qwen2.5-0.5B's numbers (2 KV heads, head_dim 64, 24 layers) and check you get 12,288 bytes per token.
- Why MQA (one KV group) saves the most memory but can hurt quality.
- The plot: how the savings grow with context length.

### Step 3: Write the code (20 min)

#### File 1 of 1 (edit this file): `folio/interfaces.py`

You add two imports at the top, then two dataclasses and three protocols at the end.

**1. New import: AsyncIterator** (lines 10–10)

```python
from collections.abc import AsyncIterator
```

- `AsyncIterator` is the type of something you loop over with `async for`. Track C's server streams tokens that way.

**2. New import: Protocol** (lines 12–12)

```python
from typing import Protocol, runtime_checkable
```

- A **Protocol** describes the methods a class must have, without forcing it to inherit from anything. `runtime_checkable` makes `isinstance` work with it.

**3. `SchedulerOutput`: one step's plan** (lines 79–86)

```python
@dataclass
class SchedulerOutput:
    """The scheduler's decision for one engine step."""

    seqs: list[Sequence]  # the sequences that run this step, in batch order
    is_prefill: bool  # prefill steps and decode steps run separately
    num_batched_tokens: int  # tokens processed this step, across all sequences
    preempted: list[Sequence] = field(default_factory=list)
```

- The scheduler (Track B) decides each step which sequences run. This bundles that decision for the model (Track A).
- Prefill steps (reading prompts) and decode steps (one new token each) run separately, so `is_prefill` says which this is.
- `num_batched_tokens` is how many tokens the model processes this step: the whole prompts for prefill, one per sequence for decode.

**4. `RequestOutput`: what a request gets after a step** (lines 89–97)

```python
@dataclass
class RequestOutput:
    """What the engine reports for one request after one step; what Track C streams."""

    request_id: str
    new_token_ids: list[int]
    delta_text: str
    finished: bool
    finish_reason: str | None = None  # "stop" | "length" | "abort" | None while running
```

- The engine (B) produces one per running request per step; the server (C) streams them to the user.
- `delta_text` is the new text since the last step. `finish_reason` stays `None` until the request ends, then says why: `"stop"`, `"length"` or `"abort"`, the values OpenAI's API uses.

**5. `ModelRunner`: what Track A builds** (lines 100–106)

```python
@runtime_checkable
class ModelRunner(Protocol):
    """Track A. Runs the model. B's FakeModelRunner (Week 2) has the same shape."""

    def execute(self, sched: SchedulerOutput) -> list[int]:
        """Run one forward pass for sched.seqs and return one new token id per sequence."""
        ...
```

- One method: run a forward pass for the scheduled sequences and return one new token id each.
- The `...` body means "no implementation here": a protocol only describes the shape. Next week you'll write a fake runner with this shape, so the engine can be built before the real model exists.

**6. `Engine`: what Track B builds** (lines 109–125)

```python
@runtime_checkable
class Engine(Protocol):
    """Track B. Synchronous: one step() is one forward pass."""

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> None: ...

    def step(self) -> list[RequestOutput]: ...

    def abort(self, request_id: str) -> None: ...

    def has_unfinished(self) -> bool: ...
```

- `add_request` queues a new request; `step` runs one forward pass and returns outputs; `abort` cancels a request; `has_unfinished` says whether there's work left.
- It's synchronous: each `step()` blocks until the forward pass is done.

**7. `EngineClient`: what Track C builds** (lines 128–136)

```python
@runtime_checkable
class EngineClient(Protocol):
    """Track C. The async face of the engine, used by the HTTP server."""

    def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]: ...

    async def abort(self, request_id: str) -> None: ...
```

- The asynchronous face of the engine. `generate` streams `RequestOutput`s for one request while other requests are served at the same time.
- `async def abort` can be awaited from the web server when a user disconnects.

### Step 4: Test it (10 min)

#### File 1 of 1 (edit this file): `tests/test_interfaces.py`

You import the new names and add two tests.

**1. The import** (lines 5–12)

```python
from folio.interfaces import (
    ModelRunner,
    RequestOutput,
    SamplingParams,
    SchedulerOutput,
    Sequence,
    SequenceStatus,
)
```

- With more names, the import is split one per line inside brackets. ruff keeps them sorted.

**2. Protocols in action** (lines 77–96)

```python
class DummyRunner:
    def execute(self, sched: SchedulerOutput) -> list[int]:
        return [0 for _ in sched.seqs]


class NotARunner:
    def run(self, sched: SchedulerOutput) -> list[int]:
        return []


def test_model_runner_protocol():
    assert isinstance(DummyRunner(), ModelRunner)
    assert not isinstance(NotARunner(), ModelRunner)
    sched = SchedulerOutput(seqs=[make_seq()], is_prefill=True, num_batched_tokens=2)
    assert DummyRunner().execute(sched) == [0]


def test_request_output_defaults():
    out = RequestOutput("r", new_token_ids=[5], delta_text="hi", finished=False)
    assert out.finish_reason is None
```

- `DummyRunner` has an `execute` method, so it counts as a `ModelRunner` without inheriting from it: that's how protocols work ("duck typing").
- `NotARunner` has a differently named method, so `isinstance` must say no.
- `test_request_output_defaults` checks a running request has no finish reason yet.

**1. Run today's tests**



```bash
pytest tests/test_interfaces.py -q
```

You should see:

```
14 passed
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

**3. Post three open questions on your PR**

Read `interfaces.py` from top to bottom. Post three questions on the PR for A and C to answer at Saturday's teach-back, for example: who sets `first_token_time`?

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/b/W1D4.md`: which track implements each protocol, and why the engine is synchronous but the client is async.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/interfaces.py
  modified:   tests/test_interfaces.py
Untracked files:
  notes/b/W1D4.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py tests/test_interfaces.py notes/b/W1D4.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(interfaces): add scheduler and request outputs and the three track protocols"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w1d4-protocols
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(interfaces): add scheduler and request outputs and the three track protocols (B-W1-D4)" --body "Completes folio/interfaces.py: SchedulerOutput, RequestOutput and the ModelRunner, Engine and EngineClient protocols (runtime-checkable), with tests. Three open questions in the comments."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

This file belongs to everyone: CODEOWNERS asks all three developers to review it. Merge when all have approved.

### Step 6: Check yourself

**Q: How many query heads and KV heads does Qwen2.5-0.5B have, and what is the group size?**

14 query heads, 2 KV heads, so groups of 7 query heads share each KV head.

**Q: Why does reducing KV heads save memory during inference but not reduce the number of attention patterns?**

Only K and V are cached, and their size is proportional to the number of KV heads. Each query head still computes its own attention pattern (its own query against the shared keys), so there are still 14 patterns per layer.

**Q: What breaks if `repeat_kv` repeats the KV heads in the wrong order (interleaved instead of grouped)?**

Query heads would be paired with the wrong KV head (e.g. query head 1 with KV head 1 instead of 0). The pretrained weights expect heads 0–6 to use KV head 0 and 7–13 to use KV head 1, so attention outputs and logits would stop matching Hugging Face.

**Q: How large would Qwen2.5-0.5B's KV cache be per token if it used full MHA?**

2 × 24 layers × 14 heads × 64 × 2 bytes = 86,016 bytes, 7× the actual 12,288.

**Q: [Interview] What is grouped-query attention and why do modern LLMs use it?**

GQA lets groups of query heads share a single key/value head. Attention patterns are still computed per query head, but only the shared K and V are stored, so the KV cache shrinks by the group factor (7× for Qwen2.5-0.5B: 14 query heads, 2 KV heads). Since decode is memory-bandwidth-bound and KV memory limits batch size, this directly increases throughput and concurrent users, with little quality loss compared with MHA.

Needs: B-W1-D3 (Sequence)

Unblocks: B-W1-D6 (the team reviews and merges the interfaces), C-W2-D1 (FakeEngine implements EngineClient), B-W2-D2 (FakeModelRunner implements ModelRunner)

## B-W1-D5: Prefill, decode and the KV cache: why one-at-a-time serving fails

Week 1, day 5 · Must · learn 17 min, build 38 min

**Today's goal:** Measure what one step costs on your laptop, and show with numbers why serving users one at a time can't work.

### Before you start

- Your protocols PR is merged.
- A's `scripts/hf_baseline.py` PR is open or merged. If it isn't merged yet: `gh pr checkout <number>` to run it.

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
git switch -c b/w1d5-step-cost
```

You should see:

```
Switched to a new branch 'b/w1d5-step-cost'
```

### Step 1: Understand the idea (8 min)

**Generation is a loop.** The model predicts one token, adds it to the text, and runs again on the longer text, until it produces an end-of-sequence token or reaches `max_tokens`. That's autoregressive generation.

**Two phases with very different costs.**
- **Prefill** reads the whole prompt in one forward pass and produces the first output token. The time this takes is the time to first token, TTFT.
- **Decode** then produces one token per forward pass. The time per token is TPOT (time per output token).

**The KV cache.** Without a cache, every decode step recomputes keys and values for the whole text so far: step n redoes n tokens of work. With a KV cache, each layer keeps the keys and values it already computed and adds one row per step, so each step's work stays small. The price is memory: 12,288 bytes per token, so a 2,048-token conversation holds 24 MiB.

**What you'll measure.** Hugging Face's `model.generate()` uses a KV cache by default. Two timings split the work:
- generate **1** token: that's prefill plus one step, our TTFT;
- generate **64** tokens, subtract the first timing, divide by 63: that's TPOT.

On an Apple laptop GPU, TPOT is about 14 ms with the cache and about 61 ms without it, roughly 4× slower.

**Why Folio exists.** `generate()` serves one request at a time. Folio's job is to serve many at once: running their decode steps together and fitting all their KV caches into a fixed amount of memory.

### Step 2: Read (9 min)

Read: [The KV Cache: Memory Usage in Transformers](https://www.youtube.com/watch?v=80bIUggRJf4) by Efficient NLP (YouTube) (video, checked 2026-11-29)

Whole video, 0:00–end (8 min): chapters "Introduction", "Review of self-attention" (1:15), "How the KV cache works" (4:07), "Memory usage and example" (5:55).

Look for:

- How the KV cache works (4:07): which rows are new each step and which are reused.
- The memory formula at 5:55. Redo the calculation with Qwen2.5-0.5B's numbers.
- Why the cache grows linearly with sequence length and batch size.

### Step 3: Write the code (28 min)

**1. Measure your laptop**

Note `ttft_s` and `tpot_ms`. You'll put them in the design document.

```bash
python scripts/hf_baseline.py
```

#### File 1 of 1 (edit this file): `docs/design.md`

You add a section with your measurements and the argument for batching.

**1. The measurements** (lines 25–34)

```markdown
### What a step costs

Measured with `scripts/hf_baseline.py` (Hugging Face `generate()`, greedy, FP16, KV cache on)
on an Apple laptop GPU (MPS), 40-token prompt, 64 new tokens:

| | |
|---|---|
| TTFT (prefill + first token) | 28 ms |
| TPOT (each later token) | 14.4 ms |
| One user's speed | 1000 ÷ 14.4 ≈ 70 tokens/s |
```

- Name the hardware: numbers mean nothing without it. Use **your** laptop's numbers; these are from an Apple laptop GPU.
- One user's speed is 1000 ÷ TPOT in milliseconds: 14.4 ms per token is about 70 tokens per second.

**2. The argument** (lines 36–44)

```markdown
**Why one-at-a-time serving fails.** Ten users who each want to read at 45 tokens/s need
10 × 45 = 450 tokens/s in total. Served one after another, each token would have to take
1000 ÷ 450 ≈ 2.2 ms, six times faster than our 14.4 ms. At 70 tokens/s, sequential serving
keeps only one or two users happy.

**Why batching is the way out.** A decode step for one token is memory-bound: most of its
14.4 ms goes into reading all 494 M weights. If one step produces a token for every user at
once, the weights are read once for the whole batch, so ten users cost little more than one.
That is what the engine is built to do, starting with static batching in Week 3.
```

- Ten readers at 45 tokens/s need 450 tokens/s in total. Served one after another, each token would have to take 2.2 ms: six times faster than the hardware manages.
- Batching: one decode step mostly reads the 494 M weights from memory. If that one read produces a token for every user at once, ten users cost little more than one. That's the whole idea behind the engine you'll build.

### Step 4: Save and share your work (10 min)

**1. Write your notes**

In `notes/b/W1D5.md`: the 10-user calculation with your own laptop's numbers.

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
  notes/b/W1D5.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs/design.md notes/b/W1D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "docs(design): measure what a step costs and why batching is needed"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w1d5-step-cost
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "docs(design): measure what a step costs and why batching is needed (B-W1-D5)" --body "Adds 'What a step costs' to docs/design.md: measured TTFT/TPOT on my laptop and the 10-user calculation showing why the engine must batch."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 5: Check yourself

**Q: Which phase produces the first output token, and which metric does it determine?**

Prefill. It determines time to first token (TTFT), together with any queueing time before it.

**Q: Why does generation without a KV cache get slower as the output gets longer?**

Each step recomputes K and V for every token so far, so step n costs work proportional to n and total work grows quadratically. With a cache, each step only computes the new token's K and V and reads the rest.

**Q: What breaks if the KV cache keeps a stale entry, e.g. a previous request's K/V at the start of the buffer?**

The new request's tokens would attend to keys and values from text they never saw, so outputs become wrong (and could leak another user's content). Cache bookkeeping (which rows belong to which sequence) is a correctness and privacy issue, which is why Folio tests it so heavily.

**Q: A conversation has a 500-token prompt and a 300-token answer. How much FP16 KV cache does it hold at the end?**

800 tokens × 12,288 B = 9,830,400 B ≈ 9.4 MiB.

**Q: [Interview] Explain the difference between prefill and decode, and why they have different performance characteristics.**

Prefill processes the whole prompt in one forward pass: many tokens share each weight read, so it's compute-bound and determines TTFT. Decode generates one token per pass: the whole model's weights (and the KV cache) must be read for very little compute, so it's memory-bandwidth-bound and determines time per output token. That's why serving systems batch many decode streams together and treat KV-cache memory as the scarce resource.

Needs: A-W1-D5 (the baseline script (or use the starter))

Unblocks: B-W2-D3 (the engine loop you build next week fixes the sequential problem)

## B-W1-D6: Integration: merge the week, compare laptops, tag v0.1

Week 1, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team.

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

Read: [Reviewing proposed changes in a pull request](https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/reviewing-changes-in-pull-requests/reviewing-proposed-changes-in-a-pull-request) by GitHub Docs (docs, checked 2026-11-29)

Sections "About reviewing pull requests", "Starting a review", "Marking a file as viewed" and "Submitting your review".

Look for:

- The difference between a single comment and a review (comments batched, then Approve / Request changes).
- Suggesting a concrete change in a comment.
- Marking files as viewed to keep track of a long PR.
- When to choose Request changes vs Comment.

### Step 2: Merge the week and test it together (20 min)

**Week 1 milestone:** the Hugging Face baseline runs on every laptop, `folio/interfaces.py` is merged, and CI is green on `main`.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge C's setup PRs first, then interfaces, then the rest.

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

Each developer explains their week to the other two, about 6 minutes each. Answer questions as you go.

- **A:** the checkpoint's 290 tensors and what each does; the reference attention and its tests; the KV formula (12,288 bytes per token) and your baseline numbers.
- **B:** `folio/interfaces.py` top to bottom; the request lifecycle diagram; answers to your three open questions.
- **C:** the repo layout, the two CI jobs and the test markers, branch protection, and the daily branch → PR → review flow.

### Step 4: Review a teammate's work (10 min)

Review one teammate's PR from this week properly, as in today's reading: read every changed file, leave your comments as one batched review, then choose **Approve** or **Request changes**.

A reviews B's protocols PR, B reviews C's GitHub setup, C reviews A's memory math.

### Step 5: Check yourself

**Q: What three things must be true to tag v0.1?**

The HF baseline runs on every laptop, `folio/interfaces.py` is merged, and CI is green on `main`.

**Q: Why does the team agree on `interfaces.py` before anyone builds the engine or the model?**

It's the only place the three tracks meet. With it fixed (and fakes implementing it), each track can build and test in parallel from Week 2 without waiting for the others, and integration becomes swapping a fake for the real implementation.

**Q: What breaks if someone changes a field name in `Sequence` without the other two approving?**

Code in the other tracks that reads that field fails, possibly only at integration time if their tests use their own fakes. That's why CODEOWNERS requires all three reviews on `interfaces.py`.

**Q: Your TPOT is 40 ms. How many tokens per second does one user get, and how many users could a sequential server give 20 tokens/s each?**

1000 / 40 = 25 tokens/s for one user. Sequentially, the server's total is still 25 tokens/s, so just 1 user at 20 tokens/s. Batching is what changes this.

Needs: A-W1-D4 (Week 1 work merged today), B-W1-D4 (Week 1 work merged today), C-W1-D4 (Week 1 work merged today)

Unblocks: B-W2-D1 (Week 2 starts from v0.1)
