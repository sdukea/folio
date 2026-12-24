# Track A, week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Days: A-W1-D1 Tokens: what the model actually reads, A-W1-D2 Embeddings and logits: what's inside the checkpoint, A-W1-D3 Attention, written out by hand, A-W1-D4 How much memory does one token cost? Grouped-query attention and the KV-cache formula, A-W1-D5 Prefill, decode and the KV cache: the baseline to beat, A-W1-D6 Integration: merge the week, compare laptops, tag v0.1

## A-W1-D1: Tokens: what the model actually reads

Week 1, day 1 · Must · learn 23 min, build 30 min

**Today's goal:** Write a script that shows how Qwen's tokenizer splits text into ids, and how much the chat template adds.

### Before you start

- Nothing from the other tracks today. C's `pyproject.toml` lands today; until then you install packages by hand.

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
git switch -c a/w1d1-tokenizer
```

You should see:

```
Switched to a new branch 'a/w1d1-tokenizer'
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

#### File 1 of 1 (new file): `scripts/explore_tokenizer.py`

A script you run, not part of the engine. It prints how text turns into tokens.

**1. What the script is for** (lines 1–4)

```python
"""Explore the Qwen2.5 tokenizer: ids, tokens, special tokens and the chat template.

Run: python scripts/explore_tokenizer.py
"""
```

- The docstring says what the script does and how to run it.

**2. Imports and settings** (lines 6–16)

```python
from transformers import AutoTokenizer

MODEL = "models/Qwen2.5-0.5B-Instruct"
SAMPLES = [
    "Hello, world!",
    "unbelievably",
    "12345678",
    "hello",
    " hello",
    "Bonjour, je m'appelle Folio.",
]
```

- `AutoTokenizer` loads the right tokenizer for any model folder.
- `MODEL` points at the folder the download script filled. It's a local path, so nothing is downloaded again.
- `SAMPLES` are six texts chosen to show the surprises: punctuation, a rare word, digits, a leading space, and French.

**3. `show`: one text, step by step** (lines 19–25)

```python
def show(tok, text: str) -> None:
    """Print the token count, ids and token strings for `text`, and check the round trip."""
    ids = tok.encode(text, add_special_tokens=False)
    tokens = tok.convert_ids_to_tokens(ids)
    print(f"{text!r:32} {len(ids):2} tokens  ids={ids}")
    print(f"{'':32}           pieces={tokens}")
    assert tok.decode(ids) == text, f"round trip failed for {text!r}"
```

- `tok.encode(text, add_special_tokens=False)` turns text into a list of ids, without adding chat markers.
- `convert_ids_to_tokens` shows the piece of text behind each id. `Ġ` is how the tokenizer writes a leading space.
- `{text!r:32}` prints the text with quotes, padded to 32 characters so the columns line up.
- The `assert` checks that decoding the ids gives back exactly the original text. If it didn't, the tokenizer would be losing information.

**4. `main`: run everything** (lines 28–45)

```python
def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL)
    print(f"vocabulary size: {len(tok)}\n")

    for text in SAMPLES:
        show(tok, text)

    print("\nspecial tokens:")
    for name in ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]:
        print(f"  {name:15} id {tok.convert_tokens_to_ids(name)}")

    messages = [{"role": "user", "content": "Hello!"}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    with_template = len(tok.encode(text, add_special_tokens=False))
    bare = len(tok.encode("Hello!", add_special_tokens=False))
    print("\nchat template output:")
    print(text)
    print(f"'Hello!' alone is {bare} tokens; with the chat template it is {with_template} tokens.")
```

- `len(tok)` is the vocabulary size including special tokens: 151,665 entries actually defined. The model's table has 151,936 rows; the extra rows are unused padding.
- The first loop prints all six samples.
- `convert_tokens_to_ids` looks up the three special markers: 151643, 151644, 151645.
- `apply_chat_template` wraps a message the way the model was trained to see it. `add_generation_prompt=True` adds the `<|im_start|>assistant` line that tells the model it's its turn.
- The last line compares 2 tokens for `Hello!` with 31 tokens once the template and default system prompt are added.

**5. Run `main` only when executed** (lines 48–49)

```python
if __name__ == "__main__":
    main()
```

- This line runs `main()` when you start the file with `python`, but not when another file imports it.

### Step 4: Test it (6 min)

**1. Run the script**

No pytest today: the script checks itself with `assert`. Compare the ids with the table in Step 1.

```bash
python scripts/explore_tokenizer.py
```

You should see:

```
'Hello, world!'   4 tokens  ids=[9707, 11, 1879, 0]
...
  <|im_start|>    id 151644
...
'Hello!' alone is 2 tokens; with the chat template it is 31 tokens.
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/a/W1D1.md`: three things about tokenization that surprised you, and the chat-template overhead you measured.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/
  scripts/explore_tokenizer.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes scripts/explore_tokenizer.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(scripts): explore the Qwen tokenizer and chat template"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w1d1-tokenizer
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(scripts): explore the Qwen tokenizer and chat template (A-W1-D1)" --body "Adds scripts/explore_tokenizer.py: prints ids and pieces for six samples, the special-token ids and the chat-template overhead (2 vs 31 tokens)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

There's no CI yet, so just wait for your reviewer's approval, then **Squash and merge**.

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

Unblocks: A-W1-D2 (you'll inspect the model that consumes these ids)

## A-W1-D2: Embeddings and logits: what's inside the checkpoint

Week 1, day 2 · Must · learn 22 min, build 36 min

**Today's goal:** List every tensor in Qwen's weight file, count its 494 million parameters, and pin those facts in a test.

### Before you start

- C's Day 1 PR is merged, so the project installs with one command.
- The full weights are downloaded: `bash scripts/download_data.sh --model` (988 MB, resumable).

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
git switch -c a/w1d2-checkpoint
```

You should see:

```
Switched to a new branch 'a/w1d2-checkpoint'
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

### Step 3: Write the code (20 min)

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

#### File 1 of 1 (new file): `scripts/inspect_model.py`

Prints the model's settings and the name and shape of every tensor in the weight file.

**1. What the script is for** (lines 1–5)

```python
"""List every tensor in Qwen2.5-0.5B-Instruct and count its parameters.

Run: python scripts/inspect_model.py
Reads only the safetensors header, so it's instant even though the file is 988 MB.
"""
```

- Reading only the file's header is instant, even though the file is 988 MB.

**2. Imports and settings** (lines 7–25)

```python
from __future__ import annotations

import json
import math
from pathlib import Path

from safetensors import safe_open

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")
CONFIG_FIELDS = [
    "num_hidden_layers",
    "hidden_size",
    "num_attention_heads",
    "num_key_value_heads",
    "intermediate_size",
    "vocab_size",
    "rope_theta",
    "tie_word_embeddings",
]
```

- `safe_open` opens a `.safetensors` file. The format starts with a small header listing every tensor's name, shape and position, followed by the raw numbers.
- `CONFIG_FIELDS` are the eight settings from `config.json` that every later week uses.

**3. `tensor_shapes`: names and shapes, without loading** (lines 28–34)

```python
def tensor_shapes(model_dir: Path = MODEL_DIR) -> dict[str, list[int]]:
    """Name -> shape for every tensor in the checkpoint, read from the file header only."""
    shapes = {}
    with safe_open(model_dir / "model.safetensors", framework="pt") as f:
        for name in f.keys():
            shapes[name] = list(f.get_slice(name).get_shape())
    return shapes
```

- `with safe_open(...) as f:` opens the file and closes it automatically at the end of the block.
- `f.keys()` lists all tensor names. `f.get_slice(name).get_shape()` reads a tensor's shape from the header without loading its numbers.
- Returns a dictionary such as `{"model.embed_tokens.weight": [151936, 896], ...}`.

**4. `main`: print the settings, layer 0 and the totals** (lines 37–57)

```python
def main() -> None:
    cfg = json.loads((MODEL_DIR / "config.json").read_text())
    print("config:")
    for key in CONFIG_FIELDS:
        print(f"  {key:22} {cfg[key]}")

    shapes = tensor_shapes()
    print(f"\n{len(shapes)} tensors. Layer 0:")
    for name, shape in sorted(shapes.items()):
        if name.startswith("model.layers.0."):
            print(f"  {name.removeprefix('model.layers.0.'):32} {shape}")
    print("Outside the layers:")
    for name, shape in sorted(shapes.items()):
        if not name.startswith("model.layers."):
            print(f"  {name:32} {shape}")

    total = sum(math.prod(s) for s in shapes.values())
    embed = math.prod(shapes["model.embed_tokens.weight"])
    print(f"\ntotal parameters: {total:,}")
    print(f"embedding table:  {embed:,} ({embed / total:.1%} of the model)")
    print(f"lm_head.weight present: {'lm_head.weight' in shapes}")
```

- `json.loads(... read_text())` reads `config.json` into a dictionary.
- All 24 layers have the same 12 tensors, so printing layer 0 shows the shape of every layer. `removeprefix` trims the long name prefix.
- `math.prod([151936, 896])` multiplies the dimensions: that's a tensor's parameter count. The sum over all 290 tensors is the model size.
- `{embed / total:.1%}` prints a fraction as a percentage with one decimal: 27.6%.
- The last line checks for `lm_head.weight`. It's absent because the output layer reuses the embedding table.

**5. Run `main` only when executed** (lines 60–61)

```python
if __name__ == "__main__":
    main()
```

- Lets the test import `tensor_shapes` without printing everything.

### Step 4: Test it (10 min)

#### File 1 of 1 (new file): `tests/model/test_checkpoint.py`

Pins the checkpoint facts every later week relies on. Marked `model`, because it needs the real file.

**1. Imports, and reusing the script's function** (lines 1–12)

```python
"""Check our understanding of the checkpoint against the real file."""

import math
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parents[2] / "scripts"))
from inspect_model import MODEL_DIR, tensor_shapes  # noqa: E402

pytestmark = pytest.mark.model
```

- `scripts/` isn't a package, so `sys.path.insert(0, ...)` lets the test import from it. `Path(__file__).parents[2]` is the project folder: two levels up from `tests/model/`.
- `# noqa: E402` tells ruff the import below other code is on purpose.
- `pytestmark = pytest.mark.model` marks **every** test in this file as a `model` test, so CI skips them.

**2. A fixture that loads the shapes once** (lines 15–19)

```python
@pytest.fixture(scope="module")
def shapes():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded (bash scripts/download_data.sh --model)")
    return tensor_shapes()
```

- A **fixture** is a function pytest runs to prepare something; a test asks for it by naming it as a parameter (`shapes`).
- `scope="module"` runs it once for the whole file instead of once per test.
- If the weights aren't downloaded, `pytest.skip` skips the tests with a message instead of failing.

**3. The four facts** (lines 22–39)

```python
def test_tensor_count(shapes):
    assert len(shapes) == 290


def test_key_shapes(shapes):
    assert shapes["model.embed_tokens.weight"] == [151936, 896]
    assert shapes["model.layers.0.self_attn.q_proj.weight"] == [896, 896]
    assert shapes["model.layers.0.self_attn.k_proj.weight"] == [128, 896]
    assert shapes["model.layers.0.self_attn.q_proj.bias"] == [896]
    assert shapes["model.layers.0.mlp.gate_proj.weight"] == [4864, 896]


def test_total_parameters(shapes):
    assert sum(math.prod(s) for s in shapes.values()) == 494_032_768


def test_embeddings_are_tied(shapes):
    assert "lm_head.weight" not in shapes
```

- 290 tensors: 24 layers × 12, plus the embedding table and the final norm.
- Key shapes: queries are 896 wide (14 heads × 64), keys only 128 (2 heads × 64). That difference is grouped-query attention, coming on Thursday.
- The total is exactly 494,032,768, and there's no `lm_head.weight`.

**1. Run the script**

Check the layer-0 shapes and the total against Step 1.

```bash
python scripts/inspect_model.py
```

You should see:

```
290 tensors. Layer 0:
  input_layernorm.weight           [896]
  ...
  self_attn.k_proj.weight          [128, 896]
  ...
total parameters: 494,032,768
embedding table:  136,134,656 (27.6% of the model)
lm_head.weight present: False
```

**2. Run the model tests**

`-m model` runs only tests marked `model`.

```bash
pytest -q -m model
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

In `notes/a/W1D2.md`: the model's eight key settings, and why there's no `lm_head.weight` in the checkpoint.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/a/W1D2.md
  scripts/inspect_model.py
  tests/model/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/a/W1D2.md scripts/inspect_model.py tests/model
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(scripts): inspect the checkpoint's tensors and parameter count"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w1d2-checkpoint
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(scripts): inspect the checkpoint's tensors and parameter count (A-W1-D2)" --body "Adds scripts/inspect_model.py (config, layer-0 shapes, 494,032,768 parameters, tied embeddings) and a model-marked test pinning them."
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

Needs: C-W1-D1 (the package and pytest setup)

Unblocks: A-W1-D3 (the weight-to-role map uses these shapes)

## A-W1-D3: Attention, written out by hand

Week 1, day 3 · Must · learn 22 min, build 36 min

**Today's goal:** Write single-head causal attention in a few readable lines, prove it matches PyTorch's, and map every tensor of a layer.

### Before you start

- C's CI PR is merged, so your PR will be checked automatically.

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
git switch -c a/w1d3-reference-attention
```

You should see:

```
Switched to a new branch 'a/w1d3-reference-attention'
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

### Step 3: Write the code (14 min)

#### File 1 of 2 (new file): `docs/model-map.md`

A table of every tensor in one layer and what it does. You'll refer to it for the next three weeks.

**1. The 12 tensors of a layer** (lines 1–19)

```markdown
# Qwen2.5-0.5B-Instruct: what every tensor does

24 identical decoder layers, each with the 12 tensors below (names start with `model.layers.N.`).
Shapes are `[out, in]`, as PyTorch's `nn.Linear` stores them.

| Tensor | Shape | Role |
|---|---|---|
| `input_layernorm.weight` | [896] | RMSNorm scale applied before attention |
| `self_attn.q_proj.weight` | [896, 896] | Projects each token to 14 query heads × 64 |
| `self_attn.q_proj.bias` | [896] | Query bias (Qwen2 uses biases on Q, K and V) |
| `self_attn.k_proj.weight` | [128, 896] | Projects to 2 key heads × 64 (grouped-query attention) |
| `self_attn.k_proj.bias` | [128] | Key bias |
| `self_attn.v_proj.weight` | [128, 896] | Projects to 2 value heads × 64 |
| `self_attn.v_proj.bias` | [128] | Value bias |
| `self_attn.o_proj.weight` | [896, 896] | Mixes the 14 heads' outputs back into 896 numbers (no bias) |
| `post_attention_layernorm.weight` | [896] | RMSNorm scale applied before the MLP |
| `mlp.gate_proj.weight` | [4864, 896] | SwiGLU gate: widens to 4,864 |
| `mlp.up_proj.weight` | [4864, 896] | SwiGLU up projection |
| `mlp.down_proj.weight` | [896, 4864] | Narrows back to 896 |
```

- The shapes come from yesterday's script. They're `[out, in]` because that's how PyTorch's `nn.Linear` stores weights.
- Q's weight is `[896, 896]` (14 heads × 64), but K's and V's are `[128, 896]` (2 heads × 64): grouped-query attention, which Thursday explains.

**2. The two tensors outside the layers** (lines 21–28)

```markdown
Outside the layers:

| Tensor | Shape | Role |
|---|---|---|
| `model.embed_tokens.weight` | [151936, 896] | One row per vocabulary token; also the output projection (tied) |
| `model.norm.weight` | [896] | Final RMSNorm before the logits |

There is no `lm_head.weight`: the logits reuse the embedding table (`tie_word_embeddings: true`).
```

- The embedding table and the final norm. The note on `lm_head` explains why there are only 290 tensors.

#### File 2 of 2 (new file): `folio/model/reference.py`

Slow but readable versions of key calculations. Later, fast code is tested against them.

**1. Imports** (lines 1–7)

```python
"""Small, readable reference implementations used to check the real ones."""

from __future__ import annotations

import math

import torch
```

- `math.sqrt` for the scaling; `torch` for tensors.

**2. The signature** (lines 10–14)

```python
def causal_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Naive single-head causal attention. q, k, v: [T, d] -> [T, d].

    Readable, not fast: it builds the full T x T score matrix.
    """
```

- Takes three tensors of shape `[T, d]`: T tokens, d numbers each (64 for one Qwen head). Returns the same shape.
- The docstring warns it's slow: it builds the full T × T score matrix.

**3. The four steps** (lines 15–20)

```python
    seq_len, head_dim = q.shape
    scores = q @ k.T / math.sqrt(head_dim)  # [T, T]: how well each query matches each key
    future = torch.triu(torch.ones(seq_len, seq_len, dtype=torch.bool), diagonal=1)
    scores = scores.masked_fill(future, float("-inf"))  # a token may not look ahead
    weights = torch.softmax(scores, dim=-1)  # each row sums to 1
    return weights @ v  # [T, d]: a weighted mix of the values
```

- `q.shape` unpacks into the number of tokens and the head width.
- `q @ k.T` multiplies every query with every key: entry (i, j) says how well token i's question matches token j's offer. Dividing by √64 = 8 keeps the numbers in a range where softmax works well.
- `torch.triu(..., diagonal=1)` builds a T × T grid that's `True` strictly above the diagonal, the future. `masked_fill` writes −∞ there.
- `torch.softmax(..., dim=-1)` turns each row into weights that add up to 1. e^(−∞) is 0, so the future gets exactly zero weight.
- `weights @ v` mixes the value vectors using those weights.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/model/test_reference_attention.py`

Three tests: it matches PyTorch, the first token only sees itself, and the future really doesn't matter.

**1. Imports and random inputs** (lines 1–9)

```python
import torch
import torch.nn.functional as F

from folio.model.reference import causal_attention


def random_qkv(seq_len: int = 5, head_dim: int = 64, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    return (torch.randn(seq_len, head_dim, generator=gen) for _ in range(3))
```

- `F.scaled_dot_product_attention` is PyTorch's built-in, fast attention: our answer key.
- `random_qkv` makes three random `[5, 64]` tensors. The `Generator` with a fixed seed makes the numbers the same on every run, so a failure can be reproduced.

**2. Matches PyTorch** (lines 12–17)

```python
def test_matches_pytorch_sdpa():
    q, k, v = random_qkv()
    expected = F.scaled_dot_product_attention(
        q[None, None], k[None, None], v[None, None], is_causal=True
    )[0, 0]
    torch.testing.assert_close(causal_attention(q, k, v), expected, atol=1e-5, rtol=1e-5)
```

- PyTorch's version expects `[batch, heads, T, d]`; `q[None, None]` adds those two dimensions of size 1, and `[0, 0]` removes them from the result.
- `assert_close` allows tiny floating-point differences (1e-5). Two correct implementations can round slightly differently.

**3. Token 0 sees only itself** (lines 20–23)

```python
def test_first_token_sees_only_itself():
    q, k, v = random_qkv()
    out = causal_attention(q, k, v)
    torch.testing.assert_close(out[0], v[0])
```

- Row 0 has one allowed position, so its weight is 1.0 and the output is exactly `v[0]`.

**4. The future doesn't leak** (lines 26–33)

```python
def test_future_tokens_do_not_matter():
    q, k, v = random_qkv()
    before = causal_attention(q, k, v)
    k[4] += 10.0
    v[4] += 10.0
    after = causal_attention(q, k, v)
    assert torch.equal(before[:4], after[:4])
    assert not torch.equal(before[4], after[4])
```

- Changing token 4's key and value must leave rows 0 to 3 **exactly** equal (`torch.equal`, no tolerance). If the mask had a bug, earlier rows would change.
- The last line checks the opposite: row 4 does change, so the test can't pass by accident.

**1. Run today's tests**

These aren't marked `model`: they use random numbers, not the real weights, so CI runs them too.

```bash
pytest tests/model/test_reference_attention.py -q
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

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/a/W1D3.md`: the four lines of causal attention in your own words, and why the scores are divided by 8.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  docs/
  folio/model/reference.py
  notes/a/W1D3.md
  tests/model/test_reference_attention.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add docs folio/model/reference.py notes/a/W1D3.md tests/model/test_reference_attention.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(model): add a reference causal attention and the model map"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w1d3-reference-attention
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(model): add a reference causal attention and the model map (A-W1-D3)" --body "Adds a readable reference causal_attention (matches PyTorch SDPA to 1e-5, mask verified) and docs/model-map.md for layer 0's 12 tensors."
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

Needs: C-W1-D2 (CI runs your tests)

Unblocks: A-W2-D5 (the real GQA attention is tested against this reference)

## A-W1-D4: How much memory does one token cost? Grouped-query attention and the KV-cache formula

Week 1, day 4 · Must · learn 18 min, build 36 min

**Today's goal:** Write and test the three functions that turn Qwen's config into memory numbers: bytes per token, and how many 16-token blocks fit in a budget.

### Before you start

- Yesterday's work is merged into `main`. Today needs nothing from the other tracks.
- Open `models/Qwen2.5-0.5B-Instruct/config.json` in your editor: you'll use four of its numbers.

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
git switch -c a/w1d4-kv-memory-math
```

You should see:

```
Switched to a new branch 'a/w1d4-kv-memory-math'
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

### Step 3: Write the code (18 min)

#### File 1 of 1 (new file): `folio/utils/memory.py`

Three small functions that turn Qwen's config into memory numbers. Track B's memory budget and Track C's memory chart will import them, so every memory number in Folio comes from one place.

**1. What the file is for** (lines 1–5)

```python
"""KV-cache memory arithmetic shared by every track.

Every memory number in Folio comes from these three functions: how many bytes
one token's keys and values take, and how many 16-token blocks fit in a budget.
"""
```

- The module **docstring**: a short description that editors and `help()` show.

**2. Imports** (lines 7–9)

```python
from __future__ import annotations

from typing import Any
```

- `from __future__ import annotations` lets you write modern type hints such as `dict[str, Any]` anywhere. It has no effect when the code runs.
- `Any` means "any kind of value". A config mixes ints, floats and strings, so `dict[str, Any]` describes it honestly.

**3. Bytes per stored number** (lines 11–14)

```python
# Bytes needed to store one number at each precision Folio supports.
FP16 = 2.0
INT8 = 1.0
INT4 = 0.5
```

- How many bytes one stored number takes: 2 for FP16, 1 for INT8, half a byte for INT4. They're floats because INT4 is 0.5.
- Other code can write `kv_bytes_per_token(cfg, INT8)` instead of a mysterious `1.0`.

**4. `head_dim`: the width of one head** (lines 17–23)

```python
def head_dim(cfg: dict[str, Any]) -> int:
    """Width of one attention head: hidden_size / num_attention_heads (896 / 14 = 64)."""
    hidden = cfg["hidden_size"]
    heads = cfg["num_attention_heads"]
    if hidden % heads != 0:
        raise ValueError(f"hidden_size {hidden} is not divisible by {heads} heads")
    return hidden // heads
```

- `cfg` is the dictionary loaded from `config.json`. Qwen splits each token's 896 numbers evenly across 14 heads: 896 ÷ 14 = **64**. The config doesn't store this, so we compute it.
- If the split isn't even, the config is broken: `raise ValueError(...)` stops with a clear message instead of carrying a wrong number forward.
- `//` is integer division: it returns `64`, not `64.0`.

**5. `kv_bytes_per_token`: the key formula** (lines 26–41)

```python
def kv_bytes_per_token(
    cfg: dict[str, Any], bytes_per_elem: float = FP16, scale_bytes: int = 0
) -> int:
    """Bytes of KV cache one token needs across the whole model.

    scale_bytes: bytes of quantization scale stored per (layer, K or V, KV head),
    e.g. 2 for one FP16 scale. Zero for the unquantized FP16 cache.
    """
    layers = cfg["num_hidden_layers"]
    kv_heads = cfg["num_key_value_heads"]
    values = 2 * layers * kv_heads * head_dim(cfg)  # K and V, in every layer, for every KV head
    scales = 2 * layers * kv_heads * scale_bytes  # one scale per K/V head per layer
    total = values * bytes_per_elem + scales
    if total != int(total):
        raise ValueError(f"{total} bytes per token is not a whole number")
    return int(total)
```

- **The signature.** By default it assumes FP16 and no scales, so `kv_bytes_per_token(cfg)` gives the baseline 12,288. It's split over three lines only to stay under the 100-character limit.
- **`values`** counts the numbers one token stores: 2 (key and value) × 24 layers × 2 KV heads × 64 = **6,144**.
- **`scales`** counts the extra bytes INT8 and INT4 need: one 2-byte scale per K or V head per layer, 2 × 24 × 2 × 2 = **192 bytes**. For FP16 it's 0.
- **`total`** = numbers × bytes per number + scales. FP16: 6,144 × 2 = **12,288**. INT8: 6,144 + 192 = **6,336**. INT4: 3,072 + 192 = **3,264**.
- **The whole-number check.** Multiplying by 0.5 could give a fraction for an odd-sized model. A fractional byte count means a mistake, so the function refuses instead of silently rounding.

**6. `blocks_for_budget`: bytes to blocks** (lines 44–49)

```python
def blocks_for_budget(kv_budget_bytes: int, bytes_per_token: int, block_size: int = 16) -> int:
    """How many whole KV blocks of block_size tokens fit in kv_budget_bytes."""
    if kv_budget_bytes < 0:
        raise ValueError("the KV budget can't be negative")
    block_bytes = block_size * bytes_per_token
    return kv_budget_bytes // block_bytes
```

- Folio stores the KV cache in **blocks** of 16 tokens (you build them in Week 6). This answers: how many whole blocks fit in the memory we have?
- One FP16 block is 16 × 12,288 = **196,608 bytes**. `//` rounds down, because a partial block can't hold 16 tokens.
- Under a 2 GiB cap there are 890,982,656 bytes for KV, so 890,982,656 // 196,608 = **4,531 blocks**.
- A negative budget means the caller made a mistake (for example, the weights don't fit), so it raises an error.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/test_memory_math.py`

Tests pin the exact numbers, so a later change that breaks the formula fails CI immediately.

**1. Setup: imports and Qwen's numbers** (lines 1–16)

```python
"""Pin Folio's KV-cache memory numbers for Qwen2.5-0.5B-Instruct."""

import pytest

from folio.utils.memory import FP16, INT4, INT8, blocks_for_budget, head_dim, kv_bytes_per_token

# The fields we need, copied from models/Qwen2.5-0.5B-Instruct/config.json.
# Tests never read files or the network, so they run the same everywhere.
QWEN = {
    "hidden_size": 896,
    "num_attention_heads": 14,
    "num_key_value_heads": 2,
    "num_hidden_layers": 24,
}

KV_BUDGET_2GIB = 890_982_656  # 2 GiB minus weights and the activation reserve
```

- `QWEN` copies only the four config fields the functions read. Tests never open files or use the network, so they behave the same everywhere.
- `KV_BUDGET_2GIB` is the memory left for KV under a 2 GiB cap (the Project Bible shows the subtraction). Underscores in `890_982_656` are just digit separators.

**2. Testing `head_dim`** (lines 19–25)

```python
def test_head_dim():
    assert head_dim(QWEN) == 64


def test_head_dim_rejects_uneven_split():
    with pytest.raises(ValueError):
        head_dim({**QWEN, "num_attention_heads": 15})
```

- `with pytest.raises(ValueError):` passes only if the code inside raises `ValueError`. 896 ÷ 15 isn't whole, so it must.
- `{**QWEN, "num_attention_heads": 15}` copies `QWEN` with one field changed. The original stays untouched for the other tests.

**3. The three precisions** (lines 28–37)

```python
def test_kv_bytes_fp16():
    assert kv_bytes_per_token(QWEN) == 12_288


def test_kv_bytes_int8_with_scales():
    assert kv_bytes_per_token(QWEN, INT8, scale_bytes=2) == 6_336


def test_kv_bytes_int4_with_scales():
    assert kv_bytes_per_token(QWEN, INT4, scale_bytes=2) == 3_264
```

- One test per precision, so a failure says exactly which number broke.

**4. Documenting the GQA saving** (lines 40–42)

```python
def test_mha_would_be_7x():
    mha = {**QWEN, "num_key_value_heads": 14}
    assert kv_bytes_per_token(mha) == 86_016 == 7 * kv_bytes_per_token(QWEN)
```

- A pretend Qwen with 14 KV heads (plain multi-head attention) would need **86,016 bytes**, exactly 7× more.
- `a == b == c` checks both equalities at once.

**5. The block counts** (lines 45–48)

```python
def test_blocks_for_budget():
    assert blocks_for_budget(KV_BUDGET_2GIB, kv_bytes_per_token(QWEN, FP16)) == 4_531
    assert blocks_for_budget(KV_BUDGET_2GIB, 6_336) == 8_788
    assert blocks_for_budget(KV_BUDGET_2GIB, 3_264) == 17_060
```

- The three numbers every track uses: **4,531**, **8,788** and **17,060** blocks under the 2 GiB cap.
- The first line calls `kv_bytes_per_token` instead of typing 12,288, so it also checks the two functions work together.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/test_memory_math.py -q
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

In `notes/a/W1D4.md`: explain in your own words why GQA makes Qwen's KV cache 7× smaller, and show the arithmetic.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/utils/memory.py
  notes/a/W1D4.md
  tests/test_memory_math.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/utils/memory.py notes/a/W1D4.md tests/test_memory_math.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(utils): add KV-cache memory math"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w1d4-kv-memory-math
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(utils): add KV-cache memory math (A-W1-D4)" --body "Adds head_dim, kv_bytes_per_token and blocks_for_budget, with tests pinning 12,288 / 6,336 / 3,264 bytes per token and 4,531 / 8,788 / 17,060 blocks under the 2 GiB cap."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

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

Unblocks: B-W7-D1 (the memory budget converts bytes to blocks with these functions), C-W7-D1 (the memory-cap experiment uses them)

## A-W1-D5: Prefill, decode and the KV cache: the baseline to beat

Week 1, day 5 · Must · learn 17 min, build 40 min

**Today's goal:** Time Hugging Face's `generate()` with and without the KV cache. These are the numbers Folio's own engine must match.

### Before you start

- Yesterday's memory math is merged.
- B and C will run your script today, so open the PR early.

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
git switch -c a/w1d5-hf-baseline
```

You should see:

```
Switched to a new branch 'a/w1d5-hf-baseline'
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

### Step 3: Write the code (18 min)

#### File 1 of 2 (new file): `results/baseline/README.md`

Explains every field of the result files, so anyone can read them later.

**1. The whole file** (lines 1–18)

```markdown
# Baseline results: Hugging Face generate()

Each file is one run of `scripts/hf_baseline.py` on one laptop, named
`<hostname>[-nocache]-<new tokens>.json`.

| Field | Meaning |
|---|---|
| `host`, `platform` | The machine the run happened on |
| `device`, `dtype` | `cuda`/`mps`/`cpu`, and float16 on a GPU or float32 on a CPU |
| `use_cache` | `false` when run with `--no-cache`: every step recomputes the whole sequence |
| `prompt_tokens` | Tokens in the chat-formatted prompt (40 for the sky question) |
| `new_tokens` | Tokens generated |
| `ttft_s` | Time to first token: one `generate()` call that produces a single token |
| `tpot_ms` | Time per output token after the first: (total − first) ÷ (new tokens − 1) |
| `tokens_per_s` | 1 ÷ TPOT: how fast one user sees text appear |
| `text` | The generated answer, to check it's sensible |

Compare runs on the same machine only: different laptops differ by several times.
```

- One row per JSON field. The last line is the most important rule for any benchmark: only compare runs from the same machine.

#### File 2 of 2 (new file): `scripts/hf_baseline.py`

Loads the real model, generates an answer, and times the two phases.

**1. Usage** (lines 1–5)

```python
"""Folio's first baseline: Hugging Face generate() on Qwen2.5-0.5B-Instruct, timed.

Run: python scripts/hf_baseline.py [--device cpu|mps|cuda] [--no-cache] [--new-tokens 64]
Prints TTFT, TPOT and tokens per second, and writes results/baseline/<hostname>.json.
"""
```

- Square brackets in the usage line mean optional flags.

**2. Imports and settings** (lines 7–20)

```python
from __future__ import annotations

import argparse
import json
import platform
import socket
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL = "models/Qwen2.5-0.5B-Instruct"
PROMPT = "Explain in two sentences why the sky is blue."
```

- `AutoModelForCausalLM` loads a text-generating model; `AutoTokenizer` its tokenizer.
- `PROMPT` is fixed, so every laptop times exactly the same work.

**3. `pick_device`** (lines 23–31)

```python
def pick_device(name: str | None) -> str:
    """Use the requested device, or the fastest one available."""
    if name:
        return name
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
```

- Uses `--device` if given, otherwise the fastest available: NVIDIA GPU, then Apple GPU, then CPU.

**4. `sync`: wait for the GPU** (lines 34–39)

```python
def sync(device: str) -> None:
    """Wait for queued GPU work to finish, so timers measure the work and not just its launch."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()
```

- GPU calls return immediately and run in the background. Without waiting, a timer would measure only how long it took to *queue* the work.
- `synchronize()` blocks until all queued GPU work is done. Every timer in Folio does this before reading the clock.

**5. `timed_generate`: one timed run** (lines 42–54)

```python
def timed_generate(model, inputs, new_tokens: int, use_cache: bool, device: str):
    """Greedy-generate exactly `new_tokens` tokens. Returns (seconds, output ids)."""
    sync(device)
    start = time.perf_counter()
    out = model.generate(
        **inputs,
        max_new_tokens=new_tokens,
        min_new_tokens=new_tokens,
        do_sample=False,
        use_cache=use_cache,
    )
    sync(device)
    return time.perf_counter() - start, out
```

- `time.perf_counter()` is the most precise clock for measuring short durations.
- `min_new_tokens` equal to `max_new_tokens` forces exactly that many tokens, even if the model would stop earlier, so runs are comparable.
- `do_sample=False` means greedy: the same output every time.
- `use_cache` switches the KV cache on or off.

**6. `main`: load the model and the prompt** (lines 57–72)

```python
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--new-tokens", type=int, default=64)
    args = ap.parse_args()
    device = pick_device(args.device)
    dtype = torch.float32 if device == "cpu" else torch.float16
    use_cache = not args.no_cache

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=dtype).to(device).eval()
    messages = [{"role": "user", "content": PROMPT}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tok(text, return_tensors="pt").to(device)
    prompt_len = inputs["input_ids"].shape[1]
```

- `argparse` reads the command-line flags into `args`.
- On a GPU the model runs in float16 (2 bytes per number, fast); on a CPU in float32, because CPUs are slow with float16.
- `.to(device)` moves the weights onto the GPU; `.eval()` switches off training-only behaviour.
- `apply_chat_template` formats the question the way the model was trained; `return_tensors="pt"` returns PyTorch tensors. The prompt is 40 tokens.

**7. The three timings** (lines 74–77)

```python
    timed_generate(model, inputs, 4, use_cache, device)  # warm-up: not measured
    t_first, _ = timed_generate(model, inputs, 1, use_cache, device)  # prefill + first token
    t_all, out = timed_generate(model, inputs, args.new_tokens, use_cache, device)
    tpot = (t_all - t_first) / (args.new_tokens - 1)  # time per output token after the first
```

- The first run is a **warm-up** and isn't measured: the first GPU call pays one-off setup costs.
- Generating 1 token takes prefill plus one step: our TTFT.
- Generating N tokens, minus the first run, divided by N − 1, gives the time per later token: TPOT.

**8. Print and save the result** (lines 79–98)

```python
    result = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "device": device,
        "dtype": str(dtype),
        "torch": torch.__version__,
        "use_cache": use_cache,
        "prompt_tokens": prompt_len,
        "new_tokens": args.new_tokens,
        "ttft_s": round(t_first, 4),
        "tpot_ms": round(tpot * 1000, 2),
        "tokens_per_s": round(1 / tpot, 1),
        "text": tok.decode(out[0, prompt_len:], skip_special_tokens=True),
    }
    print(json.dumps(result, indent=2))
    suffix = "" if use_cache else "-nocache"
    path = Path("results/baseline") / f"{socket.gethostname()}{suffix}-{args.new_tokens}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {path}")
```

- Rounding keeps the JSON readable. `tokens_per_s` is 1 ÷ TPOT: how fast one user sees text appear.
- `out[0, prompt_len:]` keeps only the new tokens; `skip_special_tokens` removes markers like `<|im_end|>`.
- The file name includes the computer's name, so each laptop's results sit side by side.

**9. Run `main`** (lines 101–102)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python`.

### Step 4: Test it (16 min)

**1. Time it with the KV cache**

Prints the result and saves it under `results/baseline/`. Read the generated text: it should be a sensible answer.

```bash
python scripts/hf_baseline.py
python scripts/hf_baseline.py --new-tokens 256
```

You should see:

```
  "prompt_tokens": 40,
  "ttft_s": 0.028,
  "tpot_ms": 14.36,
  "tokens_per_s": 69.6,
(an Apple laptop GPU; yours will differ)
```

**2. And without it**

Without the cache every step recomputes the whole text. On an Apple laptop GPU TPOT goes from about 14 ms to about 61 ms: roughly 4× slower.

```bash
python scripts/hf_baseline.py --no-cache
python scripts/hf_baseline.py --no-cache --new-tokens 256
```

You should see:

```
  "tpot_ms": 60.73,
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

In `notes/a/W1D5.md`: your cache speedup at 64 and 256 new tokens, and why the cache helps more for longer answers.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/a/W1D5.md
  results/
  scripts/hf_baseline.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add scripts/hf_baseline.py results/baseline notes/a/W1D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(scripts): add the Hugging Face generate() baseline"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin a/w1d5-hf-baseline
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer B) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(scripts): add the Hugging Face generate() baseline (A-W1-D5)" --body "Adds scripts/hf_baseline.py (TTFT, TPOT and tokens/s for HF generate, with and without the KV cache) and results/baseline/ with my laptop's runs and a README."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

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

Needs: A-W1-D2 (model inspection)

Unblocks: B-W1-D5 (B and C run this script), C-W1-D5 (B and C run this script), A-W4-D5 (your own cache is compared with these numbers)

## A-W1-D6: Integration: merge the week, compare laptops, tag v0.1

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

Unblocks: A-W2-D1 (Week 2 starts from v0.1)
