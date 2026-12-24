# Track C, week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Days: C-W1-D1 Tokens, and the project skeleton everyone builds on, C-W1-D2 Embeddings and logits, and CI that checks every pull request, C-W1-D3 Attention, and the team's editor and GitHub setup, C-W1-D4 Grouped-query attention, and protecting main, C-W1-D5 Prefill, decode and the KV cache, and recording the machine behind every number, C-W1-D6 Integration: merge the week, compare laptops, tag v0.1

## C-W1-D1: Tokens, and the project skeleton everyone builds on

Week 1, day 1 · Must · learn 23 min, build 35 min

**Today's goal:** Create `pyproject.toml`, the `folio` package folders and a first test, so A and B can install the project tomorrow.

### Before you start

- Nothing to wait for: today you lay the foundation the other two tracks build on.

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
git switch -c c/w1d1-skeleton
```

You should see:

```
Switched to a new branch 'c/w1d1-skeleton'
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

### Step 3: Write the code (15 min)

**1. Create the package folders**

One folder per part of Folio: the model (Track A), the KV cache, the engine (Track B), the HTTP server, benchmarks (Track C) and shared helpers. An empty `__init__.py` makes a folder a Python package, so `import folio.engine` works.

```bash
mkdir -p folio/model folio/cache folio/engine folio/server folio/bench folio/utils tests
touch folio/model/__init__.py folio/cache/__init__.py folio/engine/__init__.py
touch folio/server/__init__.py folio/bench/__init__.py folio/utils/__init__.py
```

#### File 1 of 2 (new file): `folio/__init__.py`

Runs when anyone writes `import folio`. It holds the version number.

**1. The whole file** (lines 1–3)

```python
"""Folio: a memory-aware LLM inference engine."""

__version__ = "0.1.0"
```

- The docstring describes the package.
- `__version__` is the standard place for a package's version. The smoke test checks it.

#### File 2 of 2 (new file): `pyproject.toml`

The project's settings file: its name, version and the packages it depends on. `uv pip install` reads it.

**1. How to build the package** (lines 1–3)

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"
```

- Tells Python's installer to use **hatchling** to turn the folder into an installable package. You never call it yourself.

**2. The project and its dependencies** (lines 5–21)

```toml
[project]
name = "folio"
version = "0.1.0"
description = "Memory-aware LLM inference engine for edge hardware"
readme = "README.md"
requires-python = ">=3.11"
dependencies = [
    "torch>=2.4",
    "transformers==5.25.1",
    "safetensors",
    "tokenizers",
    "numpy",
    "pyarrow",
    "fastapi",
    "uvicorn",
    "httpx",
]
```

- `name` and `version` identify the package. `requires-python` refuses Python older than 3.11.
- `dependencies` are installed with the project: PyTorch, Hugging Face `transformers`, readers for model and data files, NumPy, and the web server pieces (FastAPI, uvicorn, httpx) Track C uses from Week 2.
- **`transformers` is pinned** to one exact version with `==`. Track A compares its own model against Hugging Face's output, so everyone must have the same Hugging Face. Use the version you get when you install: check with `uv pip show transformers` and write that number here.

**3. Developer tools** (lines 23–24)

```toml
[project.optional-dependencies]
dev = ["pytest>=8", "pytest-asyncio", "ruff", "hypothesis", "jsonschema"]
```

- `dev` tools are installed only when you ask for `.[dev]`: pytest (tests), pytest-asyncio (tests for async code in Week 3), ruff (linting and formatting), hypothesis (property tests) and jsonschema.

**4. Which folder is the package** (lines 26–27)

```toml
[tool.hatch.build.targets.wheel]
packages = ["folio"]
```

- Says the code lives in the `folio/` folder.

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

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/test_smoke.py`

The smallest possible test: can Python import the package? CI needs at least one test, or pytest reports an error.

**1. The whole file** (lines 1–5)

```python
import folio


def test_package_imports():
    assert folio.__version__ == "0.1.0"
```

- pytest runs every function whose name starts with `test_` in files named `test_*.py`.
- `assert` fails the test if the condition is false. If the import itself fails, the test fails too, which is the point: it proves the package installs.

**1. Run the test**

Runs every test in `tests/`. `-q` keeps the output short.

```bash
pytest -q
```

You should see:

```
.   [100%]
1 passed
```

**2. Import it by hand**

The same check, without pytest.

```bash
python -c "import folio; print(folio.__version__)"
```

You should see:

```
0.1.0
```

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W1D1.md`: write down the exact `transformers` version you pinned, and one surprise from today's tokenizer reading.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/
  notes/
  pyproject.toml
  tests/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio notes pyproject.toml tests
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "build: add pyproject, package skeleton and smoke test"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w1d1-skeleton
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "build: add pyproject, package skeleton and smoke test (C-W1-D1)" --body "Adds pyproject.toml (transformers pinned), the folio package folders and a smoke test. A and B: please review quickly, your work installs from this."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

A and B depend on this PR: ask them to review it today. When CI is set up tomorrow, every PR will also need green checks.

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

Unblocks: A-W1-D2 (the package and pytest setup), B-W1-D2 (interfaces.py goes inside the folio package), C-W1-D2 (CI runs on top of this package)

## C-W1-D2: Embeddings and logits, and CI that checks every pull request

Week 1, day 2 · Must · learn 22 min, build 36 min

**Today's goal:** Add lint and test settings to `pyproject.toml` and a GitHub Actions workflow, so every PR is checked automatically.

### Before you start

- Your Day 1 PR (`pyproject.toml` and the package) is merged.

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
git switch -c c/w1d2-ci
```

You should see:

```
Switched to a new branch 'c/w1d2-ci'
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

### Step 3: Write the code (16 min)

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

#### File 1 of 2 (new file): `.github/workflows/ci.yml`

A GitHub Actions workflow: GitHub runs it on its own machines for every push to `main` and every pull request.

**1. When it runs** (lines 1–6)

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:
```

- `name: ci` is what shows on the PR's Checks tab.
- `on:` lists the triggers: pushes to `main`, and every pull request.

**2. Job 1: lint** (lines 8–19)

```yaml
jobs:
  lint:
    name: lint
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install ruff
      - run: ruff check .
      - run: ruff format --check .
```

- A **job** runs on a fresh Ubuntu machine. `name: lint` must match the name the branch protection rule requires (Thursday's script).
- Each **step** either uses a ready-made action (`uses:`) or runs a command (`run:`). `actions/checkout` downloads your code; `actions/setup-python` installs Python 3.12.
- Then it installs ruff and runs the same two checks you run locally.

**3. Job 2: unit tests** (lines 21–33)

```yaml
  test:
    name: unit tests
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      # CPU-only torch keeps the install small and fast on CI runners
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - run: pytest -m "not model and not slow"
```

- Runs in parallel with `lint`, on its own machine.
- `cache: pip` reuses downloaded packages between runs, so CI gets faster after the first time.
- `--extra-index-url .../whl/cpu` installs the CPU-only build of PyTorch (about 200 MB instead of 2 GB). CI machines have no GPU anyway.
- `pytest -m "not model and not slow"` runs every test except those marked `model` or `slow`.

#### File 2 of 2 (edit this file): `pyproject.toml`

You add three sections at the end: ruff's settings, which lint rules to use, and pytest's settings.

**1. ruff: line length and Python version** (lines 29–32)

```toml
[tool.ruff]
line-length = 100
target-version = "py311"
extend-exclude = ["roadmap"]  # the roadmap site's own tooling, not project code
```

- **ruff** is two tools in one: a linter (`ruff check` finds likely bugs and style problems) and a formatter (`ruff format` rewrites code into one consistent style).
- `line-length = 100`: lines longer than 100 characters are an error.
- `target-version` lets ruff suggest modern syntax that works on Python 3.11.
- `extend-exclude = ["roadmap"]` skips the roadmap website's own scripts. They aren't project code, and without this line CI would fail on them today.

**2. Which lint rules** (lines 34–35)

```toml
[tool.ruff.lint]
select = ["E", "F", "I", "B", "UP"]
```

- `E` = style errors such as long lines, `F` = real mistakes such as unused imports or undefined names, `I` = import order, `B` = common bug patterns, `UP` = old syntax with a modern replacement.

**3. pytest: where tests live, and markers** (lines 37–45)

```toml
[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-ra"
asyncio_default_fixture_loop_scope = "function"
markers = [
    "model: needs the real Qwen2.5-0.5B weights (nightly job and local runs only)",
    "slow: takes more than ~10 seconds",
    "gpu: needs a CUDA GPU",
]
```

- `testpaths` tells pytest to look in `tests/`. `-ra` prints a short reason for every skipped test.
- `asyncio_default_fixture_loop_scope` silences a warning from pytest-asyncio.
- **Markers** are labels you put on tests with `@pytest.mark.model`. They decide where a test runs: `model` tests need the real 988 MB weights, `slow` ones take more than about 10 seconds, `gpu` ones need an NVIDIA GPU. CI skips `model` and `slow` tests.

### Step 4: Test it (12 min)

**1. Run every check CI runs**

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

**2. Check the markers are registered**

Your three markers should be listed first.

```bash
pytest --markers | head -3
```

You should see:

```
@pytest.mark.model: needs the real Qwen2.5-0.5B weights ...
@pytest.mark.slow: takes more than ~10 seconds
@pytest.mark.gpu: needs a CUDA GPU
```

**3. Run what CI runs**

Exactly CI's test command.

```bash
pytest -m "not model and not slow" -q
```

You should see:

```
1 passed
```

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W1D2.md`: what each of the two CI jobs does, and what you'd check first if one turns red.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   pyproject.toml
Untracked files:
  .github/workflows/ci.yml
  notes/c/W1D2.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add pyproject.toml .github/workflows/ci.yml notes/c/W1D2.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "ci: add ruff and pytest settings and the CI workflow"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w1d2-ci
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "ci: add ruff and pytest settings and the CI workflow (C-W1-D2)" --body "Adds ruff and pytest settings (with model/slow/gpu markers) and .github/workflows/ci.yml with lint and unit-test jobs."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

Open the PR's **Checks** tab: both `ci / lint` and `ci / unit tests` should turn green within a few minutes. If one fails, click it and read the log. Then wait for approval and **Squash and merge**.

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

Needs: C-W1-D1 (pyproject.toml)

Unblocks: A-W1-D3 (from now on every PR is checked by CI), B-W1-D3 (from now on every PR is checked by CI)

## C-W1-D3: Attention, and the team's editor and GitHub setup

Week 1, day 3 · Must · learn 22 min, build 36 min

**Today's goal:** Add shared VS Code settings, PR and issue templates, CODEOWNERS and a short CONTRIBUTING guide.

### Before you start

- Your CI PR is merged and green.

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
git switch -c c/w1d3-repo-setup
```

You should see:

```
Switched to a new branch 'c/w1d3-repo-setup'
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

### Step 3: Write the code (24 min)

**1. Create the folders**

Folders starting with a dot are hidden by default in Finder, but VS Code shows them.

```bash
mkdir -p .vscode .github/ISSUE_TEMPLATE
```

#### File 1 of 7 (new file): `.github/CODEOWNERS`

Says who owns which folder. GitHub automatically asks the owner to review any PR that changes their files.

**1. The whole file** (lines 1–9)

```
# Each path needs a review from its owner before it can be merged.
# Replace @dev-a, @dev-b and @dev-c with your team's real GitHub usernames.
folio/model/              @dev-a
folio/cache/              @dev-a
folio/engine/             @dev-b
folio/interfaces.py       @dev-a @dev-b @dev-c
folio/server/             @dev-c
folio/bench/              @dev-c
.github/                  @dev-c
```

- Each line is a path pattern followed by owners. A trailing `/` means a whole folder.
- **Replace `@dev-a`, `@dev-b` and `@dev-c` with your team's real GitHub usernames.** GitHub shows an error on the file's page if a username doesn't exist.
- `interfaces.py` lists all three developers: a change to the shared contract needs everyone.

#### File 2 of 7 (new file): `.github/ISSUE_TEMPLATE/bug.md`

A template for bug reports.

**1. The whole file** (lines 1–15)

```markdown
---
name: Bug
about: Something that worked is broken
labels: [bug]
---

**What happened**

**What you expected**

**How to reproduce**

1.

**Commit and machine** <!-- git rev-parse --short HEAD, and your laptop or Colab -->
```

- It adds the `bug` label automatically and asks for the four things anyone fixing a bug needs: what happened, what was expected, how to reproduce it, and on which commit and machine.

#### File 3 of 7 (new file): `.github/ISSUE_TEMPLATE/task.md`

A template for a day's task, offered when someone clicks **New issue**.

**1. The whole file** (lines 1–16)

```markdown
---
name: Task
about: One day's work from the roadmap
labels: []
---

**Day:** <!-- e.g. A-W2-D3 -->

**What to build**

- [ ]

**Done when**

- [ ] Tests pass and CI is green
- [ ] Reviewed and merged
```

- The block between `---` lines is settings: the template's name and description. The rest is the issue's starting text, with checkboxes.

#### File 4 of 7 (new file): `.github/pull_request_template.md`

GitHub pre-fills every new PR's description with this.

**1. The whole file** (lines 1–13)

```markdown
## What

<!-- One or two sentences. Link the issue: Closes #N -->

## Why

## How it was tested

<!-- Commands you ran and their results. -->

## Benchmark numbers

<!-- Only if this changes performance: paste before and after. -->
```

- Four short headings keep PRs easy to review: what changed, why, how it was tested, and numbers if performance changed.
- `Closes #N` in a PR closes issue N automatically when the PR merges.
- `<!-- ... -->` are comments: visible while editing, hidden on the page.

#### File 5 of 7 (new file): `.vscode/extensions.json`

Recommended extensions: VS Code offers to install them when someone opens the project.

**1. The whole file** (lines 1–11)

```json
{
  "recommendations": [
    "ms-python.python",
    "ms-python.vscode-pylance",
    "charliermarsh.ruff",
    "ms-toolsai.jupyter",
    "eamodio.gitlens",
    "github.vscode-pull-request-github",
    "tamasfe.even-better-toml"
  ]
}
```

- Python and Pylance (language support), Ruff, Jupyter (notebooks for Colab work), GitLens (who changed what), GitHub Pull Requests (review in the editor) and TOML support.

#### File 6 of 7 (new file): `.vscode/settings.json`

Editor settings everyone shares, so code is formatted the same way on every laptop.

**1. The whole file** (lines 1–10)

```json
{
  "[python]": {
    "editor.defaultFormatter": "charliermarsh.ruff",
    "editor.formatOnSave": true,
    "editor.codeActionsOnSave": { "source.organizeImports": "explicit" }
  },
  "python.testing.pytestEnabled": true,
  "python.testing.pytestArgs": ["tests"],
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/bin/python"
}
```

- For Python files, ruff is the formatter, and VS Code formats on every save and sorts imports. You'll never hand-format code.
- The two `python.testing` lines turn on VS Code's test panel for the `tests/` folder.
- `defaultInterpreterPath` points VS Code at the project's `.venv`, so it finds the installed packages. On Windows that path is different: run **Command Palette → Python: Select Interpreter** once and pick `.venv`.

#### File 7 of 7 (new file): `CONTRIBUTING.md`

One page explaining how to set up and how to work, for teammates and anyone who finds the repo.

**1. Setup** (lines 1–13)

````markdown
# Contributing to Folio

## Set up once

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -e ".[dev]"
bash scripts/download_data.sh --model   # datasets and the Qwen weights (resumable)
python scripts/preprocess_data.py
```

Open the folder in VS Code and accept the recommended extensions.
````

- The four commands a new laptop needs. The `bash` code fence makes GitHub show them as a copyable block. In Git Bash on Windows, the second line is `source .venv/Scripts/activate`.

**2. The daily flow** (lines 15–23)

```markdown
## Every day

1. `git switch main && git pull`
2. `git switch -c <track>/w<week>d<day>-<topic>`, for example `a/w2d3-rope`
3. Build, then run what CI runs: `pytest -q && ruff check . && ruff format --check .`
4. Commit with a [Conventional Commits](https://www.conventionalcommits.org/) message,
   for example `feat(model): add rotary embeddings`
5. `git push -u origin <branch>` and `gh pr create`; your reviewer is requested automatically
6. When CI is green and the PR is approved, **Squash and merge**
```

- The same branch, check, commit, PR, merge loop every day card walks you through.

**3. Where tests run** (lines 25–30)

```markdown
## Tests

- Unmarked tests are fast and run on every PR.
- `@pytest.mark.model` tests need the real weights; they run nightly and on your laptop.
- `@pytest.mark.slow` tests take more than ~10 seconds; run them before merging changes they cover.
- `@pytest.mark.gpu` tests need CUDA; run them on Colab.
```

- What each marker means, matching yesterday's settings.

**4. Data** (lines 32–35)

```markdown
## Data

`scripts/download_data.sh` and `scripts/preprocess_data.py` fetch and prepare every dataset.
Data and weights are never committed.
```

- Reminds everyone that data and weights are downloaded by script and never committed.

### Step 4: Test it (4 min)

**1. Check the JSON files are valid**

A missing comma would make VS Code silently ignore the file.

```bash
python -m json.tool .vscode/settings.json > /dev/null && python -m json.tool .vscode/extensions.json > /dev/null && echo ok
```

You should see:

```
ok
```

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W1D3.md`: how CODEOWNERS and branch protection work together to require the right reviewer.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  .github/CODEOWNERS
  .github/ISSUE_TEMPLATE/
  .github/pull_request_template.md
  .vscode/
  CONTRIBUTING.md
  notes/c/W1D3.md
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add .github/CODEOWNERS .github/ISSUE_TEMPLATE .github/pull_request_template.md .vscode CONTRIBUTING.md notes/c/W1D3.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "chore: add editor settings, PR and issue templates, CODEOWNERS and CONTRIBUTING"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w1d3-repo-setup
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "chore: add editor settings, PR and issue templates, CODEOWNERS and CONTRIBUTING (C-W1-D3)" --body "Adds shared VS Code settings and recommended extensions, a PR template, task and bug issue templates, CODEOWNERS and CONTRIBUTING.md."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When you open the PR, check the description is pre-filled from the template. After merging, open `.github/CODEOWNERS` on GitHub: it should show no errors.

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

Needs: C-W1-D2 (CI)

Unblocks: C-W1-D4 (branch protection uses CODEOWNERS reviews)

## C-W1-D4: Grouped-query attention, and protecting main

Week 1, day 4 · Must · learn 18 min, build 40 min

**Today's goal:** Write and run a script that creates the team's labels and weekly milestones and protects `main`, then set up the project board.

### Before you start

- You have admin rights on the GitHub repo, and the GitHub CLI is logged in: `gh auth login`.
- CODEOWNERS (yesterday) is merged with real usernames.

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
git switch -c c/w1d4-github-setup
```

You should see:

```
Switched to a new branch 'c/w1d4-github-setup'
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

### Step 3: Write the code (14 min)

#### File 1 of 1 (new file): `scripts/setup_github.sh`

A one-time Bash script. Running it again is safe: everything it creates is skipped or updated if it already exists.

**1. The header** (lines 1–5)

```bash
#!/usr/bin/env bash
# One-time GitHub setup: labels, weekly milestones and branch protection for main.
# Needs the GitHub CLI logged in with admin rights on the repo (gh auth login).
set -euo pipefail
REPO=sdukea/folio
```

- `#!/usr/bin/env bash` (the "shebang") says to run the file with Bash.
- `set -euo pipefail` makes the script stop at the first failing command, treat unset variables as errors, and notice failures inside pipes. Without it, a script keeps going after a mistake.

**2. Seven labels** (lines 7–14)

```bash
label() { gh label create "$1" --color "$2" --description "$3" --repo "$REPO" --force; }
label track-a     3152cc "Model & quantization"
label track-b     b2531c "Engine: scheduler & memory"
label track-c     0d7a64 "Serving & evaluation"
label integration 6f42c1 "Cross-track integration"
label bug         d73a4a "Something is broken"
label experiment  fbca04 "Benchmark or experiment run"
label docs        0075ca "Documentation"
```

- `label()` defines a small function; `$1`, `$2`, `$3` are its three arguments.
- `gh label create ... --force` creates the label, or updates it if it already exists.
- The colors are hex codes. Each track has a label so the board can be filtered by track.

**3. Eight weekly milestones** (lines 16–19)

```bash
for w in $(seq 1 8); do
  # Creating a milestone that already exists fails; that's fine when re-running.
  gh api "repos/$REPO/milestones" -f title="Week $w" >/dev/null 2>&1 || true
done
```

- `seq 1 8` counts from 1 to 8. Each issue goes into its week's milestone, so GitHub shows a progress bar per week.
- `gh api` calls GitHub's REST API directly. `>/dev/null 2>&1` hides its output, and `|| true` ignores the error when a milestone already exists.

**4. Branch protection for main** (lines 21–35)

```bash
# main: changes only through PRs, 1 approval from a code owner, CI green and up to date.
gh api -X PUT "repos/$REPO/branches/main/protection" --input - <<'JSON'
{
  "required_status_checks": { "strict": true, "contexts": ["lint", "unit tests"] },
  "enforce_admins": false,
  "required_pull_request_reviews": {
    "required_approving_review_count": 1,
    "require_code_owner_reviews": true
  },
  "restrictions": null,
  "required_linear_history": true,
  "allow_force_pushes": false
}
JSON
echo "GitHub setup done for $REPO"
```

- `-X PUT` sends the settings; `--input -` reads them from the text that follows (a "here-document" between `<<'JSON'` and `JSON`).
- `required_status_checks`: the `lint` and `unit tests` CI jobs must pass. `strict: true` means the PR must be up to date with `main` first.
- `required_pull_request_reviews`: at least one approval, from a code owner.
- `required_linear_history` keeps `main` a straight line of squash merges; `allow_force_pushes: false` stops anyone rewriting `main`.
- `enforce_admins: false` lets an admin bypass the rules in an emergency.

### Step 4: Test it (18 min)

**1. Make the script runnable and run it**

`chmod +x` marks the file as a program. This changes the real repo's settings, so run it once.

```bash
chmod +x scripts/setup_github.sh
./scripts/setup_github.sh
```

You should see:

```
... (one line per label)
GitHub setup done for sdukea/folio
```

**2. Check the labels and milestones**

You should see your seven labels, and 8 milestones.

```bash
gh label list
gh api repos/sdukea/folio/milestones --jq length
```

You should see:

```
track-a ... track-b ... integration ...
8
```

**3. Prove main is protected**

Try to push straight to `main`. GitHub must refuse. Then clean up with `git switch -` and `git branch -D scratch`.

```bash
git switch -c scratch
git commit --allow-empty -m "test: should be rejected"
git push origin HEAD:main
```

You should see:

```
! [remote rejected] HEAD -> main (protected branch hook declined)
```

**4. Create the project board**

On GitHub: **Projects → New project → Board**. Name the columns Backlog, This Week, In Progress, In Review and Done, then link it to the repo. Add this week's remaining issues.

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W1D4.md`: what each branch-protection setting prevents, in one line each.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/c/W1D4.md
  scripts/setup_github.sh
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/c/W1D4.md scripts/setup_github.sh
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "chore(scripts): add one-time GitHub setup for labels, milestones and branch protection"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w1d4-github-setup
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "chore(scripts): add one-time GitHub setup for labels, milestones and branch protection (C-W1-D4)" --body "Adds scripts/setup_github.sh: seven labels, eight weekly milestones and branch protection for main (code-owner review, lint and unit-test checks, linear history). Already run once."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

This PR is the first one that needs an approval and green checks before it can merge: the rules you just turned on.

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

Needs: C-W1-D3 (CODEOWNERS)

Unblocks: C-W1-D6 (all Week 1 PRs merge under the new rules)

## C-W1-D5: Prefill, decode and the KV cache, and recording the machine behind every number

Week 1, day 5 · Must · learn 17 min, build 40 min

**Today's goal:** Write `environment()`, which records the machine a result was measured on, and run the baseline on your laptop.

### Before you start

- Branch protection is on, so your PR needs green CI and an approval.
- A's `scripts/hf_baseline.py` PR is open or merged. If it isn't merged yet, check out A's branch to run it: `gh pr checkout <number>`.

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
git switch -c c/w1d5-env
```

You should see:

```
Switched to a new branch 'c/w1d5-env'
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

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/bench/env.py`

Every benchmark result will include this description, so numbers from different machines are never confused.

**1. What it's for** (lines 1–4)

```python
"""Describe the machine a result was measured on. Every benchmark result records this.

Run: python -m folio.bench.env
"""
```

- Run it on its own with `python -m folio.bench.env`: `-m` runs a module inside the package.

**2. Imports** (lines 6–13)

```python
from __future__ import annotations

import json
import platform
import socket

import torch
import transformers
```

- `platform` and `socket` describe the operating system and the computer's name; `torch` and `transformers` report their versions and the GPU.

**3. `environment`: describe this machine** (lines 16–39)

```python
def environment() -> dict[str, str | int | None]:
    """Host, software versions and the accelerator, as JSON-friendly values."""
    info: dict[str, str | int | None] = {
        "host": socket.gethostname(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": "cpu",
        "device_name": platform.processor() or None,
        "gpu_memory_bytes": None,
        "cuda": None,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            device="cuda",
            device_name=props.name,
            gpu_memory_bytes=props.total_memory,
            cuda=torch.version.cuda,
        )
    elif torch.backends.mps.is_available():
        info["device"] = "mps"
    return info
```

- Starts by assuming a CPU, then upgrades the description if a GPU is found.
- `torch.cuda.is_available()` is true on an NVIDIA GPU (Colab's T4). `get_device_properties(0)` gives its name and total memory; `torch.version.cuda` the CUDA version.
- `torch.backends.mps.is_available()` is true on Apple-silicon Macs (Metal Performance Shaders, Apple's GPU interface).
- Every value is a string, a number or `None`, so the whole dictionary can be written as JSON.

**4. Print it** (lines 42–43)

```python
if __name__ == "__main__":
    print(json.dumps(environment(), indent=2))
```

- `indent=2` makes the JSON readable.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/bench/test_env.py`

Checks the keys, that it's valid JSON, and that the device matches the hardware.

**1. The required keys** (lines 1–7)

```python
import json

import torch

from folio.bench.env import environment

REQUIRED = {"host", "platform", "python", "torch", "transformers", "device", "gpu_memory_bytes"}
```

- `REQUIRED <= environment().keys()` checks the required keys are a subset of the keys returned.

**2. Three tests** (lines 10–23)

```python
def test_environment_has_required_keys():
    assert REQUIRED <= environment().keys()


def test_environment_is_json_serializable():
    json.dumps(environment())


def test_device_matches_hardware():
    device = environment()["device"]
    if torch.cuda.is_available():
        assert device == "cuda"
    else:
        assert device in {"cpu", "mps"}
```

- `json.dumps` raises an error if any value isn't JSON-friendly, so calling it is the test.
- The device test works on any machine: CI has no GPU, so there the device must be `cpu`.

**1. Print your machine**



```bash
python -m folio.bench.env
```

You should see:

```
{
  "host": "your-laptop.local",
  ...
  "device": "mps",
  ...
}
```

**2. Run today's tests**



```bash
pytest tests/bench -q
```

You should see:

```
3 passed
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

**4. Run the baseline on your laptop**

A's script from today. Post both results in the team chat: whose laptop is fastest, and why?

```bash
python scripts/hf_baseline.py
python scripts/hf_baseline.py --no-cache
```

### Step 5: Save and share your work (8 min)

**1. Write your notes**

In `notes/c/W1D5.md`: your laptop's TTFT and TPOT with and without the cache, compared with A's and B's.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/bench/env.py
  notes/c/W1D5.md
  tests/bench/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/env.py notes/c/W1D5.md tests/bench
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): describe the machine every result is measured on"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w1d5-env
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): describe the machine every result is measured on (C-W1-D5)" --body "Adds folio/bench/env.py (host, versions, CPU/CUDA/MPS device and GPU memory as JSON) with tests that pass on CI's CPU."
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

Needs: A-W1-D5 (the baseline script (or use the starter))

Unblocks: C-W4-D4 (results JSON embeds environment())

## C-W1-D6: Integration: merge the week, compare laptops, tag v0.1

Week 1, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team. Then tag v0.1.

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

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.1` marks the end of Week 1, so anyone can come back to it with `git switch --detach v0.1`.

```bash
git tag -a v0.1 -m "Week 1 milestone"
git push origin v0.1
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.1 --title "Week 1" --generate-notes
```

### Step 6: Check yourself

**Q: What three things must be true to tag v0.1?**

The HF baseline runs on every laptop, `folio/interfaces.py` is merged, and CI is green on `main`.

**Q: Why does the team agree on `interfaces.py` before anyone builds the engine or the model?**

It's the only place the three tracks meet. With it fixed (and fakes implementing it), each track can build and test in parallel from Week 2 without waiting for the others, and integration becomes swapping a fake for the real implementation.

**Q: What breaks if someone changes a field name in `Sequence` without the other two approving?**

Code in the other tracks that reads that field fails, possibly only at integration time if their tests use their own fakes. That's why CODEOWNERS requires all three reviews on `interfaces.py`.

**Q: Your TPOT is 40 ms. How many tokens per second does one user get, and how many users could a sequential server give 20 tokens/s each?**

1000 / 40 = 25 tokens/s for one user. Sequentially, the server's total is still 25 tokens/s, so just 1 user at 20 tokens/s. Batching is what changes this.

Needs: A-W1-D4 (Week 1 work merged today), B-W1-D4 (Week 1 work merged today), C-W1-D4 (Week 1 work merged today)

Unblocks: C-W2-D1 (Week 2 starts from v0.1)
