"""Week 1 day pages: shared foundations. Code comes from the `reference` branch."""

from common import integration_day  # noqa: F401  (used by the Saturday entries below)

# ---------------------------------------------------------------- shared explainers
U1 = """**What the model actually reads.** A language model can't read letters. It reads a list of integers. A [[tokenizer]] chops text into pieces it has seen often (common words, pieces of rare words, punctuation, single digits) and looks each piece up in a fixed vocabulary of **151,936** entries.

**Real examples from Qwen2.5's tokenizer** (you'll print these yourself today):

| Text | Pieces | Ids |
|---|---|---|
| `Hello, world!` | `Hello` `,` ` world` `!` | 9707, 11, 1879, 0 |
| `unbelievably` | `un` `belie` `vably` | 359, 31798, 88134 |
| `12345678` | one piece per digit | 16 … 23 |
| `hello` vs ` hello` | two different pieces | 14990 vs 23811 |

Three things to notice: the space belongs to the piece (` world`), numbers split digit by digit, and one word can become several tokens.

**Special tokens.** Some ids aren't text. `<|im_start|>` (151644) and `<|im_end|>` (151645) mark the start and end of each chat turn, and `<|endoftext|>` is 151643. The [[chat-template|chat template]] wraps a conversation in these markers plus a default system prompt, so the one-word message `Hello!` becomes **31 tokens**.

**Why Folio cares.** A request's size is its token count. Memory grows by 12,288 bytes per token, the scheduler admits requests by tokens, and every benchmark reports tokens per second."""

U2 = """**Ids become vectors.** The model's first layer is a lookup table with one row per token: shape **[151,936, 896]**. Token id 9707 picks row 9707, a list of 896 numbers. A prompt of T tokens becomes a `[T, 896]` table of numbers. The lookup table alone is 136,134,656 parameters, **27.6% of the whole model**.

**Vectors become scores.** After 24 layers, each position still holds 896 numbers. To predict the next token, the model compares them with every row of the same lookup table, giving **151,936 scores** called [[logits]]. Reusing the table for both ends is called tied embeddings, which is why the checkpoint has no separate `lm_head` weight.

**Scores become probabilities.** [[softmax|Softmax]] turns scores into probabilities: it makes them all positive and makes them add up to 1. Bigger scores win by a lot.

**Temperature.** Dividing the scores by a [[temperature]] T before softmax makes the choice sharper or flatter. For three tokens with scores [2.0, 1.0, 0.1]:

| T | probabilities |
|---|---|
| 1.0 | 0.659, 0.242, 0.099 |
| 0.5 | 0.864, 0.117, 0.019 (sharper) |
| 2.0 | 0.502, 0.304, 0.194 (flatter) |

As T gets close to 0, the model always picks the top token: [[greedy-decoding|greedy decoding]]. Folio's correctness tests use greedy, so the same prompt always gives the same answer."""

U3 = """**The idea.** In "the fluffy blue creature", understanding "creature" is easier if you look back at "fluffy" and "blue". [[attention|Attention]] lets each token look back at earlier tokens and pull in information from the ones that matter.

**Three vectors per token.** Each token's 896 numbers are multiplied by three learned matrices, giving three 64-number vectors ([[query-key-value|Q, K and V]]):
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

**The [[causal-mask|causal mask]].** Token i may only look at tokens 0 to i, because later tokens don't exist yet when it's generated. Setting future scores to −∞ makes softmax give them exactly 0 weight.

**Why this matters for Folio.** A new token needs its own query plus the keys and values of **every earlier token**, and those never change. Keeping them in memory instead of recomputing them is the [[kv-cache|KV cache]]. Fitting many users' KV caches into limited memory is what Folio is about."""

U4 = """**Today's question:** how much memory does one token cost? That number decides how many users Folio can serve at once.

**What gets stored.** When the model reads a token, every layer turns it into a **key** and a **value** for each KV head. Every later token looks back at them, so Folio keeps them in memory instead of recomputing them. That memory is the [[kv-cache|KV cache]].

**Count the numbers for one token:**

| | |
|---|---|
| K and V | × 2 |
| layers | × 24 |
| KV heads | × 2 |
| numbers per head | × 64 |
| **total** | **6,144 numbers** |

At [[fp16|FP16]], each number takes 2 bytes: **12,288 bytes per token**.

**Why only 2 KV heads?** Qwen has 14 query heads, but they share 2 sets of keys and values, 7 query heads each. This is [[gqa|grouped-query attention]] (GQA). Each query head still does its own attention; only K and V are shared, and only K and V are stored. If every head had its own K and V ([[mha|multi-head attention]]), each token would need **86,016 bytes**, 7× more.

**Smaller numbers.** Later you'll store K and V in 8 or 4 bits: 1 byte (INT8) or half a byte (INT4) per number, plus one small 2-byte scale per head per layer, which adds 192 bytes per token:

| Precision | Bytes per token |
|---|---|
| FP16 | 6,144 × 2 = **12,288** |
| INT8 | 6,144 × 1 + 192 = **6,336** |
| INT4 | 6,144 × 0.5 + 192 = **3,264** |

**From bytes to users.** Folio stores the cache in blocks of 16 tokens. Under a 2 GiB cap, 890,982,656 bytes are left for the KV cache: 4,531 FP16 blocks. A user with a 1,024-token conversation needs 64 blocks, so about **70 users** fit. At INT4, about 266 do. That gap is what this project measures."""

U5 = """**Generation is a loop.** The model predicts one token, adds it to the text, and runs again on the longer text, until it produces an [[eos|end-of-sequence]] token or reaches `max_tokens`. That's [[autoregressive|autoregressive]] generation.

**Two phases with very different costs.**
- **[[prefill|Prefill]]** reads the whole prompt in one forward pass and produces the first output token. The time this takes is the time to first token, [[ttft|TTFT]].
- **[[decode|Decode]]** then produces one token per forward pass. The time per token is [[tpot|TPOT]] (time per output token).

**The KV cache.** Without a cache, every decode step recomputes keys and values for the whole text so far: step n redoes n tokens of work. With a [[kv-cache|KV cache]], each layer keeps the keys and values it already computed and adds one row per step, so each step's work stays small. The price is memory: 12,288 bytes per token, so a 2,048-token conversation holds 24 MiB.

**What you'll measure.** Hugging Face's `model.generate()` uses a KV cache by default. Two timings split the work:
- generate **1** token: that's prefill plus one step, our TTFT;
- generate **64** tokens, subtract the first timing, divide by 63: that's TPOT.

On an Apple laptop GPU, TPOT is about 14 ms with the cache and about 61 ms without it, roughly 4× slower.

**Why Folio exists.** `generate()` serves one request at a time. Folio's job is to serve many at once: running their decode steps together and fitting all their KV caches into a fixed amount of memory."""

TOOLS = [
    {"title": "Install the tools (once per laptop)",
     "cmd": "brew install git gh uv",
     "cmd_windows": "winget install --id Git.Git -e\nwinget install --id GitHub.cli -e\n"
                    "winget install --id astral-sh.uv -e\nwinget install --id Microsoft.VCRedist.2015+.x64 -e\n"
                    "setx PYTHONUTF8 1",
     "shell_windows": "PowerShell",
     "explain": "Git, the GitHub CLI (`gh`) and [uv](https://docs.astral.sh/uv/), a fast Python installer. Skip any you "
                "already have. The Mac command needs [Homebrew](https://brew.sh). On Windows, the fourth line installs "
                "the Microsoft C++ libraries PyTorch needs, and the last makes Python read and write files as UTF-8, "
                "as it does on a Mac. This is the only step that uses PowerShell."},
    {"title": "Windows only: use Git Bash as your terminal",
     "explain": "Git Bash comes with Git and runs the same commands as a Mac terminal, so every page works for all "
                "three of you. Close and reopen VS Code, then: **Command Palette → Terminal: Select Default Profile → "
                "Git Bash**, and open a new terminal. In Settings, search for `files.eol` and choose `\\n`, so new "
                "files get the same line endings as on a Mac. Use Git Bash for every command from here on."},
    {"title": "Log in to GitHub (once per laptop)", "cmd": "gh auth login",
     "explain": "Choose GitHub.com, HTTPS and **Login with a web browser**. This lets `git push` and `gh pr create` "
                "work from your terminal."},
]
CLONE = TOOLS + [
    {"title": "Clone the repository", "cmd": "git clone https://github.com/sdukea/folio.git\ncd folio",
     "explain": "Downloads the project and moves into its folder. In VS Code you can also use **Command Palette → Git: Clone**.",
     "expect": "Cloning into 'folio'..."},
    {"title": "Tell Git who you are (once per laptop)",
     "cmd": 'git config --global user.name "Your Name"\ngit config --global user.email "you@example.com"',
     "explain": "Every commit records an author. Use the email of your GitHub account, so GitHub links commits to you."},
]


def branch_cmd(branch: str) -> dict:
    return {"title": "Create today's branch", "cmd": f"git switch -c {branch}",
            "explain": "Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.",
            "expect": f"Switched to a new branch '{branch}'"}


EARLY_ENV = {
    "title": "Create a Python environment",
    "cmd": "uv venv --python 3.12 .venv\nsource .venv/bin/activate\nuv pip install torch transformers numpy pyarrow",
    "explain": "Makes a private Python 3.12 environment in `.venv` and installs what today's script needs. "
               "`activate` applies to one terminal: run that line again in every new one. From tomorrow, C's `pyproject.toml` "
               "installs everything with one command.",
    "expect": "Installed ... packages",
}
DOWNLOAD = {
    "title": "Download the data and tokenizer",
    "cmd": "bash scripts/download_data.sh\npython scripts/preprocess_data.py",
    "explain": "Fetches the datasets and Qwen's tokenizer files into `data/` and `models/` (both are gitignored, "
               "so they're never committed), then prepares them. It's resumable: if it stops, run it again.",
    "expect": "Done. Next: python scripts/preprocess_data.py",
}
INSTALL = {
    "title": "Install the project",
    "cmd": 'source .venv/bin/activate\nuv pip install -e ".[dev]"',
    "explain": "Installs Folio and its tools from `pyproject.toml`. `-e` (editable) means your code changes take "
               "effect without reinstalling. The `activate` line is needed in every new terminal. Run the install again whenever `pyproject.toml` changes.",
    "expect": "Installed ... packages",
}
CI_CHECKS = {
    "title": "Run every check CI runs",
    "cmd": "pytest -q\nruff check .\nruff format --check .",
    "explain": "The whole test suite, the linter and the format check. If `ruff format --check` complains, "
               "run `ruff format .` and it fixes the formatting for you.",
    "expect": "... passed\nAll checks passed!\n... files already formatted",
}

DAYS = [
    # ============================================================ DAY 1
    {
        "id": "C-W1-D1", "title": "Tokens, and the project skeleton everyone builds on",
        "branch": "c/w1d1-skeleton", "time": {"learn_min": 23, "build_min": 35},
        "goal": "Create `pyproject.toml`, the `folio` package folders and a first test, so A and B can install the project tomorrow.",
        "before": ["Nothing to wait for: today you lay the foundation the other two tracks build on."],
        "start": CLONE + [branch_cmd("c/w1d1-skeleton")],
        "understand": U1, "understand_min": 8, "read": "reuse",
        "code_min": 15, "test_min": 12, "ship_min": 8,
        "code_prep": [{"title": "Create the package folders", "cmd":
                       "mkdir -p folio/model folio/cache folio/engine folio/server folio/bench folio/utils tests\n"
                       "touch folio/model/__init__.py folio/cache/__init__.py folio/engine/__init__.py\n"
                       "touch folio/server/__init__.py folio/bench/__init__.py folio/utils/__init__.py",
                       "explain": "One folder per part of Folio: the model (Track A), the KV cache, the engine (Track B), the HTTP server, benchmarks (Track C) and shared helpers. "
                                  "An empty `__init__.py` makes a folder a Python package, so `import folio.engine` works."}],
        "code_run": [INSTALL],
        "files": {
            "pyproject.toml": {"purpose": "The project's settings file: its name, version and the packages it depends on. `uv pip install` reads it.", "chunks": [
                ("[build-system]", None, "How to build the package", [
                    "Tells Python's installer to use **hatchling** to turn the folder into an installable package. You never call it yourself."]),
                ("[project]", None, "The project and its dependencies", [
                    "`name` and `version` identify the package. `requires-python` refuses Python older than 3.11.",
                    "`dependencies` are installed with the project: PyTorch, Hugging Face `transformers`, readers for model and data files, NumPy, and the web server pieces (FastAPI, uvicorn, httpx) Track C uses from Week 2.",
                    "**`transformers` is pinned** to one exact version with `==`. Track A compares its own model against Hugging Face's output, so everyone must have the same Hugging Face. Use the version you get when you install: check with `uv pip show transformers` and write that number here."]),
                ("[project.optional-dependencies]", None, "Developer tools", [
                    "`dev` tools are installed only when you ask for `.[dev]`: pytest (tests), pytest-asyncio (tests for async code in Week 3), ruff (linting and formatting), hypothesis (property tests) and jsonschema."]),
                ("[tool.hatch.build.targets.wheel]", None, "Which folder is the package", [
                    "Says the code lives in the `folio/` folder."]),
            ]},
            "folio/__init__.py": {"purpose": "Runs when anyone writes `import folio`. It holds the version number.", "chunks": [
                (None, None, "The whole file", [
                    "The docstring describes the package.",
                    "`__version__` is the standard place for a package's version. The smoke test checks it."]),
            ]},
            "folio/bench/__init__.py": {"hidden": True}, "folio/cache/__init__.py": {"hidden": True},
            "folio/engine/__init__.py": {"hidden": True}, "folio/model/__init__.py": {"hidden": True},
            "folio/server/__init__.py": {"hidden": True}, "folio/utils/__init__.py": {"hidden": True},
            "tests/test_smoke.py": {"step": "test", "purpose": "The smallest possible test: can Python import the package? CI needs at least one test, or pytest reports an error.", "chunks": [
                (None, None, "The whole file", [
                    "pytest runs every function whose name starts with `test_` in files named `test_*.py`.",
                    "`assert` fails the test if the condition is false. If the import itself fails, the test fails too, which is the point: it proves the package installs."]),
            ]},
        },
        "test_run": [{"title": "Run the test", "cmd": "pytest -q", "explain": "Runs every test in `tests/`. `-q` keeps the output short.", "expect": ".   [100%]\n1 passed"},
                     {"title": "Import it by hand", "cmd": 'python -c "import folio; print(folio.__version__)"', "explain": "The same check, without pytest.", "expect": "0.1.0"}],
        "notes": "write down the exact `transformers` version you pinned, and one surprise from today's tokenizer reading.",
        "pr_body": "Adds pyproject.toml (transformers pinned), the folio package folders and a smoke test. A and B: please review quickly, your work installs from this.",
        "after": "A and B depend on this PR: ask them to review it today. When CI is set up tomorrow, every PR will also need green checks.",
        "check": "reuse",
    },
    {
        "id": "A-W1-D1", "title": "Tokens: what the model actually reads",
        "branch": "a/w1d1-tokenizer", "time": {"learn_min": 23, "build_min": 30},
        "goal": "Write a script that shows how Qwen's tokenizer splits text into ids, and how much the chat template adds.",
        "before": ["Nothing from the other tracks today. C's `pyproject.toml` lands today; until then you install packages by hand."],
        "start": CLONE + [branch_cmd("a/w1d1-tokenizer")],
        "understand": U1, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 6, "ship_min": 6,
        "code_prep": [EARLY_ENV, DOWNLOAD],
        "files": {"scripts/explore_tokenizer.py": {"purpose": "A script you run, not part of the engine. It prints how text turns into tokens.", "chunks": [
            ('"""', '="""', "What the script is for", ["The docstring says what the script does and how to run it."]),
            ("from transformers", None, "Imports and settings", [
                "`AutoTokenizer` loads the right tokenizer for any model folder.",
                "`MODEL` points at the folder the download script filled. It's a local path, so nothing is downloaded again.",
                "`SAMPLES` are six texts chosen to show the surprises: punctuation, a rare word, digits, a leading space, and French."]),
            ("def show(", None, "`show`: one text, step by step", [
                "`tok.encode(text, add_special_tokens=False)` turns text into a list of ids, without adding chat markers.",
                "`convert_ids_to_tokens` shows the piece of text behind each id. `Ġ` is how the tokenizer writes a leading space.",
                "`{text!r:32}` prints the text with quotes, padded to 32 characters so the columns line up.",
                "The `assert` checks that decoding the ids gives back exactly the original text. If it didn't, the tokenizer would be losing information."]),
            ("def main(", None, "`main`: run everything", [
                "`len(tok)` is the vocabulary size including special tokens: 151,665 entries actually defined. The model's table has 151,936 rows; the extra rows are unused padding.",
                "The first loop prints all six samples.",
                "`convert_tokens_to_ids` looks up the three special markers: 151643, 151644, 151645.",
                "`apply_chat_template` wraps a message the way the model was trained to see it. `add_generation_prompt=True` adds the `<|im_start|>assistant` line that tells the model it's its turn.",
                "The last line compares 2 tokens for `Hello!` with 31 tokens once the template and default system prompt are added."]),
            ('if __name__ == "__main__":', None, "Run `main` only when executed", [
                "This line runs `main()` when you start the file with `python`, but not when another file imports it."]),
        ]}},
        "test_run": [{"title": "Run the script", "cmd": "python scripts/explore_tokenizer.py",
                      "explain": "No pytest today: the script checks itself with `assert`. Compare the ids with the table in Step 1.",
                      "expect": "'Hello, world!'   4 tokens  ids=[9707, 11, 1879, 0]\n...\n  <|im_start|>    id 151644\n...\n'Hello!' alone is 2 tokens; with the chat template it is 31 tokens."}],
        "notes": "three things about tokenization that surprised you, and the chat-template overhead you measured.",
        "pr_body": "Adds scripts/explore_tokenizer.py: prints ids and pieces for six samples, the special-token ids and the chat-template overhead (2 vs 31 tokens).",
        "after": "There's no CI yet, so just wait for your reviewer's approval, then **Squash and merge**.",
        "check": "reuse",
    },
    {
        "id": "B-W1-D1", "title": "Tokens: how big real requests are",
        "branch": "b/w1d1-request-sizes", "time": {"learn_min": 23, "build_min": 30},
        "goal": "Measure how many tokens real chat requests use, and how much KV-cache memory each one needs.",
        "before": ["Nothing from the other tracks today."],
        "start": CLONE + [branch_cmd("b/w1d1-request-sizes")],
        "understand": U1, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 6, "ship_min": 6,
        "code_prep": [EARLY_ENV, DOWNLOAD],
        "files": {"scripts/request_sizes.py": {"purpose": "Reads a real trace of chat requests from Microsoft Azure and prints their sizes and memory cost.", "chunks": [
            ('"""', '="""', "What the script is for", ["The docstring names the input file. `preprocess_data.py` created it from the Azure trace you downloaded."]),
            ("import numpy", None, "Imports and constants", [
                "NumPy does the statistics; `pyarrow.parquet` reads `.parquet` files, a compact table format.",
                "`BYTES_PER_TOKEN` is the KV-cache cost of one token: 2 × 24 × 2 × 64 × 2 = 12,288 bytes. Track A turns this formula into a tested function on Thursday.",
                "`MIB` and `GIB` are 2²⁰ and 2³⁰ bytes, for printing sizes."]),
            ("def kv_bytes(", None, "`kv_bytes`: tokens to bytes", [
                "Memory grows linearly with tokens: a request with n tokens needs n × 12,288 bytes. `kv_bytes(2048)` is 25,165,824 bytes, exactly 24 MiB."]),
            ("def main(", None, "`main`: read the trace and print percentiles", [
                "`pq.read_table` loads the file; `.column(...)` picks one column; `np.asarray` turns it into a NumPy array.",
                "`context_tokens` is the prompt length, `generated_tokens` the answer length. Their sum is what the KV cache must hold at the end.",
                "`np.percentile(total, 50)` is the median (p50): half the requests are smaller. p99 means only 1 in 100 is bigger. Servers plan for the big ones, not the average.",
                "Percentiles don't add up: the p50 total (1,412) isn't p50 prompt + p50 output (1,020 + 129), because the median prompt and the median answer come from different requests.",
                "`GIB // kv` is how many requests of that size fit in 1 GiB of KV cache."]),
            ('if __name__ == "__main__":', None, "Run `main` only when executed", ["Runs `main()` when you start the file with `python`."]),
        ]}},
        "test_run": [{"title": "Run the script", "cmd": "python scripts/request_sizes.py",
                      "explain": "Prints three rows: the median, p90 and p99 request.",
                      "expect": "19,366 requests in data/processed/azure_conv.parquet\n\n        prompt  output   total     KV cache  fit in 1 GiB\np50      1,020     129   1,412     16.5 MiB            61\np90      2,734     424   2,819     33.0 MiB            30\np99      4,142     601   4,259     49.9 MiB            20"},
                     {"title": "Check the function by hand", "cmd": 'python -c "import sys; sys.path.insert(0, \'scripts\'); from request_sizes import kv_bytes; print(kv_bytes(1), kv_bytes(2048))"',
                      "explain": "One token is 12,288 bytes; 2,048 tokens are exactly 24 MiB.", "expect": "12288 25165824"}],
        "notes": "how many median requests fit in 1 GiB of FP16 KV cache, and how many p99 requests. What does that mean for a server with limited memory?",
        "pr_body": "Adds scripts/request_sizes.py: p50/p90/p99 request sizes from the Azure conversation trace and their FP16 KV-cache bytes (61 median or 20 p99 requests per GiB).",
        "after": "There's no CI yet, so wait for your reviewer's approval, then **Squash and merge**. Data files are gitignored, so `git status` shows only your script.",
        "check": "reuse",
    },
]

DAYS += [
    # ============================================================ DAY 2
    {
        "id": "C-W1-D2", "title": "Embeddings and logits, and CI that checks every pull request",
        "branch": "c/w1d2-ci", "time": {"learn_min": 22, "build_min": 36},
        "goal": "Add lint and test settings to `pyproject.toml` and a GitHub Actions workflow, so every PR is checked automatically.",
        "before": ["Your Day 1 PR (`pyproject.toml` and the package) is merged."],
        "understand": U2, "understand_min": 8, "read": "reuse",
        "code_min": 16, "test_min": 12, "ship_min": 8,
        "code_prep": [INSTALL],
        "files": {
            "pyproject.toml": {"purpose": "You add three sections at the end: ruff's settings, which lint rules to use, and pytest's settings.", "chunks": [
                ("[tool.ruff]", None, "ruff: line length and Python version", [
                    "**ruff** is two tools in one: a linter (`ruff check` finds likely bugs and style problems) and a formatter (`ruff format` rewrites code into one consistent style).",
                    "`line-length = 100`: lines longer than 100 characters are an error.",
                    "`target-version` lets ruff suggest modern syntax that works on Python 3.11.",
                    "`extend-exclude = [\"roadmap\"]` skips the roadmap website's own scripts. They aren't project code, and without this line CI would fail on them today."]),
                ("[tool.ruff.lint]", None, "Which lint rules", [
                    "`E` = style errors such as long lines, `F` = real mistakes such as unused imports or undefined names, `I` = import order, `B` = common bug patterns, `UP` = old syntax with a modern replacement."]),
                ("[tool.pytest.ini_options]", None, "pytest: where tests live, and markers", [
                    "`testpaths` tells pytest to look in `tests/`. `-ra` prints a short reason for every skipped test.",
                    "`asyncio_default_fixture_loop_scope` silences a warning from pytest-asyncio.",
                    "**Markers** are labels you put on tests with `@pytest.mark.model`. They decide where a test runs: `model` tests need the real 988 MB weights, `slow` ones take more than about 10 seconds, `gpu` ones need an NVIDIA GPU. CI skips `model` and `slow` tests."]),
            ]},
            ".github/workflows/ci.yml": {"purpose": "A GitHub Actions workflow: GitHub runs it on its own machines for every push to `main` and every pull request.", "chunks": [
                ("name: ci", None, "When it runs", [
                    "`name: ci` is what shows on the PR's Checks tab.",
                    "`on:` lists the triggers: pushes to `main`, and every pull request."]),
                ("jobs:", "run: ruff format --check .", "Job 1: lint", [
                    "A **job** runs on a fresh Ubuntu machine. `name: lint` must match the name the branch protection rule requires (Thursday's script).",
                    "Each **step** either uses a ready-made action (`uses:`) or runs a command (`run:`). `actions/checkout` downloads your code; `actions/setup-python` installs Python 3.12.",
                    "Then it installs ruff and runs the same two checks you run locally."]),
                ("  test:", None, "Job 2: unit tests", [
                    "Runs in parallel with `lint`, on its own machine.",
                    "`cache: pip` reuses downloaded packages between runs, so CI gets faster after the first time.",
                    "`--extra-index-url .../whl/cpu` installs the CPU-only build of PyTorch (about 200 MB instead of 2 GB). CI machines have no GPU anyway.",
                    "`pytest -m \"not model and not slow\"` runs every test except those marked `model` or `slow`."]),
            ]},
        },
        "test_run": [CI_CHECKS,
                     {"title": "Check the markers are registered", "cmd": "pytest --markers | head -3", "explain": "Your three markers should be listed first.",
                      "expect": "@pytest.mark.model: needs the real Qwen2.5-0.5B weights ...\n@pytest.mark.slow: takes more than ~10 seconds\n@pytest.mark.gpu: needs a CUDA GPU"},
                     {"title": "Run what CI runs", "cmd": 'pytest -m "not model and not slow" -q', "explain": "Exactly CI's test command.", "expect": "1 passed"}],
        "notes": "what each of the two CI jobs does, and what you'd check first if one turns red.",
        "pr_body": "Adds ruff and pytest settings (with model/slow/gpu markers) and .github/workflows/ci.yml with lint and unit-test jobs.",
        "after": "Open the PR's **Checks** tab: both `ci / lint` and `ci / unit tests` should turn green within a few minutes. If one fails, click it and read the log. Then wait for approval and **Squash and merge**.",
        "check": "reuse",
    },
    {
        "id": "A-W1-D2", "title": "Embeddings and logits: what's inside the checkpoint",
        "branch": "a/w1d2-checkpoint", "time": {"learn_min": 22, "build_min": 36},
        "goal": "List every tensor in Qwen's weight file, count its 494 million parameters, and pin those facts in a test.",
        "before": ["C's Day 1 PR is merged, so the project installs with one command.",
                   "The full weights are downloaded: `bash scripts/download_data.sh --model` (988 MB, resumable)."],
        "understand": U2, "understand_min": 8, "read": "reuse",
        "code_min": 20, "test_min": 10, "ship_min": 6,
        "code_prep": [INSTALL],
        "files": {
            "scripts/inspect_model.py": {"purpose": "Prints the model's settings and the name and shape of every tensor in the weight file.", "chunks": [
                ('"""', '="""', "What the script is for", ["Reading only the file's header is instant, even though the file is 988 MB."]),
                ("from __future__", None, "Imports and settings", [
                    "`safe_open` opens a `.safetensors` file. The format starts with a small header listing every tensor's name, shape and position, followed by the raw numbers.",
                    "`CONFIG_FIELDS` are the eight settings from `config.json` that every later week uses."]),
                ("def tensor_shapes(", None, "`tensor_shapes`: names and shapes, without loading", [
                    "`with safe_open(...) as f:` opens the file and closes it automatically at the end of the block.",
                    "`f.keys()` lists all tensor names. `f.get_slice(name).get_shape()` reads a tensor's shape from the header without loading its numbers.",
                    "Returns a dictionary such as `{\"model.embed_tokens.weight\": [151936, 896], ...}`."]),
                ("def main(", None, "`main`: print the settings, layer 0 and the totals", [
                    "`json.loads(... read_text())` reads `config.json` into a dictionary.",
                    "All 24 layers have the same 12 tensors, so printing layer 0 shows the shape of every layer. `removeprefix` trims the long name prefix.",
                    "`math.prod([151936, 896])` multiplies the dimensions: that's a tensor's parameter count. The sum over all 290 tensors is the model size.",
                    "`{embed / total:.1%}` prints a fraction as a percentage with one decimal: 27.6%.",
                    "The last line checks for `lm_head.weight`. It's absent because the output layer reuses the embedding table."]),
                ('if __name__ == "__main__":', None, "Run `main` only when executed", ["Lets the test import `tensor_shapes` without printing everything."]),
            ]},
            "tests/model/test_checkpoint.py": {"step": "test", "purpose": "Pins the checkpoint facts every later week relies on. Marked `model`, because it needs the real file.", "chunks": [
                ('"""', None, "Imports, and reusing the script's function", [
                    "`scripts/` isn't a package, so `sys.path.insert(0, ...)` lets the test import from it. `Path(__file__).parents[2]` is the project folder: two levels up from `tests/model/`.",
                    "`# noqa: E402` tells ruff the import below other code is on purpose.",
                    "`pytestmark = pytest.mark.model` marks **every** test in this file as a `model` test, so CI skips them."]),
                ("@pytest.fixture", None, "A fixture that loads the shapes once", [
                    "A **fixture** is a function pytest runs to prepare something; a test asks for it by naming it as a parameter (`shapes`).",
                    "`scope=\"module\"` runs it once for the whole file instead of once per test.",
                    "If the weights aren't downloaded, `pytest.skip` skips the tests with a message instead of failing."]),
                ("def test_tensor_count(", None, "The four facts", [
                    "290 tensors: 24 layers × 12, plus the embedding table and the final norm.",
                    "Key shapes: queries are 896 wide (14 heads × 64), keys only 128 (2 heads × 64). That difference is grouped-query attention, coming on Thursday.",
                    "The total is exactly 494,032,768, and there's no `lm_head.weight`."]),
            ]},
        },
        "test_run": [{"title": "Run the script", "cmd": "python scripts/inspect_model.py",
                      "explain": "Check the layer-0 shapes and the total against Step 1.",
                      "expect": "290 tensors. Layer 0:\n  input_layernorm.weight           [896]\n  ...\n  self_attn.k_proj.weight          [128, 896]\n  ...\ntotal parameters: 494,032,768\nembedding table:  136,134,656 (27.6% of the model)\nlm_head.weight present: False"},
                     {"title": "Run the model tests", "cmd": "pytest -q -m model", "explain": "`-m model` runs only tests marked `model`.", "expect": "4 passed"},
                     CI_CHECKS],
        "notes": "the model's eight key settings, and why there's no `lm_head.weight` in the checkpoint.",
        "pr_body": "Adds scripts/inspect_model.py (config, layer-0 shapes, 494,032,768 parameters, tied embeddings) and a model-marked test pinning them.",
        "check": "reuse",
    },
    {
        "id": "B-W1-D2", "title": "Sampling parameters: the knobs every request carries",
        "branch": "b/w1d2-sampling-params", "time": {"learn_min": 22, "build_min": 36},
        "goal": "Start `folio/interfaces.py`, the file all three tracks share, with `SamplingParams` and `SequenceStatus`.",
        "before": ["C's Day 1 PR is merged, so the project installs with one command."],
        "understand": U2, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 12, "ship_min": 6,
        "code_prep": [INSTALL],
        "files": {
            "folio/interfaces.py": {"purpose": "The contract between the three tracks: the shapes of the objects they pass to each other. Today: what a request asks for, and the states it can be in.", "chunks": [
                ('"""', '="""', "Why this file is special", ["Every track imports it, so changing it can break someone else's code. That's why any change needs all three developers' approval."]),
                ("from __future__", None, "Imports", [
                    "`enum` makes a fixed set of named values. `dataclass` writes the boring parts of a class for you (the constructor, printing, comparing)."]),
                ("@dataclass(frozen=True)", "seed: int | None = None", "`SamplingParams`: the fields", [
                    "`@dataclass` turns the annotated fields into constructor arguments: `SamplingParams(temperature=0.7)`.",
                    "`frozen=True` makes objects read-only after creation. A request's settings shouldn't change halfway through generation.",
                    "The defaults mirror OpenAI's API: temperature 1.0, nucleus sampling and top-k off, up to 256 new tokens, no stop strings, no fixed random seed. `-1` and `1.0` mean \"off\".",
                    "`stop` is a **tuple**, not a list, because frozen objects should only hold values that can't be changed."]),
                ("def __post_init__(", None, "Rejecting bad values", [
                    "A dataclass calls `__post_init__` right after setting the fields. It's the place to validate.",
                    "Each `if` rejects one impossible value with a `ValueError` and a message saying what was wrong. Track C turns these into HTTP 400 errors in Week 2.",
                    "`not 0 < self.top_p <= 1` is a chained comparison: top_p must be above 0 and at most 1."]),
                ("@property", None, "`is_greedy`", [
                    "`@property` lets you write `params.is_greedy` without brackets, like a field, though it's computed.",
                    "Temperature 0 means always picking the most likely token: greedy decoding."]),
                ("class SequenceStatus", None, "`SequenceStatus`: the six states of a request", [
                    "`enum.auto()` gives each member a unique value; only the names matter.",
                    "A request starts `WAITING`, runs (`RUNNING`), may be paused to free memory (`PREEMPTED`, Week 7), and ends in one of three ways: stopped naturally, hit `max_tokens`, or aborted.",
                    "`is_finished` uses the naming convention: every final state starts with `FINISHED_`."]),
            ]},
            "tests/test_interfaces.py": {"step": "test", "purpose": "Checks the defaults, the validation and the enum.", "chunks": [
                ("import dataclasses", None, "Imports", ["`dataclasses` is imported for its `FrozenInstanceError`."]),
                ("def test_sampling_defaults(", None, "The defaults", ["Comparing a tuple of four fields checks them all in one line."]),
                ("@pytest.mark.parametrize(", None, "Every invalid value, in one test", [
                    "`@pytest.mark.parametrize` runs the same test once per item in the list: six bad values, six test runs.",
                    "`SamplingParams(**bad)` unpacks the dictionary into keyword arguments, so `{\"top_p\": 0}` becomes `SamplingParams(top_p=0)`."]),
                ("def test_sampling_params_are_frozen(", None, "Frozen really means frozen", ["Assigning to a field must raise `FrozenInstanceError`."]),
                ("def test_status_finished(", None, "Exactly three finished states", [
                    "A **set comprehension** collects every status whose `is_finished` is true, then compares it with the expected set. Order doesn't matter in a set."]),
            ]},
        },
        "test_run": [{"title": "Run today's tests", "cmd": "pytest tests/test_interfaces.py -q", "explain": "The parametrized test counts as six.", "expect": "9 passed"}, CI_CHECKS],
        "notes": "why `SamplingParams` is frozen, and which status a request is in while it waits for memory.",
        "pr_body": "Starts folio/interfaces.py with SamplingParams (validated, frozen) and SequenceStatus (six states, is_finished), with tests.",
        "check": "reuse",
    },
    # ============================================================ DAY 3
    {
        "id": "C-W1-D3", "title": "Attention, and the team's editor and GitHub setup",
        "branch": "c/w1d3-repo-setup", "time": {"learn_min": 22, "build_min": 36},
        "goal": "Add shared VS Code settings, PR and issue templates, CODEOWNERS and a short CONTRIBUTING guide.",
        "before": ["Your CI PR is merged and green."],
        "understand": U3, "understand_min": 8, "read": "reuse",
        "code_min": 24, "test_min": 4, "ship_min": 8,
        "code_prep": [{"title": "Create the folders", "cmd": "mkdir -p .vscode .github/ISSUE_TEMPLATE", "explain": "Folders starting with a dot are hidden by default in Finder, but VS Code shows them."}],
        "files": {
            ".vscode/settings.json": {"purpose": "Editor settings everyone shares, so code is formatted the same way on every laptop.", "chunks": [
                (None, None, "The whole file", [
                    "For Python files, ruff is the formatter, and VS Code formats on every save and sorts imports. You'll never hand-format code.",
                    "The two `python.testing` lines turn on VS Code's test panel for the `tests/` folder.",
                    "`defaultInterpreterPath` points VS Code at the project's `.venv`, so it finds the installed packages. On Windows that path is different: run **Command Palette → Python: Select Interpreter** once and pick `.venv`."]),
            ]},
            ".vscode/extensions.json": {"purpose": "Recommended extensions: VS Code offers to install them when someone opens the project.", "chunks": [
                (None, None, "The whole file", ["Python and Pylance (language support), Ruff, Jupyter (notebooks for Colab work), GitLens (who changed what), GitHub Pull Requests (review in the editor) and TOML support."]),
            ]},
            ".github/pull_request_template.md": {"purpose": "GitHub pre-fills every new PR's description with this.", "chunks": [
                (None, None, "The whole file", [
                    "Four short headings keep PRs easy to review: what changed, why, how it was tested, and numbers if performance changed.",
                    "`Closes #N` in a PR closes issue N automatically when the PR merges.",
                    "`<!-- ... -->` are comments: visible while editing, hidden on the page."]),
            ]},
            ".github/ISSUE_TEMPLATE/task.md": {"purpose": "A template for a day's task, offered when someone clicks **New issue**.", "chunks": [
                (None, None, "The whole file", ["The block between `---` lines is settings: the template's name and description. The rest is the issue's starting text, with checkboxes."]),
            ]},
            ".github/ISSUE_TEMPLATE/bug.md": {"purpose": "A template for bug reports.", "chunks": [
                (None, None, "The whole file", ["It adds the `bug` label automatically and asks for the four things anyone fixing a bug needs: what happened, what was expected, how to reproduce it, and on which commit and machine."]),
            ]},
            ".github/CODEOWNERS": {"purpose": "Says who owns which folder. GitHub automatically asks the owner to review any PR that changes their files.", "chunks": [
                (None, None, "The whole file", [
                    "Each line is a path pattern followed by owners. A trailing `/` means a whole folder.",
                    "**Replace `@dev-a`, `@dev-b` and `@dev-c` with your team's real GitHub usernames.** GitHub shows an error on the file's page if a username doesn't exist.",
                    "`interfaces.py` lists all three developers: a change to the shared contract needs everyone."]),
            ]},
            "CONTRIBUTING.md": {"purpose": "One page explaining how to set up and how to work, for teammates and anyone who finds the repo.", "chunks": [
                ("# Contributing", None, "Setup", ["The four commands a new laptop needs. The `bash` code fence makes GitHub show them as a copyable block. In Git Bash on Windows, the second line is `source .venv/Scripts/activate`."]),
                ("## Every day", None, "The daily flow", ["The same branch, check, commit, PR, merge loop every day card walks you through."]),
                ("## Tests", None, "Where tests run", ["What each marker means, matching yesterday's settings."]),
                ("## Data", None, "Data", ["Reminds everyone that data and weights are downloaded by script and never committed."]),
            ]},
        },
        "test_run": [{"title": "Check the JSON files are valid", "cmd": 'python -m json.tool .vscode/settings.json > /dev/null && python -m json.tool .vscode/extensions.json > /dev/null && echo ok',
                      "explain": "A missing comma would make VS Code silently ignore the file.", "expect": "ok"}],
        "notes": "how CODEOWNERS and branch protection work together to require the right reviewer.",
        "pr_body": "Adds shared VS Code settings and recommended extensions, a PR template, task and bug issue templates, CODEOWNERS and CONTRIBUTING.md.",
        "after": "When you open the PR, check the description is pre-filled from the template. After merging, open `.github/CODEOWNERS` on GitHub: it should show no errors.",
        "check": "reuse",
    },
    {
        "id": "A-W1-D3", "title": "Attention, written out by hand",
        "branch": "a/w1d3-reference-attention", "time": {"learn_min": 22, "build_min": 36},
        "goal": "Write single-head causal attention in a few readable lines, prove it matches PyTorch's, and map every tensor of a layer.",
        "before": ["C's CI PR is merged, so your PR will be checked automatically."],
        "understand": U3, "understand_min": 8, "read": "reuse",
        "code_min": 14, "test_min": 14, "ship_min": 8,
        "files": {
            "folio/model/reference.py": {"purpose": "Slow but readable versions of key calculations. Later, fast code is tested against them.", "chunks": [
                ('"""', None, "Imports", ["`math.sqrt` for the scaling; `torch` for tensors."]),
                ("def causal_attention(", '="""', "The signature", [
                    "Takes three tensors of shape `[T, d]`: T tokens, d numbers each (64 for one Qwen head). Returns the same shape.",
                    "The docstring warns it's slow: it builds the full T × T score matrix."]),
                ("seq_len, head_dim = q.shape", None, "The four steps", [
                    "`q.shape` unpacks into the number of tokens and the head width.",
                    "`q @ k.T` multiplies every query with every key: entry (i, j) says how well token i's question matches token j's offer. Dividing by √64 = 8 keeps the numbers in a range where softmax works well.",
                    "`torch.triu(..., diagonal=1)` builds a T × T grid that's `True` strictly above the diagonal, the future. `masked_fill` writes −∞ there.",
                    "`torch.softmax(..., dim=-1)` turns each row into weights that add up to 1. e^(−∞) is 0, so the future gets exactly zero weight.",
                    "`weights @ v` mixes the value vectors using those weights."]),
            ]},
            "tests/model/test_reference_attention.py": {"step": "test", "purpose": "Three tests: it matches PyTorch, the first token only sees itself, and the future really doesn't matter.", "chunks": [
                ("import torch", None, "Imports and random inputs", [
                    "`F.scaled_dot_product_attention` is PyTorch's built-in, fast attention: our answer key.",
                    "`random_qkv` makes three random `[5, 64]` tensors. The `Generator` with a fixed seed makes the numbers the same on every run, so a failure can be reproduced."]),
                ("def test_matches_pytorch_sdpa(", None, "Matches PyTorch", [
                    "PyTorch's version expects `[batch, heads, T, d]`; `q[None, None]` adds those two dimensions of size 1, and `[0, 0]` removes them from the result.",
                    "`assert_close` allows tiny floating-point differences (1e-5). Two correct implementations can round slightly differently."]),
                ("def test_first_token_sees_only_itself(", None, "Token 0 sees only itself", ["Row 0 has one allowed position, so its weight is 1.0 and the output is exactly `v[0]`."]),
                ("def test_future_tokens_do_not_matter(", None, "The future doesn't leak", [
                    "Changing token 4's key and value must leave rows 0 to 3 **exactly** equal (`torch.equal`, no tolerance). If the mask had a bug, earlier rows would change.",
                    "The last line checks the opposite: row 4 does change, so the test can't pass by accident."]),
            ]},
            "docs/model-map.md": {"purpose": "A table of every tensor in one layer and what it does. You'll refer to it for the next three weeks.", "chunks": [
                ("# Qwen2.5", None, "The 12 tensors of a layer", [
                    "The shapes come from yesterday's script. They're `[out, in]` because that's how PyTorch's `nn.Linear` stores weights.",
                    "Q's weight is `[896, 896]` (14 heads × 64), but K's and V's are `[128, 896]` (2 heads × 64): grouped-query attention, which Thursday explains."]),
                ("Outside the layers:", None, "The two tensors outside the layers", ["The embedding table and the final norm. The note on `lm_head` explains why there are only 290 tensors."]),
            ]},
        },
        "test_run": [{"title": "Run today's tests", "cmd": "pytest tests/model/test_reference_attention.py -q",
                      "explain": "These aren't marked `model`: they use random numbers, not the real weights, so CI runs them too.", "expect": "3 passed"}, CI_CHECKS],
        "notes": "the four lines of causal attention in your own words, and why the scores are divided by 8.",
        "pr_body": "Adds a readable reference causal_attention (matches PyTorch SDPA to 1e-5, mask verified) and docs/model-map.md for layer 0's 12 tensors.",
        "check": "reuse",
    },
    {
        "id": "B-W1-D3", "title": "The Sequence: one request inside the engine",
        "branch": "b/w1d3-sequence", "time": {"learn_min": 22, "build_min": 36},
        "goal": "Add the `Sequence` class every track uses, and draw the request lifecycle in `docs/design.md`.",
        "before": ["Your `interfaces.py` PR from yesterday is merged."],
        "understand": U3, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 10, "ship_min": 8,
        "files": {
            "folio/interfaces.py": {"purpose": "You add `Sequence` at the end, and two imports at the top.", "chunks": [
                ("import enum", "from dataclasses import dataclass, field", "New imports", [
                    "`time` gives `time.monotonic()`, a clock that never jumps backwards (unlike the wall clock, which can change for daylight saving). Good for measuring durations.",
                    "`field` customizes a dataclass field; you need it for default lists."]),
                ("=@dataclass", "tpot_slo_s: float | None = None", "`Sequence`: the fields", [
                    "Not frozen: the engine updates a sequence every step (new tokens, new status).",
                    "The first three fields are required: an id, the prompt as token ids, and the sampling settings.",
                    "`field(default_factory=list)` gives **each** sequence its own new empty list. Writing `= []` would make every sequence share one list, a classic Python bug (and dataclasses refuse it).",
                    "`block_table` will hold which memory blocks store this sequence's KV cache (Week 6).",
                    "`arrival_time` is stamped automatically when the sequence is created; `first_token_time` and `finish_time` are filled in by the engine. Track C computes TTFT and latency from these.",
                    "`num_preemptions` counts how often it was paused for memory; the two SLO fields are latency targets used for SLO attainment (C-W6-D5, B-W8-D2)."]),
                ("@property", None, "`num_tokens`", ["The current length: prompt plus everything generated so far. The KV cache grows with it."]),
            ]},
            "tests/test_interfaces.py": {"step": "test", "purpose": "You add three tests for `Sequence`, and import it at the top.", "chunks": [
                ("from folio.interfaces import", ".", "The new import", ["`Sequence` joins the import line."]),
                ("def make_seq(", None, "A helper and three tests", [
                    "`make_seq` builds a small sequence so each test doesn't repeat the constructor.",
                    "`test_sequence_defaults` checks the starting state: waiting, empty lists, no timings, 2 tokens.",
                    "`test_default_lists_are_independent` appends to one sequence's list and checks the other's is still empty: the `default_factory` bug check.",
                    "`test_arrival_time_monotonic`: a sequence created later never has an earlier arrival time."]),
            ]},
            "docs/design.md": {"purpose": "The design document you'll grow all project. Today: the request lifecycle as a diagram.", "chunks": [
                ("# Folio design notes", None, "The lifecycle diagram", [
                    "A ```` ```mermaid ```` code block is drawn as a diagram on GitHub. `stateDiagram-v2` draws states and arrows.",
                    "`[*]` is the start or end point. Each line `A --> B: label` is an arrow labelled with what causes it.",
                    "Aborts can happen in three states (waiting, running, preempted), because a user can disconnect at any time."]),
            ]},
        },
        "test_run": [{"title": "Run today's tests", "cmd": "pytest tests/test_interfaces.py -q", "expect": "12 passed", "explain": "Yesterday's 9 plus today's 3."}, CI_CHECKS,
                     {"title": "Look at the diagram", "cmd": "", "explain": "After pushing, open `docs/design.md` on GitHub (in your branch). The diagram should show all six states."}],
        "notes": "which fields of `Sequence` Track C will use, and why `default_factory` matters.",
        "pr_body": "Adds Sequence to folio/interfaces.py (independent default lists, monotonic arrival time) and the request lifecycle diagram in docs/design.md.",
        "check": "reuse",
    },
]

DAYS += [
    # ============================================================ DAY 4
    {
        "id": "C-W1-D4", "title": "Grouped-query attention, and protecting main",
        "branch": "c/w1d4-github-setup", "time": {"learn_min": 18, "build_min": 40},
        "goal": "Write and run a script that creates the team's labels and weekly milestones and protects `main`, then set up the project board.",
        "before": ["You have admin rights on the GitHub repo, and the GitHub CLI is logged in: `gh auth login`.",
                   "CODEOWNERS (yesterday) is merged with real usernames."],
        "understand": U4, "understand_min": 8, "read": "reuse",
        "code_min": 14, "test_min": 18, "ship_min": 8,
        "files": {"scripts/setup_github.sh": {"purpose": "A one-time Bash script. Running it again is safe: everything it creates is skipped or updated if it already exists.", "chunks": [
            ("#!/usr/bin/env bash", None, "The header", [
                "`#!/usr/bin/env bash` (the \"shebang\") says to run the file with Bash.",
                "`set -euo pipefail` makes the script stop at the first failing command, treat unset variables as errors, and notice failures inside pipes. Without it, a script keeps going after a mistake."]),
            ("label() {", None, "Seven labels", [
                "`label()` defines a small function; `$1`, `$2`, `$3` are its three arguments.",
                "`gh label create ... --force` creates the label, or updates it if it already exists.",
                "The colors are hex codes. Each track has a label so the board can be filtered by track."]),
            ("for w in $(seq 1 8)", None, "Eight weekly milestones", [
                "`seq 1 8` counts from 1 to 8. Each issue goes into its week's milestone, so GitHub shows a progress bar per week.",
                "`gh api` calls GitHub's REST API directly. `>/dev/null 2>&1` hides its output, and `|| true` ignores the error when a milestone already exists."]),
            ("# main: changes only", None, "Branch protection for main", [
                "`-X PUT` sends the settings; `--input -` reads them from the text that follows (a \"here-document\" between `<<'JSON'` and `JSON`).",
                "`required_status_checks`: the `lint` and `unit tests` CI jobs must pass. `strict: true` means the PR must be up to date with `main` first.",
                "`required_pull_request_reviews`: at least one approval, from a code owner.",
                "`required_linear_history` keeps `main` a straight line of squash merges; `allow_force_pushes: false` stops anyone rewriting `main`.",
                "`enforce_admins: false` lets an admin bypass the rules in an emergency."]),
        ]}},
        "test_run": [
            {"title": "Make the script runnable and run it", "cmd": "chmod +x scripts/setup_github.sh\n./scripts/setup_github.sh",
             "explain": "`chmod +x` marks the file as a program. This changes the real repo's settings, so run it once.",
             "expect": "... (one line per label)\nGitHub setup done for sdukea/folio"},
            {"title": "Check the labels and milestones", "cmd": "gh label list\ngh api repos/sdukea/folio/milestones --jq length",
             "explain": "You should see your seven labels, and 8 milestones.", "expect": "track-a ... track-b ... integration ...\n8"},
            {"title": "Prove main is protected", "cmd": "git switch -c scratch\ngit commit --allow-empty -m \"test: should be rejected\"\ngit push origin HEAD:main",
             "explain": "Try to push straight to `main`. GitHub must refuse. Then clean up with `git switch -` and `git branch -D scratch`.",
             "expect": "! [remote rejected] HEAD -> main (protected branch hook declined)"},
            {"title": "Create the project board", "cmd": "",
             "explain": "On GitHub: **Projects → New project → Board**. Name the columns Backlog, This Week, In Progress, In Review and Done, then link it to the repo. Add this week's remaining issues."},
        ],
        "notes": "what each branch-protection setting prevents, in one line each.",
        "pr_body": "Adds scripts/setup_github.sh: seven labels, eight weekly milestones and branch protection for main (code-owner review, lint and unit-test checks, linear history). Already run once.",
        "after": "This PR is the first one that needs an approval and green checks before it can merge: the rules you just turned on.",
        "check": "reuse",
    },
    {
        "id": "A-W1-D4", "title": "How much memory does one token cost? Grouped-query attention and the KV-cache formula",
        "branch": "a/w1d4-kv-memory-math", "time": {"learn_min": 18, "build_min": 36},
        "goal": "Write and test the three functions that turn Qwen's config into memory numbers: bytes per token, and how many 16-token blocks fit in a budget.",
        "before": ["Yesterday's work is merged into `main`. Today needs nothing from the other tracks.",
                   "Open `models/Qwen2.5-0.5B-Instruct/config.json` in your editor: you'll use four of its numbers."],
        "understand": U4, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 12, "ship_min": 6,
        "files": {
            "folio/utils/memory.py": {"purpose": "Three small functions that turn Qwen's config into memory numbers. Track B's memory budget and Track C's memory chart will import them, so every memory number in Folio comes from one place.", "chunks": [
                ('"""', '="""', "What the file is for", ["The module **docstring**: a short description that editors and `help()` show."]),
                ("from __future__", None, "Imports", [
                    "`from __future__ import annotations` lets you write modern type hints such as `dict[str, Any]` anywhere. It has no effect when the code runs.",
                    "`Any` means \"any kind of value\". A config mixes ints, floats and strings, so `dict[str, Any]` describes it honestly."]),
                ("# Bytes needed", None, "Bytes per stored number", [
                    "How many bytes one stored number takes: 2 for FP16, 1 for INT8, half a byte for INT4. They're floats because INT4 is 0.5.",
                    "Other code can write `kv_bytes_per_token(cfg, INT8)` instead of a mysterious `1.0`."]),
                ("def head_dim(", None, "`head_dim`: the width of one head", [
                    "`cfg` is the dictionary loaded from `config.json`. Qwen splits each token's 896 numbers evenly across 14 heads: 896 ÷ 14 = **64**. The config doesn't store this, so we compute it.",
                    "If the split isn't even, the config is broken: `raise ValueError(...)` stops with a clear message instead of carrying a wrong number forward.",
                    "`//` is integer division: it returns `64`, not `64.0`."]),
                ("def kv_bytes_per_token(", None, "`kv_bytes_per_token`: the key formula", [
                    "**The signature.** By default it assumes FP16 and no scales, so `kv_bytes_per_token(cfg)` gives the baseline 12,288. It's split over three lines only to stay under the 100-character limit.",
                    "**`values`** counts the numbers one token stores: 2 (key and value) × 24 layers × 2 KV heads × 64 = **6,144**.",
                    "**`scales`** counts the extra bytes INT8 and INT4 need: one 2-byte scale per K or V head per layer, 2 × 24 × 2 × 2 = **192 bytes**. For FP16 it's 0.",
                    "**`total`** = numbers × bytes per number + scales. FP16: 6,144 × 2 = **12,288**. INT8: 6,144 + 192 = **6,336**. INT4: 3,072 + 192 = **3,264**.",
                    "**The whole-number check.** Multiplying by 0.5 could give a fraction for an odd-sized model. A fractional byte count means a mistake, so the function refuses instead of silently rounding."]),
                ("def blocks_for_budget(", None, "`blocks_for_budget`: bytes to blocks", [
                    "Folio stores the KV cache in **blocks** of 16 tokens (you build them in Week 6). This answers: how many whole blocks fit in the memory we have?",
                    "One FP16 block is 16 × 12,288 = **196,608 bytes**. `//` rounds down, because a partial block can't hold 16 tokens.",
                    "Under a 2 GiB cap there are 890,982,656 bytes for KV, so 890,982,656 // 196,608 = **4,531 blocks**.",
                    "A negative budget means the caller made a mistake (for example, the weights don't fit), so it raises an error."]),
            ]},
            "tests/test_memory_math.py": {"step": "test", "purpose": "Tests pin the exact numbers, so a later change that breaks the formula fails CI immediately.", "chunks": [
                ('"""', None, "Setup: imports and Qwen's numbers", [
                    "`QWEN` copies only the four config fields the functions read. Tests never open files or use the network, so they behave the same everywhere.",
                    "`KV_BUDGET_2GIB` is the memory left for KV under a 2 GiB cap (the Project Bible shows the subtraction). Underscores in `890_982_656` are just digit separators."]),
                ("def test_head_dim():", None, "Testing `head_dim`", [
                    "`with pytest.raises(ValueError):` passes only if the code inside raises `ValueError`. 896 ÷ 15 isn't whole, so it must.",
                    "`{**QWEN, \"num_attention_heads\": 15}` copies `QWEN` with one field changed. The original stays untouched for the other tests."]),
                ("def test_kv_bytes_fp16", None, "The three precisions", ["One test per precision, so a failure says exactly which number broke."]),
                ("def test_mha_would_be_7x", None, "Documenting the GQA saving", [
                    "A pretend Qwen with 14 KV heads (plain multi-head attention) would need **86,016 bytes**, exactly 7× more.",
                    "`a == b == c` checks both equalities at once."]),
                ("def test_blocks_for_budget", None, "The block counts", [
                    "The three numbers every track uses: **4,531**, **8,788** and **17,060** blocks under the 2 GiB cap.",
                    "The first line calls `kv_bytes_per_token` instead of typing 12,288, so it also checks the two functions work together."]),
            ]},
        },
        "test_run": [{"title": "Run today's tests", "cmd": "pytest tests/test_memory_math.py -q", "explain": "Runs only today's tests.", "expect": "7 passed"}, CI_CHECKS],
        "notes": "explain in your own words why GQA makes Qwen's KV cache 7× smaller, and show the arithmetic.",
        "pr_body": "Adds head_dim, kv_bytes_per_token and blocks_for_budget, with tests pinning 12,288 / 6,336 / 3,264 bytes per token and 4,531 / 8,788 / 17,060 blocks under the 2 GiB cap.",
        "check": "reuse",
    },
    {
        "id": "B-W1-D4", "title": "The contracts: how the three tracks plug together",
        "branch": "b/w1d4-protocols", "time": {"learn_min": 18, "build_min": 38},
        "goal": "Finish `interfaces.py` with the step result types and the three protocols each track implements.",
        "before": ["Your `Sequence` PR is merged."],
        "understand": U4, "understand_min": 8, "read": "reuse",
        "code_min": 20, "test_min": 10, "ship_min": 8,
        "files": {
            "folio/interfaces.py": {"purpose": "You add two imports at the top, then two dataclasses and three protocols at the end.", "chunks": [
                ("from collections.abc import AsyncIterator", ".", "New import: AsyncIterator", ["`AsyncIterator` is the type of something you loop over with `async for`. Track C's server streams tokens that way."]),
                ("from typing import Protocol", ".", "New import: Protocol", ["A **Protocol** describes the methods a class must have, without forcing it to inherit from anything. `runtime_checkable` makes `isinstance` work with it."]),
                ("class SchedulerOutput:^1", None, "`SchedulerOutput`: one step's plan", [
                    "The scheduler (Track B) decides each step which sequences run. This bundles that decision for the model (Track A).",
                    "Prefill steps (reading prompts) and decode steps (one new token each) run separately, so `is_prefill` says which this is.",
                    "`num_batched_tokens` is how many tokens the model processes this step: the whole prompts for prefill, one per sequence for decode."]),
                ("class RequestOutput:^1", None, "`RequestOutput`: what a request gets after a step", [
                    "The engine (B) produces one per running request per step; the server (C) streams them to the user.",
                    "`delta_text` is the new text since the last step. `finish_reason` stays `None` until the request ends, then says why: `\"stop\"`, `\"length\"` or `\"abort\"`, the values OpenAI's API uses."]),
                ("class ModelRunner(Protocol):^1", None, "`ModelRunner`: what Track A builds", [
                    "One method: run a forward pass for the scheduled sequences and return one new token id each.",
                    "The `...` body means \"no implementation here\": a protocol only describes the shape. Next week you'll write a fake runner with this shape, so the engine can be built before the real model exists."]),
                ("class Engine(Protocol):^1", None, "`Engine`: what Track B builds", [
                    "`add_request` queues a new request; `step` runs one forward pass and returns outputs; `abort` cancels a request; `has_unfinished` says whether there's work left.",
                    "It's synchronous: each `step()` blocks until the forward pass is done."]),
                ("class EngineClient(Protocol):^1", None, "`EngineClient`: what Track C builds", [
                    "The asynchronous face of the engine. `generate` streams `RequestOutput`s for one request while other requests are served at the same time.",
                    "`async def abort` can be awaited from the web server when a user disconnects."]),
            ]},
            "tests/test_interfaces.py": {"step": "test", "purpose": "You import the new names and add two tests.", "chunks": [
                ("from folio.interfaces import (", ")", "The import", ["With more names, the import is split one per line inside brackets. ruff keeps them sorted."]),
                ("class DummyRunner:", None, "Protocols in action", [
                    "`DummyRunner` has an `execute` method, so it counts as a `ModelRunner` without inheriting from it: that's how protocols work (\"duck typing\").",
                    "`NotARunner` has a differently named method, so `isinstance` must say no.",
                    "`test_request_output_defaults` checks a running request has no finish reason yet."]),
            ]},
        },
        "test_run": [{"title": "Run today's tests", "cmd": "pytest tests/test_interfaces.py -q", "explain": "", "expect": "14 passed"}, CI_CHECKS,
                     {"title": "Post three open questions on your PR", "cmd": "", "explain": "Read `interfaces.py` from top to bottom. Post three questions on the PR for A and C to answer at Saturday's teach-back, for example: who sets `first_token_time`?"}],
        "notes": "which track implements each protocol, and why the engine is synchronous but the client is async.",
        "pr_body": "Completes folio/interfaces.py: SchedulerOutput, RequestOutput and the ModelRunner, Engine and EngineClient protocols (runtime-checkable), with tests. Three open questions in the comments.",
        "after": "This file belongs to everyone: CODEOWNERS asks all three developers to review it. Merge when all have approved.",
        "check": "reuse",
    },
    # ============================================================ DAY 5
    {
        "id": "C-W1-D5", "title": "Prefill, decode and the KV cache, and recording the machine behind every number",
        "branch": "c/w1d5-env", "time": {"learn_min": 17, "build_min": 40},
        "goal": "Write `environment()`, which records the machine a result was measured on, and run the baseline on your laptop.",
        "before": ["Branch protection is on, so your PR needs green CI and an approval.",
                   "A's `scripts/hf_baseline.py` PR is open or merged. If it isn't merged yet, check out A's branch to run it: `gh pr checkout <number>`."],
        "understand": U5, "understand_min": 8, "read": "reuse",
        "code_min": 16, "test_min": 16, "ship_min": 8,
        "files": {
            "folio/bench/env.py": {"purpose": "Every benchmark result will include this description, so numbers from different machines are never confused.", "chunks": [
                ('"""', '="""', "What it's for", ["Run it on its own with `python -m folio.bench.env`: `-m` runs a module inside the package."]),
                ("from __future__", None, "Imports", ["`platform` and `socket` describe the operating system and the computer's name; `torch` and `transformers` report their versions and the GPU."]),
                ("def environment(", None, "`environment`: describe this machine", [
                    "Starts by assuming a CPU, then upgrades the description if a GPU is found.",
                    "`torch.cuda.is_available()` is true on an NVIDIA GPU (Colab's T4). `get_device_properties(0)` gives its name and total memory; `torch.version.cuda` the CUDA version.",
                    "`torch.backends.mps.is_available()` is true on Apple-silicon Macs (Metal Performance Shaders, Apple's GPU interface).",
                    "Every value is a string, a number or `None`, so the whole dictionary can be written as JSON."]),
                ('if __name__ == "__main__":', None, "Print it", ["`indent=2` makes the JSON readable."]),
            ]},
            "tests/bench/test_env.py": {"step": "test", "purpose": "Checks the keys, that it's valid JSON, and that the device matches the hardware.", "chunks": [
                ("import json", None, "The required keys", ["`REQUIRED <= environment().keys()` checks the required keys are a subset of the keys returned."]),
                ("def test_environment_has_required_keys", None, "Three tests", [
                    "`json.dumps` raises an error if any value isn't JSON-friendly, so calling it is the test.",
                    "The device test works on any machine: CI has no GPU, so there the device must be `cpu`."]),
            ]},
        },
        "test_run": [
            {"title": "Print your machine", "cmd": "python -m folio.bench.env", "explain": "", "expect": '{\n  "host": "your-laptop.local",\n  ...\n  "device": "mps",\n  ...\n}'},
            {"title": "Run today's tests", "cmd": "pytest tests/bench -q", "explain": "", "expect": "3 passed"}, CI_CHECKS,
            {"title": "Run the baseline on your laptop", "cmd": "python scripts/hf_baseline.py\npython scripts/hf_baseline.py --no-cache",
             "explain": "A's script from today. Post both results in the team chat: whose laptop is fastest, and why?"},
        ],
        "notes": "your laptop's TTFT and TPOT with and without the cache, compared with A's and B's.",
        "pr_body": "Adds folio/bench/env.py (host, versions, CPU/CUDA/MPS device and GPU memory as JSON) with tests that pass on CI's CPU.",
        "check": "reuse",
    },
    {
        "id": "A-W1-D5", "title": "Prefill, decode and the KV cache: the baseline to beat",
        "branch": "a/w1d5-hf-baseline", "time": {"learn_min": 17, "build_min": 40},
        "goal": "Time Hugging Face's `generate()` with and without the KV cache. These are the numbers Folio's own engine must match.",
        "before": ["Yesterday's memory math is merged.", "B and C will run your script today, so open the PR early."],
        "understand": U5, "understand_min": 8, "read": "reuse",
        "code_min": 18, "test_min": 16, "ship_min": 6,
        "files": {
            "scripts/hf_baseline.py": {"purpose": "Loads the real model, generates an answer, and times the two phases.", "chunks": [
                ('"""', '="""', "Usage", ["Square brackets in the usage line mean optional flags."]),
                ("from __future__", None, "Imports and settings", [
                    "`AutoModelForCausalLM` loads a text-generating model; `AutoTokenizer` its tokenizer.",
                    "`PROMPT` is fixed, so every laptop times exactly the same work."]),
                ("def pick_device(", None, "`pick_device`", ["Uses `--device` if given, otherwise the fastest available: NVIDIA GPU, then Apple GPU, then CPU."]),
                ("def sync(", None, "`sync`: wait for the GPU", [
                    "GPU calls return immediately and run in the background. Without waiting, a timer would measure only how long it took to *queue* the work.",
                    "`synchronize()` blocks until all queued GPU work is done. Every timer in Folio does this before reading the clock."]),
                ("def timed_generate(", None, "`timed_generate`: one timed run", [
                    "`time.perf_counter()` is the most precise clock for measuring short durations.",
                    "`min_new_tokens` equal to `max_new_tokens` forces exactly that many tokens, even if the model would stop earlier, so runs are comparable.",
                    "`do_sample=False` means greedy: the same output every time.",
                    "`use_cache` switches the KV cache on or off."]),
                ("def main(", "prompt_len = inputs", "`main`: load the model and the prompt", [
                    "`argparse` reads the command-line flags into `args`.",
                    "On a GPU the model runs in float16 (2 bytes per number, fast); on a CPU in float32, because CPUs are slow with float16.",
                    "`.to(device)` moves the weights onto the GPU; `.eval()` switches off training-only behaviour.",
                    "`apply_chat_template` formats the question the way the model was trained; `return_tensors=\"pt\"` returns PyTorch tensors. The prompt is 40 tokens."]),
                ("timed_generate(model, inputs, 4", "tpot = ", "The three timings", [
                    "The first run is a **warm-up** and isn't measured: the first GPU call pays one-off setup costs.",
                    "Generating 1 token takes prefill plus one step: our TTFT.",
                    "Generating N tokens, minus the first run, divided by N − 1, gives the time per later token: TPOT."]),
                ("result = {", None, "Print and save the result", [
                    "Rounding keeps the JSON readable. `tokens_per_s` is 1 ÷ TPOT: how fast one user sees text appear.",
                    "`out[0, prompt_len:]` keeps only the new tokens; `skip_special_tokens` removes markers like `<|im_end|>`.",
                    "The file name includes the computer's name, so each laptop's results sit side by side."]),
                ('if __name__ == "__main__":', None, "Run `main`", ["Runs `main()` when started with `python`."]),
            ]},
            "results/baseline/README.md": {"purpose": "Explains every field of the result files, so anyone can read them later.", "chunks": [
                (None, None, "The whole file", ["One row per JSON field. The last line is the most important rule for any benchmark: only compare runs from the same machine."]),
            ]},
        },
        "test_run": [
            {"title": "Time it with the KV cache", "cmd": "python scripts/hf_baseline.py\npython scripts/hf_baseline.py --new-tokens 256",
             "explain": "Prints the result and saves it under `results/baseline/`. Read the generated text: it should be a sensible answer.",
             "expect": '  "prompt_tokens": 40,\n  "ttft_s": 0.028,\n  "tpot_ms": 14.36,\n  "tokens_per_s": 69.6,\n(an Apple laptop GPU; yours will differ)'},
            {"title": "And without it", "cmd": "python scripts/hf_baseline.py --no-cache\npython scripts/hf_baseline.py --no-cache --new-tokens 256",
             "explain": "Without the cache every step recomputes the whole text. On an Apple laptop GPU TPOT goes from about 14 ms to about 61 ms: roughly 4× slower.",
             "expect": '  "tpot_ms": 60.73,'},
            CI_CHECKS,
        ],
        "extra_paths": ["results/baseline/your-laptop-64.json", "results/baseline/your-laptop-nocache-64.json"],
        "add_targets": ["scripts/hf_baseline.py", "results/baseline", "notes/a/W1D5.md"],
        "notes": "your cache speedup at 64 and 256 new tokens, and why the cache helps more for longer answers.",
        "pr_body": "Adds scripts/hf_baseline.py (TTFT, TPOT and tokens/s for HF generate, with and without the KV cache) and results/baseline/ with my laptop's runs and a README.",
        "check": "reuse",
    },
    {
        "id": "B-W1-D5", "title": "Prefill, decode and the KV cache: why one-at-a-time serving fails",
        "branch": "b/w1d5-step-cost", "time": {"learn_min": 17, "build_min": 38},
        "goal": "Measure what one step costs on your laptop, and show with numbers why serving users one at a time can't work.",
        "before": ["Your protocols PR is merged.",
                   "A's `scripts/hf_baseline.py` PR is open or merged. If it isn't merged yet: `gh pr checkout <number>` to run it."],
        "understand": U5, "understand_min": 8, "read": "reuse",
        "code_min": 28, "ship_min": 10,
        "code_prep": [{"title": "Measure your laptop", "cmd": "python scripts/hf_baseline.py",
                       "explain": "Note `ttft_s` and `tpot_ms`. You'll put them in the design document."}],
        "files": {"docs/design.md": {"purpose": "You add a section with your measurements and the argument for batching.", "chunks": [
            ("### What a step costs", None, "The measurements", [
                "Name the hardware: numbers mean nothing without it. Use **your** laptop's numbers; these are from an Apple laptop GPU.",
                "One user's speed is 1000 ÷ TPOT in milliseconds: 14.4 ms per token is about 70 tokens per second."]),
            ("**Why one-at-a-time serving fails.**", None, "The argument", [
                "Ten readers at 45 tokens/s need 450 tokens/s in total. Served one after another, each token would have to take 2.2 ms: six times faster than the hardware manages.",
                "Batching: one decode step mostly reads the 494 M weights from memory. If that one read produces a token for every user at once, ten users cost little more than one. That's the whole idea behind the engine you'll build."]),
        ]}},
        "notes": "the 10-user calculation with your own laptop's numbers.",
        "pr_body": "Adds 'What a step costs' to docs/design.md: measured TTFT/TPOT on my laptop and the 10-user calculation showing why the engine must batch.",
        "check": "reuse",
    },
]

# ============================================================ DAY 6
W1_TEACH = """Each developer explains their week to the other two, about 6 minutes each. Answer questions as you go.

- **A:** the checkpoint's 290 tensors and what each does; the reference attention and its tests; the KV formula (12,288 bytes per token) and your baseline numbers.
- **B:** `folio/interfaces.py` top to bottom; the request lifecycle diagram; answers to your three open questions.
- **C:** the repo layout, the two CI jobs and the test markers, branch protection, and the daily branch → PR → review flow."""
W1_REVIEW = """Review one teammate's PR from this week properly, as in today's reading: read every changed file, leave your comments as one batched review, then choose **Approve** or **Request changes**.

A reviews B's protocols PR, B reviews C's GitHub setup, C reviews A's memory math."""
W1_MILESTONE = """**Week 1 milestone:** the Hugging Face baseline runs on every laptop, `folio/interfaces.py` is merged, and CI is green on `main`."""

for _t, _tag in (("A", None), ("B", None), ("C", "v0.1")):
    DAYS.append(integration_day(
        f"{_t}-W1-D6", "Integration: merge the week, compare laptops, tag v0.1",
        "Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team." + (" Then tag v0.1." if _tag else ""),
        merge_note="Merge C's setup PRs first, then interfaces, then the rest.",
        teach=W1_TEACH, review=W1_REVIEW, milestone=W1_MILESTONE, tag=_tag))
