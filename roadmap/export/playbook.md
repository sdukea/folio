# Git & GitHub playbook

## One-time setup (Week 1)

Done once, on Week 1 days 1–4. Each step's day card has the details.

1. **Repository skeleton** (C-W1-D1): `pyproject.toml`, `folio/` package, `tests/`, `.gitignore` (data, models and raw results are never committed), README stub.
2. **Tooling and CI** (C-W1-D2): ruff and pytest settings with the `model`, `slow` and `gpu` markers; `.github/workflows/ci.yml`.
3. **Editor and repo files** (C-W1-D3): `.vscode/settings.json` and `extensions.json`, the PR template, `CODEOWNERS` (replace the placeholder usernames), `CONTRIBUTING.md`.
4. **GitHub settings** (C-W1-D4): run the script below once. It creates the labels and the 8 weekly milestones and protects `main`: pull requests only, one approving review from the code owner, and both CI checks green and up to date.
5. **Projects board**: one board with columns Todo / In progress / In review / Done. Each day card's issue goes on it with its track label and week milestone.

Branch protection on a free GitHub plan needs a public repository (Folio's is public).

`scripts/setup_github.sh`

```bash
#!/usr/bin/env bash
# One-time GitHub setup (C-W1-D4): labels, weekly milestones and branch protection.
# Needs the GitHub CLI logged in with admin rights on the repo: gh auth login
set -euo pipefail
REPO=sdukea/folio

label() { gh label create "$1" --color "$2" --description "$3" --repo "$REPO" --force; }
label track-a     3152cc "Model & quantization"
label track-b     b2531c "Engine: scheduler & memory"
label track-c     0d7a64 "Serving & evaluation"
label integration 6f42c1 "Cross-track integration"
label bug         d73a4a "Something is broken"
label experiment  fbca04 "Benchmark or experiment run"
label docs        0075ca "Documentation"

for w in $(seq 1 8); do
  # Creating an existing milestone fails with 422; that's fine on re-runs.
  gh api "repos/$REPO/milestones" -f title="Week $w" >/dev/null 2>&1 || true
done

# main: PRs only, 1 approval (code owners), CI green and up to date before merging.
gh api -X PUT "repos/$REPO/branches/main/protection" --input - <<'JSON'
{
  "required_status_checks": { "strict": true, "contexts": ["lint", "unit tests"] },
  "enforce_admins": false,
  "required_pull_request_reviews": { "required_approving_review_count": 1, "require_code_owner_reviews": true },
  "restrictions": null
}
JSON
echo "GitHub setup done for $REPO"
```

## Environment setup: laptop and Colab

**Laptop (every developer, Week 1 Day 1).** Python 3.11 or newer, Git, VS Code with the recommended extensions, and the GitHub CLI.

```bash
git clone https://github.com/sdukea/folio.git && cd folio
uv venv --python 3.12 .venv
source .venv/bin/activate                    # Windows (Git Bash): source .venv/Scripts/activate
uv pip install -e ".[dev]"                   # CPU or Apple-silicon torch is fine for development
pytest -q                                    # the fast suite must pass before you start
bash scripts/download_data.sh                # datasets + tokenizer/config into data/raw/ and models/
bash scripts/download_data.sh --model        # also the 988 MB model weights (needed from Week 2)
python scripts/preprocess_data.py            # writes data/processed/ (samples, traces, WikiText-2)
```

Everything under `data/`, `models/` and `results/raw/` is gitignored: never commit datasets or weights.

**Colab (benchmark GPU, from Week 4).** Runtime → Change runtime type → T4 GPU. Then, in the first cell of the official notebook:

```bash
!git clone https://github.com/sdukea/folio.git && cd folio && git checkout <commit-or-tag>
!pip install -e ".[dev]" -q
!bash scripts/download_data.sh --model && python scripts/preprocess_data.py
!nvidia-smi                                   # confirm "Tesla T4"
```

Always check out the exact commit you're measuring, and write results incrementally (Colab sessions can end without warning). Copy results into the repo or Google Drive before closing the runtime.

**Hugging Face downloads** use the public model `Qwen/Qwen2.5-0.5B-Instruct`; no token is needed for it.

## Windows laptops: use Git Bash

Every command in this roadmap is written for a Mac terminal. **Git Bash**, which comes with Git for Windows, runs the same commands, so Windows developers use it instead of PowerShell or Command Prompt. In PowerShell, commands like `source`, `touch` and `curl -d '{...}'` fail or mean something else.

**Set up once.** Run this in PowerShell, then close and reopen VS Code:

```powershell
winget install --id Git.Git -e
winget install --id GitHub.cli -e
winget install --id astral-sh.uv -e
winget install --id Microsoft.VCRedist.2015+.x64 -e
setx PYTHONUTF8 1
```

Then, in VS Code:

1. **Command Palette → Terminal: Select Default Profile → Git Bash**, and open a new terminal.
2. In Settings, search for `files.eol` and choose `\n`, so new files get the same line endings as on a Mac.
3. Once `.venv` exists: **Command Palette → Python: Select Interpreter**, and pick `.venv`.

**What's different on Windows.** Day pages show both versions wherever a command differs. There are only two cases:

| On a Mac | In Git Bash on Windows |
|---|---|
| `source .venv/bin/activate` | `source .venv/Scripts/activate` |
| `--device mps` (Apple GPU) | `--device cpu`, or `--device cuda` with an NVIDIA GPU and the CUDA build of PyTorch |

**If something goes wrong.**

- `$'\r': command not found`: the script has Windows line endings. In VS Code, click **CRLF** in the status bar, choose **LF** and save.
- `UnicodeDecodeError` or `UnicodeEncodeError`: `PYTHONUTF8` isn't set in this terminal. Run `export PYTHONUTF8=1`, then restart VS Code.
- `python` opens the Microsoft Store or isn't found: the environment isn't active. Run `source .venv/Scripts/activate`.
- `bash` complains about WSL: you're in PowerShell. Open a Git Bash terminal.

## Daily flow

```bash
git checkout main && git pull
git checkout -b a/w2d3-rope-cache        # <track>/w<week>d<day>-<slug>
# ... work, then run the same checks CI runs:
pytest -q && ruff check . && ruff format --check .
git add -p                               # review each hunk before staging
git commit -m "feat(model): add RoPE frequencies and cos/sin cache"
git push -u origin a/w2d3-rope-cache
# open the PR in VS Code (GitHub Pull Requests extension): fill the template,
# request your teammate's review, and write "Closes #<issue>" in the description
```

Every day card shows these commands with that day's branch name and commit messages filled in.

## Commit messages and PRs

Use [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/): `type(scope): summary`. The types are `feat`, `fix`, `test`, `refactor`, `perf`, `docs`, `chore` and `bench`; the scope is the package you touched (`model`, `cache`, `engine`, `server`, `bench`).

- Keep PRs small: under about 300 changed lines.
- Squash-merge, then delete the branch.
- One GitHub issue per day per track; the PR closes it with `Closes #N`.

## Code review

Every PR has one reviewer: A's PRs go to B, B's to C, C's to A (cross-track PRs get the affected track's owner too). Reviews happen within one working day.

**Reviewer checklist:**
- Does it do what the day card's acceptance criteria say? Check them one by one.
- Would the tests fail if the code were wrong? Break one line locally if unsure.
- Is anything more complicated than it needs to be?
- Are names, comments and docstrings clear to someone from another track?
- For performance PRs: are before/after numbers in the description, with hardware?

**Comments:** prefix optional suggestions with `nit:`; say what's good too. Approve when the acceptance criteria are met, even if you'd have written it differently.

**Authors:** reply to every comment (fix it or explain why not), push fixes as new commits during review, then squash-merge when approved and CI is green.

## GitHub Actions workflows

Five workflows, each added on the day shown. Copy them from here or from the day card.

| Workflow | Added | Runs | What it does |
|---|---|---|---|
| `ci.yml` | C-W1-D2 | every push to main and every PR | ruff lint + format check; fast unit tests (`not model and not slow`) |
| `model-tests.yml` | A-W7-D2 | nightly 03:00 UTC, or by hand | real Qwen2.5-0.5B tests on CPU (`-m model`), weights cached |
| `bench-smoke.yml` | C-W5-D5 | PRs touching engine, bench, server or runner | tiny-model server + 8-request benchmark; fails on errors or broken metrics |
| `charts.yml` | C-W8-D3 | by hand (Actions tab or `gh workflow run charts.yml`) | regenerates every chart from committed results |
| `pages.yml` | Stage 7 | pushes to main touching `roadmap/` | validates the roadmap data and publishes this site to GitHub Pages |

The required checks for merging are `lint` and `unit tests`. A red nightly `model-tests` run gets an issue labelled `bug` the same morning.

`.github/workflows/ci.yml`

```yaml
name: ci

on:
  push:
    branches: [main]
  pull_request:

jobs:
  lint:
    name: lint
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: pip install ruff
      - run: ruff check .
      - run: ruff format --check .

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

`.github/workflows/model-tests.yml`

```yaml
name: model-tests

on:
  schedule:
    - cron: "0 3 * * *"        # nightly, 03:00 UTC
  workflow_dispatch:

jobs:
  model:
    name: model tests (real Qwen2.5-0.5B, CPU)
    runs-on: ubuntu-latest
    timeout-minutes: 90
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - uses: actions/cache@v4
        with:
          path: ~/.cache/huggingface
          key: hf-qwen2.5-0.5b-instruct-v1
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - run: pytest -m model -q
```

`.github/workflows/bench-smoke.yml`

```yaml
name: bench-smoke

on:
  pull_request:
    paths:
      - "folio/engine/**"
      - "folio/bench/**"
      - "folio/server/**"
      - "folio/model/runner.py"

jobs:
  smoke:
    name: bench smoke (tiny model, 8 requests)
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - name: Start the server
        run: |
          python -m folio.server --tiny --port 8000 > server.log 2>&1 &
          for i in $(seq 1 60); do curl -sf localhost:8000/health && break; sleep 1; done
      - name: Run the smoke benchmark
        run: python -m folio.bench.run --base-url http://localhost:8000 --synthetic --n 8 --rate inf --max-tokens-cap 16 --name smoke
      - run: python scripts/check_smoke.py results/smoke.json
      - uses: actions/upload-artifact@v4
        if: always()
        with:
          name: bench-smoke-results
          path: |
            results/smoke.json
            results/raw/smoke.json
            server.log
          retention-days: 14
```

`.github/workflows/charts.yml`

```yaml
name: charts

on:
  workflow_dispatch:

jobs:
  charts:
    name: rebuild charts from committed results
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
          cache: pip
          cache-dependency-path: pyproject.toml
      - run: pip install -e ".[dev]" --extra-index-url https://download.pytorch.org/whl/cpu
      - run: python -m folio.bench.plots results/charts/spec.json
      - uses: actions/upload-artifact@v4
        with:
          name: charts
          path: results/charts/*.png
```

`.github/workflows/pages.yml`

```yaml
name: pages

on:
  push:
    branches: [main]
    paths: ["roadmap/**", ".github/workflows/pages.yml"]
  workflow_dispatch:

permissions:
  contents: read
  pages: write
  id-token: write

concurrency:
  group: pages
  cancel-in-progress: false

jobs:
  build:
    name: validate and build the roadmap site
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with:
          python-version: "3.12"
      - run: pip install jsonschema
      - run: python roadmap/scripts/validate.py
      - run: python roadmap/scripts/build_site.py _site
      - uses: actions/configure-pages@v5
      - uses: actions/upload-pages-artifact@v3
        with:
          path: _site

  deploy:
    name: deploy to GitHub Pages
    needs: build
    runs-on: ubuntu-latest
    environment:
      name: github-pages
      url: ${{ steps.deployment.outputs.page_url }}
    steps:
      - id: deployment
        uses: actions/deploy-pages@v4
```

## pytest markers

Three markers, declared in `pyproject.toml` (C-W1-D2), decide where a test runs:

| Marker | Meaning | Runs in |
|---|---|---|
| *(none)* | fast, no weights, no network | every PR (`ci.yml`) and locally on every commit |
| `model` | needs the real Qwen2.5-0.5B weights or the network | nightly (`model-tests.yml`), and locally before merging model changes |
| `slow` | takes more than about 10 seconds | locally (`pytest -m slow`) before merging changes it covers; never in the PR job |
| `gpu` | needs CUDA | Colab only (`pytest -m gpu`); skipped automatically anywhere without CUDA |

```python
import pytest

@pytest.mark.model
def test_greedy_matches_hf():
    ...

@pytest.mark.slow
@pytest.mark.gpu
def test_paged_engine_on_t4():
    ...
```

So a `gpu` test can never fail a job for lack of a GPU, `tests/conftest.py` skips it when CUDA isn't available:

```python
import pytest
import torch


def pytest_collection_modifyitems(config, items):
    if torch.cuda.is_available():
        return
    skip_gpu = pytest.mark.skip(reason="needs a CUDA GPU")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip_gpu)
```

Rules: a test that loads real weights **must** be marked `model` (otherwise the PR job tries to download 988 MB and times out). Tiny-model versions of the same checks stay unmarked so every PR still exercises the logic.

## When things go wrong

**Your branch is behind main or has conflicts:**

```bash
git fetch origin
git rebase origin/main          # replay your commits on top of the latest main
# fix conflicts in the editor, then:
git add <files> && git rebase --continue
git push --force-with-lease     # safe force-push: refuses if someone else pushed to your branch
```

**A merged PR broke main:** revert first, fix later. `git revert <merge-commit>` on a new branch, open a PR, merge it once CI is green; then fix the original change properly.

**A flaky test:** don't re-run until it passes. Open a `bug` issue with the failing seed or log, mark the test `@pytest.mark.skip(reason="#<issue>")` only with the reviewer's agreement, and fix it within the week.

**You committed something that must not be in the repo** (a dataset, weights, a token): tell the team immediately. Remove it in a new commit, and if it was a secret, revoke it at its source; rewriting history comes second.

**Stuck for more than 30 minutes:** post in the team chat with what you tried and the error. Every day card's hints and hard-part notes are the first place to look.

## Weekly tags and the v1.0 release

On each integration day (Day 6), after the integration test passes on `main`, Track C tags the week:

```bash
git checkout main && git pull
git tag -a v0.3 -m "Week 3: full-model logits match HF; static batching; real model streams"
git push origin v0.3
```

Then write a short GitHub release note: the milestone, any benchmark numbers, and known issues.

**Release candidates (Week 8).** Final runs use `v1.0-rc1` (or a later `rc` if a fix forces reruns), recorded in `results/final/MANIFEST.md`.

**v1.0 (C-W8-D6):**

```bash
git tag -a v1.0 -m "Folio v1.0"
git push origin v1.0
gh release create v1.0 --title "Folio v1.0" --notes-file docs/release-notes/v1.0.md \
  results/charts/memory.png results/charts/latency.png
```

Versions stay `0.y` until Week 8's integration day: under semantic versioning, 0.y.z means initial development where interfaces may still change.
