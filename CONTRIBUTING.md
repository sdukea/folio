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

## Every day

1. `git switch main && git pull`
2. `git switch -c <track>/w<week>d<day>-<topic>`, for example `a/w2d3-rope`
3. Build, then run what CI runs: `pytest -q && ruff check . && ruff format --check .`
4. Commit with a [Conventional Commits](https://www.conventionalcommits.org/) message,
   for example `feat(model): add rotary embeddings`
5. `git push -u origin <branch>` and `gh pr create`; your reviewer is requested automatically
6. When CI is green and the PR is approved, **Squash and merge**

## Tests

- Unmarked tests are fast and run on every PR.
- `@pytest.mark.model` tests need the real weights; they run nightly and on your laptop.
- `@pytest.mark.slow` tests take more than ~10 seconds; run them before merging changes they cover.
- `@pytest.mark.gpu` tests need CUDA; run them on Colab.

## Data

`scripts/download_data.sh` and `scripts/preprocess_data.py` fetch and prepare every dataset.
Data and weights are never committed.
