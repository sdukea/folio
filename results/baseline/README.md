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
