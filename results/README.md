# Results

Each benchmark run writes `results/<name>.json` (summary, committed) and
`results/raw/<name>.json` (every request, gitignored). See `folio/bench/results.py`.

## Week 4 baseline: no cache vs KV cache through the API

`python -m folio.server --device mps --runner {nocache,cached}`, then
`python -m folio.bench.run --name baseline-<runner>-rate0.5 --n 10 --rate 0.5 --max-tokens-cap 64`.
ShareGPT prompts, Poisson arrivals at 0.5 requests/s, one request at a time (FIFO).
Example from an Apple laptop GPU (MPS), FP16:

| Runner | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Output tokens/s |
|---|---|---|---|---|---|
| No cache | 4.46 s | 6.68 s | 42 ms | 102 ms | 16.9 |
| KV cache | 2.35 s | 4.32 s | 32 ms | 41 ms | 17.8 |

The cache cuts TPOT, most of all at p99, where long prompts make the uncached runner redo the
most work per token. TTFT falls too: with one request at a time, every request waits for the
ones before it, so a faster runner shortens the queue. Week 5 attacks that queue with batching.

## Week 5: static vs continuous batching on the real model

`python -m folio.server --device mps --runner cached --scheduler {static,continuous} --max-num-seqs 4`,
then `python -m folio.bench.sweep --tag <scheduler> --rates 0.5,1,2 --n 12`. Apple laptop GPU:

| Rate (req/s) | Scheduler | TTFT p50 | TTFT p99 | TPOT p50 | Output tokens/s |
|---|---|---|---|---|---|
| 0.5 | static | 0.57 s | 3.24 s | 31 ms | 16.8 |
| 0.5 | continuous | 0.11 s | 0.42 s | 64 ms | 16.7 |
| 1 | static | 1.16 s | 4.76 s | 90 ms | 31.2 |
| 1 | continuous | 0.16 s | 4.55 s | 96 ms | 31.2 |
| 2 | static | 5.02 s | 7.72 s | 89 ms | 32.8 |
| 2 | continuous | 4.49 s | 7.60 s | 119 ms | 32.4 |

Continuous batching cuts waiting: a newcomer starts at the next step instead of waiting for a
whole group, so median TTFT drops five- to sevenfold at the lower rates. Throughput doesn't
change, because the cached runner still computes the sequences in a step **one after another**:
more sequences per step means longer steps (higher TPOT), not more tokens per second. Folding
the whole step into one forward pass (the batched runner, A-W5-D5) is what raises throughput.
