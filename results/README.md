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
