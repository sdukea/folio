# KV cache speedup

`scripts/bench_cache.py` times generation with Folio's own model, without and with the KV
cache. One file per machine: `<hostname>-<device>.json`. Example, Apple laptop GPU (MPS), FP16:

| Runner | 64 new tokens | 256 new tokens |
|---|---|---|
| No cache | 36.8 ms/token | 61.1 ms/token |
| KV cache | 23.4 ms/token | 27.4 ms/token |

Without the cache every step recomputes the whole text, so it slows down as the text grows.
With the cache each step does the same small amount of work, so its time stays nearly flat.

A cached decode step reads every weight once (988 MB in FP16) plus the cache so far. Bytes read
÷ step time is the achieved memory bandwidth (about 40 GB/s here). On a T4, run with
`--peak-gbps 320` to also get the memory-bandwidth utilization (MBU).
