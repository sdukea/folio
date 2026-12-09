# Resume bullets

Every number links back to a results file or a test, so each bullet survives "how did you
measure that?". Laptop numbers are labelled informal; official ones come from the T4.

## Model & Quantization (Track A)

- Implemented Qwen2.5-0.5B's forward pass from scratch in PyTorch (RMSNorm, RoPE, grouped-query
  attention, SwiGLU); greedy output matches Hugging Face token for token (`tests/model/`).
- Built a paged KV cache (16-token blocks, block tables, slot mapping) and replaced 288
  per-sequence attention calls per step with one batched call per layer: decode step
  114.8 → 72.7 ms, 37% faster (laptop CPU, informal; `docs/design.md`).
- Designed INT8 and INT4 KV caches (INT4: two codes per byte, a scale per 32 values) that fit
  1.94× and 3.56× more tokens per GiB (`folio/cache/paged.py`).
- Found that Qwen's key outlier channels caused all of INT8's quality loss, and fixed it with
  offline per-channel key calibration: perplexity change +3.9% → +0.1% (INT8) and
  +189% → +11.7% (INT4) on WikiText-2 (`results/quality.json`; laptop CPU, informal).

## Engine (Track B)

- Built a continuous-batching scheduler (Orca-style, iteration-level) with an explicit request
  state machine; batched output equals sequential output on the real model (`tests/e2e/`).
- Designed paged KV memory management: an all-or-nothing block allocator, per-sequence block
  tables and a memory budget that turns `--memory 2GiB` into 4,531 blocks; never exceeds the
  cap across 100 randomized workloads (`tests/engine/`).
- Implemented admission control (HTTP 400 / 429) and preemption by recompute, and measured its
  cost: 23% of processed tokens recomputed when the pool is a third too small (laptop, informal).
- Added FCFS and shortest-prompt-first-with-aging queue policies and evaluated them on the real
  scheduler in virtual time: at 3 requests/s TTFT-SLO attainment rose from 0.27 to 0.71
  (`results/policies-sim.json`, simulated).

## Serving & Evaluation (Track C)

- Built an OpenAI-compatible server (FastAPI, Server-Sent Events) over a synchronous engine
  through an asyncio bridge; the official OpenAI Python SDK streams from it (`tests/server/`).
- Wrote the benchmark harness: open-loop load generator with Poisson and BurstGPT arrivals,
  TTFT / TPOT / ITL percentiles, repeats with 95% confidence intervals, and a results format
  that records the machine, the git commit and the server's configuration (`folio/bench/`).
- Designed the memory-cap experiment: maximum simultaneous users by bisection, paged vs
  reserved KV, checked against predictions from the bytes-per-token arithmetic.
- Added GPU energy measurement from NVML with idle-power subtraction (tokens per joule), and
  made every README table and chart regenerate from results files with one command.
