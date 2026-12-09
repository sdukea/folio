# Folio

**A memory-aware LLM inference engine for edge hardware: many users, one small device, a hard memory cap.**

Folio serves an open LLM ([Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)) to several users at once on a machine with limited memory. It's written from scratch in Python and PyTorch: our own transformer forward pass, KV cache, continuous-batching scheduler, paged KV memory, and an OpenAI-compatible streaming API. On top of that, Folio adds what edge deployments need and datacenter engines don't provide: a scheduler that **never exceeds a fixed memory budget**, and **quantized KV caches** evaluated against latency, output quality and energy under that budget.

![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C) ![Status](https://img.shields.io/badge/status-in%20development-orange)

---

## Why this project exists

LLM serving splits into two camps, and neither covers a common real-world case.

| | Examples | Good at | Missing for the edge |
|---|---|---|---|
| **Datacenter engines** | vLLM, SGLang, TGI, TensorRT-LLM | Serving many users efficiently | Assume large GPUs with plenty of memory |
| **Edge runtimes** | llama.cpp, Ollama, MLC-LLM | Running on laptops and small devices | Mostly one user at a time, or a fixed number of slots chosen up front |

The gap is **efficient multi-user serving when memory, compute and power are tight**: an office, a lab, a school or a field gateway where a handful of people share one modest machine and data has to stay local. There, memory is the binding constraint, and the questions change. Not just "how fast?", but "how many people fit, and what does fitting more of them cost in latency, quality and energy?"

## The research question

> Under a fixed memory budget, what is the best trade-off between KV-cache precision (FP16 / INT8 / INT4) and the number of simultaneous users, measured by throughput, p50/p99 time-to-first-token, time per output token, output quality (WikiText-2 perplexity) and energy (tokens per joule)?

## What we're building

**Core: re-creating the techniques that modern serving is built on, to prove we understand them**

| Component | What it does | How we verify it |
|---|---|---|
| Qwen2 forward pass | RMSNorm, rotary position embeddings (RoPE), grouped-query attention, SwiGLU MLP, tied embeddings, loaded from the real weights | Greedy output **matches Hugging Face token for token** |
| KV cache | Stores past keys and values so each step only computes the new token | Same outputs as recomputing from scratch; speedup measured |
| Continuous batching | Requests join and leave the batch on every step (Orca-style iteration-level scheduling) | Batched outputs equal one-at-a-time outputs |
| Paged KV memory | Fixed-size 16-token blocks, a block allocator, per-sequence block tables, slot mapping (PagedAttention-style) | Paged attention equals contiguous attention |
| OpenAI-compatible API | `/v1/completions` and `/v1/chat/completions` with SSE token streaming | Works with `curl` and the official OpenAI Python SDK |

**Folio's own contribution**

| Feature | Why it matters on the edge |
|---|---|
| **Memory-budget-aware scheduling**: a hard cap (`--memory 2GiB`), admission control, and preemption by recompute | Graceful degradation under load instead of out-of-memory crashes |
| **KV-cache quantization**: FP16 → INT8 → INT4, with per-token/per-head scales | Halving bytes per token nearly doubles the users that fit |
| **SLO-aware scheduling**: TTFT/TPOT targets; FCFS vs shortest-job-first, measured by SLO attainment | Who waits, when not everyone can run |
| **Energy measurement**: tokens per joule via NVML, with idle-power subtraction | Power is a first-class constraint on small devices |

## Architecture

```mermaid
flowchart TD
    C["Clients<br/>curl · OpenAI SDK · load generator"] --> API["API server<br/>FastAPI · OpenAI-compatible · SSE streaming"]
    API --> BR["Async engine bridge<br/>asyncio queues · background engine loop"]
    BR --> SCH["Scheduler<br/>continuous batching · memory budget · SLO policy · preemption"]
    SCH --> BM["Block manager<br/>block allocator · block tables · memory accounting"]
    SCH --> MR["Model runner<br/>our Qwen2 forward · paged attention · KV quantization"]
    MR --> SA["Sampler<br/>greedy · temperature · top-k · top-p · stop"]
    SA -. "tokens streamed back to each client" .-> C
```

The three layers meet only through one typed contract, `folio/interfaces.py` (`SamplingParams`, `Sequence`, `SchedulerOutput`, `ModelRunner`, `Engine`, `EngineClient`). It's specified in full in the [roadmap's Project Bible](roadmap/) and lands in Week 1. Fakes of each side let all three parts be developed and tested in parallel.

## The numbers that drive the design

Every design decision traces back to arithmetic on the model's real configuration (24 layers, 14 query heads, 2 KV heads, head_dim 64, 494M parameters).

**KV cache per token** = 2 (K, V) × 24 layers × 2 KV heads × 64 head_dim × bytes per element:

| KV precision | Bytes per token | KV blocks in a 2 GiB budget\* | Tokens that fit |
|---|---|---|---|
| FP16 | 12,288 | 4,531 | 72,496 |
| INT8 (+ scales) | 6,336 | 8,788 | 140,608 |
| INT4 (+ scales) | 3,264 | 17,060 | 272,960 |

\* 2 GiB total, minus 988 MB of BF16 weights and a 256 MiB activation reserve = 891 MB for the KV pool, in 16-token blocks.

**Why batching is the whole game:** one decode step streams all 0.99 GB of weights to do ~1 GFLOP of work, an arithmetic intensity of ~1 FLOP/byte. A T4 GPU needs ~203 FLOPs/byte to be compute-bound. Decode is therefore memory-bandwidth-bound (≥ 3.1 ms per step on a T4, whatever the batch size), so serving 32 users together costs little more than serving one. Serving many users then becomes a question of fitting their KV caches in memory, which is exactly what paging, budgets and quantization address.

## Results

Official numbers come from one GPU type (an NVIDIA T4 on Colab or Kaggle), ShareGPT prompts,
≥ 200 requests per run and 3 repeats, following [docs/benchmarking.md](docs/benchmarking.md).
Laptop numbers in [results/README.md](results/README.md) are informal. Nothing is reported
before it is measured.

### Progression: what each stage buys

Same workload for every variant (ShareGPT, Poisson arrivals at 1 request/s, 200 requests).
Mean ± 95% confidence interval over 3 repeats. Generated by
`python -m folio.bench.table --readme README.md` from `results/progression-t4/`:

<!-- results-table:start -->
*Filled in from the T4 runs (notebook cell 10).*
<!-- results-table:end -->

![Progression chart](results/charts/progression.png)

### Quality: what each KV precision costs

WikiText-2 perplexity decoded through the paged KV cache (`folio/quality/perplexity.py`).
Keys are smoothed with per-channel scales calibrated offline on WikiText-2 *train*
(`scripts/calibrate_kv.py`), because a few of Qwen's key channels are about 40× larger than the
rest. Generated by `python -m folio.quality.report`:

<!-- quality-table:start -->
| KV cache | Perplexity | Change | Bytes / token | Users in 1 GiB |
|---|---:|---:|---:|---:|
| Unquantized | 17.76 | — | 12,288 | 85 |
| INT8 | 18.45 | +3.9% | 6,336 | 165 |
| INT8, calibrated keys | 17.78 | +0.1% | 6,336 | 165 |
| INT4 | 51.31 | +188.9% | 3,456 | 303 |
| INT4, calibrated keys | 19.83 | +11.7% | 3,456 | 303 |

*WikiText-2 test, 1,792 tokens scored in 512-token windows; Apple laptop CPU, float32 weights, informal. Bytes assume an FP16 cache, as on the T4; users: 1,024-token requests.*
<!-- quality-table:end -->

### Charts

| Chart | Question it answers | When |
|---|---|---|
| Progression | No cache → KV cache → static → continuous batching → paged: what does each step buy? | Week 7 |
| Memory | Max simultaneous users under a memory cap: reserved vs paged | Week 7 |
| Quality | WikiText-2 perplexity per KV precision (FP16, INT8, INT4) | Week 8 |
| Scheduling | TTFT-SLO attainment: FCFS vs shortest-prompt-first | Week 8 |
| Energy | Tokens per joule: FP16 vs INT8 KV, and vs number of users | Week 8 |

Rebuild every chart from the results files with `python -m folio.bench.plots`.

## Engineering practices

- **Correctness first.** Every model module has an equivalence test against Hugging Face's implementation; the full model must match token for token. Paged attention is tested against the contiguous cache, and batched execution against one-at-a-time.
- **Invariants, not hopes.** The request lifecycle is an explicit state machine with a transition table. The memory cap is an invariant checked by randomized and property-based tests.
- **CI on every PR.** Lint (ruff), fast unit tests on CPU with tiny random-weight configs; nightly token-match tests against the real model; a smoke benchmark on engine changes.
- **Reproducible benchmarks.** A written protocol (warmup, repeats, variance, fixed seeds); every results file records its full configuration, hardware and library versions; datasets are fetched by script, never committed.
- **Design decisions are documented** in `docs/design.md`, including the alternatives we rejected and our profiling findings.

## Status

| Milestone | Target | Status |
|---|---|---|
| Plan, architecture, interfaces, learning roadmap | Week 0 | ✅ Done |
| Data pipeline: download + preprocessing scripts | Week 0 | ✅ Done |
| Shared foundations; HF baseline; CI | Week 1 | ⏳ |
| Own Qwen2 forward pass matching Hugging Face | Weeks 2–3 | ⏳ |
| KV cache, sampler, continuous batching, streaming API | Weeks 4–5 | ⏳ |
| Paged KV memory, memory budget, preemption | Weeks 6–7 | ⏳ |
| INT8 KV cache + perplexity; all core features done | Week 8 | ⏳ |
| Scheduling policies, energy, experiment grid | Weeks 10–11 | ⏳ |
| Stretch: INT4, adaptive precision, chunked prefill, prefix caching | Week 12 | ⏳ |
| Final results, write-up, demo | Week 13 | ⏳ |

## Getting started

```bash
git clone https://github.com/sdukea/folio && cd folio
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r scripts/requirements-data.txt

bash scripts/download_data.sh            # ShareGPT, BurstGPT, WikiText-2, Azure traces, Qwen tokenizer (resumable)
bash scripts/download_data.sh --model    # also the 988 MB model weights
python scripts/preprocess_data.py        # → data/processed/: token-length-filtered prompts, arrival traces, stats.json
```

The engine and server commands will be added here as they land.

## Repository layout

```
folio/            the engine: model/ (A) · cache/ (A) · engine/ (B) · server/ (C) · bench/ (C) · interfaces.py
tests/            unit, equivalence and integration tests
scripts/          data download and preprocessing, baselines
configs/          experiment grid definitions
docs/             design.md, benchmarking protocol
roadmap/          the team's learning roadmap site and plan (see roadmap/README.md)
```

## Team

Folio is built by three developers, each owning one layer end to end and able to explain the other two:

- **Model & Quantization (Track A):** forward pass, KV cache, paged attention, INT8/INT4 KV quantization, quality evaluation.
- **Engine (Track B):** request lifecycle, continuous-batching scheduler, block allocator, memory budget and preemption, scheduling policies.
- **Serving & Evaluation (Track C):** streaming API, async bridge, load generator, metrics, memory and energy measurement, experiments.

The [roadmap](roadmap/) is our 13-week plan: a first-principles Project Bible and 78 one-hour days per developer.

## References

- Kwon et al., *Efficient Memory Management for Large Language Model Serving with PagedAttention* (SOSP 2023), [arXiv:2309.06180](https://arxiv.org/abs/2309.06180)
- Yu et al., *Orca: A Distributed Serving System for Transformer-Based Generative Models* (OSDI 2022)
- Ainslie et al., *GQA: Training Generalized Multi-Query Transformer Models from Multi-Head Checkpoints*, [arXiv:2305.13245](https://arxiv.org/abs/2305.13245)
- Su et al., *RoFormer: Enhanced Transformer with Rotary Position Embedding*, [arXiv:2104.09864](https://arxiv.org/abs/2104.09864)
- Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache*, [arXiv:2402.02750](https://arxiv.org/abs/2402.02750)
- Zhong et al., *DistServe* (goodput), [arXiv:2401.09670](https://arxiv.org/abs/2401.09670) · Agrawal et al., *Sarathi-Serve*, [arXiv:2403.02310](https://arxiv.org/abs/2403.02310)
- [nano-vllm](https://github.com/GeeeekExplorer/nano-vllm), a compact vLLM re-implementation we read alongside our own build
