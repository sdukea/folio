# Folio Roadmap — Stage 1 Plan

Status: **approved; revised 2026-12 for an 8-week timeline** (8 weeks × 6 days = 48 days per track). All 144 day pages are built from the `reference` branch.

---

## 1. What I found

**Repo.** `github.com/sdukea/folio` exists and is **empty** (no commits, no default branch). The local folder has only the master prompt. So Week 1 (C) makes the first commit, and branch protection can only be switched on after that commit.

**Model: real `config.json` of Qwen2.5-0.5B-Instruct (fetched 2026-11-26).**

| Field | Value | Notes |
|---|---|---|
| `num_hidden_layers` | 24 | |
| `hidden_size` | 896 | |
| `num_attention_heads` | 14 | |
| `num_key_value_heads` | 2 | GQA group size = 14 / 2 = **7** query heads per KV head |
| `head_dim` (derived) | 896 / 14 = **64** | not stored in config; derived |
| `intermediate_size` | 4864 | SwiGLU MLP |
| `vocab_size` | 151,936 | |
| `rope_theta` | 1,000,000 | |
| `rms_norm_eps` | 1e-6 | |
| `tie_word_embeddings` | true | no `lm_head.weight` in the checkpoint (confirmed: 290 tensors = 24×12 + embed + final norm) |
| `max_position_embeddings` | 32,768 | |
| `torch_dtype` | bfloat16 | checkpoint is a single 988 MB `model.safetensors`, 494,032,768 params |
| `bos_token_id` / `eos_token_id` | 151643 / 151645 | `generation_config.json` stops on **both** 151645 (`<\|im_end\|>`) and 151643 |

Checked in the safetensors header, and easy to miss: **q_proj, k_proj and v_proj have biases** (`q_proj.bias [896]`, `k_proj.bias [128]`, `v_proj.bias [128]`). `o_proj` and the MLP have none. The forward-pass days have to cover this.

`generation_config.json` defaults to sampling (temperature 0.7, top_p 0.8, top_k 20, repetition_penalty 1.1). For the token-match test we have to pass `do_sample=False` explicitly, and the Week 4 days will say so.

**KV-cache bytes per token (reused on every memory/quant day):**

```
elements/token = 2 (K,V) × 24 layers × 2 kv_heads × 64 head_dim = 6,144
FP16/BF16 : 6,144 × 2 B           = 12,288 B = 12 KiB / token
INT8      : 6,144 × 1 B + scales  = 6,144 + 192* = 6,336 B   (~1.94× fewer bytes)
INT4      : 6,144 × 0.5 B + scales= 3,072 + 192* = 3,264 B   (~3.76× fewer bytes)
* one FP16 scale per (token, layer, K/V, kv_head) = 2×24×2×2 B = 192 B
Block of 16 tokens, FP16 = 196,608 B = 192 KiB
1 GiB of KV at FP16 ≈ 87,381 tokens ≈ 5,461 blocks; e.g. 42 users × 2,048-token contexts
```

Weights in BF16 take about 0.99 GB, and the tied embedding alone is 151,936 × 896 × 2 B ≈ 272 MB. So under `--memory 2GB`, roughly 1 GB is left for KV plus activations. That pressure is real, which is exactly what the experiment needs.

**Datasets (all verified to resolve, 2026-11-26):**

| Dataset | Verified detail |
|---|---|
| ShareGPT V3 cleaned split | `wget` URL returns 200. 672,837,942 bytes (~642 MB). JSON list of `{id, conversations:[{from:"human"/"gpt", value}]}` |
| BurstGPT | v1.1 release CSV returns 200. Columns: `Timestamp, Model, Request tokens, Response tokens, Total tokens, Log Type` |
| WikiText-2 | `Salesforce/wikitext`, config `wikitext-2-raw-v1`, splits train/validation/test confirmed |
| LMSYS-Chat-1M | page resolves (gated; each person accepts the terms on HF) |
| Azure traces | `Azure/AzurePublicDataset` resolves; downloaded but not used in the 8-week plan |
| lm-eval | repo resolves |

---

## 2. Decisions and assumptions (please confirm or correct)

1. **What `--memory` means.** It is a *total* device budget. KV blocks = (cap − measured weight bytes − fixed activation reserve) / bytes-per-block. Alternative: cap = KV pool only (simpler, but a less honest edge story). **My pick: total budget.**
2. **Energy method.** The headline numbers come from **NVML on a Colab/Kaggle T4, read with `pynvml`** (no sudo needed, repeatable). macOS `powermetrics` needs sudo and is described only as an optional local check.
3. **Benchmark hardware.** The official numbers come from one fixed Colab/Kaggle GPU type (T4), with laptop CPU/MPS for development. Every results JSON records the hardware.
4. **Dtype.** Our forward pass loads BF16 weights. Equivalence tests run in **FP32 on CPU** (tight tolerances); benchmarks run FP16 on GPU. The FP16 KV cache is the baseline for "FP16 vs INT8 vs INT4".
5. **README and design doc** are Must items, but they can't be *finished* by Week 8. `README.md` gets a skeleton in W1 and `docs/design.md` gets sections every week from W4. Final versions land in Week 8.
6. **Track owners stay unnamed** (Developer A/B/C) in the site, and no personal details go anywhere.
7. **Deployment.** I'll publish the site as a private claude.ai Artifact, and also keep the source in `roadmap/` plus a `pages.yml` workflow (opened as a PR, never pushed to main).
8. **Week 1 is shared:** the same learning resource each day for all three, with a different build task per track.

---

## 3. Timeline: 8 weeks × 6 days

Revised 2026-12 from 13 weeks to **8 weeks** (about 2 months): **48 working days per track** (Sundays off), 144 day entries in total, **48 hours per developer**. Every day is still at most 60 minutes, and every day ships a merged PR.

What changed from the 13-week plan:
- **INT4 is in** (A-W8-D2), with calibrated per-channel key scales; the quality table covers FP16, INT8 and INT4.
- **Designed, not built:** chunked prefill and prefix caching (`docs/future-work.md`, B-W8-D3).
- **Dropped:** the consolidation and Stretch weeks, the experiment grid, per-layer quantization error, adaptive precision, slack-based scheduling, LMSYS and the Azure workload.
- **Simpler day pages:** each day shows the real project code in chunks, every part explained, with git and terminal steps kept separate. The code is on the `reference` branch, one commit per day.

| Wk | Theme | Milestone (main stays green) | Tag |
|---|---|---|---|
| 1 | Shared foundations | HF baseline runs on every laptop; `interfaces.py` merged; CI green | v0.1 |
| 2 | Parallel start on fakes | A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine | v0.2 |
| 3 | Full model · static batching · real streaming | A: full-model logits match HF · B: static batching passes · C: real model streams through the API | v0.3 |
| 4 | KV cache · continuous batching · metrics | A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines | v0.4 |
| 5 | Packed batching + first integration | Real continuous batching end to end; progression chart up to continuous | v0.5 |
| 6 | Paged memory | A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol | v0.6 |
| 7 | Memory budget | Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache | v0.7 |
| 8 | Quality, policies, energy, v1.0 | **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A | v1.0 |

---

## 4. Daily titles: all 144

Generated from `data/track-*.json` (the pages themselves). Day 6 of every week is the integration day: merge, run everything on `main`, teach back, cross-review, tag a release.


### Week 1: Shared foundations

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Tokens: what the model actually reads | Tokens: how big real requests are | Tokens, and the project skeleton everyone builds on |
| 2 | Embeddings and logits: what's inside the checkpoint | Sampling parameters: the knobs every request carries | Embeddings and logits, and CI that checks every pull request |
| 3 | Attention, written out by hand | The Sequence: one request inside the engine | Attention, and the team's editor and GitHub setup |
| 4 | How much memory does one token cost? Grouped-query attention and the KV-cache formula | The contracts: how the three tracks plug together | Grouped-query attention, and protecting main |
| 5 | Prefill, decode and the KV cache: the baseline to beat | Prefill, decode and the KV cache: why one-at-a-time serving fails | Prefill, decode and the KV cache, and recording the machine behind every number |
| 6 | Integration: merge the week, compare laptops, tag v0.1 | Integration: merge the week, compare laptops, tag v0.1 | Integration: merge the week, compare laptops, tag v0.1 |


### Week 2: Parallel start on fakes

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Reading Qwen's code: the config and the weight loader | The request lifecycle as a state machine | FastAPI first steps: the app, /health and a fake engine |
| 2 | Token embedding and RMSNorm | A fake model runner, so the engine can be built before the model exists | OpenAI-compatible requests and responses |
| 3 | RoPE I: rotation speeds and the cos/sin table | The engine loop: add requests, step, abort | Streaming with Server-Sent Events |
| 4 | RoPE II: rotating queries and keys | Stop conditions: end-of-sequence, max_tokens and stop strings | Chat completions and Qwen's chat format |
| 5 | Grouped-query attention: projections, shared heads and the mask | Testing every lifecycle path with one table | Testing with the official OpenAI SDK |
| 6 | Integration: merge the week, demo the stream, tag v0.2 | Integration: merge the week, demo the stream, tag v0.2 | Integration: merge the week, demo the stream, tag v0.2 |


### Week 3: Full model · static batching · real streaming

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Attention II: the output projection, a fast path, and matching Hugging Face | Why batch: measuring what one step costs | asyncio essentials, and a channel for each request |
| 2 | The SwiGLU MLP | Static batching, and measuring its wasted slots | The async bridge: the engine in a background loop |
| 3 | The decoder block, the 24-layer model and the tied output layer | Packed inputs for a batch, and a token budget | Starting the engine with the server |
| 4 | The whole model against Hugging Face, layer by layer | Streaming real text without broken characters | The ShareGPT loader: real requests for benchmarks |
| 5 | Generating text, and a model runner for the engine | Shared test fixtures, and static batching's numbers | The real model behind the API, and handling disconnects |
| 6 | Integration: your own model through the API, tag v0.3 | Integration: your own model through the API, tag v0.3 | Integration: your own model through the API, tag v0.3 |


### Week 4: KV cache · continuous batching · metrics

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | The sampler: temperature, top-k, top-p and seeds | Orca's idea, and a simulator to check schedulers against | Serving metrics: TTFT, TPOT, ITL, E2E and throughput |
| 2 | The KV cache, built as one buffer per request | The continuous-batching scheduler | A load generator that times every chunk |
| 3 | Prefill and decode through the cache | Joining and leaving mid-batch: freeing memory and a step timeline | Realistic arrivals: Poisson and bursts |
| 4 | Token-identical to Hugging Face with the cache, and a CachedRunner | Proving continuous batching wins | Percentiles, summaries and the results file |
| 5 | Measuring what the cache buys | Timestamps for latency, and aborts mid-batch | First real numbers: no cache vs KV cache through the API |
| 6 | Integration: the cache, continuous batching and first numbers, tag v0.4 | Integration: the cache, continuous batching and first numbers, tag v0.4 | Integration: the cache, continuous batching and first numbers, tag v0.4 |


### Week 5: Packed batching + first integration

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Packed batches: one row of tokens, many sequences | Prefill/decode interference and the token budget | BurstGPT replay: real arrival patterns with time scaling |
| 2 | The per-sequence causal mask for packed prefill | Prefill-first vs decode-first: two admission policies | Request-rate sweeps: finding where latency breaks |
| 3 | Packed prefill through the full model, writing per-sequence caches | A conformance suite for ModelRunners | Static vs continuous batching on the real model |
| 4 | Packed decode: one new token per sequence, many caches | Engine statistics at GET /v1/engine/stats | Charts with matplotlib: the progression chart |
| 5 | BatchedRunner: one forward pass per step | End-to-end equality: batched results equal sequential results | A bench-smoke CI job that uploads results |
| 6 | Integration: real continuous batching end to end, progression chart, tag v0.5 | Integration: real continuous batching end to end, progression chart, tag v0.5 | Integration: real continuous batching end to end, progression chart, tag v0.5 |


### Week 6: Paged memory

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Paged KV layout: one pool of blocks, and slot mapping | Paging from first principles: how operating systems do it | Benchmark methodology: active benchmarking and a written protocol |
| 2 | Write path: scattering K and V into slots | Fragmentation and the block allocator | Measuring memory: CUDA, MPS and process RSS |
| 3 | Read path: gathering a sequence's blocks | Block tables: each sequence's map of its KV memory | Repeats, variance and confidence intervals |
| 4 | Paged attention end to end: paged equals contiguous | The BlockManager: can_allocate, can_append and running out of memory | Official runs on Colab/Kaggle: the benchmark notebook |
| 5 | Paged edge cases: block boundaries, reuse and block size | Putting the block manager inside the scheduler | Goodput and SLO attainment |
| 6 | Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6 | Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6 | Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6 |


### Week 7: Memory budget

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Wire the paged runner to Track B's block manager | The memory budget: from --memory to a number of blocks | Designing the memory-cap experiment |
| 2 | End-to-end token match through the paged engine | Admission control: who may start, and who can never fit | A reserved (contiguous) mode to compare against |
| 3 | Profiling a decode step with torch.profiler | Preemption by recompute | Running the memory-cap experiment on the T4 |
| 4 | Fixing the top hotspot: batched decode attention | Never exceed the cap: invariants under random load and a burst | The memory chart |
| 5 | An INT8 KV cache: quantize on write, dequantize on read | Swapping vs recompute, and measuring what preemption costs | The progression on the T4, and a README table nobody types |
| 6 | Integration: the memory cap, preemption, the experiment, tag v0.7 | Integration: the memory cap, preemption, the experiment, tag v0.7 | Integration: the memory cap, preemption, the experiment, tag v0.7 |


### Week 8: Quality, policies, energy, v1.0

| Day | Track A | Track B | Track C |
|---|---|---|---|
| 1 | Perplexity through the paged KV cache: FP16 vs INT8 | Pluggable queue policies: FCFS and shortest-prompt-first with aging | GPU energy per run: idle baseline, net energy, tokens per joule |
| 2 | INT4 nibble packing and calibrated key scales | SLO attainment, FCFS vs SJF, simulated on the real scheduler | Energy runs: FP16 vs INT8 at four loads, and the chart |
| 3 | The quality table: perplexity, bytes and users for each precision | Chunked prefill and prefix caching, designed, and the backlog | The v1.0 README: every result, labelled, and how to run it |
| 4 | design.md: the KV quantization section, and resume bullets | design.md: the queue-policy decision, and resume bullets | A five-minute demo script, and resume bullets |
| 5 | Track A's questions and answers, and a rehearsal | Track B's questions and answers, and a cross-teach | Track C's questions and answers, and the full rehearsal |
| 6 | Final integration: v1.0 | Final integration: v1.0 | Final integration: v1.0 |

---

## 5. "Behind schedule?" cut list (on the Overview page)

1. Drop first, in this order: the energy runs (keep the measurement code) → the T4 policy sweeps (keep the simulation) → INT4 (keep INT8 with calibrated keys) → the demo's fifth beat.
2. Then trim documents, not tests.
3. Minimum research question: *"FP16 vs INT8 KV cache under a fixed memory cap: users served vs latency vs perplexity."*

---

## 6. Resource shortlist (✓ = URL verified live on 2026-11-26; timestamps marked ⏱ were read from the video's own chapter list)

| Resource | Status | Planned slices |
|---|---|---|
| Karpathy, *Let's build the GPT Tokenizer* (zduSFxRajkE, 133 min) | ✓ ⏱ | W1-D1 00:00:00–00:14:56; B-W3-D4 00:42:47–00:48:21 (decoding) |
| 3B1B, *Transformers, the tech behind LLMs*, DL Ch.5 (wjZofJX0v4M) | ✓ ⏱ | W1-D2 12:27–26:03 |
| 3B1B, *Attention in transformers, step-by-step*, DL Ch.6 (eMlx5fFNoYc) | ✓ ⏱ | W1-D3 1:39–15:44; review 19:19–24:54 |
| 3B1B, *How might LLMs store facts*, DL Ch.7 (9-Jl0dxWQs8) | ✓ ⏱ | A-W3-D2 6:07–15:38 (MLP) |
| Karpathy, *Let's build GPT* (kCc8FmEb1nY, 116 min) | ✓ ⏱ | A-W3-D3 01:24:25–01:37:49 (FFN, residual, layernorm) |
| Umar Jamil, *LLaMA explained: KV-Cache, RoPE, RMSNorm, GQA, SwiGLU* (Mn_9W1nCFLo) | ✓ ⏱ | A-W2-D2 00:08:52–00:24:31 (RMSNorm); A-W2-D5 00:54:00–01:04:07 (GQA) |
| Efficient NLP, *Rotary Positional Embeddings* (o29P0Kpobz0, 11 min) | ✓ ⏱ | A-W2-D3 whole video |
| Efficient NLP, *The KV Cache: Memory Usage in Transformers* (80bIUggRJf4, 8 min) | ✓ ⏱ | W1-D5 whole video |
| EleutherAI blog, *Rotary Embeddings: A Relative Revolution* | ✓ | A-W2-D4 (sections verified in Stage 4) |
| Raschka, LLMs-from-scratch `ch04/03_kv-cache`, `ch04/04_gqa`, `ch05/11_qwen3` | ✓ (folders listed) | W1-D4, A-W4-D2 |
| HF `modeling_qwen2.py` (raw source) | ✓ | A-W2-D1, A-W3-D4 |
| Jay Alammar, Illustrated Transformer / GPT-2 | ✓ | backups / Project Bible links |
| Orca (OSDI '22, USENIX page) | ✓ | B-W4-D1 (sections verified in Stage 4) |
| Anyscale, continuous batching blog | ✓ | B-W3-D1, B-W4 |
| vLLM PagedAttention paper (arXiv 2309.06180) | ✓ | A-W6-D1, B-W6-D2, B-W7-D3 |
| nano-vllm (files confirmed: `engine/{scheduler,block_manager,sequence,llm_engine,model_runner}.py`, `layers/attention.py`, `utils/context.py`) | ✓ | B-W2-D1, B-W2-D3, A-W6-D5 |
| OSTEP ch.17 free-space, ch.18 paging, ch.19 TLBs, ch.7 scheduling (PDFs) | ✓ | B-W6, B-W8-D1 |
| Databricks, LLM Inference Performance Engineering | ✓ | C-W4-D1, A-W4-D5 |
| DistServe (2401.09670), Sarathi-Serve (2403.02310) | ✓ | B-W5-D1, B-W8-D2, B-W8-D3 |
| Grootendorst, Visual Guide to Quantization | ✓ | A-W8-D1 |
| KIVI (2402.02750), KVQuant (2401.18079) | ✓ | A-W8-D2 |
| FastAPI custom-response + lifespan docs; MDN SSE; Python asyncio queue/task docs | ✓ | C-W2, C-W3 |
| OpenAI API reference (completions) | ✓ | C-W2-D2 |
| HF chat templating docs; HF perplexity docs | ✓ | C-W2-D4; A-W8-D1 |
| NVML API docs | ✓ | C-W8-D1 |
| GitHub Actions quickstart; pytest marks; torch.profiler recipe; torch.gather docs | ✓ | W1, A-W7-D3, A-W6-D3 |
| HF LLM course ch.6.5 (BPE) | ✓ | backup for W1-D1 |

To verify in Stage 4 (not yet confirmed): exact section numbers in the Orca, vLLM, Sarathi, KIVI and RoPE papers; the EleutherAI and Grootendorst section headings; Raschka's KV-cache article (the magazine URL resolves; the blog URL blocks bots); the Anyscale vLLM talk (5ZlavKF_98U) didn't return metadata, so it isn't used unless verified.

---

## 7. Repo layout (as built on `reference`)

```
folio/
  interfaces.py
  model/  cache/  quality/        # Track A
  engine/                         # Track B
  server/  bench/                 # Track C
  utils/memory.py
tests/{model,cache,engine,server,bench,quality,e2e}/
scripts/  docs/  notebooks/  results/  notes/{a,b,c}/
roadmap/ (this site)
.github/{workflows/{ci,model-tests,bench-smoke,pages}.yml,CODEOWNERS,pull_request_template.md,ISSUE_TEMPLATE/}
```

---

## 8. Days expected to be tight for 60 minutes

A-W3-D4 (full-logit debugging), A-W6-D3 (gather), B-W5-D3/D4 (integration), C-W3-D2 (async bridge), A-W8-D2 (INT4 and calibration). Each shows the real code in small chunks, and the integration days give some slack.
