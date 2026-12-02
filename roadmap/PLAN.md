# Folio Roadmap — Stage 1 Plan

Status: **approved; revised 2026-11-26 for a 3-month timeline** (13 weeks × 6 days = 78 days per track, Should items moved into the core plan). Stage 2 (schema + renderer) is in progress.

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
| Azure traces | `Azure/AzurePublicDataset` resolves; exact 2023/2024 LLM trace file paths get verified on the C-W9 day |
| lm-eval | repo resolves |

---

## 2. Decisions and assumptions (please confirm or correct)

1. **What `--memory` means.** It is a *total* device budget. KV blocks = (cap − measured weight bytes − fixed activation reserve) / bytes-per-block. Alternative: cap = KV pool only (simpler, but a less honest edge story). **My pick: total budget.**
2. **Energy method.** The headline numbers come from **NVML on a Colab/Kaggle T4, via Zeus** (no sudo needed, repeatable). macOS `powermetrics` needs sudo and is described only as an optional local check.
3. **Benchmark hardware.** The official numbers come from one fixed Colab/Kaggle GPU type (T4), with laptop CPU/MPS for development. Every results JSON records the hardware.
4. **Dtype.** Our forward pass loads BF16 weights. Equivalence tests run in **FP32 on CPU** (tight tolerances); benchmarks run FP16 on GPU. The FP16 KV cache is the baseline for "FP16 vs INT8 vs INT4".
5. **README and design doc** are Must items, but they can't be *finished* by Week 8. `README.md` gets a skeleton in W1 and `docs/design.md` gets sections every week from W4. Final polish is W13. I'm treating "started and kept current by W8" as meeting the rule.
6. **Track owners stay unnamed** (Developer A/B/C) in the site, and no personal details go anywhere.
7. **Deployment.** I'll publish the site as a private claude.ai Artifact, and also keep the source in `roadmap/` plus a `pages.yml` workflow (opened as a PR, never pushed to main).
8. **Week 1 is shared:** the same learning resource each day for all three, with a different build task per track.

---

## 3. Timeline: 13 weeks × 6 days

The timeline changed from 10 weeks to **3 months**. That's **13 weeks × 6 days = 78 working days per track** (Sundays off), 234 day entries in total, and **78 hours per developer** (234 team-hours). Every day is still exactly 60 minutes (~20–25 min learning, ~35–40 min building).

The extra 3 weeks go here:
- **Should items move into the core plan.** Robustness, the scheduling-policy comparison, energy (tokens per joule) and the precision × users × memory-cap grid are scheduled work now, not optional. They're due by the end of Week 11.
- **Week 9 is a consolidation week.** Catch-up time, plus each developer reads the other two tracks' code alongside a learning resource, hardens tests and drafts their part of `design.md`. This serves goal 1: everyone can answer questions about parts they didn't build.
- **Week 12 is the Stretch week**, and it doubles as a second buffer. If the team is behind, Week 12 becomes catch-up and the Stretch items are dropped.

Deadlines by tier:
- **Must:** by the end of Week 8 (unchanged).
- **Should:** by the end of Week 11.
- **Stretch:** Week 12 only.

| Wk | Theme | Milestone (main stays green) | Tag |
|---|---|---|---|
| 1 | Shared foundations | HF baseline runs on every laptop; `interfaces.py` merged; CI green | v0.1 |
| 2 | Parallel start on fakes | A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine | v0.2 |
| 3 | Full model · static batching · real streaming | A: full-model logits match HF · B: static batching passes · C: real model streams through the API | v0.3 |
| 4 | KV cache · continuous batching · metrics | A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines | v0.4 |
| 5 | Packed batching + first integration | Real continuous batching end to end; progression chart up to continuous | v0.5 |
| 6 | Paged memory | A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol | v0.6 |
| 7 | Memory budget | Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous) | v0.7 |
| 8 | INT8 + robustness | **All Must done**: INT8 KV; WikiText-2 FP16 vs INT8 perplexity; memory-cap FP16 vs INT8; latency chart | v0.8 |
| 9 | Consolidation | Every developer has read and quizzed the other two tracks; property tests; design.md draft; full Colab run | v0.9 |
| 10 | Should I | Quality table; scheduling-policy chart; energy numbers | v0.10 |
| 11 | Should II: experiments | **All Should done**: experiment grid runs end to end; research results | v0.11 |
| 12 | Stretch / buffer | Whatever Stretch items fit (INT4, adaptive precision, chunked prefill, prefix caching, LMSYS, Azure) | v0.12 |
| 13 | Finish | Final charts, README, design.md, demo script, blog outline, Q&A rehearsal | v1.0 |

---

## 4. Daily titles — all 234

Tier tags: **[M]** Must, **[S]** Should (now core, due by Week 11), **[X]** Stretch. `→` marks a cross-track dependency (shown on both days in the site). Day 6 of every week is the 60-minute integration day (10 min learning · 20 min merge + integration test · 20 min teach-back · 10 min cross-review).

### Week 1 — Shared foundations (all tracks) [M]

| Day | Shared learning (same for A, B, C) | A builds | B builds | C builds |
|---|---|---|---|---|
| D1 | Tokens & tokenization — Karpathy *Let's build the GPT Tokenizer* 00:00:00–00:14:56 | env + Qwen tokenizer exploration notebook | env + tokenizer exploration | **repo skeleton** (layout, `pyproject.toml`, `.gitignore`, README stub), first commit |
| D2 | Embeddings, unembedding, logits, softmax with temperature — 3B1B Ch.5 12:27–26:03 | `scripts/inspect_model.py`: config + state_dict shapes | `SamplingParams`, `SequenceStatus` drafts | ruff + pytest + markers; `ci.yml` |
| D3 | Self-attention: Q/K/V, attention pattern, masking — 3B1B Ch.6 1:39–15:44 | weight→role map + param count (`docs/model-map.md`) | `Sequence` dataclass + state-machine diagram | `scripts/download_data.sh`, `.vscode/`, PR/issue templates, CODEOWNERS |
| D4 | Multi-head → grouped-query attention; the decoder block — Raschka `ch04/04_gqa` README | compute KV bytes/token from config in code (`folio/utils/memory.py`) | `SchedulerOutput`, `ModelRunner`/`Engine` protocols in `interfaces.py` | branch protection, Projects board, milestones, labels |
| D5 | Autoregressive generation, prefill vs decode, the KV cache idea — Efficient NLP *The KV Cache* 0:00–8:xx | `scripts/hf_baseline.py`: HF `generate()` + timing (shared script) | run baseline; stub `FakeModelRunner` signature | run baseline; stub `FakeEngine` signature |
| D6 | Integration: review + merge `interfaces.py`, CI green, everyone runs the baseline, teach-back, tag v0.1 | | | |

### Track A — Model & Quantization

| ID | Title | Tier | Deps |
|---|---|---|---|
| A-W2-D1 | Reading `modeling_qwen2.py` + safetensors weight loader (`folio/model/loader.py`), tiny random config for CI | M | |
| A-W2-D2 | Token embedding + RMSNorm, equivalence tests vs `Qwen2RMSNorm` | M | |
| A-W2-D3 | RoPE I: intuition, frequencies with θ=1e6, cos/sin cache for head_dim 64 | M | |
| A-W2-D4 | RoPE II: `rotate_half`, applying to q/k at arbitrary positions, test vs HF `apply_rotary_pos_emb` | M | |
| A-W2-D5 | GQA attention I: q/k/v projections **with bias**, reshape to heads, `repeat_kv` (×7), causal mask (manual softmax) | M | |
| A-W2-D6 | Integration day | M | |
| A-W3-D1 | GQA attention II: o_proj, SDPA path, equivalence test vs `Qwen2Attention` | M | |
| A-W3-D2 | SwiGLU MLP (gate/up/down, SiLU), test vs `Qwen2MLP` | M | |
| A-W3-D3 | Decoder block: pre-norm residual stream; stack 24 layers + final norm + tied LM head | M | |
| A-W3-D4 | Full-model logits vs HF; layer-by-layer diff debugging with `hidden_states` | M | |
| A-W3-D5 | Greedy loop (no cache) + chat template; sensible text; first `@pytest.mark.model` test | M | unblocks C-W3-D3 |
| A-W3-D6 | Integration day (no-cache runner handed to C) | M | |
| A-W4-D1 | Sampler: greedy, temperature, top-k, top-p, seeded generator (`folio/model/sampler.py`) | M | used by B-W4 |
| A-W4-D2 | KV cache from first principles; contiguous cache class (`folio/cache/contiguous.py`) | M | |
| A-W4-D3 | Separate prefill and decode paths; position offsets into RoPE | M | |
| A-W4-D4 | Token-identical greedy vs HF `generate(do_sample=False)`, EOS {151645, 151643} | M | unblocks C-W4-D5 |
| A-W4-D5 | Cache vs no-cache speedup; decode is memory-bound (roofline intuition) | M | with C-W4 load gen |
| A-W4-D6 | Integration day | M | |
| A-W5-D1 | Packed variable-length batching: concat tokens, `cu_seqlens`, per-seq positions; `AttnMetadata` | M | |
| A-W5-D2 | Per-sequence (block-diagonal) causal mask for packed prefill | M | |
| A-W5-D3 | Packed prefill through the full model = per-sequence runs | M | |
| A-W5-D4 | Packed decode (one token per seq, per-seq contiguous caches) | M | unblocks B-W5-D3 |
| A-W5-D5 | `ModelRunner.forward` to spec; parity tests against `FakeModelRunner` contract | M | unblocks B-W5-D3 |
| A-W5-D6 | Integration day (real continuous batching end to end) | M | |
| A-W6-D1 | Paged KV layout `[num_blocks, block_size, kv_heads, head_dim]` per layer; slot = block·16 + offset | M | pairs B-W6-D3 |
| A-W6-D2 | Write path: scatter K/V via `slot_mapping` | M | |
| A-W6-D3 | Read path: block-table gather to per-seq K/V | M | |
| A-W6-D4 | Paged attention for prefill + decode; paged = contiguous test | M | |
| A-W6-D5 | Edge cases: lengths 15/16/17, shuffled block tables; read nano-vllm `store_kvcache` | M | |
| A-W6-D6 | Integration day | M | |
| A-W7-D1 | Wire `ModelRunner` to `SchedulerOutput` (slot mappings + block tables from B) | M | needs B-W6-D5 |
| A-W7-D2 | End-to-end paged token-match test through `Engine` | M | unblocks C-W7-D3 |
| A-W7-D3 | `torch.profiler` basics; profile one decode step | M | |
| A-W7-D4 | Top-3 hotspots → `docs/design.md` profiling section; one cheap fix | M | |
| A-W7-D5 | Pre-allocate KV pool from the block count; verify bytes vs formula | M | supports B-W7-D1 |
| A-W7-D6 | Integration day | M | |
| A-W8-D1 | Quantization first principles: scale, zero-point, symmetric absmax; round-trip error tests | M | |
| A-W8-D2 | Granularity: per-token vs per-head vs per-channel; measure on real captured K/V | M | |
| A-W8-D3 | INT8 paged cache: int8 storage + FP16 scales, quantize on write | M | |
| A-W8-D4 | Dequantize on read; greedy-agreement drift test | M | unblocks C-W8-D5 |
| A-W8-D5 | WikiText-2 perplexity harness (sliding window); FP16 vs INT8 perplexity | M | |
| A-W8-D6 | Integration day | M | |
| A-W9-D1 | Cross-read Track B: scheduler + block manager, alongside nano-vllm `scheduler.py`; write 5 questions for B | S | reads B-W4…W7 |
| A-W9-D2 | Cross-read Track C: async bridge + load generator; trace one request through the code | S | reads C-W3…W4 |
| A-W9-D3 | Property-based tests (Hypothesis) for the paged write/gather path | S | |
| A-W9-D4 | `docs/design.md` draft: model and cache decisions in ADR format | M | |
| A-W9-D5 | Catch-up slot, then a full-engine run on Colab (T4) with INT8 | S | |
| A-W9-D6 | Integration day + mid-project review | M | |
| A-W10-D1 | Quality table: perplexity across FP16/INT8 × block sizes | S | |
| A-W10-D2 | Per-layer quantization error: which layers' K/V suffer most | S | |
| A-W10-D3 | Profile dequantization overhead in decode (`torch.profiler`) | S | |
| A-W10-D4 | Vectorize the INT8 dequant + gather hot path; re-measure | S | |
| A-W10-D5 | Export `results/quality.json` for the experiment grid | S | feeds C-W11-D2 |
| A-W10-D6 | Integration day | M | |
| A-W11-D1 | Quality axis of the grid runs (perplexity per precision setting) | S | with C-W11-D3 |
| A-W11-D2 | Greedy agreement vs FP16 on the ShareGPT 1,000-prompt sample | S | |
| A-W11-D3 | Perplexity vs context length under INT8 | S | |
| A-W11-D4 | Quality results notebook + charts | S | feeds C-W11-D4 |
| A-W11-D5 | A's results section for `docs/design.md` | S | |
| A-W11-D6 | Integration day | M | |
| A-W12-D1 | INT4 nibble packing: pack/unpack two values per byte | X | |
| A-W12-D2 | INT4 KV cache with group scales | X | |
| A-W12-D3 | INT4 perplexity + memory numbers | X | feeds C-W12 |
| A-W12-D4 | Adaptive-precision hook (precision per block) | X | pairs B-W12-D1 |
| A-W12-D5 | lm-eval accuracy on one small task (FP16 vs INT8) | X | |
| A-W12-D6 | Integration day | M | |
| A-W13-D1 | Final quality runs on the benchmark GPU | M | |
| A-W13-D2 | Final `docs/design.md` A sections: model, paged attention, quantization, rejected alternatives | M | |
| A-W13-D3 | Q&A rehearsal I: own track | M | |
| A-W13-D4 | Cross-teach: explain B's scheduler and C's metrics back to the team | M | |
| A-W13-D5 | Demo rehearsal + resume bullet with real numbers | M | |
| A-W13-D6 | Final integration: v1.0 | M | |

### Track B — Engine (scheduler & memory)

| ID | Title | Tier | Deps |
|---|---|---|---|
| B-W2-D1 | Request lifecycle: `Sequence` methods (append, lengths, finish checks); read nano-vllm `sequence.py` | M | |
| B-W2-D2 | Fakes vs mocks; deterministic `FakeModelRunner` with configurable latency | M | |
| B-W2-D3 | `Engine.add_request / step / abort` with a FIFO scheduler | M | unblocks C-W3 (real-ish engine) |
| B-W2-D4 | Stop conditions (max_tokens, EOS ids, stop strings); `RequestOutput` deltas | M | |
| B-W2-D5 | State-transition tests (pytest parametrize) | M | |
| B-W2-D6 | Integration day | M | |
| B-W3-D1 | Why batch: GPU utilization; static batching intro (Anyscale blog, first half) | M | |
| B-W3-D2 | Static batch scheduler: `max_batch_size`, run-to-completion, wasted-slots metric | M | |
| B-W3-D3 | `SchedulerOutput` for prefill vs decode steps (packed interface) | M | |
| B-W3-D4 | Incremental detokenization for streaming (UTF-8 partial tokens) | M | used by C streaming |
| B-W3-D5 | Static batching tests + wasted-slots numbers | M | |
| B-W3-D6 | Integration day | M | |
| B-W4-D1 | Orca: iteration-level scheduling, selective batching | M | |
| B-W4-D2 | Continuous scheduler: waiting/running queues, admit every step up to `max_num_seqs` | M | |
| B-W4-D3 | Retire finished sequences every step; mid-batch joins; step timeline log | M | |
| B-W4-D4 | Tests: join/leave mid-batch; steps-to-drain vs static | M | |
| B-W4-D5 | Timing stamps (arrival, first token, each token, finish) for TTFT/TPOT; abort mid-batch | M | feeds C-W4 |
| B-W4-D6 | Integration day | M | |
| B-W5-D1 | Token budget `max_num_batched_tokens`; prefill/decode interference (Sarathi-Serve) | M | |
| B-W5-D2 | Prefill-vs-decode priority + budget enforcement tests | M | |
| B-W5-D3 | Integrate A's real packed `ModelRunner` | M | needs A-W5-D5 (FakeModelRunner until then) |
| B-W5-D4 | Integrate C's async bridge: continuous batching through the API | M | needs C-W3-D5 |
| B-W5-D5 | E2E test: 8 concurrent requests = sequential outputs | M | |
| B-W5-D6 | Integration day | M | |
| B-W6-D1 | OS paging from first principles (OSTEP ch.18) | M | |
| B-W6-D2 | Fragmentation (internal/external); `BlockAllocator` free list | M | |
| B-W6-D3 | `BlockTable` per sequence; slot-mapping computation | M | pairs A-W6-D1 |
| B-W6-D4 | Free on finish/abort; `can_allocate`/`can_append`; exhaustion tests | M | |
| B-W6-D5 | `BlockManager` inside the scheduler (allocate on admit, append on decode) on the fake runner | M | unblocks A-W7-D1 |
| B-W6-D6 | Integration day | M | |
| B-W7-D1 | Memory budget: bytes → blocks with the 12,288 B/token formula; `--memory` | M | |
| B-W7-D2 | Admission control with a watermark | M | |
| B-W7-D3 | Preemption by recompute: victim choice, free, requeue at front | M | unblocks C-W7-D3 |
| B-W7-D4 | "Never exceed the cap" invariant + randomized load test; BurstGPT burst | M | with C BurstGPT replay |
| B-W7-D5 | Swapping vs recompute (conceptual); preemption counters; design.md notes | M | |
| B-W7-D6 | Integration day | M | |
| B-W8-D1 | Client disconnect → abort; freeing blocks on abort | S | pairs C-W8-D2 |
| B-W8-D2 | Per-request timeouts and a maximum waiting-queue length | S | |
| B-W8-D3 | Backpressure: reject with HTTP 429 when the queue is full | S | pairs C-W8-D2 |
| B-W8-D4 | Per-step engine stats (running, waiting, free blocks, preemptions) for experiments | M | feeds C-W8-D1 |
| B-W8-D5 | Overload stress test; stable under overload | S | |
| B-W8-D6 | Integration day | M | |
| B-W9-D1 | Cross-read Track A: paged attention + INT8 cache, alongside vLLM paper §4; write 5 questions for A | S | reads A-W6…W8 |
| B-W9-D2 | Cross-read Track C: metrics + load generator; recompute one TTFT by hand from a results JSON | S | reads C-W4…W7 |
| B-W9-D3 | Property-based tests (Hypothesis) for allocator and scheduler invariants | S | |
| B-W9-D4 | `docs/design.md` draft: engine decisions in ADR format | M | |
| B-W9-D5 | Catch-up slot, then a full-engine BurstGPT run on Colab | S | |
| B-W9-D6 | Integration day + mid-project review | M | |
| B-W10-D1 | Scheduling theory: FCFS, SJF, starvation, Little's law (OSTEP ch.7) | S | |
| B-W10-D2 | Pluggable policy interface; FCFS policy | S | |
| B-W10-D3 | SJF by prompt length; aging against starvation | S | |
| B-W10-D4 | TTFT-SLO attainment runs with C's load generator | S | needs C-W6-D5 |
| B-W10-D5 | Policy comparison chart + starvation write-up | S | |
| B-W10-D6 | Integration day | M | |
| B-W11-D1 | Policy × memory cap runs | S | with C-W11-D3 |
| B-W11-D2 | Preemption cost: recomputed tokens and the TTFT they cost | S | |
| B-W11-D3 | Sweep `max_num_seqs` / `max_num_batched_tokens` under a cap | S | |
| B-W11-D4 | Fairness and starvation analysis on BurstGPT | S | |
| B-W11-D5 | B's results section for `docs/design.md` | S | |
| B-W11-D6 | Integration day | M | |
| B-W12-D1 | Adaptive-precision trigger under memory pressure | X | pairs A-W12-D4 |
| B-W12-D2 | Slack-based SLO policy (goodput) | X | |
| B-W12-D3 | Chunked prefill (Sarathi-Serve) | X | |
| B-W12-D4 | Prefix caching I: block hashing and reference counts | X | |
| B-W12-D5 | Prefix caching II: reuse on shared system prompts; measure hits | X | |
| B-W12-D6 | Integration day | M | |
| B-W13-D1 | Final scheduling runs | M | |
| B-W13-D2 | Final `docs/design.md` B sections | M | |
| B-W13-D3 | Q&A rehearsal I: own track | M | |
| B-W13-D4 | Cross-teach: explain A's paged attention/quant and C's bridge | M | |
| B-W13-D5 | Demo rehearsal + resume bullet | M | |
| B-W13-D6 | Final integration: v1.0 | M | |

### Track C — Serving & Evaluation

| ID | Title | Tier | Deps |
|---|---|---|---|
| C-W2-D1 | HTTP + FastAPI first steps; app factory, `/health`, `FakeEngine` | M | |
| C-W2-D2 | OpenAI request/response schemas with pydantic | M | |
| C-W2-D3 | SSE wire format + `StreamingResponse`; `/v1/completions` streaming | M | |
| C-W2-D4 | `/v1/chat/completions` + `apply_chat_template` | M | |
| C-W2-D5 | Test with curl, the OpenAI Python SDK and httpx | M | |
| C-W2-D6 | Integration day | M | |
| C-W3-D1 | asyncio: event loop, tasks, queues | M | |
| C-W3-D2 | Async engine bridge: background loop, `asyncio.to_thread(engine.step)`, per-request queues | M | |
| C-W3-D3 | FastAPI lifespan starts the loop; wire A's no-cache runner | M | needs A-W3-D5 |
| C-W3-D4 | ShareGPT loader: fields, filters, Qwen length stats, seed=0 sampling | M | |
| C-W3-D5 | Real model streams through the API; disconnect handling | M | unblocks B-W5-D4 |
| C-W3-D6 | Integration day | M | |
| C-W4-D1 | Metrics: TTFT, TPOT, ITL, E2E, throughput (Databricks blog) | M | |
| C-W4-D2 | Async load-generator client with per-chunk timestamps | M | |
| C-W4-D3 | Poisson arrivals (exponential gaps, seeded) | M | |
| C-W4-D4 | Percentiles p50/p99; results JSON schema | M | |
| C-W4-D5 | Naive vs KV-cache baseline numbers | M | needs A-W4-D4 |
| C-W4-D6 | Integration day | M | |
| C-W5-D1 | BurstGPT replay with time scaling | M | |
| C-W5-D2 | Request-rate sweep harness | M | |
| C-W5-D3 | Static vs continuous benchmark | M | needs B-W4-D4 |
| C-W5-D4 | matplotlib progression chart | M | |
| C-W5-D5 | `bench-smoke.yml` CI job uploading results JSON | M | |
| C-W5-D6 | Integration day | M | |
| C-W6-D1 | Benchmark methodology: warmup, repeats, variance | M | |
| C-W6-D2 | Memory tracking: CUDA stats, MPS, psutil RSS | M | |
| C-W6-D3 | Repeats + confidence intervals; environment capture | M | |
| C-W6-D4 | Colab/Kaggle runner notebook; `docs/benchmarking.md` protocol | M | |
| C-W6-D5 | Goodput + TTFT-SLO attainment computation | M | unblocks B-W10-D4 |
| C-W6-D6 | Integration day | M | |
| C-W7-D1 | Memory-cap experiment design: defining "max simultaneous users" | M | |
| C-W7-D2 | Contiguous vs paged configs under a cap | M | |
| C-W7-D3 | Run the memory-cap experiment | M | needs A-W7-D2, B-W7-D3 |
| C-W7-D4 | Memory chart | M | |
| C-W7-D5 | Add paged point to the progression chart | M | |
| C-W7-D6 | Integration day | M | |
| C-W8-D1 | Latency chart: p50/p99 TTFT vs request rate on the paged engine | M | uses B-W8-D4 |
| C-W8-D2 | API polish: `usage`, `finish_reason`, stop, error responses, 429 | M | pairs B-W8-D1/D3 |
| C-W8-D3 | One command regenerates every chart from results JSON | M | |
| C-W8-D4 | README skeleton with chart slots + reproduction commands | M | |
| C-W8-D5 | Memory-cap experiment FP16 vs INT8 (memory chart, INT8 axis) | M | needs A-W8-D4 |
| C-W8-D6 | Integration day | M | |
| C-W9-D1 | Cross-read Track A: forward pass + INT8 cache; write 5 questions for A | S | reads A-W2…W8 |
| C-W9-D2 | Cross-read Track B: scheduler + preemption, alongside the Anyscale blog; write 5 questions for B | S | reads B-W4…W7 |
| C-W9-D3 | Reproducibility audit: rerun one benchmark, compare variance to the protocol | S | |
| C-W9-D4 | `docs/design.md` draft: serving and evaluation decisions in ADR format | M | |
| C-W9-D5 | Catch-up slot, then the full benchmark suite on Colab | S | |
| C-W9-D6 | Integration day + mid-project review | M | |
| C-W10-D1 | Power vs energy; measurement methods (Zeus docs) | S | |
| C-W10-D2 | Energy meter abstraction; NVML via Zeus on Colab | S | |
| C-W10-D3 | Idle-baseline subtraction; tokens per joule | S | |
| C-W10-D4 | Energy runs FP16 vs INT8 | S | |
| C-W10-D5 | Energy vs number of simultaneous users | S | |
| C-W10-D6 | Integration day | M | |
| C-W11-D1 | Config-driven experiment harness (YAML grid) | S | |
| C-W11-D2 | Grid runner: precision × users × memory cap | S | uses A-W10-D5 |
| C-W11-D3 | Grid runs on Colab | S | with A-W11-D1, B-W11-D1 |
| C-W11-D4 | Research results: analysis + charts | S | |
| C-W11-D5 | Goodput and SLO attainment across the grid | S | |
| C-W11-D6 | Integration day | M | |
| C-W12-D1 | LMSYS-Chat-1M loader (gated) | X | |
| C-W12-D2 | Azure trace replay | X | |
| C-W12-D3 | `/metrics` endpoint (Prometheus format) | X | |
| C-W12-D4 | Second-workload runs (LMSYS / Azure) | X | |
| C-W12-D5 | INT4 points on the memory chart | X | needs A-W12-D3 |
| C-W12-D6 | Integration day | M | |
| C-W13-D1 | Final runs on the benchmark GPU | M | |
| C-W13-D2 | Final charts | M | |
| C-W13-D3 | README with charts | M | |
| C-W13-D4 | Demo video script + blog outline | M | |
| C-W13-D5 | Q&A rehearsal + resume bullet | M | |
| C-W13-D6 | Final integration: v1.0 | M | |

---

## 5. "Behind schedule?" cut list (goes on the Overview page)

1. Week 12 Stretch items go first: adaptive precision, INT4, slack-SLO, chunked prefill, prefix caching, LMSYS, Azure, lm-eval, `/metrics`. Week 12 becomes catch-up.
2. If still behind after Week 9, trim the Should items in this order:
   - energy vs number of users (C-W10-D5)
   - per-layer quantization error (A-W10-D2)
   - the scheduling-parameter sweep (B-W11-D3)
   - the full grid (fall back to 2 precisions × 3 user counts at one cap)
   - energy entirely
   - the policy comparison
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
| OSTEP ch.17 free-space, ch.18 paging, ch.19 TLBs, ch.7 scheduling (PDFs) | ✓ | B-W6, B-W10-D1 |
| Databricks, LLM Inference Performance Engineering | ✓ | C-W4-D1, A-W4-D5 |
| DistServe (2401.09670), Sarathi-Serve (2403.02310) | ✓ | B-W5-D1, B-W12-D2/D3 |
| Grootendorst, Visual Guide to Quantization | ✓ | A-W8-D1 |
| KIVI (2402.02750), KVQuant (2401.18079) | ✓ | A-W8-D2, A-W12-D2 |
| FastAPI custom-response + lifespan docs; MDN SSE; Python asyncio queue/task docs | ✓ | C-W2, C-W3 |
| OpenAI API reference (completions) | ✓ | C-W2-D2 |
| HF chat templating docs; HF perplexity docs | ✓ | C-W2-D4; A-W8-D5 |
| Linux powercap docs; Zeus docs (repo moved to `ml-energy/zeus`, ✓); NVML API docs | ✓ | C-W10 |
| GitHub Actions quickstart; pytest marks; torch.profiler recipe; torch.gather docs | ✓ | W1, A-W7-D3, A-W6-D3 |
| HF LLM course ch.6.5 (BPE) | ✓ | backup for W1-D1 |

To verify in Stage 4 (not yet confirmed): exact section numbers in the Orca, vLLM, Sarathi, KIVI and RoPE papers; the EleutherAI and Grootendorst section headings; Raschka's KV-cache article (the magazine URL resolves; the blog URL blocks bots); Azure trace file names; the Anyscale vLLM talk (5ZlavKF_98U) didn't return metadata, so it isn't used unless verified.

---

## 7. Repo layout the days will target

```
folio/
  interfaces.py
  model/{loader,config,layers,rope,attention,mlp,qwen2,sampler,runner}.py
  cache/{contiguous,paged,quant}.py
  engine/{sequence,scheduler,policies,block_manager,engine,fake_runner}.py
  server/{app,schemas,bridge,fake_engine,chat}.py
  bench/{datasets,loadgen,arrivals,metrics,memory,energy,harness,plots}.py
  utils/memory.py
tests/{model,cache,engine,server,bench}/
scripts/{download_data.sh,hf_baseline.py,inspect_model.py}
configs/experiments/*.yaml
docs/{design.md,benchmarking.md,model-map.md}
notes/{a,b,c}/WxDy.md
results/ (raw/ ignored)
roadmap/ (this site)
.github/{workflows/{ci,model-tests,bench-smoke,pages}.yml,CODEOWNERS,pull_request_template.md,ISSUE_TEMPLATE/}
```

---

## 8. Days I already expect to be tight for 60 minutes

A-W3-D4 (full-logit debugging), A-W6-D3 (gather), B-W5-D3/D4 (integration), C-W3-D2 (async bridge), A-W8-D5 (perplexity harness). Each of these will get heavier starter code and a hard-part breakdown, and the integration days plus the Week 9 and Week 12 buffers give slack.
