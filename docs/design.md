# Folio design notes

## Engine (Track B)

### Request lifecycle

Every request is a `Sequence` (in `folio/interfaces.py`) with one of six statuses.

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (memory available)
    RUNNING --> PREEMPTED: memory needed by others
    PREEMPTED --> RUNNING: re-admitted (prefill again)
    RUNNING --> FINISHED_STOPPED: end-of-sequence or stop string
    RUNNING --> FINISHED_LENGTH: reached max_tokens
    WAITING --> FINISHED_ABORTED: client disconnected
    RUNNING --> FINISHED_ABORTED: client disconnected
    PREEMPTED --> FINISHED_ABORTED: client disconnected
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH --> [*]
    FINISHED_ABORTED --> [*]
```

### What a step costs

Measured with `scripts/hf_baseline.py` (Hugging Face `generate()`, greedy, FP16, KV cache on)
on an Apple laptop GPU (MPS), 40-token prompt, 64 new tokens:

| | |
|---|---|
| TTFT (prefill + first token) | 28 ms |
| TPOT (each later token) | 14.4 ms |
| One user's speed | 1000 ÷ 14.4 ≈ 70 tokens/s |

**Why one-at-a-time serving fails.** Ten users who each want to read at 45 tokens/s need
10 × 45 = 450 tokens/s in total. Served one after another, each token would have to take
1000 ÷ 450 ≈ 2.2 ms, six times faster than our 14.4 ms. At 70 tokens/s, sequential serving
keeps only one or two users happy.

**Why batching is the way out.** A decode step for one token is memory-bound: most of its
14.4 ms goes into reading all 494 M weights. If one step produces a token for every user at
once, the weights are read once for the whole batch, so ten users cost little more than one.
That is what the engine is built to do, starting with static batching in Week 3.

### Why batch

`scripts/batch_scaling.py` times one decode step (one new token for every sequence, with a
32-token KV cache) as the batch grows. Apple laptop GPU (MPS), FP16:

| Sequences per step | Step time | Tokens/s | Step time vs 1 sequence |
|---|---|---|---|
| 1 | 14.2 ms | 70 | 1.00× |
| 2 | 18.9 ms | 106 | 1.33× |
| 4 | 19.1 ms | 209 | 1.34× |
| 8 | 19.5 ms | 409 | 1.37× |
| 16 | 23.5 ms | 681 | 1.65× |

Sixteen sequences cost only 1.65× the time of one, so throughput rises almost 10×. A decode
step is dominated by reading the weights from memory, and that read is shared by the whole
batch. On the CPU (float32) the step time triples from 1 to 16 sequences, but throughput
still rises 5× (24 → 125 tokens/s).

### Static vs continuous batching

Eight requests needing 20, 50, 200, 30, 40, 10, 60 and 25 tokens, all arriving at once,
up to 4 running at a time (`tests/engine/test_compare.py`, fake model, one token per step):

| Policy | Total steps | Mean completion step | Slot utilization |
|---|---|---|---|
| One at a time (FIFO) | 435 | 274.4 | — |
| Static batching | 260 | 154.4 | 41.8% |
| Continuous batching | 204 | 74.0 | — |

Continuous batching refills a slot the step after a request finishes, so short requests
never wait for the longest member of a group: mean completion drops by more than half.

**It can take more steps in total.** With 2 slots and requests of 10, 1, 1 and 1 tokens,
static batching takes 11 steps and continuous takes 12, because each newcomer's prefill step
pauses the running request. But the mean completion falls from 8.25 to 4.5 steps: three users
get their answer almost at once instead of waiting for the long one. Users feel completion
time, not total steps.

The real scheduler matches the simulator (`folio/engine/sim.py`) step for step on workload_8
and on 50 random workloads.

### Prefill stalls running requests

`scripts/measure_stalls.py`: four requests are decoding (25 ms per step) when long prompts
arrive; prefill costs 2 ms per prompt token (fake timings, prefill-first scheduling).

| Token budget | Newcomers | Longest gap for a running request |
|---|---|---|
| 4,096 | one 1,000-token prompt | 2,025 ms |
| 512 | two 400-token prompts | 1,625 ms |

A prefill step processes only the newcomers, so every running request waits for it: one
decode step (25 ms) becomes a two-second freeze in the middle of a reply. The token budget
splits the two prompts into separate steps, but prefill-first runs those steps back to back,
so the freeze barely shrinks. Interleaving decode steps between prefills (decode-first, next)
or splitting a long prompt into chunks (chunked prefill) are the ways out.

### Prefill-first vs decode-first

`scripts/compare_policies.py`: six long replies stream while a 100-token newcomer arrives
every 12 steps (fake timings: decode 25 ms per step, prefill 2 ms per prompt token).

| Policy | Newcomer TTFT (mean) | Stalls in long replies | Longest gap |
|---|---|---|---|
| Prefill-first | 201 ms | 174 | 225 ms |
| Decode-first (max wait 10 steps) | 2,120 ms | 162 | 225 ms |

Decode-first makes newcomers wait ten times longer and saves only a few stalls: slots free up
one at a time, so it can rarely group several newcomers into one prefill, and every newcomer
still needs its own 200 ms prefill. **Folio keeps prefill-first as the default.** Shrinking the
stalls themselves needs chunked prefill: splitting a long prompt across several steps. It is
designed, not built: see [future-work.md](future-work.md).

### Watching the engine: GET /v1/engine/stats

`engine.stats()` returns how many requests are running, waiting and finished, how many prefill
and decode steps ran, and the size and duration of the latest step. The server exposes it at
`GET /v1/engine/stats`; C's sweep waits on it until the server is idle between rates. Polling it
during a load test shows batches filling as requests arrive and draining as they finish.

## Paged KV memory

### Paging, borrowed from operating systems

The KV cache is managed the way an operating system manages RAM (vLLM's PagedAttention paper
makes the same comparison):

| Operating system | Folio |
|---|---|
| Physical memory, cut into pages | The KV pool, cut into blocks of 16 tokens |
| A process | A sequence (one request) |
| A virtual page | A logical block: positions 0-15 are block 0, 16-31 block 1, ... |
| The page table | The block table: logical block i lives in physical block `table[i]` |
| The free list of pages | `BlockAllocator`'s free list |
| Allocating on demand when memory is touched | Adding a block when a sequence's next token needs one |
| Swapping pages to disk | Preemption: recompute or swap a sequence's KV (Week 7) |

Where the analogy ends: there is no hardware doing the translation (Folio computes each
token's slot itself, `slot = table[pos // 16] * 16 + pos % 16`), every block is the same size
so there is no fragmentation between blocks, and a sequence only ever grows at its end.

## Memory management

### From a cap to blocks

`--memory` is the whole budget. Weights (988 MB for Qwen in FP16) and an activation reserve
(256 MiB by default) come off the top; what is left becomes the paged pool, rounded down to
whole 16-token blocks (`folio/engine/budget.py`). At `--memory 2GiB` that is 4,531 blocks,
72,496 tokens. The pool is allocated once at startup and never grows, so the server can't
exceed its cap however many requests arrive.

### Who may start

- **Never fits** (prompt + max_tokens needs more blocks than the pool has, or exceeds
  `--max-model-len`): rejected at once with HTTP 400. Waiting would never help.
- **Fits, but not now:** waits in queue order (arrival order by default; see "Queue policies").
  Nobody overtakes the head of the queue.
- **Queue full** (`--max-waiting`): HTTP 429 with `Retry-After`, so clients back off.
- A **watermark** (1% of blocks) stays free at admission, so running requests can still grow.

### When memory runs out mid-decode: preemption by recompute

Every decode step, each running sequence (oldest first) needs room for its next token. If no
block is free, the **newest** running sequence is preempted: its blocks are freed and it goes
to the **front** of the waiting queue. When it is readmitted, its prompt and every token it
already generated are prefilled again, rebuilding its KV in one step. Its output so far is
kept, so the client never sees a repeated token.

**Why the newest:** it has done the least work, so recomputing it is cheapest, and the oldest
requests (closest to finishing) keep going.

**Why recompute and not swap:** swapping copies a victim's KV to CPU memory and back. For
Qwen that is 12 KiB per token each way; a 1,000-token sequence is 12 MB. Recompute redoes a
prefill, which is fast on a GPU because it processes all tokens in parallel. vLLM made the
same choice by default for the same reason. Swap would also need a second, CPU-side memory
budget, and on an edge device the CPU memory *is* the cap.

**Measured cost** (Apple laptop CPU, float32, informal: 8 requests of 200 prompt + 150 output
tokens, needing 176 blocks in total):

| KV pool | preemptions | recomputed tokens | share of processed tokens | wall time |
|---|---|---|---|---|
| 400 blocks (fits) | 0 | 0 | 0% | 12.8 s |
| 120 blocks | 3 | 835 | 23% | 20.0 s |

Preemption keeps the server inside its cap and every request correct, but it is not free:
here a quarter of the model's work was recomputation. The scheduler logs a warning when
preemptions pile up (more than 10 in 50 steps), which means the cap is too small for the load.

## Profiling findings

**Setup:** Apple laptop CPU, float32, paged engine, 12 sequences decoding together, 300-token
prompts, after 10 warm-up decode steps; 5 steps profiled with `scripts/profile_decode.py`.
One decode step took about 136 ms. These are informal laptop numbers; the official
ones come from the T4.

| # | Hotspot | Share of the step | Why | Essential? |
|---|---|---|---|---|
| 1 | `aten::mm` / `addmm` (the linear layers) | ~44% self | Every weight is read once per step: this is the real work of decoding | Yes |
| 2 | `folio.repeat_kv` (`repeat_interleave` → `copy_`) | ~20% total | Copies each sequence's 2 KV heads 7 times so 14 query heads can use them | No: SDPA can broadcast KV heads itself |
| 3 | `folio.kv_read` (`index` + `copy_`) | ~15% total | Gathers one sequence's blocks at a time: 24 layers × 12 sequences = 288 small gathers per step | Partly: one batched gather would do |

`folio.decode_sdpa` adds another ~12%: 288 tiny attention calls per step instead of 24.
Together, the per-sequence decode loop (2 + 3 + SDPA) is about 47% of the step, more than the
weights. **The fix (A-W7-D4):** one batched decode attention per layer.

### The fix: batched decode attention

Each layer now gathers every sequence's blocks with one indexing operation (block tables
padded to the longest, padding hidden by the attention mask) and calls SDPA once with
`enable_gqa=True`, which shares each KV head with its 7 query heads without copying.

**Measured** (same setup, median decode step over 30 steps, 3 repeats, mean ± 95% CI):
114.8 ± 2.7 ms → **72.7 ± 2.6 ms, 37% faster**. The intervals don't overlap. The paged
token-match tests (tiny model, and real Qwen against Hugging Face) still pass.

**Left as is:** the linear layers (essential work) and the Python that builds each step's
inputs (`folio.prepare_inputs`, not in the top 25 rows).

## KV quantization (Track A)

### What is stored

| Pool | Codes per token and head | Scales | Bytes per token (Qwen) |
|---|---|---|---|
| `PagedKVPool` (FP16) | 64 × 2 B | none | 12,288 |
| `Int8PagedKVPool` | 64 × 1 B, codes −127..127 | one FP16 per token and head | 6,336 (1.94× fewer) |
| `Int4PagedKVPool` | 32 B, two codes −7..7 per byte | one FP16 per 32 values | 3,456 (3.56× fewer) |

Quantization is symmetric absmax: `scale = max |x| / levels`, `code = round(x / scale)`. The
scale is rounded to FP16 *before* the codes are computed, so writer and reader use the same
number. The pool quantizes on `write` and dequantizes on `gather`; attention never sees codes.
INT4 packs codes as `code + 8` (1..15) into nibbles: `byte = low | high << 4`.

### The finding: Qwen's keys have outlier channels

Plain INT8 raised perplexity by 3.9%, far more than 8-bit rounding should. A one-off
experiment that quantized only keys or only values (2 windows of 256 tokens) put **all of the
loss in the keys**: values alone were free. A few key channels in every layer are 30–40× larger
than the median channel, so they set the scale for the whole head and every other channel
is rounded to a handful of codes. INT4, with only 7 levels each side, collapsed (+189%).

### The fix: calibrated per-channel key scales

`scripts/calibrate_kv.py` runs 1,024 tokens of WikiText-2 *train* through the model and
records each key channel's largest |value| per layer and KV head (`folio/quality/calibrate.py`).
The pool divides keys by those numbers before quantizing and multiplies them back after
dequantizing, so every channel uses the full code range. The scales are fixed (13 KB,
`results/kv-calibration.pt`) and loaded with `--kv-calibration`; nothing is computed per request.

| KV cache | Perplexity change vs unquantized |
|---|---:|
| INT8 | +3.9% → **+0.1%** with calibrated keys |
| INT4 | +189% → **+11.7%** with calibrated keys |

(The quality table in the README: 1,792 tokens of WikiText-2 *test*, laptop CPU, informal.)

### Alternatives we rejected

- **Per-channel key scales computed online (as in KIVI).** KIVI quantizes keys per channel
  over groups of tokens and keeps the newest tokens in full precision until a group fills. That
  needs a full-precision buffer and scales per token group; Folio's pool writes each token once,
  into a fixed block layout. Offline smoothing gets most of the benefit with no layout change.
- **Calibrating on the test text.** It would flatter the numbers: the scales come from the
  train split, and the quality table is measured on the test split.
- **INT4 groups of 64** (one scale per head). In our experiments (2 windows of 256 tokens)
  they were close to groups of 32 when calibrated on 1,024 tokens, but fell behind with a short
  120-token calibration text (perplexity 25.8 vs 22.1). Groups of 32 cost 96 B more per token
  and are less sensitive to the calibration text, so we kept them.
- **Keeping values in FP16 and quantizing only keys** (values were free in INT8). It saves
  only half the bytes, and the point of the cache is users per GiB.

### What it does not buy

Speed. `gather` expands codes back to float before attention, so a quantized step does
extra work and we claim no speed-up (we did not measure one). The win is
capacity: under the same 1 GiB of KV, 165 users (INT8) or 303 (INT4) instead of 85, with
1,024-token requests. Dequantizing inside attention is on the backlog
([future-work.md](future-work.md)).

## Queue policies (Track B)

### Who goes first when not everyone can run

`ContinuousScheduler` takes a `queue_policy` (`folio/engine/policy.py`, `--queue-policy`).
Before each step it reorders the waiting queue; admission is unchanged, so the memory
guarantees above still hold.

- **FCFS:** arrival order. Fair, but one long prompt at the head delays every short request
  behind it (head-of-line blocking).
- **SJF + aging:** shortest prompt first, `priority = prompt_tokens - aging × seconds_waited`.
  The prompt is the only length known on arrival, and it sets the prefill's cost. Aging (100
  tokens per second by default) guarantees a long prompt eventually starts: a 2,000-token prompt
  that has waited 19.5 s ranks with a 50-token newcomer. Preempted sequences always go first.

### How it was measured: the real scheduler in virtual time

`folio/bench/policy_sim.py` runs the real `ContinuousScheduler` and `BlockManager` with a fake
runner that advances a virtual clock by a cost model (prefill 20 ms + 0.2 ms per prompt token,
decode 30 ms per step). 500 requests, 80% short prompts (50–200 tokens) and 20% long
(1,000–3,000), Poisson arrivals; the scheduler, engine and clock are the production code.
Capacity is about 4.8 requests per second with this mix. The T4 measures the same comparison
with real timings (notebook cell 11, `--from-sweeps`).

| Rate | TTFT ≤ 1 s, FCFS | TTFT ≤ 1 s, SJF | Long prompts' TTFT p99, FCFS → SJF |
|---|---:|---:|---|
| 1 req/s | 1.00 | 1.00 | 1.0 s → 1.0 s |
| 2.5 req/s | 0.81 | 0.89 | 3.1 s → 9.2 s |
| 3 req/s | 0.27 | 0.71 | 9.3 s → 19.9 s |

### Decision

**FCFS stays the default.** SJF only matters near capacity, where it keeps more short requests
inside the SLO by making the long ones wait about twice as long. That trade is right when
most requests are short and interactive (chat) and wrong when long requests are the important
ones (summarizing documents), so it is a flag, not the default.

### Alternatives we rejected

- **SJF on predicted output length.** Better in principle (the answer is most of a request's
  cost), but needs a length predictor we could not validate in time. On the backlog.
- **Strict priority classes.** Needs clients to label requests; the OpenAI API has no field for it.
- **SJF without aging.** Under a steady stream of short requests a long prompt never starts
  (`test_aging_prevents_starvation` checks both cases); aging bounds its wait to roughly
  its prompt length ÷ the aging rate, plus the time to drain what is already running.
