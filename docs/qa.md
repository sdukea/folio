# Questions we expect, and our answers

Every developer must be able to answer every question here, not only their own track's.
Each answer names where to look, so it can be shown, not just said. Rehearse by having
someone from another track ask them in random order.

## Model & Quantization (Track A)

**How do you know your model is correct?**
Greedy output matches Hugging Face token for token on the real weights, and every module
(RMSNorm, RoPE, attention, MLP) matches its Hugging Face counterpart (`tests/model/`).
`scripts/diff_vs_hf.py` compares layer by layer, so a bug shows up in the layer that has it.

**What does the KV cache save, and what does it cost?**
Without it, each new token recomputes attention over the whole sequence. With it, each step
processes one token and reads the stored keys and values. The cost is memory: 12,288 B per
token for Qwen in FP16 (2 × 24 layers × 2 KV heads × 64 × 2 B).

**Why grouped-query attention matters for memory.**
Qwen has 14 query heads but only 2 KV heads, so the cache is 7× smaller than with full
multi-head attention. Batched decode shares each KV head with its 7 query heads without
copying (`enable_gqa=True`).

**Why is paged attention exactly equal to the contiguous cache?**
It stores the same keys and values; only where they live changes. `gather` reassembles a
sequence's blocks in order before attention. Tested: paged = contiguous, and the paged engine
matches Hugging Face (`tests/e2e/test_paged_token_match.py`).

**Why did plain INT8 lose 3.9% perplexity?**
A few key channels in every layer are 30–40× larger than the median, so one absmax scale per
head leaves the ordinary channels with very few codes. Values quantize almost for free.

**How does calibration fix it, and isn't it cheating?**
Keys are divided by fixed per-channel scales before quantizing and multiplied back after.
The scales come from WikiText-2 *train*; perplexity is measured on *test*. Nothing is tuned on
the evaluation text.

**Why groups of 32 for INT4?**
Smaller groups mean an outlier affects fewer values. 32 cost 96 B more per token than 64 and
were less sensitive to the calibration text in our experiments (`docs/design.md`).

**Is the quantized cache faster?**
We claim no speed-up: codes are expanded to float before attention. The win is capacity:
1.94× (INT8) and 3.56× (INT4) the tokens per GiB. A fused kernel is on the backlog.

**How reliable is the quality table?**
1,792 scored tokens of WikiText-2 test on a laptop CPU in float32: informal, and one run with
no error bars. Read +0.1% as "no measurable change", not "slightly worse"; the large gaps
(+3.9%, +189%) are what the table shows. The T4 run with all windows is backlog item 7.

## Engine (Track B)

**What is continuous batching, and why is it better than static batching?**
The scheduler decides who runs at every step, not once per group. A finished request's slot
is refilled on the next step instead of idling until the whole group ends. Batched output
equals sequential output (`tests/e2e/test_batched_equals_sequential.py`).

**Why does batching help so much for decode?**
One decode step reads every weight once (about 1 GB) to do about 1 GFLOP per user: it is
limited by memory bandwidth, not arithmetic. Adding users adds little time per step
(`docs/design.md`, "What a step costs").

**How can the server never exceed its memory cap?**
The cap becomes a fixed pool of blocks at startup (weights and an activation reserve come off
the top). Every KV write goes into an allocated block, and a request starts only if its
prompt's blocks fit. Checked across 100 random workloads (`tests/engine/`).

**What happens when memory runs out in the middle of a reply?**
The newest running request is preempted: its blocks are freed and it goes to the front of the
queue. Later its prompt and generated tokens are prefilled again. The client never sees a
repeated token. Cost measured: 23% of processed tokens recomputed when the pool was a third
too small.

**Why recompute instead of swapping to CPU memory?**
On an edge device CPU memory *is* the cap, and a prefill on a GPU is fast because all tokens
run in parallel. Swap would need a second budget and 12 KiB per token copied each way.

**What do 400 and 429 mean?**
400: the request can never fit (more blocks than the pool, or over `--max-model-len`).
429 with `Retry-After`: it could fit, but the waiting queue is full.

**Why is FCFS still the default when SJF scores better?**
SJF only helps near capacity, and it makes long prompts wait about twice as long. For chat
that trade is often right; for document work it is wrong. So it is a flag.

**How do you know the simulation means anything?**
It runs the production scheduler, block manager and engine; only the model's timing is a cost
model. The T4 notebook measures the same comparison with real timings (cell 11).

**Why not chunked prefill or prefix caching?**
Both need prefill from the middle of a sequence, which changes the runner, scheduler and block
manager at once. They are designed in `docs/future-work.md`; chunked prefill is first.

## Serving & Evaluation (Track C)

**How does an async web server talk to a synchronous engine?**
One background asyncio task owns the engine and runs its steps. Handlers never touch the
engine: they leave commands (add, abort) that the loop applies between steps, and each request
reads its tokens from its own queue (`RequestStream`; `folio/server/bridge.py`). Each step runs
in a worker thread (`asyncio.to_thread`), so the event loop keeps accepting requests and
streaming tokens meanwhile; only one step runs at a time, so the engine needs no locks. A client
that disconnects aborts its request, freeing its slot.

**Is it really OpenAI-compatible?**
The official OpenAI Python SDK streams from it in the tests (`tests/server/`), for both
`/v1/completions` and `/v1/chat/completions`, with Server-Sent Events.

**What are TTFT, TPOT and ITL, and why report p99?**
Time to first token (how long before anything appears), time per output token after that,
and the gap between consecutive tokens. Users notice the worst cases, so we report p50 and p99,
not only the mean.

**Why open-loop load with Poisson arrivals?**
Real users don't wait for each other. A closed loop (send the next request when one finishes)
hides overload, because a slow server slows the load too. BurstGPT replays real burstiness.

**How do you make benchmarks reproducible?**
`docs/benchmarking.md`: warmup, 3 repeats, mean ± 95% confidence interval, fixed seeds, one GPU
type (T4). Every results file records the machine, library versions, git commit and server
configuration, and every table and chart is regenerated from those files.

**How is the maximum number of users measured?**
Bisection on the number of simultaneous requests: the largest number that all complete
without preemption under the cap, compared against the prediction from bytes per token.

**How is energy measured, and what does "net" mean?**
NVML's GPU energy counter before and after each run (joules). Idle power is measured once
with the server up and no requests; net energy subtracts idle × duration. Tokens per joule
divides output tokens by energy. GPU only: the CPU and memory are not counted.

**Why are some numbers labelled informal?**
They come from a laptop (Apple CPU/GPU, float32). Official numbers come only from the T4
protocol. Nothing is reported before it is measured, and the README says which is which.

**What would you measure next?**
The energy runs and the policy sweeps on the T4 (notebook cells 11 and 12), then the quality
table with FP16 weights on the T4.
