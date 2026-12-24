# Folio: A memory-aware LLM inference engine for edge hardware: many users, one small device, a hard memory cap.

## What Folio is

**Folio is a Python/PyTorch inference engine that serves a small open LLM (Qwen2.5-0.5B-Instruct) to several users at once on memory-limited hardware.** It uses continuous batching, paged KV-cache memory, memory-budget-aware scheduling and quantized KV caches. It measures the tradeoffs between precision, number of users, latency, quality and energy.

**The gap it fills.** Datacenter engines (vLLM, SGLang, TGI, TensorRT-LLM) serve many users efficiently but assume big GPUs with plenty of memory. Edge tools (llama.cpp, Ollama, MLC-LLM) run on small devices but mostly serve one user at a time. Folio targets the space in between: an office, a lab or a farm gateway where a handful of people share one modest machine and memory is the binding constraint.

**What's re-created and what's new.** Weeks 2–8 re-create established techniques (our own forward pass, KV cache, continuous batching, paged attention) to prove we understand them. Folio's own contribution is a **hard memory cap** with admission control and preemption, **KV-cache quantization** (FP16 → INT8 → INT4), **SLO-aware scheduling** and **energy measurement**, all evaluated under that cap.

The diagram shows the path every request takes; the letters mark which track owns each layer.

## The landscape and what's new

Six well-known systems already serve LLMs. Each is excellent at its own job; none targets *many users on one small, memory-capped machine*.

| System | Built for | How it handles several users | KV-cache memory |
|---|---|---|---|
| **vLLM** | Datacenter GPUs | Continuous batching | PagedAttention (paged blocks) |
| **SGLang** | Datacenter GPUs | Continuous batching | Paged, plus a radix tree that reuses shared prefixes |
| **TGI** (Hugging Face) | Datacenter GPUs | Continuous batching | Paged |
| **TensorRT-LLM** (NVIDIA) | NVIDIA datacenter GPUs | In-flight (continuous) batching | Paged, in compiled engines |
| **llama.cpp** | CPUs, laptops, small devices | A fixed number of parallel slots set at start-up | Context split evenly across slots |
| **Ollama** | Desktop convenience (wraps llama.cpp) | A configured number of parallel requests | Same as llama.cpp |
| **MLC-LLM** | Compiling models for many devices, including phones | Has a serving engine; device builds focus on one user | Paged in its engine |

**What's new in Folio** is the combination, and the place it's applied:

1. A **hard memory budget** (`--memory 2GiB`) that the scheduler never exceeds. It does this with admission control and preemption, instead of a fixed slot count chosen up front.
2. **KV-cache quantization evaluated under that budget.** The question isn't only "how much quality do we lose at INT8?" but "how many more users fit, and what happens to their latency?"
3. **Energy per token** measured alongside latency and quality, because on edge hardware power matters.
4. A small, readable engine whose every line the three of us can explain.

Folio re-creates established techniques first (Weeks 2–8) and then studies the trade-off nobody has measured for this setting (Weeks 8–11).

## LLM fundamentals

This section is the minimum you need to read any line of Folio's model code. Every number is Qwen2.5-0.5B's real value.

**Tokens.** The model never sees characters. A tokenizer splits text into tokens (whole words, word pieces, punctuation) using byte-pair encoding, and maps each to an integer id. Qwen2.5's vocabulary has **151,936** tokens. A prompt becomes a list of ids, length *T*.

**Embeddings.** Each id selects one row of a learned table of shape `[151,936, 896]`. The row is that token's embedding: a vector of 896 numbers. The prompt is now a matrix `x` of shape `[T, 896]`, and it keeps that shape through the whole model. This 896-wide vector per token is called the **residual stream**.

**Attention: tokens talking to earlier tokens.** In every layer, each token builds three vectors from its slice of the stream: a **query** ("what am I looking for?"), a **key** ("what do I contain?") and a **value** ("what do I pass on?"); see Q, K, V. Each token's query is compared (dot product) with the keys of itself and every *earlier* token. A causal mask hides later tokens, because during generation they don't exist yet. The scores are divided by √64, turned into weights by softmax, and used to average the values. That's attention.

**Many heads, fewer KV heads.** Attention runs as several independent **heads**, each on a 64-number slice (head_dim = 896 ÷ 14 = 64). Qwen2.5-0.5B has **14 query heads but only 2 key/value heads**: each KV head is shared by a group of 7 query heads. That's grouped-query attention, and it makes the KV cache 7× smaller than multi-head attention would.

**Position.** Attention alone ignores order. Qwen2 rotates each query and key by an angle that depends on the token's position (RoPE, rope_theta = 1,000,000), so the q·k score depends on how far apart two tokens are.

**The decoder block.** One block is: RMSNorm → attention → add the result back onto the stream (residual connection) → RMSNorm → a SwiGLU MLP that widens each token to 4,864 numbers and back to 896 → add back again. Qwen2.5-0.5B stacks **24** of these. Each block holds 14,912,384 parameters; the 24 blocks hold 357.9 M of the model's 494.0 M. The other 136.1 M are the embedding table.

**Logits and the next token.** After the last block and a final RMSNorm, each position's vector is multiplied by the transposed embedding table (the weights are **tied**, so there's no separate output matrix). That gives 151,936 scores, the logits. Only the last position matters for generation. Softmax turns its logits into probabilities, and the sampler picks the next token: the highest one (greedy), or a random draw shaped by temperature, top k and top p.

**Autoregression.** The chosen token is appended and the whole thing repeats, one token at a time, until an end-of-sequence token (eos: ids 151645 or 151643) or `max_tokens`. That's autoregressive generation.

## Inference: prefill vs decode

**Training vs inference.** Training processes whole known texts in parallel and updates the weights. Inference keeps the weights frozen and must generate one token at a time, because each new token depends on the previous one. Folio only does inference.

**Two phases per request.**
- **Prefill**: one forward pass over the entire prompt (say 512 tokens at once). It produces the first output token and fills the KV cache.
- **Decode**: every later step processes just *one* new token per sequence, reading the cached keys and values of everything before it.

**Why decode is slow in a surprising way.** Every forward pass must stream all the weights from memory to the compute units: 494 M parameters × 2 bytes ≈ **0.99 GB**. A forward pass does roughly 2 floating-point operations per parameter per token, so ~1 GFLOP per token.

- Decode at batch 1: ~1 GFLOP of work for ~1 GB of reads, so an arithmetic intensity of about **1 FLOP per byte**.
- Prefill of 512 tokens: the same 1 GB of reads does 512× the work, about **512 FLOPs per byte**.

An NVIDIA T4 (the free Colab GPU) moves about 320 GB/s and computes about 65 TFLOPS in FP16. It can only reach full compute when intensity exceeds 65 T ÷ 320 G ≈ **203 FLOPs/byte**: the ridge of the roofline chart below. Decode at batch 1 sits 200× below the ridge. It is **memory-bandwidth-bound**: the floor for one decode step on a T4 is 0.99 GB ÷ 320 GB/s ≈ **3.1 ms**, however few FLOPs it needs. Prefill is **compute-bound**.

**The consequence that drives all of Folio.** Decoding 32 sequences together costs almost the same weight traffic as decoding one, so it's nearly 32× more efficient. That's why batching matters so much, and why serving many users at once is mostly a *memory* problem: every extra sequence needs its own KV cache.

One caveat for a model this small: in eager PyTorch, Python and kernel-launch overhead per layer can exceed the 3.1 ms memory floor. Folio's profiling day (A-W7-D3) measures how much.

## The KV cache and its memory cost

During decode, every layer needs the keys and values of all earlier tokens. Recomputing them each step would redo the entire prefill every time, so we store them: that store is the KV cache, and it's the thing Folio has to fit in memory.

**Bytes per token** = 2 (K and V) × layers × KV heads × head_dim × bytes per element. With Qwen2.5-0.5B's config (24 layers, 2 KV heads, head_dim 64), that's 6,144 numbers per token:

| Precision | Bytes/token | Bytes per 16-token block | Tokens in 1 GiB |
|---|---|---|---|
| FP16 / BF16 | 6,144 × 2 = **12,288** | 196,608 | ≈ 87,381 |
| INT8 + FP16 scales | 6,144 + 192 = **6,336** | 101,376 | ≈ 169,467 |
| INT4 + FP16 scales | 3,072 + 192 = **3,264** | 52,224 | ≈ 328,965 |

The 192 bytes are one FP16 scale per (token, layer, K or V, KV head): 2 × 24 × 2 × 2 B.

**How it grows.** Memory is users × context length × bytes per token. At FP16:

| Context per user | 1 user | 8 users | 32 users |
|---|---|---|---|
| 512 tokens | 6 MiB | 48 MiB | 192 MiB |
| 2,048 tokens | 24 MiB | 192 MiB | 768 MiB |
| 8,192 tokens | 96 MiB | 768 MiB | 3 GiB |

Compare that with the weights' fixed 942 MiB. With a handful of long conversations, the KV cache outgrows the model itself. It also has to be *read* on every decode step: 24 MiB per step for one 2,048-token sequence, on top of the weights. That's why a smaller cache also means faster decode at high load.

**Why GQA matters here.** With 14 KV heads instead of 2, every number in these tables would be 7× larger.

## Batching: static vs continuous

**Why batch at all.** Decode is memory-bound: a step for one sequence and a step for 32 sequences read the same 0.99 GB of weights. Running sequences together in one forward pass shares that cost.

**Padding waste.** The textbook way to batch sequences of different lengths is to pad them to the longest one, which wastes compute on padding tokens. Folio skips padding entirely. It uses **packed** batches: all sequences' tokens are concatenated into one long row, and per-sequence lengths tell attention where each sequence starts and ends. One code path serves both static and continuous batching.

**Static batching** picks a group of requests, runs them until *all* of them finish, then starts the next group. If requests in a batch want 20, 50, 200 and 30 output tokens, the batch runs 200 steps but only 300 of its 800 slot-steps do useful work: **62.5% wasted**. New requests wait for the whole batch to finish, which wrecks their TTFT.

**Continuous batching** (from the Orca paper, also called iteration-level scheduling) re-decides the batch on *every* step. A finished sequence leaves immediately, and a waiting request takes its place on the next step. The GPU stays full and newcomers start quickly. vLLM, TGI, SGLang and TensorRT-LLM all work this way, and Folio's scheduler (Track B, Week 4) does too.

**Mixing prefill and decode.** A newcomer needs a prefill (hundreds of tokens) while the others need one decode token each. Folio runs prefill steps and decode steps separately, and limits how many tokens one step may process (`max_num_batched_tokens`) so a huge prompt can't stall everyone's decode for long. Splitting a long prompt across steps (chunked prefill) is designed but not built in v1.0 (B-W8-D3).

## Paged memory

**The problem.** The simplest KV cache gives each sequence one contiguous buffer sized for the longest possible conversation. Reserve 2,048 tokens (24 MiB at FP16) for a chat that ends at 400 tokens, and 80% of that reservation is wasted. Memory also ends up chopped into gaps between buffers that no new request fits into. Both are kinds of fragmentation.

**The OS analogy.** Operating systems solved this decades ago with paging. A program sees one contiguous address space, but the OS backs it with fixed-size pages scattered anywhere in physical memory, and a page table maps one to the other.

**Folio's version** (following vLLM's PagedAttention):
- The KV memory is one big pool of fixed-size **blocks** of 16 tokens each (block size = 16).
- A block allocator hands out free blocks from a free list.
- Each sequence keeps a block table: logical block *i* (tokens 16i to 16i + 15) lives in physical block `table[i]`.
- When the model writes the K and V for a new token, it needs the exact place in the pool: its slot = `table[position // 16] × 16 + position % 16`.
- To compute attention, the model gathers each sequence's blocks back into order using the block table.

**What it buys.** A sequence only ever wastes the unused tail of its last block: at most 15 tokens (180 KiB at FP16), about 7.5 tokens on average. No memory is reserved for tokens that may never exist, so far more sequences fit in the same pool. Blocks are also the unit that the memory budget, preemption and quantization all count in.

Folio's paged attention is a plain PyTorch gather, not a custom GPU kernel. It's slower than vLLM's kernels but clear, testable against the contiguous cache, and fast enough for the experiments.

## Admission, preemption and memory budgets

**The budget.** Folio starts with a hard cap, e.g. `--memory 2GiB`, and must never go over it. The scheduler converts the cap into a number of KV blocks once, at start-up:

```
KV bytes  = cap − weights − activation reserve
          = 2,147,483,648 − 988,065,536 − 268,435,456 = 890,982,656 B
FP16 blocks = 890,982,656 // (16 × 12,288) = 4,531 blocks  (72,496 tokens)
INT8 blocks = 890,982,656 // (16 × 6,336)  = 8,788 blocks  (140,608 tokens)
INT4 blocks = 890,982,656 // (16 × 3,456)  = 16,112 blocks (257,792 tokens)
```

The 256 MiB activation reserve is a starting guess; Track B measures the real peak on B-W7-D1. The block count is the whole contract: if the scheduler never hands out more blocks than that, the cap holds.

**Admission control.** A waiting request is admitted only if there are enough free blocks for its whole prompt plus a small safety margin (a watermark, e.g. 1% of blocks). Otherwise it waits. Admitting it anyway would just force a preemption a moment later.

**Growth during decode.** Each running sequence needs one new block every 16 tokens. When a sequence needs a block and none is free, someone has to give memory back.

**Preemption by recompute.** Folio picks a victim: the most recently admitted running sequence, since it has the least work invested. It frees all of the victim's blocks, marks it PREEMPTED and puts it at the front of the waiting queue. When memory frees up, the victim is re-prefilled over its prompt *and* the tokens it had already generated, then continues where it stopped. Nothing is lost except the recompute time, which Folio counts.

**Why not swap to CPU?** vLLM can also copy a victim's blocks to CPU memory and back. On an edge device, CPU and GPU often share the same physical memory, and the copies add complexity, so Folio explains swapping but only builds recompute. *Eviction* in Folio means exactly this: freeing a sequence's blocks so others can run.

The result is a system that degrades gracefully under load: more users means more queueing and some preemptions, never an out-of-memory crash.

## Quantization

**Idea.** Store each KV number in fewer bits, keeping just enough information to reconstruct it approximately. Halving the bytes per token nearly doubles the users that fit under the same cap.

**Symmetric quantization in one picture.** For a group of numbers, take the largest absolute value *m*. For INT8, set the scale `s = m / 127`, store `q = round(x / s)` as an 8-bit integer, and reconstruct `x̂ = q × s`. Worked through for the group `[0.31, −0.80, 0.07, 0.52]`:

| | value | INT8 (s = 0.8/127 ≈ 0.0063) | INT4 (s = 0.8/7 ≈ 0.114) |
|---|---|---|---|
| | 0.31 | q = 49 → 0.3087 (err 0.0013) | q = 3 → 0.343 (err 0.033) |
| | 0.07 | q = 11 → 0.0693 (err 0.0007) | q = 1 → 0.114 (err 0.044) |
| | 0.52 | q = 83 → 0.5228 (err 0.0028) | q = 5 → 0.571 (err 0.051) |

The largest value (−0.80) is always exact. Everything else rounds to the nearest grid step, so INT4's steps are 18× coarser than INT8's.

**Zero-point (asymmetric) quantization** shifts the grid so it covers `[min, max]` instead of `[−m, m]`. That helps when values are lopsided, at the cost of storing an offset too. Folio starts symmetric.

**Granularity: who shares a scale?** One outlier inflates the scale for its whole group and flattens everyone else into a few codes. Smaller groups mean better accuracy but more scale storage. Folio's baseline uses one scale per (token, layer, K or V, KV head): 64 numbers per group, 192 bytes of scales per token. The KIVI paper observed that *keys* have outlier channels and quantize better per channel, while values do well per token. Folio tests it in Week 8: calibrated per-channel key scales take INT8's perplexity cost from +3.9% to +0.1% (A-W8-D2).

**INT4** packs two 4-bit codes into each byte ("nibble packing"): 3,072 bytes per token plus a scale per 32 values, 3,456 bytes in all (A-W8-D2).

**Measuring the cost.** Folio measures quality with perplexity on WikiText-2: how surprised the model is by real text, where lower is better. It also measures greedy agreement: how often the quantized cache produces the same tokens as FP16. Quantization only changes the *cache*; the weights stay BF16.

## Scheduling

When more requests want to run than memory allows, the scheduler decides who goes first. Different rules favour different users.

- **FCFS** (first come, first served): fair and predictable. But one very long prompt at the head of the queue delays everyone behind it (*head-of-line blocking*).
- **SJF** (shortest job first): run the request expected to finish soonest. It minimizes average waiting time, but long requests can wait forever if short ones keep arriving. That's starvation. The usual fix is aging: a request's priority grows the longer it waits. Folio estimates "short" by prompt length, since output length isn't known in advance.
- **SLO-aware / slack-based**: give each request a deadline from its service-level objective (e.g. first token within 2 s). Its slack is the time left before the deadline minus the work it still needs; run the least slack first. Folio doesn't build this; it compares FCFS and SJF with aging (B-W8-D1, D2).

**Little's law ties scheduling to memory.** In any stable queueing system, average number in the system = arrival rate × average time in the system (L = λW). If requests arrive at 2 per second and each spends 10 s in Folio, about 20 are in flight at once. At ~1,000 tokens of context each, that's 20,000 tokens of KV cache, about 234 MiB at FP16. With a 72,496-token FP16 pool and 10 s per request, the system saturates around 7 requests per second. Beyond that, queues grow without bound whatever the policy. Policies decide *who* waits, not *whether* someone waits.

**Fairness** here means no request class is systematically starved. Folio reports per-request TTFT distributions, not just averages, so unfair policies show up in p99.

## Metrics

These are the numbers every Folio benchmark reports. All are measured on the client side, from the timestamps of streamed chunks.

- **TTFT (time to first token)**: from sending the request to receiving the first token. It includes queueing and prefill, and it's what makes a system *feel* responsive.
- **ITL (inter-token latency)**: the gap between two consecutive tokens of one request.
- **TPOT (time per output token)**: the average ITL of one request, (E2E − TTFT) ÷ (output tokens − 1). Example: TTFT 0.35 s, 120 tokens, E2E 3.00 s → TPOT = 2.65 ÷ 119 = **22.3 ms**, about 45 tokens/s of reading speed for that user.
- **E2E latency**: from send to the last token.
- **Throughput**: output tokens per second summed over all requests in the measurement window, and requests per second.
- **Goodput**: as defined by the DistServe paper, the highest request rate at which a target fraction of requests (e.g. 90%) still meets *both* the TTFT and TPOT targets. It comes from a rate sweep, not one run. Throughput can keep rising past that rate while users' experience collapses; goodput can't.

**Percentiles, and why the tail matters.** p50 is the median request; p99 is the request slower than 99% of the others. Averages hide pain: if a user sends 50 requests in a session, the chance that at least one exceeds the p99 latency is 1 − 0.99⁵⁰ ≈ **39.5%**. So Folio reports p50 and p99 for TTFT and TPOT. A p99 needs many samples: with 200 requests, only 2 lie above it, so every experiment uses at least 200 requests and 3 repeats.

## Energy

**Power vs energy.** Power is a rate, measured in watts (joules per second). Energy is the total, in joules: power integrated over time. A GPU running at 50 W for 10 s uses 500 J.

**The metric.** Tokens per joule = output tokens ÷ energy used *by the work*. The hardware draws power even when idle, so Folio first measures idle power, then subtracts it:

```
tokens/J = output_tokens / (E_measured − P_idle × duration)
```

Without the subtraction, a slow run looks worse just because it sat idle longer.

**How to measure it.**
- **NVIDIA GPUs (NVML)**: the driver keeps a running energy counter in millijoules on Volta-generation GPUs and newer. The Colab/Kaggle T4 (Turing) has it. Folio reads it through `pynvml` (the `nvidia-ml-py` package): read the counter before and after a run, take the difference. This is Folio's chosen method because it needs no special permissions and works on the shared benchmark GPU.
- **Intel/AMD CPUs on Linux (RAPL)**: package and DRAM energy counters under `/sys/class/powercap/`. Newer kernels require root to read them.
- **macOS**: `powermetrics` samples power but needs `sudo`. It's an optional local check only.

**What to expect.** Bigger batches spread the fixed power cost over more tokens, so tokens per joule should rise with the number of users until the GPU saturates. Whether INT8 helps or hurts depends on whether the dequantization work costs more than the memory traffic it saves. That's one of Folio's open questions.

## Edge constraints

"Edge" here means a modest machine near its users: a laptop, a small office server or a gateway box, not a datacenter GPU.

**What changes compared with a datacenter:**
- **Memory is small and often shared.** A laptop's GPU may share 8–16 GB with the OS and every other app. Folio can't assume it owns the device, hence an explicit cap.
- **Memory bandwidth is low.** Laptop and embedded memory systems move tens to low hundreds of GB/s; a datacenter H100 moves over 3 TB/s. Decode speed tracks bandwidth (see *Inference: prefill vs decode*), so every byte of KV cache saved matters twice: more users fit, and each step reads less.
- **Power and heat are limited.** Fanless or battery-powered devices throttle under sustained load. Energy per token is a first-class metric, not an afterthought.
- **There's one device.** No tensor parallelism and no pool of GPUs to spread load over. When memory runs out, the scheduler must queue or preempt.
- **Load is bursty and small.** A handful of users who arrive in bursts (a team after a meeting, a class doing an exercise), which is why Folio replays BurstGPT traces.
- **Software overhead is visible.** With a 0.5 B-parameter model, Python and kernel-launch overhead can be a large share of each step.

**What carries over from datacenter engines:** continuous batching and paged KV memory both help *more* when memory is tight. **What Folio adds:** a budget the scheduler enforces, and a cheaper cache (INT8/INT4) to fit more users inside it.

## Research question and experiment design

**The question.** Under a fixed memory budget, what is the best trade-off between KV-cache precision (FP16 / INT8 / INT4) and the number of simultaneous users, measured by throughput, p50/p99 TTFT, time per output token, output quality (WikiText-2 perplexity) and energy (tokens per joule)?

**Hypotheses** (to test, not assume):
- **H1.** INT8 roughly doubles the number of users that fit under a cap (6,336 vs 12,288 bytes per token), with a perplexity increase below 1%.
- **H2.** Under heavy load, INT8 *lowers* p99 TTFT despite its dequantization overhead, because fewer requests are preempted and re-prefilled.
- **H3.** INT4 fits ~3.6× the users of FP16 but costs noticeably more quality than INT8.
- **H4.** Tokens per joule rises with the number of concurrent users until the GPU saturates.

**Variables.**
- *Independent* (what we change): KV precision {FP16, INT8, INT4}; memory cap {e.g. 1.5, 2, 3 GiB}; request rate / number of users; scheduling policy {FCFS, SJF}.
- *Dependent* (what we measure): throughput, goodput, p50/p99 TTFT and TPOT, maximum simultaneous users, preemption count, perplexity, greedy agreement with FP16, tokens per joule.
- *Controls* (fixed): model and weights (Qwen2.5-0.5B-Instruct, BF16), hardware (one Colab/Kaggle T4 type, recorded in every results file), workload (ShareGPT sample, seed 0), arrival process (Poisson or BurstGPT replay with a fixed seed), software versions, warmup.

**Protocol.** Warm up before measuring; at least 200 requests per run; 3 repeats per configuration; report the mean with the spread across repeats. Every run writes one results JSON that includes its full configuration and environment.

**Deliverables and the charts they feed:**

| Chart | Question | Owner |
|---|---|---|
| Progression | naive → KV cache → static → continuous → paged: how much does each step buy? | C |
| Latency | p50/p99 TTFT vs request rate | C |
| Memory | max simultaneous users under a cap: contiguous vs paged, FP16 vs INT8 (vs INT4) | C, with A and B |
| Quality | perplexity, bytes per token and users per precision | A |
| Policy | TTFT-SLO attainment, FCFS vs SJF (simulated, then T4) | B |
| Energy | tokens per joule by load, FP16 vs INT8 | C |

## The journey of one request

Follow one chat message from a user's laptop to the last streamed word. Track letters show who owns each step.

1. **Client (C).** The user's app sends `POST /v1/chat/completions` with `stream: true`, exactly as it would to OpenAI.
2. **API server (C).** FastAPI validates the JSON into a request object, applies Qwen's chat template and tokenizes the text into, say, 180 token ids. It assigns a request id.
3. **Async bridge (C).** The server calls `engine_client.generate(...)`, which puts the request on the engine's input queue and creates a private output queue for it. The HTTP handler now waits on that queue.
4. **Engine loop (B).** A background loop calls `engine.step()` over and over. On the next step, `add_request` turns the request into a `Sequence` in state WAITING, stamped with its arrival time.
5. **Scheduler (B).** It checks the memory budget: 180 tokens need ⌈180 / 16⌉ = 12 blocks. If 12 blocks (plus the watermark) are free, the sequence is admitted: the block manager allocates 12 blocks, records them in its block table, and the status becomes RUNNING.
6. **Prefill (A).** The model runner packs this prompt (alone or with other newcomers), computes slot mappings from the block table, runs all 24 layers, writes K and V into the paged pool, and returns logits for the last position.
7. **Sampler (A).** It turns the logits into the first token (e.g. temperature 0.7, top-p 0.8).
8. **Back up the stack (B → C).** The engine appends the token, stamps the first-token time and returns a `RequestOutput` with the new text. The bridge drops it into this request's queue, and the server immediately writes an SSE event. The user sees the first word: that moment is TTFT.
9. **Decode steps (A, B).** On every following step this sequence joins the decode batch alongside everyone else. Each step adds one token and, every 16 tokens, one more block.
10. **Under pressure (B).** If the pool runs dry, the scheduler may preempt a newer sequence, or this one if it's the newest. It's re-prefilled later and the user just sees a pause.
11. **Finish (B → C).** The sampler emits `<|im_end|>` (id 151645), or the request hits `max_tokens`. The status becomes FINISHED_STOPPED or FINISHED_LENGTH, the blocks are freed, the final chunk carries `finish_reason`, and the server sends `data: [DONE]`.
12. **If the user closes the tab (C → B).** The server notices the disconnect and calls `abort`. The sequence becomes FINISHED_ABORTED and its blocks go back to the pool right away.

## Interfaces and repo layout

The three tracks only meet through this one file. It's drafted by Track B in Week 1 (B-W1-D2 to D4), reviewed by everyone on W1-D6, and changed only by a PR that all three approve. Each class below names the day that fills it in.

**How the tracks use it.**
- **Track A** implements `ModelRunner` and `KVCacheStore`.
- **Track B** implements `Engine`, and owns `Sequence` and `SchedulerOutput`.
- **Track C** implements `EngineClient` (the async side) and only ever talks to the engine through it.

**Working in parallel.** From Week 2, B tests against a `FakeModelRunner` (deterministic tokens, configurable delay) and C against a `FakeEngine`. Each fake obeys the same protocol as the real thing, so swapping in the real implementation is a one-line change.

The repo layout follows the file.

`folio/interfaces.py`

```python
"""Shared contracts between Track A (model), Track B (engine) and Track C (serving).

Changing anything here needs a PR approved by all three developers.
"""

from __future__ import annotations

import enum
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol

import torch


@dataclass(frozen=True)
class SamplingParams:
    """How to pick tokens and when to stop. Mirrors the OpenAI request fields."""
    temperature: float = 1.0        # 0.0 means greedy
    top_p: float = 1.0              # 1.0 disables nucleus sampling
    top_k: int = -1                 # -1 disables top-k
    max_tokens: int = 256
    stop: tuple[str, ...] = ()      # stop strings, checked on detokenized text
    seed: int | None = None


class SequenceStatus(enum.Enum):
    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()          # blocks freed; must re-prefill prompt + output so far
    FINISHED_STOPPED = enum.auto()   # EOS (151645 / 151643) or a stop string -> finish_reason "stop"
    FINISHED_LENGTH = enum.auto()    # hit max_tokens                        -> finish_reason "length"
    FINISHED_ABORTED = enum.auto()   # client disconnected or timed out      -> finish_reason "abort"


@dataclass
class Sequence:
    """One request in flight. Owned by Track B; read by A (token ids) and C (status, timing)."""
    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list[int] = field(default_factory=list)   # physical KV block ids (B-W6-D3)
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None                   # timing stamps (B-W4-D5)
    finish_time: float | None = None
    num_preemptions: int = 0
    ttft_slo_s: float | None = None                          # SLO targets (C-W6-D5, B-W8-D2)
    tpot_slo_s: float | None = None

    # Added on B-W2-D1 (see that day for the transition table):
    #   num_prompt_tokens, num_output_tokens, num_tokens, all_token_ids, is_finished  (properties)
    #   append_token(token_id) -> None      only while RUNNING
    #   set_status(new) -> None             raises InvalidTransition for illegal moves


@dataclass
class AttnMetadata:
    """What attention needs to know about one packed batch (A-W5-D1; paged fields A-W6-D1).

    Tokens of all sequences are concatenated into one row of num_tokens.
    """
    is_prefill: bool
    seq_lens: torch.Tensor        # int32 [num_seqs]   total tokens per sequence after this step
    query_lens: torch.Tensor      # int32 [num_seqs]   new tokens this step (prompt length, or 1 in decode)
    cu_query_lens: torch.Tensor   # int32 [num_seqs+1] prefix sums: where each sequence's new tokens start
    slot_mapping: torch.Tensor | None = None   # int64 [num_tokens] pool slot each new token's K/V goes to
    block_tables: torch.Tensor | None = None   # int32 [num_seqs, max_blocks], padded with -1


@dataclass
class SchedulerOutput:
    """The scheduler's decision for one engine step (B-W3-D3)."""
    seqs: list[Sequence]                  # sequences that run this step, in batch order
    is_prefill: bool                      # Folio runs prefill steps and decode steps separately
    num_batched_tokens: int               # <= max_num_batched_tokens
    preempted: list[Sequence] = field(default_factory=list)


class KVCacheStore(Protocol):
    """Contiguous (A-W4-D2), paged (A-W6) and INT8/INT4 paged (A-W7, A-W8) caches all fit this."""
    bytes_per_token: int                  # 12,288 at FP16 for Qwen2.5-0.5B
    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor, meta: AttnMetadata) -> None:
        """Store this step's new K and V, each [num_tokens, num_kv_heads=2, head_dim=64]."""
    def read(self, layer: int, meta: AttnMetadata) -> tuple[torch.Tensor, torch.Tensor]:
        """Return each sequence's full K and V for attention (gathered and dequantized if needed)."""


class ModelRunner(Protocol):
    """Track A. FakeModelRunner (B-W2-D2) implements the same protocol."""
    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor,
                kv_cache: KVCacheStore, attn_metadata: AttnMetadata) -> torch.Tensor:
        """input_ids, positions: int64 [num_tokens], packed.
        Returns float32 logits [num_seqs, 151936] for each sequence's last new token."""
    def execute(self, sched: SchedulerOutput) -> list[int]:
        """Build inputs from sched.seqs, run forward, sample. Returns one new token id per sequence."""


@dataclass
class RequestOutput:
    """What the engine reports per request per step; what C streams."""
    request_id: str
    new_token_ids: list[int]
    delta_text: str                       # incremental detokenization (B-W3-D4)
    finished: bool
    finish_reason: str | None = None      # "stop" | "length" | "abort" | None


class Engine(Protocol):
    """Track B. Synchronous; one call to step() is one forward pass."""
    def add_request(self, request_id: str, prompt_token_ids: list[int],
                    params: SamplingParams, arrival_time: float | None = None) -> None: ...
    def step(self) -> list[RequestOutput]: ...
    def abort(self, request_id: str) -> None: ...
    def has_unfinished(self) -> bool: ...


class EngineClient(Protocol):
    """Track C. The async face of the engine used by the HTTP server.
    FakeEngine (C-W2-D1) and AsyncEngine (C-W3-D2) implement it."""
    def generate(self, request_id: str, prompt: str,
                 params: SamplingParams) -> AsyncIterator[RequestOutput]: ...
    async def abort(self, request_id: str) -> None: ...
```

`repo layout`

```
folio/
├── interfaces.py            # shared contracts (above)
├── model/                   # Track A: loader, config, rope, attention, mlp, qwen2, runner, sampler
├── cache/                   # Track A: contiguous and paged pools (FP16, INT8, INT4)
├── quality/                 # Track A: perplexity, calibration, the quality table
├── engine/                  # Track B: scheduler, block manager, budget, policy, engine, factory
├── server/                  # Track C: app, schemas, sse, chat, bridge, streams
├── bench/                   # Track C: loadgen, metrics, run, stats, memory, energy, plots, policy_sim
└── utils/memory.py          # bytes-per-token and block math (shared)
tests/{model,cache,engine,server,bench,quality,e2e}/
scripts/download_data.sh preprocess_data.py hf_baseline.py perplexity.py calibrate_kv.py ...
docs/design.md benchmarking.md model-map.md future-work.md demo.md qa.md resume.md
notes/{a,b,c}/WxDy.md         # daily Feynman notes → interview prep
results/                     # results JSON + charts (results/raw/ is gitignored)
data/ models/                # gitignored; filled by scripts/download_data.sh
roadmap/                     # this site
.github/workflows/ci.yml model-tests.yml bench-smoke.yml pages.yml
```

## Datasets

Four datasets, three of them used in the plan. None is committed to the repo: `scripts/download_data.sh` fetches them, and `scripts/preprocess_data.py` turns them into small files ready for benchmarking. Full details, fields and the days that use each are on the [Datasets page](#datasets).

| Dataset | Used for | Tier | Main user |
|---|---|---|---|
| ShareGPT V3 | Realistic prompts and output lengths (the main workload) | Must | C, then everyone's experiments |
| BurstGPT | Bursty real arrival times, to stress the memory cap | Must | C, B |
| WikiText-2 | Perplexity: what quantization costs in quality | Must | A |
| Azure LLM traces 2023 | Production arrival patterns: downloaded, not used in the 8-week plan | Stretch | n/a |

Synthetic workloads (fixed or random lengths, Poisson arrivals with a fixed seed) are used alongside them for controlled experiments.

## Hardware and environment setup

Everyone uses the same Python version and pinned libraries, so that "it works on my machine" means the same thing for all three of us.

**1. Python environment (once per laptop).** Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate          # Windows (Git Bash): source .venv/Scripts/activate
uv pip install -e ".[dev]"
```

On Windows, use Git Bash for every command: see [Windows laptops](#playbook) in the playbook.

**2. PyTorch for your hardware.** The default wheel works for CPU and for Apple Silicon (the `mps` device). For an NVIDIA GPU, use the command that the selector on [pytorch.org/get-started](https://pytorch.org/get-started/locally/) gives for your CUDA version. Check what you have:

```python
import torch
print(torch.__version__, torch.cuda.is_available(), torch.backends.mps.is_available())
```

**3. Data and model.**

```bash
bash scripts/download_data.sh --model     # ~1.8 GB; resumable if interrupted
python scripts/preprocess_data.py
```

**4. Colab / Kaggle for benchmarks.** Official numbers all come from one GPU type: the **T4** (16 GB, available on both). In Colab: Runtime → Change runtime type → T4 GPU. Then clone the repo, `pip install -e .`, run the download script, and run the benchmark notebook (C-W6-D4). Free GPU time has quotas and sessions get disconnected, so experiment scripts must save results after every configuration. Every results JSON records the GPU name, driver, PyTorch and transformers versions.

**Device notes.**
- **CPU:** correctness tests run here, and so does CI.
- **MPS:** good for development. Not every op is supported; set `PYTORCH_ENABLE_MPS_FALLBACK=1` if one is missing.
- **CUDA:** benchmarks.

Hugging Face comparisons pin one `transformers` version in `pyproject.toml`, because the reference implementation changes between releases.

## 8-week timeline and dependency map

8 weeks × 6 days × 1 hour per developer: **48 hours each, 144 for the team**. Every day is ~20 minutes of learning and ~40 minutes of building. Day 6 of every week is integration day: merge, run the integration test, teach back, tag a release (v0.1 … v0.7, then v1.0).

**Key cross-track dependencies** (each is marked on both days in the track pages):

| Needed by | Needs | Until then |
|---|---|---|
| C-W3-D3 (real model behind the API) | A-W3-D5 (greedy loop, no cache) | C keeps using FakeEngine |
| C-W4-D5 (naive vs KV-cache numbers) | A-W4-D4 (token-identical greedy with cache) | measure the no-cache path only |
| B-W5-D3 (real model in the engine) | A-W5-D5 (packed ModelRunner) | FakeModelRunner |
| B-W5-D4 (continuous batching through the API) | C-W3-D5 (async bridge with the real model) | engine tests without HTTP |
| A-W7-D1 (paged runner wired to scheduler) | B-W6-D5 (BlockManager in the scheduler) | random block tables in tests |
| C-W7-D3 (memory-cap experiment) | A-W7-D2 + B-W7-D3 (paged engine + preemption) | contiguous-only numbers |
| C-W8-D2 (energy, FP16 vs INT8) | A-W8-D2 (`--kv-dtype`) | FP16 only |
| C-W8-D3 (the v1.0 README) | A-W8-D3 (quality table) + B-W8-D2 (policy simulation) | placeholders |

## Risks and mitigations

| Risk | Early warning sign | Mitigation |
|---|---|---|
| **Falling behind** | Two days in a row that overflow the hour | The real code for every day is on the `reference` branch; the cut list on this page says exactly what to drop. |
| **Integration hell** | PRs that touch another track's folder; a red `main` | One shared `interfaces.py`; fakes from Week 2; integration every Day 6; CODEOWNERS review; never leave `main` broken. |
| **Logits don't match HF** | Divergence after the first layer | Equivalence test per module (Week 2) before the full model; compare in FP32 on CPU; layer-by-layer diff day (A-W3-D4). |
| **Hardware variance** | Different numbers on each laptop | Official benchmarks only on one GPU type (T4); every results file records hardware and versions. |
| **Flaky benchmarks** | Repeats disagree by more than ~10% | Warmup; ≥ 200 requests; 3 repeats; fixed seeds; the written benchmark protocol (C-W6-D4). |
| **Colab limits** | Disconnected mid-run | Save results after every configuration; resumable experiment harness; use Kaggle as a second source of T4 time. |
| **One person blocked or away** | An issue untouched for 2+ days | Daily issues on the Projects board; teach-back means someone else understands every component; Week 8's cross-teach and Q&A rehearsal. |
| **Scope creep** | Building something not on a day page | Chunked prefill and prefix caching are designed, not built (docs/future-work.md); new ideas go in its backlog. |

## Resume bullets

Fill the brackets with your own measured numbers in Week 8 (A-W8-D4, B-W8-D4, C-W8-D4 write the final versions in docs/resume.md). Every claim must trace back to a results file in the repo.

**Developer A (model & quantization)**
- Implemented a Qwen2.5 transformer forward pass from scratch in PyTorch (RMSNorm, RoPE, grouped-query attention, SwiGLU) that matches Hugging Face token-for-token on greedy decoding.
- Built paged KV-cache attention with block tables and INT8 KV quantization, cutting KV memory per token from 12,288 to 6,336 bytes ([X]× more concurrent users) at a [Y]% WikiText-2 perplexity cost.

**Developer B (engine & scheduling)**
- Designed a continuous-batching scheduler with a block allocator and memory-budget admission control and preemption, serving [N] concurrent users under a [2 GiB] cap with zero out-of-memory failures in BurstGPT replays.
- Compared FCFS and shortest-job-first policies, improving TTFT-SLO attainment from [a]% to [b]% at [r] requests/s.

**Developer C (serving & evaluation)**
- Built an OpenAI-compatible streaming API (FastAPI, SSE) with an async engine bridge, plus a load generator replaying ShareGPT and BurstGPT traffic.
- Designed the benchmark and energy methodology (p50/p99 TTFT, TPOT, goodput, tokens per joule via NVML) and the memory-cap experiment behind Folio's results: [Z]× throughput from naive to paged continuous batching.

**Team line**
- Folio: a memory-aware LLM inference engine for edge hardware. [X]× throughput and [N] concurrent users under a [2 GiB] memory cap on a T4, with measured precision/latency/quality/energy trade-offs.

## Behind schedule? The cut list

1. **Drop first, in this order:** the energy runs (keep the measurement code) → the T4 policy sweeps (keep the simulation) → INT4 (keep INT8 with calibrated keys) → the demo's fifth beat.
2. **Then trim documents, not tests:** shorten design.md sections and the Q&A to the questions you'd be asked first. Never merge code without its tests.
3. **Never cut the core.** The minimum research question is: *FP16 vs INT8 KV cache under a fixed memory cap: users served vs latency vs perplexity.* That needs the paged engine (Week 7), the memory-cap experiment (C-W7) and the quality table (A-W8-D3).
