# Glossary

## Adaptive precision

Storing KV blocks at different precisions, e.g. old tokens in INT4 and recent ones in INT8, or INT8 only when memory is tight. Not built in Folio; it's an item in the post-v1.0 backlog (docs/future-work.md).

First appears in B-W8-D3.

## Admission control

Only starting a waiting request when enough free KV blocks exist for its prompt plus a safety margin.

First appears in B-W7-D2.

## ADR

Architecture decision record: a short document of one design decision (context, decision, alternatives, consequences), kept in the repo so later readers know why.

First appears in B-W8-D4.

## Aging

Raising a request's priority the longer it waits, so it can't starve.

First appears in B-W7-D2.

## Arithmetic intensity

FLOPs performed per byte moved from memory. Low intensity means the hardware waits on memory; high intensity means it waits on compute.

First appears in B-W3-D1.

## Async bridge

Track C's link between the asyncio web server and the synchronous engine: requests go in through a queue, the engine steps run in a worker thread (`asyncio.to_thread`), and each request's tokens come back on its own queue.

First appears in C-W3-D1.

## Attention

The operation that lets each token gather information from earlier tokens, weighting each by how well its key matches the current query.

First appears in A-W1-D3.

## Autoregressive generation

Generating one token at a time, where each new token is fed back as input for the next step.

First appears in A-W1-D5.

## Batching

Running several sequences through the model in one forward pass, so they share the cost of reading the weights.

First appears in A-W1-D3.

## Block allocator

Keeps a free list of physical KV blocks and hands them out or takes them back.

First appears in B-W6-D1.

## Block size

Tokens per KV block. Folio uses 16, so a sequence wastes at most 15 token slots in its last block.

First appears in B-W6-D1.

## Block table

Per-sequence list mapping logical KV-cache blocks (tokens 0–15, 16–31, …) to physical block numbers in the shared pool.

First appears in A-W5-D4.

## Byte-pair encoding (BPE)

A way to build a vocabulary: start from single bytes and repeatedly merge the most frequent adjacent pair into a new token. Common words end up as one token, rare words as several.

First appears in A-W1-D1.

## Causal mask

Blocks each token from attending to tokens after it, by setting those attention scores to minus infinity before softmax.

First appears in A-W1-D3.

## Chat template

The model-specific way to format a conversation as text, e.g. Qwen's <|im_start|>user … <|im_end|> markers, applied with tokenizer.apply_chat_template.

First appears in A-W1-D1.

## Chunked prefill

Splitting a long prompt's prefill across several steps so it doesn't stall other sequences' decoding (Sarathi-Serve).

First appears in B-W3-D3.

## Confidence interval

A range that, by a stated procedure, contains the true value with a given probability (e.g. 95%). Folio reports the mean of repeated runs ± t × s / √n.

First appears in C-W6-D3.

## Continuous batching

Re-forming the batch every step: finished sequences leave and waiting ones join immediately.

First appears in B-W2-D3.

## CUDA synchronize

`torch.cuda.synchronize()`: wait until all queued GPU work finishes. GPU calls return before the work is done, so timers must synchronize first or they measure only the launch.

First appears in C-W6-D4.

## Decode

Each later step that generates one token per sequence, reading the whole KV cache. Memory-bandwidth-bound.

First appears in A-W1-D5.

## Decoder block

One layer of the model: RMSNorm, attention, residual add, RMSNorm, MLP, residual add. Qwen2.5-0.5B has 24.

First appears in A-W1-D4.

## Dequantization

Turning quantized integers back into approximate floats: x̂ = q × scale (minus the zero-point, if any). Folio dequantizes INT8/INT4 K and V on read, just before attention.

First appears in A-W8-D2.

## Embedding

The learned vector for a token: one row of a [151,936, 896] table in Qwen2.5-0.5B. Looking up embeddings turns token ids into the numbers the model works on.

First appears in A-W1-D2.

## End-to-end latency (E2E)

Time from sending a request to receiving its last token.

First appears in C-W4-D1.

## Energy

Power accumulated over time, in joules. 50 W for 10 s is 500 J.

First appears in C-W8-D3.

## EOS (end of sequence)

A special token that means "I'm done". Qwen2.5-Instruct stops on <|im_end|> (151645) or <|endoftext|> (151643).

First appears in A-W1-D5.

## FCFS (first come, first served)

Run requests in arrival order. Simple and fair, but one long request can delay everyone behind it.

First appears in B-W7-D3.

## FP16 / BF16

16-bit floating-point formats (2 bytes per number). FP16 has more precision, BF16 more range. Folio stores Qwen2.5-0.5B's weights and its baseline KV cache in 16 bits: 12,288 bytes of KV per token.

First appears in A-W1-D4.

## Fragmentation

Memory that is free but unusable: internal (reserved inside an allocation but unused) or external (scattered gaps too small for a new allocation).

First appears in B-W6-D1.

## Goodput

The highest request rate a system can sustain while a target fraction of requests (e.g. 90%) meets both its TTFT and TPOT targets, as defined by DistServe. Folio also reports, per run, the rate of requests that met their targets.

First appears in C-W4-D1.

## Greedy decoding

Always choose the highest-scoring token. Deterministic, which is why Folio uses it to check its output against Hugging Face token for token.

First appears in A-W1-D2.

## Grouped-query attention (GQA)

Several query heads share one key/value head. Qwen2.5-0.5B has 14 query heads and 2 KV heads (groups of 7), which shrinks the KV cache 7×.

First appears in A-W1-D4.

## head_dim

The size of one attention head's vectors: hidden size ÷ number of query heads = 896 ÷ 14 = 64 for Qwen2.5-0.5B.

First appears in A-W2-D3.

## INT4 packing

Storing two 4-bit codes in one byte (each half is a nibble), e.g. as unsigned values q + 8, so an INT4 KV cache really uses half the bytes of INT8.

First appears in A-W8-D2.

## Iteration-level scheduling

The Orca paper's name for scheduling at the granularity of single model steps (iterations), which is what makes continuous batching possible.

First appears in B-W4-D1.

## ITL (inter-token latency)

The time between two consecutive streamed tokens of one request.

First appears in C-W4-D1.

## KV block

A fixed-size chunk of the KV cache holding 16 tokens' keys and values for every layer: 196,608 bytes at FP16 for Qwen2.5-0.5B.

First appears in B-W4-D3.

## KV cache

Stored keys and values of all earlier tokens, so each decode step computes K and V only for the new token. Costs 12,288 bytes per token at FP16 for Qwen2.5-0.5B.

First appears in A-W1-D1.

## Little's law

In a stable system, average number of requests inside = arrival rate × average time inside (L = λW).

First appears in B-W8-D2.

## Logits

The raw scores the model gives every vocabulary token for the next position: 151,936 numbers. Softmax turns them into probabilities.

First appears in A-W1-D2.

## Memory bandwidth

How many bytes per second memory can deliver to the compute units: about 320 GB/s on an NVIDIA T4. It sets the speed limit for decode.

First appears in A-W4-D5.

## Memory budget

Folio's hard cap on memory (e.g. --memory 2GiB), converted at start-up into a fixed number of KV blocks.

First appears in A-W6-D1.

## Multi-head attention (MHA)

Attention split into several heads, each with its own queries, keys and values. In plain MHA, every query head has its own key/value head.

First appears in A-W1-D4.

## NVML

NVIDIA's management library. It exposes a GPU energy counter in millijoules on Volta and newer, including the T4. Folio reads it through Zeus.

First appears in C-W8-D1.

## Open-loop load

A benchmark whose requests arrive on a schedule regardless of how fast the server responds, like real users. A closed-loop benchmark waits for each response before sending the next, so it slows down with the server and hides queueing.

First appears in C-W4-D3.

## OpenAPI

A standard JSON description of an HTTP API's endpoints and data shapes. FastAPI generates it automatically and serves interactive docs from it at /docs.

First appears in C-W2-D1.

## Paged attention

Attention that reads each sequence's keys and values from fixed-size blocks scattered in a shared pool, located through the sequence's block table (vLLM's PagedAttention).

First appears in A-W5-D4.

## Paging

The operating-system technique of backing a contiguous logical address space with fixed-size pages anywhere in physical memory, tracked by a page table.

First appears in B-W5-D5.

## Percentile (p50, p99)

The value below which that percentage of measurements fall. p50 is the median; p99 is what the slowest 1% exceed.

First appears in C-W4-D1.

## Perplexity

exp(average negative log-likelihood) of real text under the model: how surprised it is. Lower is better. Folio measures it on WikiText-2.

First appears in A-W8-D2.

## Poisson arrivals

Requests arriving independently at a constant average rate λ: the gaps between arrivals are exponentially distributed with mean 1/λ. Folio's synthetic load uses them.

First appears in C-W4-D2.

## Position

A token's index in its sequence (0, 1, 2, …). Each sequence in a batch has its own positions, so Folio passes them to the model explicitly.

First appears in A-W2-D3.

## Power

Energy per unit time, in watts (joules per second).

First appears in C-W8-D1.

## Preemption

Taking a running sequence off the device to free memory for others. Folio uses recompute: free its KV blocks, then re-run prefill over prompt + output when it resumes.

First appears in B-W2-D1.

## Prefill

The first forward pass over a request's whole prompt, which fills the KV cache and produces the first output token. Compute-bound.

First appears in A-W1-D1.

## Prefix caching

Reusing the KV blocks of a shared prompt prefix (e.g. a system prompt) across requests instead of recomputing them; blocks are found by hashing their tokens.

First appears in B-W6-D5.

## Property-based testing

Testing a rule that must hold for all inputs and letting a library (Hypothesis) generate many inputs, shrinking any failure to a minimal example.

First appears in B-W2-D5.

## Pydantic

A Python library that validates data against typed classes. FastAPI uses it to parse JSON request bodies and reject invalid ones with a 422 error.

First appears in C-W2-D2.

## pytest fixture

A function marked @pytest.fixture that builds something tests need (an engine, a workload). A test receives it by naming it as a parameter; fixtures can be shared across files via conftest.py.

First appears in B-W3-D5.

## Quantization

Storing numbers with fewer bits (e.g. 8 or 4 instead of 16) plus a scale, trading a little accuracy for memory.

First appears in B-W5-D3.

## Quantization granularity

Which numbers share one scale: per tensor, per channel, per token, per head or per group. Finer groups give less error and more scale storage.

First appears in A-W8-D2.

## Query, key, value (Q, K, V)

Three vectors computed from each token inside attention. A token's query is compared with every earlier token's key to get attention weights; those weights mix the values. In Qwen2.5-0.5B, queries have 14 heads and keys/values have 2.

First appears in A-W1-D3.

## Qwen2.5-0.5B-Instruct

The open model Folio serves: 494 million parameters, 24 layers, hidden size 896, Apache 2.0 licence. Small enough for a laptop, real enough to matter.

First appears in A-W1-D2.

## Residual connection

Adding a sub-layer's output back onto its input (x + f(x)), so information and gradients can flow straight through deep stacks.

First appears in A-W1-D4.

## RMSNorm

Normalization that divides a vector by its root-mean-square, then multiplies by a learned per-dimension weight. Cheaper than LayerNorm (no mean subtraction).

First appears in A-W1-D4.

## Roofline model

A chart of attainable speed vs arithmetic intensity: a sloped memory-bandwidth roof that meets a flat compute roof at the ridge point.

First appears in B-W3-D1.

## RoPE (rotary position embeddings)

Encodes position by rotating each pair of query/key dimensions by an angle proportional to the position. Attention scores then depend on the distance between tokens. Qwen2.5 uses rope_theta = 1,000,000.

First appears in A-W2-D3.

## safetensors

A file format for model weights: a JSON header (names, shapes, dtypes, offsets) followed by raw tensor bytes. Loading it can't execute code, unlike Python pickles.

First appears in A-W2-D1.

## Sampler

The code that picks the next token from the logits, using greedy choice or temperature, top-k and top-p.

First appears in A-W1-D2.

## Scale (quantization)

The step size between quantized values. With symmetric INT8, scale = max|x| / 127 and x ≈ q × scale.

First appears in A-W8-D1.

## Scheduler

Track B's component that decides, every step, which sequences run, which wait and which get preempted.

First appears in A-W1-D1.

## Sequence

Folio's object for one request in flight: its prompt and output token ids, status, sampling parameters, timing stamps and (from Week 6) block table.

First appears in B-W1-D3.

## Server-Sent Events (SSE)

A way to stream messages over one HTTP response: `Content-Type: text/event-stream`, each event a `data:` line followed by a blank line. OpenAI-style APIs end the stream with `data: [DONE]`.

First appears in C-W2-D3.

## SJF (shortest job first)

Run the request expected to finish soonest. Minimizes average waiting time but can starve long requests.

First appears in B-W7-D2.

## SLO (service-level objective)

A latency target a request should meet, e.g. first token within 2 s and at most 100 ms per token after that.

First appears in B-W2-D3.

## SLO attainment

The share of requests that meet all their latency SLOs (e.g. TTFT and TPOT); failed requests count as not attained.

First appears in C-W6-D5.

## Slot mapping

For each new token, the exact position in the paged KV pool where its K and V are written: block_table[pos // 16] × 16 + pos % 16.

First appears in A-W6-D1.

## Softmax

Turns a list of scores into probabilities: exponentiate each score and divide by the total. Bigger scores get exponentially more probability.

First appears in A-W1-D2.

## Starvation

A request that waits indefinitely because the policy keeps preferring others.

First appears in B-W5-D1.

## State machine

A fixed set of states plus the allowed moves between them. Folio's Sequence moves between WAITING, RUNNING, PREEMPTED and three FINISHED states.

First appears in B-W2-D1.

## Static batching

Forming a batch and running it until every sequence in it finishes before admitting new requests.

First appears in B-W3-D1.

## SwiGLU MLP

Qwen2's feed-forward layer: down( SiLU(gate(x)) × up(x) ), widening 896 → 4,864 → 896.

First appears in A-W1-D4.

## Teacher-forced agreement

Feeding the same reference tokens to two models (e.g. FP16 and INT8 KV) and counting how often their next-token predictions match. Unlike free-running comparison, one early difference doesn't derail the rest.

First appears in A-W8-D4.

## Temperature

Divides the logits before softmax. Below 1 sharpens the distribution (more predictable text); above 1 flattens it (more varied). 0 means always pick the top token.

First appears in A-W1-D2.

## Test double

Anything that stands in for a real component in a test: a stub returns canned answers, a mock checks how it was called, a fake is a simplified working implementation.

First appears in B-W2-D2.

## Throughput

Work completed per unit time: output tokens per second across all requests, or requests per second.

First appears in B-W4-D1.

## Tied embeddings

Using the same matrix for the input embedding table and the output projection to logits. Qwen2.5-0.5B ties them (`tie_word_embeddings: true`), so the 151,936 × 896 table is stored once.

First appears in A-W2-D1.

## Token

A small chunk of text (a word, part of a word, or punctuation) that the model reads and writes. Qwen2.5's tokenizer has 151,936 of them; each is an integer id.

First appears in A-W1-D1.

## Token budget

`max_num_batched_tokens`: the most tokens one engine step may process. It bounds prefill steps (and so decode stalls); a smaller budget means shorter stalls but slower admission.

First appears in B-W3-D3.

## Tokenizer

The component that turns text into token ids and back. Qwen2.5 uses a byte-level BPE tokenizer with 151,936 tokens.

First appears in A-W1-D1.

## Tokens per joule

Output tokens divided by the energy the work used above idle. Folio's efficiency metric.

First appears in C-W8-D1.

## Top-k sampling

Keep only the k highest-probability tokens, renormalize, and sample among them.

First appears in A-W3-D5.

## Top-p (nucleus) sampling

Keep the smallest set of top tokens whose probabilities add up to at least p (e.g. 0.8), renormalize, and sample among them.

First appears in A-W3-D5.

## TPOT (time per output token)

Average time between output tokens after the first one: (end-to-end latency − TTFT) ÷ (output tokens − 1).

First appears in A-W1-D5.

## Trace replay

Sending requests with the arrival times (and lengths) recorded in a real trace such as BurstGPT, often time-scaled to hit a target mean rate.

First appears in C-W5-D1.

## TTFT (time to first token)

Time from sending a request until the first output token arrives. Dominated by queueing and prefill.

First appears in A-W1-D5.

## Warm-up

Untimed requests or iterations run before measuring, so one-off costs (CUDA context, kernel compilation, caches) don't distort the numbers.

First appears in C-W5-D2.

## Watermark

A small reserve of free KV blocks (e.g. 1% of the pool, at least 1) that admission keeps untouched, so running sequences can grow without immediately forcing preemption.

First appears in B-W6-D4.

## Zero-point

An offset in asymmetric quantization so the integer range covers [min, max] instead of a range centred on zero.

First appears in A-W8-D1.
