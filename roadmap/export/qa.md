# Q&A bank

Questions every team member should be able to answer, including about parts they didn't build.

## Fundamentals

### Why do LLMs struggle with tasks like counting letters or reversing strings?

Tracks: all · covered in A-W1-D1, B-W1-D1, C-W1-D1

They never see letters. Text is converted to tokens (sub-word chunks) before the model sees it, so 'strawberry' might be one or a few tokens with no explicit character boundaries. Character-level tasks require the model to have memorized each token's spelling, which it does only imperfectly.

### What does temperature do in LLM sampling, mathematically?

Tracks: all · covered in A-W1-D2, B-W1-D2, C-W1-D2

It divides the logits by T before softmax: p_i = exp(z_i/T) / Σ_j exp(z_j/T). T < 1 exaggerates differences between logits, so the distribution concentrates on the top tokens (more deterministic). T > 1 compresses them, so the distribution flattens (more diverse). T → 0 approaches argmax (greedy).

### Walk me through scaled dot-product attention.

Tracks: all · covered in A-W1-D3, B-W1-D3, C-W1-D3

Project each token to a query, key and value. Compute scores QKᵀ/√d_k, add a causal mask (−∞ above the diagonal) for autoregressive models, apply softmax row-wise to get attention weights, and multiply by V to get a weighted mix of values. The cost is quadratic in sequence length for prefill; during decode, each new query attends over all cached keys, so cost is linear in context per step.

### What is grouped-query attention and why do modern LLMs use it?

Tracks: all · covered in A-W1-D4, B-W1-D4, C-W1-D4

GQA lets groups of query heads share a single key/value head. Attention patterns are still computed per query head, but only the shared K and V are stored, so the KV cache shrinks by the group factor (7× for Qwen2.5-0.5B: 14 query heads, 2 KV heads). Since decode is memory-bandwidth-bound and KV memory limits batch size, this directly increases throughput and concurrent users, with little quality loss compared with MHA.

### Explain the difference between prefill and decode, and why they have different performance characteristics.

Tracks: all · covered in A-W1-D5, B-W1-D5, C-W1-D5

Prefill processes the whole prompt in one forward pass: many tokens share each weight read, so it's compute-bound and determines TTFT. Decode generates one token per pass: the whole model's weights (and the KV cache) must be read for very little compute, so it's memory-bandwidth-bound and determines time per output token. That's why serving systems batch many decode streams together and treat KV-cache memory as the scarce resource.

### What is greedy decoding, and what are its weaknesses?

Tracks: A · covered in A-W3-D5

At each step pick the argmax token. It's deterministic and cheap, and ideal for correctness checks, but it can miss higher-probability sequences that start with a less likely token, and it tends to produce repetitive, bland text on open-ended prompts. Sampling with temperature, top-k or top-p (or beam search for closed tasks) addresses that.

### Explain top-p (nucleus) sampling and why it's often preferred to top-k.

Tracks: A · covered in A-W4-D1

Sort tokens by probability and sample only from the smallest set whose cumulative probability reaches p, after renormalizing. Unlike a fixed k, the candidate set adapts: a confident prediction keeps few tokens, an uncertain one keeps many. That avoids both sampling junk from long tails and over-truncating genuinely open choices.

### How do you stream text from a byte-level BPE model without emitting broken characters?

Tracks: B · covered in B-W3-D4

Keep a small window of recent token ids and two offsets. After each new token, decode the window with and without the new tokens and emit only the newly added suffix, but hold it back while the decoded text ends in the Unicode replacement character, which means a multi-byte character is incomplete. Concatenated deltas then equal the full decode.

## Numbers

### Under Folio's 2 GiB cap, how much memory is left for the KV cache, and how many 1,024-token requests fit at FP16, INT8 and INT4?

Tracks: all · covered in B-W7-D1, A-W8-D3

2 GiB = 2,147,483,648 B. Subtract the FP16 weights (494,032,768 params × 2 = 988,065,536 B) and the 256 MiB activation reserve (268,435,456 B): 890,982,656 B for KV. Blocks of 16 tokens cost 196,608 B (FP16), 101,376 B (INT8) and 55,296 B (INT4 with a scale per 32 values), giving 4,531 / 8,788 / 16,112 blocks. A 1,024-token request needs 64 blocks, so about 70, 137 and 251 requests fit.

### State Qwen2.5-0.5B-Instruct's shape: layers, hidden size, heads, head_dim, MLP size and vocabulary.

Tracks: all · covered in A-W1-D2, A-W1-D4

24 layers, hidden size 896, 14 query heads sharing 2 KV heads (GQA, 7 queries per KV head), head_dim 64, MLP intermediate size 4,864, vocabulary 151,936 with tied input/output embeddings, rope_theta 1,000,000, and 494,032,768 parameters.

### Where do 6,336 bytes per token for the INT8 KV cache come from?

Tracks: A, B · covered in A-W8-D1, A-W8-D3

Codes: 2 (K, V) × 24 layers × 2 KV heads × 64 values × 1 byte = 6,144 B. Scales: one FP16 scale per token per KV head per layer for K and V: 2 × 24 × 2 × 2 B = 192 B. Total 6,336 B, 51.6% of FP16's 12,288 B.

## Model

### Why does rotating queries and keys by position make attention depend on relative distance?

Tracks: A, all · covered in A-W2-D3

A rotation by angle a followed by the inverse of rotation b equals a rotation by a − b. The q·k dot product after rotating q by mω and k by nω therefore depends only on (m − n)ω, the distance, not on m and n separately.

### Why is safetensors preferred over pickle-based PyTorch checkpoints?

Tracks: A · covered in A-W2-D1

A pickle can execute arbitrary code when loaded, so a malicious checkpoint is a security risk. Safetensors is a plain header plus raw tensor bytes: loading can't run code, it's fast (memory-mappable), and the header lets tools read names and shapes without loading the data.

### What's the difference between LayerNorm and RMSNorm, and why do recent LLMs use RMSNorm?

Tracks: A · covered in A-W2-D2

LayerNorm subtracts the mean and divides by the standard deviation, then applies a learned scale and bias. RMSNorm only divides by the root-mean-square and applies a learned scale. It's cheaper (one reduction instead of two, no bias) and empirically works as well, so LLaMA, Qwen and most recent models use it.

### How does RoPE encode relative position, and why is that better than learned absolute position embeddings?

Tracks: A · covered in A-W2-D3

RoPE rotates each pair of q and k dimensions by an angle proportional to the token's position. The dot product of a query rotated by mθ and a key rotated by nθ equals the unrotated dot product rotated by (m − n)θ, so attention scores depend on relative distance, not absolute index. Unlike learned absolute embeddings, there's no table to outgrow, nothing is added to the residual stream, and it applies inside every attention layer. Different pairs rotate at geometrically spaced speeds, so the model can resolve both nearby and distant offsets.

### How is RoPE implemented efficiently?

Tracks: A · covered in A-W2-D4

Instead of multiplying by a block-diagonal rotation matrix, precompute cos and sin of position × frequency for every position, then compute x·cos + rotate_half(x)·sin, where rotate_half swaps and negates the two halves of each head's vector. That's two element-wise multiplies and an add per query/key, applied only to q and k, typically right after the projections.

### How do you implement GQA on top of a standard attention kernel?

Tracks: A · covered in A-W2-D5

Project to Hq query heads and Hkv key/value heads, apply RoPE, then expand each KV head to Hq/Hkv query heads (repeat_interleave along the head axis, in grouped order) so standard multi-head attention math applies. Only the un-expanded K and V are cached. Optimized kernels skip the explicit copy and index the shared KV head directly.

### How would you verify a hand-written transformer layer is correct?

Tracks: A · covered in A-W3-D1

Load identical weights into the reference implementation (e.g. Hugging Face) and yours, feed the same inputs, and compare outputs in float32 with tight tolerances, one module at a time (norm, RoPE, attention, MLP, block), before comparing full-model logits. Keep a slow, readable reference path to test optimized kernels against.

### What is SwiGLU and why is it used in modern LLMs?

Tracks: A · covered in A-W3-D2

A gated feed-forward layer: out = W_down(SiLU(W_gate x) ⊙ W_up x). The SiLU-activated gate modulates the up projection element-wise. Shazeer showed GLU variants improve quality over ReLU/GELU MLPs at equal compute; models compensate for the third matrix with a smaller hidden width (Qwen2.5-0.5B: 4,864 for a 896-wide model).

### What does weight tying mean in a language model?

Tracks: A · covered in A-W3-D3

The output projection reuses the input embedding matrix (transposed), so logits are dot products between the final hidden state and every token's embedding. It halves the parameters spent on the vocabulary (significant for small models with large vocabularies: 136 M of Qwen2.5-0.5B's 494 M) and often helps quality.

### Your reimplementation's outputs don't match the reference. How do you debug it?

Tracks: A · covered in A-W3-D4

Remove noise first (float32, CPU, eager reference, same inputs), then bisect: compare intermediate activations (embedding output, then each layer's output) and find the first point of divergence; zoom into that layer's sub-modules. Typical culprits are positional encoding layout or offsets, normalization epsilon or dtype order, attention scaling and masking, and weight loading or tying.

### Explain what happens inside a decoder-only transformer when it generates a token.

Tracks: C · covered in A-W3-D1, C-W8-D5

The new token is embedded and passes through each block: normalized, projected to Q/K/V (K and V appended to the cache), attention over all cached keys and values, residual add, then an MLP with another residual. After the last block, a final norm and the output projection give logits over the vocabulary, from which the next token is sampled. Prefill does the same for all prompt tokens at once.

## KV cache

### How many bytes of KV cache does one token cost in Qwen2.5-0.5B at FP16, and where does each factor come from?

Tracks: all · covered in A-W1-D4

2 (K and V) × 24 layers × 2 KV heads × 64 head_dim × 2 bytes = 12,288 bytes. Layers and KV heads come from config.json; head_dim is hidden size 896 ÷ 14 query heads. GQA is why the KV head count is 2, not 14.

### What is the KV cache and what does it cost?

Tracks: A · covered in A-W4-D2

During autoregressive decoding, each layer's keys and values for past tokens are stored so each step only computes K/V for the new token, turning quadratic recomputation into constant work per step. The cost is memory: 2 × layers × KV heads × head_dim × bytes per element per token (12,288 bytes for Qwen2.5-0.5B in FP16), times every token of every concurrent sequence, which is why KV memory, not weights, usually limits batch size.

### How does attention change between prefill and decode when using a KV cache?

Tracks: A · covered in A-W4-D3

Prefill processes the whole prompt: queries and keys are the same T tokens with a standard causal mask, and all K/V are written to the cache. Decode processes one new token: its query attends over all cached keys plus its own (no masking needed), and its K/V are appended. Positions must be passed explicitly so RoPE uses the token's true index.

### How do you tell whether LLM decode is limited by compute or by memory?

Tracks: A · covered in A-W4-D5

Estimate bytes moved per step (weights plus KV cache read) and divide by measured time per token to get achieved bandwidth, then compare with the hardware's peak (MBU). Decode at small batch has arithmetic intensity near 1 FLOP/byte, far below the roofline ridge, so it's memory-bound; low MBU then points to software overhead rather than hardware limits.

## Batching

### How do inference engines batch variable-length sequences efficiently?

Tracks: A · covered in A-W5-D1

They pack all tokens of all sequences into one flat batch with cumulative sequence offsets (cu_seqlens) and per-sequence positions. Token-wise layers run on the flat batch directly; attention uses the offsets to restrict each token to its own sequence (varlen attention). No padding is computed, unlike [B, max_len] padded batches.

### How does attention keep sequences separate in a packed batch?

Tracks: A · covered in A-W5-D2

With a block-diagonal causal structure: a token may attend only to tokens of the same sequence at earlier or equal positions. Reference code builds an explicit [T, T] mask from sequence ids and positions; production kernels (varlen flash attention) use cumulative sequence offsets to skip cross-sequence blocks entirely. Tests should check packed outputs equal solo outputs and are invariant to batch order.

### Why can't decode attention for a batch be one simple batched matmul?

Tracks: A · covered in A-W5-D4

Each sequence has a different number of cached keys, so the score matrices are ragged ([1, len_i] per sequence). Options are padding to the longest (wasteful), looping per sequence, or kernels like flash_attn_with_kvcache/PagedAttention that take per-sequence lengths (and block tables) and handle the raggedness inside one launch.

### Why do LLM serving systems batch requests?

Tracks: B · covered in B-W3-D1

Decode is memory-bandwidth-bound: each step streams all weights for very little arithmetic. Batching many sequences into one step shares the weight traffic, so throughput grows nearly linearly with batch size until compute saturates or KV-cache memory runs out. That's why memory management of the KV cache, not FLOPs, usually caps throughput.

### What's wrong with static batching for LLM serving?

Tracks: B · covered in B-W3-D2

A batch runs until its longest sequence finishes, so slots of early-finishing sequences sit idle and newly arrived requests wait for the entire batch. With highly variable output lengths this wastes most of the batch capacity and inflates time-to-first-token; continuous batching fixes both by re-forming the batch every step.

### How do serving engines batch sequences of different lengths without padding?

Tracks: B · covered in B-W3-D3

They pack (concatenate) all tokens of all sequences into one 1-D batch, with per-token positions and per-sequence lengths (cumulative offsets) describing where each sequence starts. Attention uses those offsets to keep sequences separate. Prefill steps contribute each sequence's prompt; decode steps contribute one token per sequence.

### What is continuous batching and why does it improve LLM serving?

Tracks: B · covered in B-W4-D1

Instead of running a fixed batch until all its requests finish, the scheduler re-forms the batch every iteration (Orca's iteration-level scheduling): finished sequences leave immediately and waiting ones join at the next step. Slots stop idling on early finishers and new requests don't wait for a whole batch, so both throughput and latency improve, often several-fold for variable-length chat workloads.

### How would you implement a continuous-batching scheduler?

Tracks: B · covered in B-W4-D2

Keep waiting and running queues. Every step, admit waiting requests into free slots subject to a max batch size and a per-step token budget; if any were admitted, run a prefill step for them, otherwise a decode step for all running sequences. Remove finished sequences immediately so their slots and memory are reused on the next step. Verify the policy against a simple step-level simulator.

### What has to happen when a request leaves a continuously batched engine?

Tracks: B · covered in B-W4-D3

Remove it from the running set so its slot is reusable on the next iteration, emit its final output with the finish reason, and release all per-request resources: KV-cache blocks or buffers, sampler state, stream handles. Leaks here are invisible in short tests, so assert release counts explicitly.

### How can one forward pass contain requests at different stages and lengths?

Tracks: B · covered in B-W4-D4

Flatten all tokens of all requests into one batch for token-wise operations (projections, MLPs, norms), and handle attention per sequence using sequence offsets, positions and a block-diagonal or paged causal structure. Orca called this selective batching; modern engines implement it with packed (ragged) batches and varlen or paged attention kernels.

### What is prefill-decode interference and how do serving systems handle it?

Tracks: B · covered in B-W5-D1

When a long prompt's prefill shares the GPU with ongoing decodes, the step takes much longer, stalling every running sequence (a time-between-tokens spike). Schedulers bound per-step work with a token budget, choose prefill- or decode-priority policies, or split prompts into chunks (Sarathi-Serve's chunked prefill with stall-free batching) so decodes keep flowing; disaggregated systems (DistServe) run prefill and decode on different GPUs.

### Your latency chart has a p99 inter-token latency spike. How would you explain it?

Tracks: C · covered in B-W5-D1

Correlate the slow tokens with engine step logs: in our case they coincide with prefill steps for long prompts, which stall all decoding sequences for the step's duration (or with preemption recompute). Mitigations are chunked prefill or token budgets that cap prefill size per step, at some cost to TTFT.

## Paged memory

### What is PagedAttention?

Tracks: A · covered in A-W6-D1

A way to store each sequence's KV cache in fixed-size blocks that can live anywhere in a shared GPU pool, tracked by a per-sequence block table, like OS virtual memory pages. Attention reads the sequence's blocks via the table. It eliminates reservation and external fragmentation, so far more sequences fit in the same memory (the vLLM paper found existing systems used only 20–38% of KV memory for real tokens).

### How are new tokens' keys and values written into a paged KV cache?

Tracks: A · covered in A-W6-D2

Each new token gets a slot index (physical block × block size + offset) from its sequence's block table. The pool is viewed as a flat array of slots per layer, and all new K/V rows are scattered with one indexed assignment (or a fused kernel on GPU). Slots must be unique, and every other slot must be left untouched.

### How do you read a sequence's KV cache when it's stored in non-contiguous blocks?

Tracks: A · covered in A-W6-D3

Index the block pool with the sequence's block table (logical order → physical blocks), flatten blocks to token rows, and truncate to the sequence length, since the last block may be partly full and slots can hold stale data. Batched versions pad block tables and trim per sequence; optimized kernels read blocks in place instead of copying.

### What are the trade-offs in choosing the KV block size for paged attention?

Tracks: A · covered in A-W6-D5

Small blocks minimize internal fragmentation (waste in each sequence's last block) and allow finer-grained sharing, but increase block-table size and per-block overhead in kernels, reducing efficiency. Large blocks are efficient to read but waste up to block_size − 1 tokens per sequence. vLLM measured 16 as a good default; Folio uses it too.

### How does PagedAttention relate to operating-system virtual memory?

Tracks: B · covered in B-W6-D1

Sequences are like processes, token positions like virtual addresses, KV blocks like physical frames and block tables like page tables: a position maps to (logical block, offset), the table gives the physical block, and the slot is block × block size + offset. As with paging, fixed-size blocks remove external fragmentation and allocate memory on demand.

### How would you design the block allocator for a paged KV cache?

Tracks: B · covered in B-W6-D2

A free list of fixed-size block ids (e.g. a deque) plus a set of allocated ids. Allocation is all-or-nothing; freeing checks for double and foreign frees; an invariant (free + allocated = total, disjoint) is asserted in tests after every operation. Fixed-size blocks remove external fragmentation, so no splitting or coalescing is needed.

### What does a KV cache manager track per request?

Tracks: B · covered in B-W6-D3

A block table mapping the request's logical KV blocks (token order) to physical blocks in the shared pool, plus the number of filled slots. Blocks are allocated on demand as tokens are generated and all freed when the request finishes or is preempted. The runner turns the table into slot mappings (writes) and block-table tensors (reads).

### What happens in your engine when KV memory runs out?

Tracks: B · covered in B-W6-D4

Admission control refuses to start requests that don't fit (with a free-block watermark for running sequences' growth). If a running sequence needs a new block and none is free, the block manager refuses cleanly without partial updates, and the scheduler preempts a sequence (Folio: recompute) to free blocks. Allocator invariants are asserted after every operation in tests.

### How does your engine guarantee it stays under a memory cap?

Tracks: B · covered in B-W7-D1

The cap is turned into a fixed KV block count at start-up: cap minus measured weight bytes minus a profiled activation reserve, divided by bytes per block. The KV pool is pre-allocated to exactly that size, and the scheduler's allocator can never hand out more blocks than exist, using admission control and preemption to stay within them. If the cap can't fit one maximal request, the server refuses to start.

### What does admission control do in an LLM server with a fixed KV memory budget?

Tracks: B · covered in B-W7-D2

It decides whether a new request can start: admit if its prompt's KV blocks fit with a safety margin for running sequences' growth, queue it if it would fit later, and reject it outright if it can never fit (or exceeds the max context length) so it doesn't block the queue. Knobs like max batch size, max context length and the watermark trade concurrency against preemption frequency.

### What happens when a paged-attention engine runs out of KV blocks mid-generation?

Tracks: B · covered in B-W7-D3

The scheduler preempts running sequences, typically the most recently admitted, evicting all of a victim's blocks at once. With recompute, the victim returns to the front of the queue and is later re-prefilled over its prompt plus already-generated tokens, then continues; with swapping, its blocks are copied to CPU and back. Outputs must be unaffected, only delayed.

### How does PagedAttention work, and how does your implementation differ?

Tracks: B · covered in A-W6-D4, B-W6-D3

KV memory is split into fixed-size blocks; each sequence has a block table mapping logical blocks to physical ones, so memory is allocated on demand without fragmentation. vLLM's kernel reads blocks directly during attention. Ours writes new K/V by slot mapping and gathers each sequence's blocks into a contiguous tensor before standard attention: exactly equal outputs, simpler code, extra memory traffic.

### How does prefix caching work in a paged KV cache?

Tracks: B · covered in B-W8-D3

Each full block is identified by a hash of its tokens chained with the previous block's hash; a table maps hashes to physical blocks with reference counts. New requests reuse blocks whose hashes match their prompt's prefix; blocks whose count drops to zero stay cached and are evicted LRU only when memory is needed. Shared blocks are read-only and partial blocks are never shared.

### How is a token's physical slot in the paged KV pool computed?

Tracks: all · covered in A-W6-D2, B-W6-D3

slot = block_table[p // 16] × 16 + p % 16, where p is the token's position in its sequence and 16 is the block size. Example: block table [7, 2, 9], position 35 → block 9, offset 3 → slot 147.

## Scheduling

### Why does Folio's Sequence have a PREEMPTED state instead of moving preempted requests back to WAITING?

Tracks: B · covered in B-W2-D1

A preempted request has already produced output tokens whose KV cache was freed. On resume it must re-prefill prompt + output, not just the prompt, and the metrics should count it as a preemption. A separate state keeps that fact visible to the scheduler, the runner and the benchmarks.

### How would you model the lifecycle of requests in an LLM serving engine, and how do you keep it correct?

Tracks: B · covered in B-W2-D1

As an explicit state machine: WAITING → RUNNING → FINISHED, with a PREEMPTED state for requests whose memory was reclaimed. The legal transitions live in one table, and the only way to change status is a method that checks it, so illegal moves fail loudly in tests instead of corrupting scheduler queues. Separate terminal states record why a request finished (stop, length, abort), which the API and the metrics both need.

### Describe the core loop of an LLM serving engine.

Tracks: B · covered in B-W2-D3

Requests are queued as sequences. Each engine step asks the scheduler which sequences to run (and whether it's a prefill or decode step), runs one forward pass for them, appends the sampled tokens, checks stop conditions (EOS, max tokens, stop strings), frees finished sequences' resources and emits incremental outputs. The scheduler policy is the part that changes between systems; the loop shape is the same.

### How would you implement stop sequences in a streaming LLM server?

Tracks: B · covered in B-W2-D4

Track the full generated text per request. After each token, search the whole text for the earliest occurrence of any stop string. If found, truncate there, send the remaining unsent prefix and finish with reason "stop". Otherwise send everything except a tail of (longest stop length − 1) characters, which might be the beginning of a stop string; release it later or when the request ends another way. EOS tokens are excluded from the text and max-token limits end with reason "length".

### How do you choose between favoring new requests and ongoing ones in an LLM scheduler?

Tracks: B · covered in B-W5-D2

It's a TTFT vs inter-token latency trade-off. Prefill-first admits newcomers immediately but stalls running streams; decode-first keeps streams smooth but delays newcomers, so it needs a starvation bound. A token budget limits stall size. The best systems avoid the dilemma with chunked prefill and stall-free batching, filling each step's budget with all decodes plus prompt chunks.

### Swapping or recomputation for preempted sequences: how would you choose?

Tracks: B · covered in B-W7-D5

Swapping copies KV blocks to host memory and back, so cost scales with blocks moved and needs host capacity and bandwidth; recomputation re-runs a prefill over prompt + generated tokens, which is compute-efficient. vLLM measured them as comparable for typical block sizes, with swapping hurt by small blocks. On edge hardware with unified memory, swapping frees nothing, so recompute is the natural choice; measure recomputed tokens to keep its cost visible.

### Why recompute instead of swapping KV to CPU on preemption?

Tracks: B · covered in B-W7-D5

For a 0.5B model with prompts of a few hundred tokens, re-running the prefill is cheap, while swapping needs pinned CPU buffers, transfers both ways and extra bookkeeping. vLLM's ablation (§7.3) also shows recompute is competitive for small blocks. The cost is wasted compute, which Folio measures as the share of processed tokens that were recomputed: 23% when the pool is a third too small (laptop, informal).

### What scheduling policy should an LLM server use?

Tracks: B · covered in B-W8-D1

It depends on the goal. FCFS is fair in arrival order but suffers head-of-line blocking from long prompts; shortest-prompt-first minimizes average TTFT but can starve long requests, so it needs aging. Output length is unknown, so true SJF isn't possible without prediction. Folio keeps FCFS as the default and offers SJF as a flag: in a simulation on the real scheduler it raised TTFT-SLO attainment from 0.27 to 0.71 at 3 requests/s, but doubled the long prompts' p99.

### How do you prevent starvation in a shortest-job-first scheduler?

Tracks: B · covered in B-W8-D1

Aging: priority = prompt tokens − aging × seconds waited, lower first, so a waiting request's priority keeps improving. With aging 100, a 2,000-token prompt that has waited 19.5 s ranks with a 50-token newcomer. A test sends a 10-token request every second and checks that a 300-token prompt starts within 30 s with aging, and never without. Preempted sequences always go first.

### How do you prevent long prompts from stalling streaming users?

Tracks: B · covered in B-W8-D3

Chunked prefill with stall-free batching (Sarathi-Serve): split prefills into chunks and build each step from all ongoing decodes plus a prefill chunk that fills a token budget, so decodes never wait for a whole prefill. Folio has it designed, not built (docs/future-work.md): with 256-token chunks the longest gap should drop from about 2,025 ms to about 540 ms, and the first test checks that a prompt prefilled in two steps gives the same logits as in one.

### How should an LLM engine handle cancellations?

Tracks: B · covered in B-W8-D1

Make abort idempotent and state-aware: remove queued (waiting or preempted) requests from the queue; for running ones, remove them from the batch and free their KV blocks and per-request state; treat finished or unknown ids as no-ops to tolerate races. Apply aborts between steps so a forward pass is never interrupted, and test cleanup in every state plus under preemption churn.

## Quantization

### How does symmetric INT8 quantization work, and what does it cost?

Tracks: A · covered in A-W8-D1

Pick a scale per group, s = max|x|/127, store round(x/s) as int8 codes plus the FP16 scale, and dequantize as code × scale. Each value's error is at most half a step (s/2), and outliers inflate the step for their whole group. Memory drops to about half of FP16 plus scale overhead (for Folio's KV cache, 6,336 vs 12,288 bytes per token).

### Why do keys and values need different quantization granularity?

Tracks: A · covered in A-W8-D2

Empirically (KIVI, KVQuant), keys have outlier channels with consistently large magnitudes across tokens, so a per-token scale wastes precision on every token while per-channel scales isolate the outliers; values have no such channel structure and errors in them map directly into the output, so per-token scales work well. Streaming per-channel quantization requires buffering until a group of tokens fills.

### How do you implement an INT8 KV cache?

Tracks: A · covered in A-W8-D3

Store codes as int8 and a small FP16 scale per group (e.g. per token per KV head) in the paged pool; on each write, quantize the new K/V (absmax) and scatter codes and scales by slot; on read, gather codes and scales and dequantize before attention (or inside a fused kernel). Memory per token drops to roughly half plus scale overhead, nearly doubling capacity under a fixed budget.

### How do you measure the quality cost of KV-cache quantization?

Tracks: A · covered in A-W8-D5

Compute perplexity on a standard corpus (WikiText-2) with a sliding window so every scored token has ample context, once with full-precision K/V and once with K/V quantized exactly as the cache stores them (quantize→dequantize before attention), holding everything else fixed. Report the relative increase alongside agreement metrics; INT8 per-token-per-head typically stays within about a percent.

### How did you optimize your decode path?

Tracks: A · covered in A-W7-D3, A-W7-D4

Profile first, then change one thing: torch.profiler on steady-state decode steps found the top hotspot, decode attention run one sequence at a time; it was replaced with batched decode attention, with tests asserting identical outputs and a before/after measurement of the step.

### How do you store 4-bit values in PyTorch?

Tracks: A · covered in A-W8-D2

There's no 4-bit dtype, so offset the signed codes (−8…7) into unsigned nibbles and pack two per uint8: byte = low | high << 4, even positions in the low nibble. Unpack with & 0x0F and >> 4, then subtract the offset. Tests check the round trip and the byte layout; scales (one per 32 values) stay in FP16 alongside.

## Serving

### Why use an async web framework for an LLM serving API?

Tracks: C · covered in C-W2-D1

LLM requests are long-lived and mostly waiting (on the engine to produce tokens, on clients to read streamed output). An async server multiplexes many such connections on one event loop without a thread per request, so hundreds of concurrent streams cost little. The compute-heavy model step runs separately (a background thread or process) so it never blocks the loop.

### Why do self-hosted LLM servers implement the OpenAI API?

Tracks: C · covered in C-W2-D2

It's the de facto standard interface: official SDKs, frameworks like LangChain and many evaluation and benchmark tools already speak it. Matching its request/response schema (including streaming chunks and finish reasons) lets users switch between providers or self-host by changing a base URL, with no client code changes.

### How do LLM APIs stream tokens to clients, and why SSE rather than WebSockets?

Tracks: C · covered in C-W2-D3

They keep one HTTP response open with `Content-Type: text/event-stream` and write each new piece of text as an event: a `data:` line carrying a small JSON chunk, then a blank line, ending with `data: [DONE]`. SSE fits because the traffic is one-way, it's ordinary HTTP (works through proxies, load balancers, curl), and clients get simple line-based parsing. WebSockets add a bidirectional protocol and upgrade handshake that token streaming doesn't need.

### How does a chat API turn a list of messages into model input?

Tracks: C · covered in C-W2-D4

The server applies the model's chat template: a model-specific format with special tokens marking each role's turn (for Qwen, <|im_start|>role … <|im_end|>), plus a generation prompt that opens the assistant's turn. The rendered text is tokenized and generated like any prompt; the model's end-of-turn token acts as EOS. Using the template that ships with the tokenizer keeps the prompt identical to the fine-tuning format.

### How does an asyncio server handle many concurrent streaming requests on one thread?

Tracks: C · covered in C-W3-D1

Each request is a coroutine. Whenever it awaits I/O or a queue, the event loop switches to another ready coroutine, so many connections progress concurrently without threads. CPU-heavy or blocking work must be moved off the loop (to a thread or process), otherwise it stalls every request.

### How do you serve a synchronous, GPU-bound engine from an async web server?

Tracks: C · covered in C-W3-D2

Run a single background loop task that owns the engine: it applies incoming requests and aborts between steps, runs each blocking step in a worker thread (asyncio.to_thread or an executor) or a separate process, and routes outputs to per-request async queues that HTTP handlers stream from. Handlers never touch the engine directly, avoiding races, and the event loop never blocks.

### How should an LLM server handle a client disconnecting mid-stream?

Tracks: C · covered in C-W3-D5

Detect it (in ASGI, the streaming generator is cancelled, or poll request.is_disconnected()), then abort the request in the engine so it's removed from the batch and its KV-cache memory is freed, and re-raise the cancellation. Otherwise abandoned requests keep consuming GPU time and memory.

### How does a synchronous GPU engine coexist with an async web server?

Tracks: A · covered in C-W3-D5, C-W8-D5

One background asyncio task owns the engine: it applies queued commands (add, abort) between steps and runs each step in a worker thread via asyncio.to_thread, so the event loop stays free for HTTP traffic. Outputs are routed to per-request async queues that the streaming handlers consume. Only one step runs at a time, so the engine needs no locks.

### How do you keep latency bounded when an inference server is overloaded?

Tracks: B · covered in B-W8-D2

Bound the admission queue (refuse with 429 when full), time out requests that can't finish within a useful window, and size limits from capacity via Little's law (queue length ≈ service rate × acceptable delay). Refused work fails fast and clients back off, while accepted requests keep predictable latency instead of everyone waiting forever.

### How does an LLM API signal overload to clients?

Tracks: B · covered in B-W8-D3

Refuse new work with HTTP 429 (Too Many Requests) in the API's standard error format, with a Retry-After header estimated from the current backlog and drain rate, decided before any streaming starts. Clients (e.g. the OpenAI SDK) back off and retry; the server keeps accepted requests' latency bounded.

### How does your server behave under overload?

Tracks: B · covered in B-W8-D5

It stays responsive and within its memory cap: it rejects excess requests early with 429 and a Retry-After estimate (bounded queue), times out stale ones, preempts within the KV budget, and completes accepted requests with bounded latency. We verified it by replaying a bursty trace at 3× measured goodput and asserting health latency, memory peak, outcome types, completion rate and post-burst cleanup.

### How did you make your API robust for real clients?

Tracks: C · covered in C-W8-D2

Every failure mode maps to a standard status and one consistent error body (OpenAI's shape): validation and context-length errors as 400, overload as 429 with Retry-After, unexpected errors as 500 with logged details. Finish reasons come from one mapping, stop sequences are validated, and tests check that the official SDK raises the right exception class for each case.

## Metrics

### What metrics do you use to evaluate an LLM serving system?

Tracks: C · covered in C-W4-D1

Per request: time to first token (responsiveness; queueing + prefill), time per output token or inter-token latency (streaming speed), and end-to-end latency. Per run: output tokens/s and requests/s throughput, and goodput (requests/s meeting TTFT and TPOT SLOs). Report percentiles (p50, p99), not just means, and measure at several request rates because latency rises sharply near saturation.

### How do you build an accurate client-side benchmark for a streaming API?

Tracks: C · covered in C-W4-D2

Use an async client so many requests run concurrently without threads; reuse one connection pool sized above the concurrency; record a high-resolution timestamp at send time and on arrival of each content chunk; get exact token counts from the server (usage in the final chunk) rather than counting chunks; and record failures per request instead of aborting.

### How should request arrivals be generated for an LLM serving benchmark?

Tracks: C · covered in C-W4-D3

Open-loop, at a target rate, with random inter-arrival gaps: exponential gaps (a Poisson process) by default, or gamma-distributed gaps to dial burstiness (CV = 1/√shape) at the same mean rate, with a fixed seed. Also replay real traces (e.g. BurstGPT, Azure) because production arrivals are often burstier than Poisson.

### Why do latency SLOs use percentiles like p99 instead of averages?

Tracks: C · covered in C-W4-D4

Averages hide the tail: a few very slow requests barely move the mean but ruin those users' experience, and users making many requests will hit the tail often (with 50 requests, ~40% chance of exceeding p99 at least once). Percentiles describe what fraction of requests meet a target; estimating p99 well needs enough samples and repeated runs.

### How do you determine the capacity of a serving system?

Tracks: C · covered in C-W5-D2

Sweep the offered load (request rate) with a fixed workload, measure throughput and tail latency at each point, and find the knee where throughput saturates and latency explodes; capacity is the highest rate that still meets latency SLOs (goodput). Report the whole curve, not one point.

### How do you measure GPU memory usage of a PyTorch service accurately?

Tracks: C · covered in C-W6-D2

Use PyTorch's allocator stats: memory_allocated (live tensors), memory_reserved (allocator cache) and max_memory_allocated with reset_peak_memory_stats between runs; note that nvidia-smi also includes the CUDA context. Measure inside the serving process after warm-up, sample or use peak counters, and record results alongside performance numbers.

### How do you decide whether a benchmark difference is real?

Tracks: C · covered in C-W6-D3

Repeat each configuration several times under a fixed protocol, compute the mean and sample standard deviation per metric, and form confidence intervals (mean ± t·s/√n). If intervals overlap or the coefficient of variation is high, gather more data or remove noise sources before claiming a difference; report error bars on charts.

### What is goodput in LLM serving, and why use it?

Tracks: C · covered in C-W6-D5

Goodput (as defined by DistServe) is the highest request rate a system can sustain while a target fraction of requests (e.g. 90%) meets both TTFT and TPOT SLOs. Unlike throughput, it ignores work delivered too slowly to be useful, so it reflects user-perceived capacity and cost per acceptable query. It's measured by sweeping request rate and finding where SLO attainment drops below the goal.

### How do you characterize the latency of a serving system?

Tracks: C · covered in C-W8-D1

Sweep request rate on fixed hardware and workload; plot TTFT p50 and p99 (log scale, with confidence intervals) and inter-token latency p99 against rate; mark the goodput rate where SLO attainment drops below the target. Explain the knee with engine-side signals (queue length, memory utilization). Tails matter because users and fan-out requests hit them constantly.

### How do you know your benchmark numbers are right?

Tracks: B · covered in C-W6-D1, C-W6-D3

Understand and verify the pipeline: seeded arrival processes, raw per-token timestamps recorded by the client, metrics computed afterwards with documented definitions, percentiles per run and confidence intervals across repeats. Spot-check by recomputing metrics by hand from raw records, and pin those checks as tests.

### What would you instrument in an LLM serving engine?

Tracks: B · covered in B-W8-D4

Per request: TTFT, inter-token latency, end-to-end latency, tokens. Per scheduler iteration: batch size and tokens, step duration, running and waiting counts, KV-cache utilization (free blocks), admissions, preemptions, finishes and aborts, written as structured logs (e.g. JSON Lines) or metrics, cheap enough not to perturb timing. Iteration-level data explains request-level latency.

### Attainment is 93% at 2.0 req/s and 85% at 2.5 req/s. What's the goodput at a 90% goal?

Tracks: all · covered in C-W6-D5

Interpolate linearly: 2.0 + 0.5 × (0.93 − 0.90) / (0.93 − 0.85) ≈ 2.19 req/s. Goodput is the highest request rate at which at least 90% of requests meet their latency SLOs (DistServe's definition).

## Energy

### How do you measure the energy efficiency of LLM inference?

Tracks: C · covered in C-W8-D1

Read the GPU's cumulative energy counter through NVML (Volta and newer; the T4 has it) before and after each run: the difference is the run's energy, with no sampling. Report tokens per joule (output tokens ÷ energy) and average power, measure idle power once with the server up and no requests, and report net tokens per joule with idle subtracted. Label it GPU-only energy, with the hardware and repeats.

### How do you handle idle power when reporting inference energy?

Tracks: C · covered in C-W8-D1

Report both: total energy (what the electricity bill sees) and net energy with idle power × duration subtracted (fairer for comparing configurations that run for different times). Idle is measured once per run command, with the server up and no load, over 5 s. Noise can make net energy come out negative, so it's clamped at 0 and net tokens per joule is reported as missing instead of a nonsense number.

### Does KV-cache quantization save energy?

Tracks: C · covered in C-W8-D2

Nobody should guess. At the same load an INT8 cache reads half the KV bytes but adds dequantization work; under a fixed memory cap it fits about twice the users, and bigger batches spread the GPU's fixed power over more tokens. Folio's notebook cell 12 measures FP16 vs INT8 at four loads with three repeats on the T4; the README reports the result only once it's measured.

### A run generates 600 tokens/s at an average 60 W. What's its tokens per joule, and why does it rise with more concurrent users?

Tracks: C, all · covered in C-W8-D1

600 / 60 = 10 tokens per joule (equivalently, tokens in the window ÷ joules in the window). It rises with concurrency because each decode step reads all the weights and pays the GPU's baseline power regardless of batch size; more users per step share those fixed costs.

## Experiments

### How do you set up a fair before/after performance comparison for a serving optimization?

Tracks: C · covered in C-W4-D5

Fix everything except the change: same hardware, model, workload sample and seed, arrival process and rate, output caps, warm-up procedure and software versions; record them all in the results file. Choose a load the improved system can sustain and run both at it; report percentiles of TTFT and TPOT and throughput, with repeats to show variance.

### How do you make performance measurements trustworthy?

Tracks: C · covered in C-W6-D1

Follow a written protocol: fixed hardware and pinned software, a fixed workload and seed, warm-up, an idle machine, enough samples for the percentiles you report, repeats with variance, one change at a time, and full configuration recorded with results. Benchmark actively: observe the system during runs and sanity-check numbers against expectations before believing them.

### How did you get reproducible GPU benchmarks without dedicated hardware?

Tracks: C · covered in C-W6-D4

We standardized on one free GPU type (T4 on Colab/Kaggle), asserted it in the notebook, pinned the commit and library versions, followed a written protocol with warm-up and repeats, and made runs resumable and incremental (results saved per configuration to Drive) because free sessions disconnect. Every results file records the environment.

### How do you know your benchmark results are reproducible?

Tracks: C · covered in C-W6-D3, C-W6-D4

Every results file records the git commit, the machine, the seeds and the server's configuration; runs follow a written protocol with warmup, 3 repeats and 95% confidence intervals. Rerunning a configuration should land inside those intervals; if it doesn't, the protocol under-reports variance and needs more repeats or a longer run.

### How did you make scheduling policies comparable?

Tracks: B · covered in B-W8-D1

Narrow the policy to one decision, the order of the waiting queue, behind a small object; memory checks, preemption and the head-of-line rule stay in the shared scheduler. FCFS is the identity, so default behaviour is unchanged and every earlier scheduler test still passes. The policy (and aging) is recorded in the server's configuration, which every results file includes.

### How did you evaluate scheduling policies?

Tracks: B · covered in B-W8-D2

First in simulation: the real engine, scheduler and policies in virtual time, with a cost model for step durations, on a seeded mixed workload (80% short, 20% long prompts), measuring TTFT-SLO attainment (DistServe's metric) across request rates and the long prompts' p99 to see who pays. Then the same comparison on the T4 (notebook cell 11) in the same results format.

### How do you keep benchmark charts in sync with the data?

Tracks: C · covered in C-W8-D3

Charts are generated only by script from a declarative spec that references committed results files; the spec is schema-validated and CI checks its inputs exist. A manually triggered workflow regenerates every chart from a clean checkout and uploads them, run before each release, so nothing depends on local files or hand edits.

## Testing

### How did you test the scheduler's correctness?

Tracks: B · covered in B-W5-D5, B-W7-D4

Two kinds of test. Invariants under 100 seeded random workloads on a small pool, so preemption happens constantly: after every step blocks are conserved, never shared, never above the cap, and every request finishes exactly once. And equivalence: batched results equal sequential results on the real model.

### How do you test a stateful system like a request scheduler?

Tracks: B · covered in B-W2-D5

Model it as a state machine and test it with a table of named scenarios (setup, events, expected final state and outputs) using parametrized tests, plus invariants checked after every step (e.g. finished requests are never rescheduled, resource accounting never goes negative). Later, property-based tests generate random request mixes and check the same invariants.

### How did you verify your paged KV-cache implementation?

Tracks: A · covered in A-W6-D4

By equivalence with the contiguous implementation: the same requests through both runners must produce identical greedy tokens and near-identical logits, with deliberately shuffled block tables, staggered joins and lengths straddling block boundaries; plus a shared runner contract suite and unit tests that writes never touch other slots and gathers never return stale data.

### How did you verify the engine never exceeds its memory budget?

Tracks: B · covered in B-W7-D4

By construction (a fixed pre-allocated KV pool sized from the budget, and an allocator that can't over-allocate) plus testing: hundreds of randomized workloads with invariants checked every step (block conservation and ownership, table coverage, progress, and greedy output equality with an unlimited pool), and a bursty production-trace replay on the target GPU measuring peak allocated memory against the cap.

### How do you guard a serving system's concurrency behaviour in CI?

Tracks: C · covered in C-W5-D5

Run a small end-to-end smoke benchmark on relevant PRs: start the real server with a tiny model, send a burst of concurrent streaming requests, assert all complete without errors, and upload results and logs as artifacts. Keep it fast with path filters and tiny models; measure performance separately on fixed hardware.

### Why might an LLM server give different outputs for the same greedy request at different times?

Tracks: B · covered in B-W5-D5

Mostly batch-size-dependent numerics: floating-point addition isn't associative, and kernels (matmul, norms, attention) pick reduction strategies based on batch shape, so a request's logits depend on concurrent load. Near-tied argmaxes then flip. Fixes are batch-invariant kernels, or tests that compare with tolerances and distinguish ties (tiny logit gaps) from real bugs.

### How do you keep slow, model-dependent tests from slowing down every PR?

Tracks: A · covered in A-W7-D2

Mark them (e.g. `@pytest.mark.model`), register markers with --strict-markers so typos fail loudly, deselect them in the PR workflow, and run them in a scheduled or manually dispatched workflow with the model cached. Fast tests use tiny random-weight models that exercise the same code paths.

## Design decisions

### How do you keep multiple implementations of an interface interchangeable?

Tracks: B · covered in B-W5-D3

Define the interface (e.g. a Python Protocol) and a shared conformance test suite, owned by the consumer, that every implementation must pass: parametrize the tests over implementation factories. New implementations join the list; any behavioural mismatch fails CI before integration.

### Describe the architecture of an LLM serving engine like vLLM.

Tracks: B · covered in B-W5-D4

An API server handles HTTP/OpenAI requests, tokenization and streaming; it forwards requests to an engine core that runs a step loop: the scheduler picks which sequences run each iteration (continuous batching, KV-block allocation, preemption), the executor/workers run the model forward pass on GPUs, and outputs are detokenized and streamed back. Separating these lets the async front end stay responsive while the core keeps the GPU busy.

### How do the scheduler and the model runner cooperate in a paged-attention engine?

Tracks: A · covered in A-W7-D1

The scheduler's block manager owns the KV block pool's bookkeeping: it allocates blocks at admission and on block boundaries and frees them on finish or preemption, recording each sequence's block table. The runner owns the KV tensors and, every step, turns block tables and positions into slot mappings (writes) and gather indices (reads). Both are sized from one block count computed from the memory budget.

### Walk me through what happens in one engine step.

Tracks: A · covered in A-W7-D1, B-W7-D3

Pending adds and aborts are applied between steps. The scheduler orders the waiting queue by its policy, extends running sequences (allocating a block when one crosses a 16-token boundary, preempting the newest if memory runs out), then admits waiting requests while blocks and the token budget allow. The runner gets the batch with block tables and slot mappings, runs one forward pass, writes new K/V into the paged pool and samples; the engine appends tokens, checks stop conditions, frees finished sequences' blocks and emits outputs.

### Why did you make the API OpenAI-compatible?

Tracks: C · covered in C-W8-D5

It lets existing clients, SDKs and benchmarking tools work unchanged, so the system can be evaluated and demoed with standard tooling. Tests use the official SDK to check streaming, usage and error classes. The cost is matching details (error bodies, finish reasons, usage chunks), which we pinned with tests.

### Walk me through your model and cache design.

Tracks: A · covered in A-W8-D4

A from-scratch Qwen2.5 forward pass (RMSNorm, RoPE, GQA, SwiGLU) verified against Hugging Face; packed ragged batches; a paged KV pool with 16-token blocks addressed by block tables and slot mappings; gather-then-attend for exactness and simplicity; INT8 per token and head, and INT4 in groups of 32 packed two per byte, with FP16 scales, quantized on write and dequantized on read; per-channel key scales calibrated offline to tame outlier channels (+3.9% → +0.1% perplexity for INT8). Rejected alternatives (a fused kernel, swapping) are documented with reasons.

### Walk me through your scheduler's design.

Tracks: B · covered in B-W8-D4

An engine loop with iteration-level (continuous) batching; prefill-first steps within a token budget; a pluggable waiting-queue policy (FCFS by default, shortest-prompt-first with aging as a flag); a block manager with a pool sized from the memory cap, admitting by free blocks and preempting the newest sequence by recompute; requests that can never fit get 400, a full queue gets 429. Rejected alternatives (swapping, max-length reservation, SJF without aging) are documented with evidence.

### What is Folio's research question, and what is its minimum version?

Tracks: all · covered in C-W8-D3

Under a fixed memory cap, how do FP16, INT8 and INT4 KV caches trade users served against latency, quality and energy? The minimum version, kept whatever else is cut: FP16 vs INT8 under the cap, users served vs latency vs perplexity. v1.0 answers it with INT4 too: 4,531 / 8,788 / 16,112 blocks in 2 GiB, for +0.1% and +11.7% perplexity with calibrated keys.

### Why write the model from scratch instead of wrapping Hugging Face's implementation?

Tracks: all · covered in A-W3-D1

Folio needs control over the forward pass: packed ragged batches, writing K/V into a paged pool by slot mapping, and quantize-on-write / dequantize-on-read, which a wrapped HF model doesn't expose cleanly. Writing it also forces the team to understand every layer. HF remains the reference: logit-match and token-match tests prove the reimplementation is correct.
