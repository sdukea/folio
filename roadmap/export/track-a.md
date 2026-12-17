# Track A: Model & Quantization

Build Folio's own Qwen2 forward pass, the KV cache in contiguous and paged form, packed batching and INT8/INT4 KV quantization, and measure output quality.

Owns: `folio/model/`, `folio/cache/`, `folio/quality/ (perplexity, calibration, the quality table)`

## Weeks

### Week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Full text: [week-01.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-01.md)

- **A-W1-D1: Tokens: what the model actually reads**. Write a script that shows how Qwen's tokenizer splits text into ids, and how much the chat template adds.
- **A-W1-D2: Embeddings and logits: what's inside the checkpoint**. List every tensor in Qwen's weight file, count its 494 million parameters, and pin those facts in a test.
- **A-W1-D3: Attention, written out by hand**. Write single-head causal attention in a few readable lines, prove it matches PyTorch's, and map every tensor of a layer.
- **A-W1-D4: How much memory does one token cost? Grouped-query attention and the KV-cache formula**. Write and test the three functions that turn Qwen's config into memory numbers: bytes per token, and how many 16-token blocks fit in a budget.
- **A-W1-D5: Prefill, decode and the KV cache: the baseline to beat**. Time Hugging Face's `generate()` with and without the KV cache. These are the numbers Folio's own engine must match.
- **A-W1-D6: Integration: merge the week, compare laptops, tag v0.1**. Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team.

### Week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Full text: [week-02.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-02.md)

- **A-W2-D1: Reading Qwen's code: the config and the weight loader**. Turn `config.json` into a `ModelConfig`, list every weight the model needs, and load the real weights from disk.
- **A-W2-D2: Token embedding and RMSNorm**. Write the embedding lookup and RMSNorm, and prove RMSNorm matches Hugging Face's bit for bit.
- **A-W2-D3: RoPE I: rotation speeds and the cos/sin table**. Compute RoPE's rotation speeds and precompute a cos/sin table for every position, matching Hugging Face.
- **A-W2-D4: RoPE II: rotating queries and keys**. Apply the rotation to queries and keys, and prove the attention score then depends only on the distance between tokens.
- **A-W2-D5: Grouped-query attention: projections, shared heads and the mask**. Build Qwen2's attention layer: project, rotate, share K and V across heads, mask the future, and mix the values.
- **A-W2-D6: Integration: merge the week, demo the stream, tag v0.2**. Merge every Week 2 PR, run everything together on `main`, and teach your week to the team.

### Week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Full text: [week-03.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-03.md)

- **A-W3-D1: Attention II: the output projection, a fast path, and matching Hugging Face**. Finish the attention layer with its output projection and a fast PyTorch path, and prove both match Hugging Face's attention.
- **A-W3-D2: The SwiGLU MLP**. Build the feed-forward layer that holds 88% of each block's parameters, and prove it matches Hugging Face's exactly.
- **A-W3-D3: The decoder block, the 24-layer model and the tied output layer**. Assemble the whole model, load the real checkpoint into it with every name checked, and turn hidden states into scores for every token.
- **A-W3-D4: The whole model against Hugging Face, layer by layer**. Run the real model and Hugging Face's side by side on the same prompt, and show they agree at every layer and pick the same next token everywhere.
- **A-W3-D5: Generating text, and a model runner for the engine**. Generate text with your own model token for token like Hugging Face, and wrap it as a `ModelRunner` so B's engine and C's server can use it.
- **A-W3-D6: Integration: your own model through the API, tag v0.3**. Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model.

### Week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Full text: [week-04.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-04.md)

- **A-W4-D1: The sampler: temperature, top-k, top-p and seeds**. Turn the model's scores into a chosen token the way OpenAI's API does: greedy, or random but controlled by temperature, top-k, top-p and a seed.
- **A-W4-D2: The KV cache, built as one buffer per request**. Build the simplest KV cache: two pre-allocated tensors per request that keys and values are written into and read back from.
- **A-W4-D3: Prefill and decode through the cache**. Make the forward pass write each token's keys and values into the cache, and let a decode step process only the newest token.
- **A-W4-D4: Token-identical to Hugging Face with the cache, and a CachedRunner**. Generate with the cache, prove it matches Hugging Face token for token, and give B's engine a runner that keeps one cache per request.
- **A-W4-D5: Measuring what the cache buys**. Time generation with and without the cache at two lengths, and estimate how close decode is to the memory-bandwidth limit.
- **A-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4**. Merge every Week 4 PR, run everything on `main`, and compare numbers as a team.

### Week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Full text: [week-05.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-05.md)

- **A-W5-D1: Packed batches: one row of tokens, many sequences**. Turn a scheduler step into one row of token ids, plus the offsets that say where each sequence starts and ends, so a whole batch can go through the model in one pass.
- **A-W5-D2: The per-sequence causal mask for packed prefill**. Let several prompts share one attention call without seeing each other: each token attends only to earlier tokens of its own sequence.
- **A-W5-D3: Packed prefill through the full model, writing per-sequence caches**. Run a packed prefill through all 24 layers, saving each sequence's keys and values in its own cache, and score only each sequence's last token.
- **A-W5-D4: Packed decode: one new token per sequence, many caches**. Handle decode steps in the packed path: each sequence's single new token attends to that sequence's whole cached history.
- **A-W5-D5: BatchedRunner: one forward pass per step**. Wrap the packed model in a ModelRunner, so B's engine runs every scheduled sequence in one forward pass, and make it selectable in the server.
- **A-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5**. Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart.

### Week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Full text: [week-06.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-06.md)

- **A-W6-D1: Paged KV layout: one pool of blocks, and slot mapping**. Replace one big buffer per request with a single pool of 16-token blocks that every request shares, and compute where each token of a sequence lives in it.
- **A-W6-D2: Write path: scattering K and V into slots**. Write a step's new keys and values into the pool, each token straight to its slot, with optional checks for bad slot lists.
- **A-W6-D3: Read path: gathering a sequence's blocks**. Read one sequence's keys and values back out of the pool in token order, and prove it gives exactly what a contiguous cache gives.
- **A-W6-D4: Paged attention end to end: paged equals contiguous**. Put the pool behind the store interface the model already uses, build a PagedRunner, and prove it produces exactly the batched runner's tokens and logits.
- **A-W6-D5: Paged edge cases: block boundaries, reuse and block size**. Hunt the off-by-one bugs paging invites: every prompt length around a block boundary, freed blocks being reused, interleaved tables and random workloads.
- **A-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6**. Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team.

### Week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Full text: [week-07.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-07.md)

- **A-W7-D1: Wire the paged runner to Track B's block manager**. Build the paged engine in one place, so the KV pool and B's block manager always agree on the number of blocks, and let the runner read block tables instead of allocating.
- **A-W7-D2: End-to-end token match through the paged engine**. Prove the whole paged engine computes exactly what the model should: against the contiguous engine on the tiny model, and against Hugging Face on real Qwen, in-process and over HTTP.
- **A-W7-D3: Profiling a decode step with torch.profiler**. Measure where a steady decode step spends its time, with Folio's phases labelled, and write down the top hotspots with numbers.
- **A-W7-D4: Fixing the top hotspot: batched decode attention**. Replace the per-sequence decode loop with one gather and one attention call per layer, measure the speedup properly, and prove the outputs didn't change.
- **A-W7-D5: An INT8 KV cache: quantize on write, dequantize on read**. Store keys and values as 8-bit integers with one scale per token and head, so the same memory holds 1.94× the tokens, and check the model still starts its answers the same way.
- **A-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7**. Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built.

### Week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Full text: [week-08.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-a/week-08.md)

- **A-W8-D1: Perplexity through the paged KV cache: FP16 vs INT8**. Measure what a KV precision costs in quality: WikiText-2 perplexity, with every scored token read back from the paged pool.
- **A-W8-D2: INT4 nibble packing and calibrated key scales**. Find out why INT8 loses quality, fix it with calibrated per-channel key scales, and add an INT4 pool with two codes per byte.
- **A-W8-D3: The quality table: perplexity, bytes and users for each precision**. Put both sides of the trade in one generated table: what each KV precision costs in perplexity and buys in users per GiB.
- **A-W8-D4: design.md: the KV quantization section, and resume bullets**. Write down what the quantized caches store, the outlier finding, the fix, the rejected alternatives and the limits, then four resume bullets with real numbers.
- **A-W8-D5: Track A's questions and answers, and a rehearsal**. Write the questions a sceptical engineer would ask about the model and the caches, with answers that point at evidence, then rehearse them with a teammate.
- **A-W8-D6: Final integration: v1.0**. Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built.
