# Designed, not built: chunked prefill and prefix caching

Folio v1.0 ships the paged engine, INT8 and INT4 KV caches, and two queue policies. Two
well-known engine features are designed here but **not implemented**: chunked prefill and
prefix caching. This page explains what each one would change in Folio's code, how it would
be tested and measured, and why it was left out of v1.0. The backlog at the end lists the rest
of the work after v1.0.

## Why both were left out

Both features change the hardest code in the engine: the scheduler and the block manager. Each
one needs **a prefill that starts in the middle of a sequence** (positions from *k*, attention
over blocks that are already filled), and Folio's prefill always starts at position 0. Within
eight weeks we chose to measure what we built (the quality table, SLO attainment and energy)
over adding two features we could not measure properly. Prefill stalls are real and measured
(`docs/design.md`, "Prefill stalls running requests"), so chunked prefill is first in the backlog.

## Shared groundwork: prefill from position *k*

Today `PagedRunner._prepare` builds positions `0 .. n-1` for a prefill and the attention
kernel sees only the new tokens. A prefill from position *k* needs:

1. **Positions** `k .. k+c-1` for the *c* new tokens, so RoPE rotates them correctly.
2. **Attention over the past.** The new tokens attend to the *k* tokens already in the
   sequence's blocks plus themselves (causal). The decode path already reads earlier blocks
   (`gather_batch`), so this is a prefill version of that gather, with a causal mask that is
   offset by *k*.
3. **A slot mapping** that writes the *c* new tokens into slots `k .. k+c-1` of the block table.

**Test first:** prefill a 100-token prompt in one step, and again as 40 + 60 tokens (the
second step starting at position 40). Logits for the last token must match (atol 1e-4), as the
existing paged-vs-contiguous tests do.

## Chunked prefill

**Problem.** A 1,000-token prompt is one 2-second step (fake timings: 2 ms per prompt token).
Every running request waits for it, so a reply freezes for 2 s mid-stream.

**Design.**

- `Sequence` gets `num_computed_tokens`: how much of the prompt is already in the cache. A
  request is still prefilling while `num_computed_tokens < prompt length`.
- `ContinuousScheduler.schedule()` builds **mixed steps**: one decode token for every running
  request, then the leftover budget (`max_num_batched_tokens - len(running)`) goes to the next
  chunk of the prefilling request. With a `chunk_tokens` limit of 256, the 1,000-token prompt
  takes four steps.
- `SchedulerOutput.is_prefill` stops being one flag for the whole step: each sequence carries
  its own `(start, num_new_tokens)`. The runner packs decode tokens and the prompt chunk into
  one forward pass, using the groundwork above.
- Blocks: the block manager allocates blocks chunk by chunk (`ensure_capacity(start + c)`),
  so a long prompt no longer needs all its blocks at admission. Preemption is unchanged: a
  preempted request recomputes from position 0.
- A request samples its first token only after its last chunk; TTFT is measured from there.

**What it should buy (prediction, fake timings).** With 256-token chunks the longest gap for
a running request drops from about 2,025 ms to about 540 ms (256 × 2 ms + one 25 ms decode).
The cost is a later first token for the long prompt (four steps instead of one).

**How to measure.** `scripts/measure_stalls.py` with a new `--chunk-tokens` option (0, 128, 256, 512):
longest gap and the long prompt's TTFT. Then the real engine on a T4: TPOT p99 of short
requests while long prompts arrive (the mixed workload in `folio/bench/policy_sim.py`).

**Tests.** Chunked and unchunked prefill give the same tokens (greedy); every step stays
within `max_num_batched_tokens`; a prefilling request is never also decoded in the same step;
the memory-cap invariant still holds under the randomized block-manager tests.

## Prefix caching

**Problem.** Chat requests often start with the same system prompt. Every request prefills it
again and stores its own copy of the same keys and values.

**Design.**

- **Block hashes.** A *full* block of 16 tokens is identified by
  `hash(parent_block_hash, the 16 token ids)`. Chaining in the parent means two blocks match
  only if everything before them matches too, which is what makes their K/V identical.
- **Reference counts.** `BlockAllocator` counts how many sequences use each block. `free()`
  lowers the count; a block whose count reaches 0 stays cached (its hash still points to it)
  until it is reused for something else, least recently used first.
- **Admission.** `BlockManager.allocate` walks the prompt's full blocks, reuses every block
  whose hash is cached, and sets `num_computed_tokens` to the tokens it covers. Only the rest
  of the prompt is prefilled, from that position: the same groundwork as chunked prefill. The
  last token is always recomputed, because its logits are needed to sample.
- **Writes.** A shared block is never written again: tokens after the cached prefix go into
  the sequence's own new blocks. The partly filled last block is never shared.
- **Memory accounting.** `can_allocate` counts only the blocks that are not already cached.
  Blocks with count 0 count as free, so a full cache still admits new requests.
- **Quantized caches.** INT8 and INT4 blocks can be shared the same way: the codes and scales
  live in the same block slots. Calibrated key scales are per layer and channel, not per
  sequence, so they do not stop sharing.

**What it should buy (arithmetic).** A 300-token system prompt fills 18 full blocks. Each
request that reuses them skips 288 prompt tokens of prefill and saves
18 × 16 × 12,288 B ≈ 3.5 MB of FP16 KV.

**How to measure.** A workload where 80% of requests share a 300-token system prompt: TTFT
p50, the cache hit rate (new `engine.stats()` fields) and users under the 2 GiB cap, with and
without prefix caching.

**Tests.** A cached request gives the same tokens as an uncached one (greedy); a block is
never freed while its count is above 0; a hash collision test (same tokens, different parent)
does not share; the randomized memory-cap test with shared prefixes never goes over the cap.

## Backlog after v1.0

In order. Each item names its first test.

| # | Item | Why | First test |
|---|---|---|---|
| 1 | Prefill from position *k* | Both features below need it | 40 + 60 split matches one 100-token prefill |
| 2 | Chunked prefill | Removes the measured 2 s stalls | Longest gap ≤ chunk cost + one decode step |
| 3 | Prefix caching | Shared system prompts: faster TTFT, less memory | Cached and uncached outputs match |
| 4 | Dequantize inside attention | INT4/INT8 save memory but not time today: `gather` expands to float first | Fused path matches `gather` + attention |
| 5 | Adaptive precision | Old tokens in INT4, recent ones in INT8 | Perplexity between the two pure caches |
| 6 | SJF on predicted output length | Prompt length is only half of a request's cost | Simulation: attainment ≥ prompt-length SJF |
| 7 | Measured quality on a T4 | The quality table is a laptop run in float32 | Same table, FP16 weights, all windows |
| 8 | CUDA graphs for decode | Launch overhead dominates small decode batches | Same tokens with and without graphs |

Speculative decoding and tensor parallelism are out of scope: Folio serves one small model on
one GPU.
