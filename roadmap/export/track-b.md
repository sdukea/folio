# Track B: Engine: scheduler & memory

Build the request lifecycle, the engine step loop, static then continuous batching, the block allocator, the memory budget with admission and preemption, and scheduling policies.

Owns: `folio/engine/`, `folio/interfaces.py (shared)`

## Weeks

### Week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Full text: [week-01.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-01.md)

- **B-W1-D1: Tokens: how big real requests are**. Measure how many tokens real chat requests use, and how much KV-cache memory each one needs.
- **B-W1-D2: Sampling parameters: the knobs every request carries**. Start `folio/interfaces.py`, the file all three tracks share, with `SamplingParams` and `SequenceStatus`.
- **B-W1-D3: The Sequence: one request inside the engine**. Add the `Sequence` class every track uses, and draw the request lifecycle in `docs/design.md`.
- **B-W1-D4: The contracts: how the three tracks plug together**. Finish `interfaces.py` with the step result types and the three protocols each track implements.
- **B-W1-D5: Prefill, decode and the KV cache: why one-at-a-time serving fails**. Measure what one step costs on your laptop, and show with numbers why serving users one at a time can't work.
- **B-W1-D6: Integration: merge the week, compare laptops, tag v0.1**. Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team.

### Week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Full text: [week-02.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-02.md)

- **B-W2-D1: The request lifecycle as a state machine**. Give `Sequence` its token counts and make illegal status changes impossible: every move is checked against a table.
- **B-W2-D2: A fake model runner, so the engine can be built before the model exists**. Write `FakeModelRunner`: it behaves like Track A's model (one token per sequence per step) but is predictable and instant.
- **B-W2-D3: The engine loop: add requests, step, abort**. Build `LLMEngine` with a first-in, first-out scheduler: requests queue up, each `step()` runs one forward pass, and aborts work at any time.
- **B-W2-D4: Stop conditions: end-of-sequence, max_tokens and stop strings**. Stop requests for the right reason, and never stream text that turns out to be part of a stop string.
- **B-W2-D5: Testing every lifecycle path with one table**. Describe seven request scenarios as data and run them all through one test, checking the engine's rules after every step.
- **B-W2-D6: Integration: merge the week, demo the stream, tag v0.2**. Merge every Week 2 PR, run everything together on `main`, and teach your week to the team.

### Week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Full text: [week-03.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-03.md)

- **B-W3-D1: Why batch: measuring what one step costs**. Measure how one decode step's time changes as more sequences share it, and write down why that makes batching worth it.
- **B-W3-D2: Static batching, and measuring its wasted slots**. Run requests in groups of four, measure how many batch slots sit idle, and let the engine take any scheduler.
- **B-W3-D3: Packed inputs for a batch, and a token budget**. Define exactly which token ids and positions a batched step sends to the model, and cap how many tokens one step may hold.
- **B-W3-D4: Streaming real text without broken characters**. Turn generated tokens into text one token at a time, waiting when a character spans several tokens, and use it in the engine.
- **B-W3-D5: Shared test fixtures, and static batching's numbers**. Move shared test setup into fixtures, pin static batching's numbers on an eight-request workload, and run every lifecycle test under both schedulers.
- **B-W3-D6: Integration: your own model through the API, tag v0.3**. Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model.

### Week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Full text: [week-04.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-04.md)

- **B-W4-D1: Orca's idea, and a simulator to check schedulers against**. Write a tiny simulator of static and continuous batching, and pin its numbers: it becomes the specification the real scheduler must match.
- **B-W4-D2: The continuous-batching scheduler**. Build the scheduler that refills a slot the step after a request finishes, and prove it behaves exactly like the simulator.
- **B-W4-D3: Joining and leaving mid-batch: freeing memory and a step timeline**. Free a request's runner memory the moment it ends, and record what every step ran so batching can be seen.
- **B-W4-D4: Proving continuous batching wins**. Compare the three schedulers on the same workload, check the engine against the simulator on 50 random workloads, and write the result up.
- **B-W4-D5: Timestamps for latency, and aborts mid-batch**. Let tests control the engine's clock, compute each request's TTFT, TPOT and end-to-end time, and check an abort doesn't disturb the others.
- **B-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4**. Merge every Week 4 PR, run everything on `main`, and compare numbers as a team.

### Week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Full text: [week-05.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-05.md)

- **B-W5-D1: Prefill/decode interference and the token budget**. Record when every output token is made, and measure how long running requests freeze while a long prompt is prefilled.
- **B-W5-D2: Prefill-first vs decode-first: two admission policies**. Add a decode-first policy that never makes a newcomer wait forever, compare it with prefill-first, and report the trade-off honestly.
- **B-W5-D3: A conformance suite for ModelRunners**. Write down the rules every ModelRunner must follow as tests, and run them against every runner so A's BatchedRunner is checked the moment it's added.
- **B-W5-D4: Engine statistics at GET /v1/engine/stats**. Give the engine a stats snapshot (queue sizes, step counts, the last step's size and time) and serve it, so you can watch continuous batching happen through the real server.
- **B-W5-D5: End-to-end equality: batched results equal sequential results**. Prove batch invariance end to end: every request gets the same greedy tokens whether it runs alone or in a full batch, with the tiny model and the real one.
- **B-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5**. Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart.

### Week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Full text: [week-06.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-06.md)

- **B-W6-D1: Paging from first principles: how operating systems do it**. Write the block arithmetic the scheduler and the pool share, and explain in the design document how KV paging borrows from operating systems.
- **B-W6-D2: Fragmentation and the block allocator**. Build the free list that hands out and takes back block ids: all or nothing, with guards against freeing twice and a check that no block is ever lost.
- **B-W6-D3: Block tables: each sequence's map of its KV memory**. Give each sequence a block table that grows by one block exactly when its next token needs one, and gives everything back when it finishes.
- **B-W6-D4: The BlockManager: can_allocate, can_append and running out of memory**. Build the object that owns KV memory for the scheduler: can this request start, can this sequence take another step, and what happens when memory runs out.
- **B-W6-D5: Putting the block manager inside the scheduler**. Make the continuous scheduler respect KV memory: newcomers start only when their blocks fit, every decode step reserves room first, and finished requests give their blocks back.
- **B-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6**. Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team.

### Week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Full text: [week-07.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-07.md)

- **B-W7-D1: The memory budget: from --memory to a number of blocks**. Turn one flag, `--memory 2GiB`, into an exact number of KV blocks: cap minus measured weights minus an activation reserve, and refuse to start when it doesn't fit.
- **B-W7-D2: Admission control: who may start, and who can never fit**. Reject requests that could never finish with HTTP 400, answer 429 when the queue is full, and let everything else wait its turn.
- **B-W7-D3: Preemption by recompute**. When a running sequence needs a block and none is free, take the newest sequence's blocks, send it to the front of the queue, and rebuild its KV later, without changing a single output token.
- **B-W7-D4: Never exceed the cap: invariants under random load and a burst**. Check the block manager's promises after every step of 100 random workloads, warn when preemptions pile up, and write the burst check that proves the server stays under its cap.
- **B-W7-D5: Swapping vs recompute, and measuring what preemption costs**. Count the tokens preemption makes the model compute twice, report the cost per run, and write the memory-management design with a measured example.
- **B-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7**. Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built.

### Week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Full text: [week-08.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-b/week-08.md)

- **B-W8-D1: Pluggable queue policies: FCFS and shortest-prompt-first with aging**. Make the order in which waiting requests start a choice: FCFS (arrival order) or SJF (shortest prompt first, aged so long prompts can't starve).
- **B-W8-D2: SLO attainment, FCFS vs SJF, simulated on the real scheduler**. Find out where SJF helps and what it costs before an hour of T4 time: the real engine and scheduler in virtual time, a mixed workload, TTFT-SLO attainment and a chart.
- **B-W8-D3: Chunked prefill and prefix caching, designed, and the backlog**. Write the designs for chunked prefill and prefix caching precisely enough to build from, with first tests and a measurement plan, and order the work after v1.0.
- **B-W8-D4: design.md: the queue-policy decision, and resume bullets**. Record the queue-policy decision with its context, evidence, consequences and rejected alternatives, keep older sections true, and write Track B's resume bullets.
- **B-W8-D5: Track B's questions and answers, and a cross-teach**. Write the questions an engineer would ask about the engine, with answers that cite evidence, then teach the scheduler and block manager to another track.
- **B-W8-D6: Final integration: v1.0**. Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built.
