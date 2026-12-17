# Track C: Serving & Evaluation

Build the repo and CI, the OpenAI-compatible streaming server, the async engine bridge, dataset loaders, the load generator, metrics, memory and energy measurement, and every chart.

Owns: `folio/server/`, `folio/bench/`, `.github/`, `scripts/`

## Weeks

### Week 1: Shared foundations

Milestone: HF baseline runs on every laptop; `interfaces.py` merged; CI green

Full text: [week-01.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-01.md)

- **C-W1-D1: Tokens, and the project skeleton everyone builds on**. Create `pyproject.toml`, the `folio` package folders and a first test, so A and B can install the project tomorrow.
- **C-W1-D2: Embeddings and logits, and CI that checks every pull request**. Add lint and test settings to `pyproject.toml` and a GitHub Actions workflow, so every PR is checked automatically.
- **C-W1-D3: Attention, and the team's editor and GitHub setup**. Add shared VS Code settings, PR and issue templates, CODEOWNERS and a short CONTRIBUTING guide.
- **C-W1-D4: Grouped-query attention, and protecting main**. Write and run a script that creates the team's labels and weekly milestones and protects `main`, then set up the project board.
- **C-W1-D5: Prefill, decode and the KV cache, and recording the machine behind every number**. Write `environment()`, which records the machine a result was measured on, and run the baseline on your laptop.
- **C-W1-D6: Integration: merge the week, compare laptops, tag v0.1**. Merge every Week 1 PR, check everything passes together on `main`, and explain your week to the team. Then tag v0.1.

### Week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Full text: [week-02.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-02.md)

- **C-W2-D1: FastAPI first steps: the app, /health and a fake engine**. Start Folio's HTTP server with a `/health` endpoint and a fake engine that streams a fixed reply.
- **C-W2-D2: OpenAI-compatible requests and responses**. Define the OpenAI request and response formats with Pydantic and serve `POST /v1/completions`.
- **C-W2-D3: Streaming with Server-Sent Events**. Stream completions token by token with Server-Sent Events, exactly as OpenAI's API does.
- **C-W2-D4: Chat completions and Qwen's chat format**. Serve `POST /v1/chat/completions`: turn chat messages into Qwen's prompt format and stream replies in OpenAI's chat format.
- **C-W2-D5: Testing with the official OpenAI SDK**. Prove compatibility the strongest way: the official OpenAI Python library must work against Folio unchanged.
- **C-W2-D6: Integration: merge the week, demo the stream, tag v0.2**. Merge every Week 2 PR, run everything together on `main`, and teach your week to the team. Then tag v0.2.

### Week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Full text: [week-03.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-03.md)

- **C-W3-D1: asyncio essentials, and a channel for each request**. Build `RequestStream`, the async queue that carries one request's outputs from the engine loop to its HTTP handler.
- **C-W3-D2: The async bridge: the engine in a background loop**. Connect B's synchronous engine to the async server: one background task owns the engine and runs its steps in a worker thread.
- **C-W3-D3: Starting the engine with the server**. Start and stop the engine bridge together with the server using FastAPI's lifespan, and count prompt tokens with the real tokenizer.
- **C-W3-D4: The ShareGPT loader: real requests for benchmarks**. Load the processed ShareGPT conversations, filter them like vLLM does, and sample the same requests every time.
- **C-W3-D5: The real model behind the API, and handling disconnects**. Serve Folio's own model through the API, and stop generating when a client disconnects.
- **C-W3-D6: Integration: your own model through the API, tag v0.3**. Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model. Then tag v0.3.

### Week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Full text: [week-04.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-04.md)

- **C-W4-D1: Serving metrics: TTFT, TPOT, ITL, E2E and throughput**. Define every latency and throughput metric from raw timestamps, exactly as serving benchmarks do.
- **C-W4-D2: A load generator that times every chunk**. Send many streaming requests at once and timestamp every chunk; ask the server for exact token counts at the end of each stream.
- **C-W4-D3: Realistic arrivals: Poisson and bursts**. Schedule requests the way real users arrive, randomly at an average rate, and send each on time however busy the server is.
- **C-W4-D4: Percentiles, summaries and the results file**. Summarize a run with means and percentiles, and save it in a standard results file that records the machine and the settings.
- **C-W4-D5: First real numbers: no cache vs KV cache through the API**. Turn the pieces into one benchmark command, and measure the KV cache's effect on TTFT and TPOT through the real server.
- **C-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4**. Merge every Week 4 PR, run everything on `main`, and compare numbers as a team. Then tag v0.4.

### Week 5: Packed batching + first integration

Milestone: Real continuous batching end to end; progression chart up to continuous

Full text: [week-05.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-05.md)

- **C-W5-D1: BurstGPT replay: real arrival patterns with time scaling**. Replay real request times and lengths from the BurstGPT trace, sped up or slowed down to any average rate while keeping its bursts.
- **C-W5-D2: Request-rate sweeps: finding where latency breaks**. Run the same workload at increasing rates, waiting for the server to go idle between rates and stopping once latency is clearly broken.
- **C-W5-D3: Static vs continuous batching on the real model**. Let the server choose its scheduler from the command line, record the server's settings in every results file, and sweep static against continuous batching on the real model.
- **C-W5-D4: Charts with matplotlib: the progression chart**. Draw the project's charts only from results files, listed in one spec file, so a single command rebuilds every chart.
- **C-W5-D5: A bench-smoke CI job that uploads results**. Add a CI job that starts the whole server with a tiny random model, sends 8 requests through the real benchmark, fails if any don't complete, and uploads the results.
- **C-W5-D6: Integration: real continuous batching end to end, progression chart, tag v0.5**. Merge every Week 5 PR, sweep the batched runner as a team, and update the progression chart. Then tag v0.5.

### Week 6: Paged memory

Milestone: A: paged = contiguous · B: allocator fully tested · C: reproducible benchmark protocol

Full text: [week-06.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-06.md)

- **C-W6-D1: Benchmark methodology: active benchmarking and a written protocol**. Write down the rules every official number follows, add repeats to the benchmark, and record the exact commit in every results file.
- **C-W6-D2: Measuring memory: CUDA, MPS and process RSS**. Measure the server's memory while a benchmark runs (GPU memory where there is one, process memory everywhere) and save the peak with every result.
- **C-W6-D3: Repeats, variance and confidence intervals**. Turn repeated runs into a mean with a 95% confidence interval, flag noisy points, and draw error bars on the progression chart.
- **C-W6-D4: Official runs on Colab/Kaggle: the benchmark notebook**. Write the notebook that produces official numbers on a T4, make sweeps resumable after a disconnect, and document how to run it.
- **C-W6-D5: Goodput and SLO attainment**. Measure what users care about: the share of requests meeting latency targets, and goodput, the highest request rate at which 90% still do.
- **C-W6-D6: Integration: paged = contiguous, allocator tested, benchmark protocol, tag v0.6**. Merge every Week 6 PR, run everything on `main`, and agree on the benchmark protocol as a team. Then tag v0.6.

### Week 7: Memory budget

Milestone: Paged engine passes the token-match test; stays under the cap in a BurstGPT burst; memory chart (paged vs contiguous); INT8 KV cache

Full text: [week-07.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-07.md)

- **C-W7-D1: Designing the memory-cap experiment**. Write the experiment's spec with predictions before measuring anything, add `ignore_eos` so every request has an exact length, and build the probe that sends one burst and reports what happened.
- **C-W7-D2: A reserved (contiguous) mode to compare against**. Add a KV mode that reserves `max_model_len` tokens for every request up front, as a contiguous cache must, so the experiment can measure exactly what paging buys.
- **C-W7-D3: Running the memory-cap experiment on the T4**. Find the largest burst that fits for each (cap, mode) by probing around the prediction and bisecting, and add the experiment to the T4 notebook.
- **C-W7-D4: The memory chart**. Draw max simultaneous users per memory cap as grouped bars, paged next to reserved, with each prediction marked on its bar.
- **C-W7-D5: The progression on the T4, and a README table nobody types**. Run all five stages of the project on the T4 under one protocol, and generate the README's results table from those runs.
- **C-W7-D6: Integration: the memory cap, preemption, the experiment, tag v0.7**. Merge every Week 7 PR, run everything on `main`, start the T4 runs, and teach each other what you built. Then tag v0.7.

### Week 8: Quality, policies, energy, v1.0

Milestone: **v1.0**: perplexity through the cache, INT4 and calibrated key scales, the quality table; FCFS vs SJF with SLO attainment; GPU energy; the v1.0 README, design notes, demo and Q&A

Full text: [week-08.md](https://raw.githubusercontent.com/sdukea/folio/main/roadmap/export/track-c/week-08.md)

- **C-W8-D1: GPU energy per run: idle baseline, net energy, tokens per joule**. Measure what a benchmark run costs in energy from the GPU's own counter, separate idle power from the work, and record tokens per joule in every results file.
- **C-W8-D2: Energy runs: FP16 vs INT8 at four loads, and the chart**. Set up the T4 energy runs (FP16 and INT8 KV at four loads, three repeats) and the grouped-bar chart that will show them.
- **C-W8-D3: The v1.0 README: every result, labelled, and how to run it**. Make the README the v1.0 front page: correct numbers, the quality, scheduling and energy sections with their sources, the 8-week status, and commands that were actually run.
- **C-W8-D4: A five-minute demo script, and resume bullets**. Write a five-minute demo in five beats, each a checked command with a fallback, and Track C's resume bullets.
- **C-W8-D5: Track C's questions and answers, and the full rehearsal**. Write the evaluation and serving questions with answers checked against the code, then rehearse all three tracks' questions and the demo together.
- **C-W8-D6: Final integration: v1.0**. Merge every Week 8 PR, run everything on `main`, rehearse the demo together, and teach each other what you built. Then tag and release v1.0.
