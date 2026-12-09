# The demo: five minutes, one T4

What the audience should leave with: **Folio serves many users from one small GPU, never
goes over its memory cap, and quantizing the KV cache fits twice as many users for almost no
quality.** Every step below is a command that was run before the demo; the fallback for each
is a saved output or chart, so a slow network never stalls the talk.

## Before the demo (10 minutes, not on stage)

On a Colab T4, in the repository at tag `v1.0`:

```bash
pip install -e ".[dev,energy]"
bash scripts/download_data.sh --model
python -m folio.server --device cuda --runner paged --memory 2GiB > server.log 2>&1 &
```

Open three panes: the server log, a shell, and the README's Results section. Have the charts
open in tabs: `results/charts/progression.png`, `memory.png`, `policies.png`.

## 1. It is a real model, written from scratch (45 s)

> "Every layer of this model is our code. It matches Hugging Face token for token."

```bash
python scripts/demo_client.py "Explain a KV cache in one sentence."
```

The official OpenAI SDK streams the answer from Folio. Say: the test suite checks greedy
output against Hugging Face on every change (`tests/model/`).

## 2. Many users at once (60 s)

> "One decode step costs about the same for 1 user or 16, so we batch them."

```bash
python -m folio.bench.run --name demo --n 60 --rate 4 --synthetic &
sleep 8; curl -s localhost:8000/v1/engine/stats | python -m json.tool
```

While the load runs, point at `running` and `last_batch_size` (up to 16 requests in one
step), then at the throughput line when the run finishes. Then show the
progression chart: each stage of the project, same workload, what it bought.

## 3. A hard memory cap (75 s)

> "Edge machines have no spare memory. Folio turns `--memory 2GiB` into a fixed number of
> blocks at startup and never allocates more."

```bash
curl -s localhost:8000/v1/engine/config | python -m json.tool   # "memory": num_blocks 4,531
python scripts/burst_cap_test.py --n 300 --rate 8
```

The burst replays real BurstGPT arrivals. The verdict shows peak GPU memory under the cap,
every request completed or rejected cleanly, and how many preemptions it took. If the server
log prints the preemption warning, say what it means: the cap is too small for this load, and
the server degrades instead of crashing. Then the memory chart: paged fits far more users than
reserving the maximum length up front.

## 4. Twice the users for almost no quality (60 s)

Restart with an INT8 cache and calibrated keys:

```bash
pkill -f folio.server
python -m folio.server --device cuda --runner paged --memory 2GiB --kv-dtype int8 \
  --kv-calibration results/kv-calibration.pt > server.log 2>&1 &
curl -s localhost:8000/v1/engine/config | python -m json.tool   # num_blocks 8,788
```

Same cap, 1.94× the blocks. Show the quality table in the README: plain INT8 costs 3.9%
perplexity because a few of Qwen's key channels are huge; calibrated per-channel key scales
bring it to 0.1%. INT4 fits 3.6× the users for +11.7%.

## 5. Who waits, and what it costs (40 s)

The policies chart: near capacity, shortest-prompt-first keeps far more short requests under a
1-second TTFT (0.71 vs 0.27 at 3 requests/s), and long prompts wait about twice as long. Say
it is simulated on the real scheduler, and that FCFS stays the default.

## Close (20 s)

> "From-scratch model, continuous batching, paged memory under a hard cap, quantized KV with
> measured quality cost. Everything in the README is regenerated from results files."

Then: what we would build next is chunked prefill (`docs/future-work.md`).

## If something fails on stage

| Failure | Fallback |
|---|---|
| Colab has no T4 | Laptop: drop `--device cuda`, use `--memory 3GiB` (float32 weights) |
| Model download is slow | The server was started before the talk; never restart it except in step 4 |
| Burst test takes too long | `--n 100`; or show the saved verdict in `results/` |
| A question nobody rehearsed | "Let me show you where that is measured" → README Results or `docs/design.md` |
