# Folio benchmark protocol

Official numbers (the ones in the README, the charts and the resume) follow every rule below.
Anything measured another way is labelled **informal**.

## Rules

1. **Hardware.** Official runs use one NVIDIA T4 (16 GB) on Colab or Kaggle. Laptop numbers are
   informal and labelled with the device ("Apple laptop GPU"). `environment.device_name` in every
   results file records which it was.
2. **Software.** Every results file records the exact commit (`config.git_commit`). A commit
   ending in `-dirty` had uncommitted changes and can't be official.
3. **Server settings.** The server is started with explicit flags and the run records them
   (`config.server`, from `GET /v1/engine/config`). Change one setting at a time between runs.
4. **Model and precision.** Qwen2.5-0.5B-Instruct, float16 on the GPU (float32 on CPU). Changing
   either is a different experiment, never a footnote.
5. **Workload.** ShareGPT prompts (or the BurstGPT trace) with a fixed `--seed`; output capped
   by `--max-tokens-cap`, recorded in the results file. Compared runs use the same workload.
6. **Arrivals.** Open-loop: requests are sent on a schedule (Poisson or the trace) whether or not
   earlier ones finished. Closed-loop runs hide queueing and are informal.
7. **Warm-up.** 3 requests are sent and discarded first (`--warmup 3`, the default): the first
   requests pay one-off costs such as GPU kernel compilation.
8. **Repeats.** Every official point is run 3 times (`--repeats 3`) and reported as a mean with
   a 95% confidence interval. A point whose repeats vary by more than 10% is re-run.
9. **Idle start.** Each run starts with the server idle (the sweep waits on
   `GET /v1/engine/stats`) and nothing else heavy running on the machine.
10. **Everything is kept.** Summary files are committed under `results/`; charts are rebuilt only
    from those files (`python -m folio.bench.plots`). A number that isn't in a results file
    isn't reported.

## Pre-run checklist

- [ ] On the commit you mean to measure, with no uncommitted changes (`git status` is clean)
- [ ] The machine is otherwise idle: no other GPU or CPU-heavy processes (`nvidia-smi`, `top`)
- [ ] The server is started with the intended flags; `curl localhost:8000/v1/engine/config` agrees
- [ ] `curl localhost:8000/v1/engine/stats` shows nothing running or waiting
- [ ] The results folder doesn't already hold a file with this name (or you mean to replace it)
- [ ] You know what result you expect, so a surprising one gets investigated, not published

## Watching a run (active benchmarking)

Don't start a run and walk away: watch it, so you know what the numbers actually measured.

- **Engine stats** (`watch -n1 curl -s localhost:8000/v1/engine/stats`): `running` should rise
  to `--max-num-seqs` under load. If `waiting` keeps growing, the server is past its capacity
  and latency will climb for the rest of the run.
- **GPU** (`nvidia-smi -l 1`, or Activity Monitor's GPU history on a Mac): utilization should be
  high during a heavy run. Low utilization with long queues means the bottleneck is elsewhere
  (CPU, Python overhead, the load generator).
- **The load generator's CPU** (`top`): if it's near 100%, it can't send on schedule and the
  run measures the client, not the server.
- **Server log**: errors or restarts make the run invalid.

Write down anything odd next to the result. Brendan Gregg's *active benchmarking* is the idea:
measure, and at the same time find out *why* the number is what it is.

## Official runs

Official numbers come from `notebooks/colab_benchmark.py` on a Colab (or Kaggle) T4:

1. Tag the commit to measure (`git tag v0.6 && git push origin v0.6`) and set `COMMIT` to it.
2. Convert and open: `jupytext --to ipynb notebooks/colab_benchmark.py`, upload to Colab, choose
   **Runtime → Change runtime type → T4 GPU**.
3. Edit the parameters cell only (server flags, rates, number of requests, repeats, tag) and run
   every cell. The notebook refuses to run on anything but a T4.
4. Results are copied to Drive after each repeat. If Colab disconnects, run the notebook again:
   `--skip-existing` reuses every rate whose results file already exists.
5. Copy the `results/` folder from Drive into the repository on a branch, check the files name
   `Tesla T4` in `environment.device_name` and a clean `config.git_commit`, and open a PR.
