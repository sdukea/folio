# Experiment: how many users fit under a memory cap?

## Question

With the whole server limited to a fixed amount of memory, how many requests can run at the
same time with paged KV memory, compared with reserving each request's maximum length up front?

## Definition

**Max simultaneous users** for a configuration is the largest burst size `n` such that, when `n`
identical requests arrive at once:

1. all `n` run at the same time (`peak_running == n`, polled from `/v1/engine/stats`),
2. nobody is preempted (`preemptions == 0`), and
3. all `n` complete with exactly `output_tokens` tokens (`ignore_eos: true`).

## Predictions

From block arithmetic (`folio.bench.memcap.predict_max_users`), Qwen2.5-0.5B in FP16
(196,608 B per 16-token block), activation reserve 256 MiB, requests of 512 prompt + 512 output
tokens (64 blocks each), `max_model_len` 2,048 (128 blocks):

| `--memory` | KV blocks | paged | reserved |
|---|---|---|---|
| 1.5 GiB | 1,801 | 28 | 14 |
| 2 GiB | 4,531 | 70 | 35 |
| 3 GiB | 9,993 | 156 | 78 |

`max_num_seqs` is raised above the prediction for every run, so memory is the only limit.

## Variables

- **Independent:** memory cap (1.5, 2, 3 GiB) and KV mode (`paged`, `reserved`).
- **Dependent:** max simultaneous users; peak memory from `/v1/engine/memory`.
- **Controlled:** model, FP16, the GPU (T4), prompt and output lengths, `temperature 0`,
  watermark 0, `max_num_batched_tokens`, the commit.

## Procedure

1. Start the server for one (cap, mode) pair: `python -m folio.server --runner paged
   --memory 2GiB --kv-mode paged --max-num-seqs 256 --watermark 0`.
2. Probe burst sizes around the prediction, then bisect to the largest passing `n`
   (`find_max_users`, C-W7-D3). One results file per burst.
3. Restart the server for the next pair, so no state carries over.
4. Compare measured with predicted. Any deviation over 10% gets an explanation.

## Threats to validity

- The synthetic prompt is about, not exactly, 512 tokens; the server reports real counts.
- Polling every 100 ms can miss a short peak; bursts are long enough (512 decode steps) that it
  doesn't matter here.
