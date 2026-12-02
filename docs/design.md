# Folio design notes

## Engine (Track B)

### Request lifecycle

Every request is a `Sequence` (in `folio/interfaces.py`) with one of six statuses.

```mermaid
stateDiagram-v2
    [*] --> WAITING: add_request
    WAITING --> RUNNING: admitted (memory available)
    RUNNING --> PREEMPTED: memory needed by others
    PREEMPTED --> RUNNING: re-admitted (prefill again)
    RUNNING --> FINISHED_STOPPED: end-of-sequence or stop string
    RUNNING --> FINISHED_LENGTH: reached max_tokens
    WAITING --> FINISHED_ABORTED: client disconnected
    RUNNING --> FINISHED_ABORTED: client disconnected
    PREEMPTED --> FINISHED_ABORTED: client disconnected
    FINISHED_STOPPED --> [*]
    FINISHED_LENGTH --> [*]
    FINISHED_ABORTED --> [*]
```

### What a step costs

Measured with `scripts/hf_baseline.py` (Hugging Face `generate()`, greedy, FP16, KV cache on)
on an Apple laptop GPU (MPS), 40-token prompt, 64 new tokens:

| | |
|---|---|
| TTFT (prefill + first token) | 28 ms |
| TPOT (each later token) | 14.4 ms |
| One user's speed | 1000 ÷ 14.4 ≈ 70 tokens/s |

**Why one-at-a-time serving fails.** Ten users who each want to read at 45 tokens/s need
10 × 45 = 450 tokens/s in total. Served one after another, each token would have to take
1000 ÷ 450 ≈ 2.2 ms, six times faster than our 14.4 ms. At 70 tokens/s, sequential serving
keeps only one or two users happy.

**Why batching is the way out.** A decode step for one token is memory-bound: most of its
14.4 ms goes into reading all 494 M weights. If one step produces a token for every user at
once, the weights are read once for the whole batch, so ten users cost little more than one.
That is what the engine is built to do, starting with static batching in Week 3.
