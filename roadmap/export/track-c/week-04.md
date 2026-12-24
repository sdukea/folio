# Track C, week 4: KV cache · continuous batching · metrics

Milestone: A: greedy token-identical to HF; cache speedup measured · B: continuous batching on the fake model · C: naive + KV-cache baselines

Days: C-W4-D1 Serving metrics: TTFT, TPOT, ITL, E2E and throughput, C-W4-D2 A load generator that times every chunk, C-W4-D3 Realistic arrivals: Poisson and bursts, C-W4-D4 Percentiles, summaries and the results file, C-W4-D5 First real numbers: no cache vs KV cache through the API, C-W4-D6 Integration: the cache, continuous batching and first numbers, tag v0.4

## C-W4-D1: Serving metrics: TTFT, TPOT, ITL, E2E and throughput

Week 4, day 1 · Must · learn 20 min, build 34 min

**Today's goal:** Define every latency and throughput metric from raw timestamps, exactly as serving benchmarks do.

### Before you start

- Week 3 is merged and tagged v0.3.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w4d1-work
```

You should see:

```
Switched to a new branch 'c/w4d1-work'
```

### Step 1: Understand the idea (7 min)

**The client's view of one request.** The load generator records three kinds of timestamps (`time.perf_counter()`): when it sent the request, when each streamed chunk arrived, and when the stream ended. Everything else is derived:

- **TTFT**: first content chunk − send. Includes queueing, prefill and network. It's what makes a chat feel responsive.
- **ITL** (inter-token latencies): the gaps between consecutive chunks. One request has many.
- **TPOT**: (last chunk − first chunk) ÷ (output tokens − 1), the average decode speed this user saw. Worked example: TTFT 0.35 s, E2E 3.00 s, 120 tokens → (3.00 − 0.35) ÷ 119 = **22.3 ms**, about 45 tokens/s.
- **E2E**: last chunk − send.

**Across a run:**
- **Output throughput** = total output tokens ÷ wall-clock duration of the run (tokens/s), and requests completed ÷ duration (requests/s).
- **Goodput** (later, C-W6-D5): requests per second that met TTFT and TPOT targets.

**Tokens vs chunks.** One SSE chunk usually carries one token, but not always: the incremental detokenizer holds back incomplete characters, and the server skips empty deltas. So TPOT should divide by the real token count. OpenAI's API has a standard way to get it in a stream: request `"stream_options": {"include_usage": true}` and the server sends a final chunk with `usage` before `[DONE]`. Folio's server adds that tomorrow; today's functions take the token count as an input.

**TPOT vs ITL.** TPOT is one number per request (its average); ITL is every gap. A request with smooth 20 ms gaps and one with 19 gaps of 1 ms and one of 400 ms have similar TPOT but feel very different. Report ITL percentiles too.

**Design: pure functions.** `RequestRecord` holds raw timestamps; `ttft(r)`, `tpot(r)`, `itls(r)`, `e2e(r)` compute from it; `aggregate(records, duration)` totals the run. No I/O, no clocks, so every metric is unit-testable with hand-made timestamps.

### Step 2: Read (10 min)

Read: [LLM Inference Performance Engineering: Best Practices](https://www.databricks.com/blog/llm-inference-performance-engineering-best-practices) by Databricks (Megha Agarwal et al.) (article, checked 2026-11-29)

Sections "How do large language models generate text?" and "What metrics matter for measuring LLM serving performance?".

Look for:

- The four metrics: time to first token, time per output token, latency, throughput.
- The formula latency = TTFT + TPOT × (tokens − 1).
- The throughput-vs-latency tension and why both must be reported.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/bench/metrics.py`

Pure functions: timestamps in, numbers out. Easy to test.

**1. Imports** (lines 1–5)

```python
"""Per-request and per-run serving metrics, computed from raw timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field
```

- Dataclasses only.

**2. `RequestRecord`** (lines 8–18)

```python
@dataclass
class RequestRecord:
    """Everything the client saw for one request. All times are seconds on the same clock."""

    request_id: str
    send_time: float
    chunk_times: list[float] = field(default_factory=list)  # arrival of each chunk with text
    output_tokens: int = 0
    prompt_tokens: int = 0
    ok: bool = True
    error: str | None = None
```

- What the client saw: when it sent the request, when each chunk with text arrived, token counts, and whether it failed.

**3. TTFT and E2E** (lines 21–28)

```python
def ttft(r: RequestRecord) -> float | None:
    """Time to first token: how long the user stared at an empty screen."""
    return r.chunk_times[0] - r.send_time if r.ok and r.chunk_times else None


def e2e(r: RequestRecord) -> float | None:
    """End-to-end latency: from sending to the last chunk."""
    return r.chunk_times[-1] - r.send_time if r.ok and r.chunk_times else None
```

- Time to first token: first chunk − send. End-to-end: last chunk − send. Both `None` for failed requests.

**4. TPOT** (lines 31–35)

```python
def tpot(r: RequestRecord) -> float | None:
    """Time per output token after the first: the average speed text appears."""
    if not r.ok or r.output_tokens < 2 or not r.chunk_times:
        return None
    return (r.chunk_times[-1] - r.chunk_times[0]) / (r.output_tokens - 1)
```

- Average gap between tokens after the first: (last − first chunk) ÷ (tokens − 1).

**5. ITL** (lines 38–42)

```python
def itls(r: RequestRecord) -> list[float]:
    """Inter-token latencies: the gap before every chunk after the first."""
    if not r.ok:
        return []
    return [b - a for a, b in zip(r.chunk_times, r.chunk_times[1:], strict=False)]
```

- Every individual gap. TPOT is their average; ITL percentiles reveal stalls an average hides.

**6. Run totals** (lines 45–54)

```python
def aggregate(records: list[RequestRecord], duration_s: float) -> dict[str, float]:
    """Totals for a whole run."""
    ok = [r for r in records if r.ok]
    tokens = sum(r.output_tokens for r in ok)
    return {
        "completed": len(ok),
        "failed": len(records) - len(ok),
        "output_tokens_per_s": tokens / duration_s if duration_s > 0 else 0.0,
        "requests_per_s": len(ok) / duration_s if duration_s > 0 else 0.0,
    }
```

- Completed and failed counts, output tokens per second and requests per second over the run.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_metrics.py`

Worked examples for each metric.

**1. The worked example** (lines 1–11)

```python
import pytest

from folio.bench.metrics import RequestRecord, aggregate, e2e, itls, tpot, ttft


def test_worked_example():
    # Sent at 0.00; first chunk at 0.35; 120 tokens, the last at 3.00.
    r = RequestRecord("r", send_time=0.0, chunk_times=[0.35, 3.00], output_tokens=120)
    assert ttft(r) == pytest.approx(0.35)
    assert tpot(r) == pytest.approx((3.00 - 0.35) / 119, abs=1e-5)  # about 22.3 ms
    assert e2e(r) == pytest.approx(3.00)
```

- First chunk after 0.35 s, 120 tokens ending at 3.00 s: TPOT = 2.65 ÷ 119 ≈ 22.3 ms.

**2. Gaps, single tokens and failures** (lines 14–26)

```python
def test_itls():
    r = RequestRecord("r", 0.0, chunk_times=[1.0, 1.1, 1.3], output_tokens=3)
    assert itls(r) == pytest.approx([0.1, 0.2])


def test_single_token_tpot_none():
    assert tpot(RequestRecord("r", 0.0, chunk_times=[0.5], output_tokens=1)) is None


def test_failed_request():
    r = RequestRecord("r", 0.0, chunk_times=[0.5], output_tokens=1, ok=False, error="boom")
    assert ttft(r) is None and e2e(r) is None and tpot(r) is None and itls(r) == []
    assert aggregate([r], 1.0)["failed"] == 1
```

- Gaps 0.1 and 0.2; no TPOT for one token; a failed request has no metrics and counts as failed.

**3. Throughput** (lines 29–37)

```python
def test_aggregate_throughput():
    records = [RequestRecord(f"r{i}", 0.0, [1.0, 2.0], output_tokens=100) for i in range(2)]
    totals = aggregate(records, duration_s=4.0)
    assert totals == {
        "completed": 2,
        "failed": 0,
        "output_tokens_per_s": 50.0,
        "requests_per_s": 0.5,
    }
```

- 200 tokens and 2 requests in 4 s: 50 tokens/s and 0.5 requests/s.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_metrics.py -q
```

You should see:

```
5 passed
```

**2. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W4D1.md`: why TPOT and ITL can disagree, with an example of a stall.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/bench/metrics.py
  notes/c/W4D1.md
  tests/bench/test_metrics.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/metrics.py notes/c/W4D1.md tests/bench/test_metrics.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): add serving metrics: TTFT, TPOT, ITL, E2E and throughput"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w4d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): add serving metrics: TTFT, TPOT, ITL, E2E and throughput (C-W4-D1)" --body "Adds RequestRecord and the serving metrics (TTFT, TPOT, ITL, E2E, aggregate throughput) with worked-example tests."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Write the formula connecting E2E, TTFT and TPOT.**

E2E ≈ TTFT + TPOT × (output tokens − 1).

**Q: Why compute metrics from raw timestamps in pure functions instead of inside the load generator?**

Pure functions are trivially testable with hand-made numbers, can be recomputed later from saved raw records (e.g. with a different definition), and keep the load generator focused on sending requests and recording times.

**Q: What breaks if TPOT divides by the number of chunks when the detokenizer sometimes merges two tokens into one chunk?**

Fewer chunks than tokens makes TPOT too large, so Folio would look slower than it is, and differently so for text with many multi-token characters (emoji, CJK), biasing comparisons.

**Q: A run lasts 60 s, completes 30 requests averaging 150 output tokens. Output throughput?**

30 × 150 / 60 = 75 tokens/s (and 0.5 requests/s).

**Q: [Interview] What metrics do you use to evaluate an LLM serving system?**

Per request: time to first token (responsiveness; queueing + prefill), time per output token or inter-token latency (streaming speed), and end-to-end latency. Per run: output tokens/s and requests/s throughput, and goodput (requests/s meeting TTFT and TPOT SLOs). Report percentiles (p50, p99), not just means, and measure at several request rates because latency rises sharply near saturation.

Needs: C-W1-D5 (environment capture)

Unblocks: C-W4-D2 (the load generator fills RequestRecords), C-W4-D4 (percentiles over these metrics)

## C-W4-D2: A load generator that times every chunk

Week 4, day 2 · Must · learn 15 min, build 40 min

**Today's goal:** Send many streaming requests at once and timestamp every chunk; ask the server for exact token counts at the end of each stream.

### Before you start

- The metrics are merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w4d2-work
```

You should see:

```
Switched to a new branch 'c/w4d2-work'
```

### Step 1: Understand the idea (7 min)

**One request, timed.**

```python
async def send(client, url, payload) -> RequestRecord:
    rec = RequestRecord(request_id=..., send_time=time.perf_counter())
    async with client.stream("POST", url, json=payload) as resp:
        async for line in resp.aiter_lines():
            if not line.startswith("data: "): continue
            data = line[6:]
            if data == "[DONE]": break
            chunk = json.loads(data)
            if chunk.get("usage"): rec.output_tokens = chunk["usage"]["completion_tokens"]
            if has_text(chunk): rec.chunk_times.append(time.perf_counter())
    return rec
```

Timestamps are taken the moment each line arrives, and only for chunks that carry text. Errors (connection refused, HTTP 500, timeout) are caught and recorded in the record (`ok=False`), never raised: one failed request must not crash a 500-request benchmark.

**Concurrency.** Many `send` coroutines run at once on one event loop, sharing one `httpx.AsyncClient` (connection pooling). Set its timeout generously (e.g. 600 s for slow CPU runs) and raise `max_connections` above the number of concurrent requests, or requests queue inside the client and corrupt TTFT.

**`include_usage`.** Add to Folio's server: when a streaming request has `"stream_options": {"include_usage": true}`, send one extra chunk before `[DONE]` with empty `choices` and a `usage` object (`prompt_tokens`, `completion_tokens`, `total_tokens`). This follows OpenAI's convention, so the official SDK understands it too. The engine knows the exact count, and the client no longer has to guess from chunks.

**Testing without a server.** `httpx.ASGITransport(app=app)` lets an `AsyncClient` call the FastAPI app in-process. The load generator's tests run against `create_app(fake=True)` (FakeEngine) or the real engine with a fake model, with no ports and no flakiness.

**Where it goes.** `folio/bench/loadgen.py` holds `send_request` and `run_concurrent(payloads, concurrency)`. Tomorrow adds Poisson arrival times on top.

### Step 2: Read (8 min)

Read: [Async Support](https://www.python-httpx.org/async/) by HTTPX documentation (docs, checked 2026-11-29)

Sections "Making Async requests", "API Differences" (Making requests, Opening and closing clients, Streaming responses) and "Calling into Python Web Apps".

Look for:

- `async with httpx.AsyncClient()` and why to reuse one client.
- `client.stream(...)` with `aiter_lines()` for streamed responses.
- "Calling into Python Web Apps": ASGITransport for in-process tests.

### Step 3: Write the code (22 min)

#### File 1 of 5 (new file): `folio/bench/loadgen.py`

The client side of every benchmark.

**1. Imports** (lines 1–11)

```python
"""Send streaming requests to an OpenAI-compatible server and time every chunk."""

from __future__ import annotations

import asyncio
import json
import time

import httpx

from folio.bench.metrics import RequestRecord
```

- `httpx.AsyncClient` sends many requests concurrently from one event loop.

**2. `has_text`** (lines 14–19)

```python
def has_text(chunk: dict) -> bool:
    """True if a completion or chat chunk carries generated text."""
    for choice in chunk.get("choices", []):
        if choice.get("text") or (choice.get("delta") or {}).get("content"):
            return True
    return False
```

- Only chunks with generated text count for timing; role and usage chunks don't.

**3. `send_request`** (lines 22–49)

```python
async def send_request(
    client: httpx.AsyncClient, url: str, payload: dict, request_id: str
) -> RequestRecord:
    """Stream one request; timestamp every chunk with text. Failures are recorded, not raised."""
    payload = {**payload, "stream": True, "stream_options": {"include_usage": True}}
    rec = RequestRecord(request_id=request_id, send_time=time.perf_counter())
    chunks_with_text = 0
    try:
        async with client.stream("POST", url, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line.startswith("data: "):
                    continue
                data = line.removeprefix("data: ")
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                if chunk.get("usage"):
                    rec.output_tokens = chunk["usage"]["completion_tokens"]
                    rec.prompt_tokens = chunk["usage"]["prompt_tokens"]
                if has_text(chunk):
                    rec.chunk_times.append(time.perf_counter())
                    chunks_with_text += 1
        if not rec.output_tokens:  # the server sent no usage chunk: count text chunks instead
            rec.output_tokens = chunks_with_text
    except Exception as exc:  # noqa: BLE001 - every failure becomes part of the results
        rec.ok, rec.error = False, f"{type(exc).__name__}: {exc}"
    return rec
```

- Asks for usage, notes the send time, then reads the stream line by line, timestamping each chunk with text.
- Token counts come from the usage chunk (exact); without one, it counts text chunks.
- Any failure (refused connection, HTTP error) is caught and recorded in the result, so one bad request never stops a benchmark.

**4. `run_concurrent`** (lines 52–66)

```python
async def run_concurrent(
    base_url: str, payloads: list[dict], concurrency: int, transport=None
) -> list[RequestRecord]:
    """Send every payload, at most `concurrency` at a time (a closed-loop benchmark)."""
    sem = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 8)
    async with httpx.AsyncClient(
        base_url=base_url, transport=transport, timeout=600, limits=limits
    ) as client:

        async def one(i: int, payload: dict) -> RequestRecord:
            async with sem:  # waits here while `concurrency` requests are already in flight
                return await send_request(client, endpoint(payload), payload, f"req-{i}")

        return await asyncio.gather(*(one(i, p) for i, p in enumerate(payloads)))
```

- An `asyncio.Semaphore` lets at most `concurrency` requests run at once: a closed-loop benchmark.

**5. `endpoint`** (lines 69–71)

```python
def endpoint(payload: dict) -> str:
    """Chat payloads have messages; completion payloads have a prompt."""
    return "/v1/chat/completions" if "messages" in payload else "/v1/completions"
```

- Chat payloads have `messages`; completion payloads have `prompt`.

#### File 2 of 5 (edit this file): `folio/server/app.py`

Both endpoints pass the prompt length and the option along.

**1. Completions** (lines 76–86)

```python
            stream = completion_stream(
                app.state.engine,
                request_id,
                req.model,
                req.prompt,
                params,
                prompt_tokens=app.state.count_tokens(req.prompt),
                include_usage=bool(req.stream_options and req.stream_options.include_usage),
            )
            return StreamingResponse(
                stream,
```

- `bool(req.stream_options and req.stream_options.include_usage)` is false when the option is missing.

**2. Chat** (lines 106–116)

```python
            stream = chat_stream(
                app.state.engine,
                request_id,
                req.model,
                prompt,
                params,
                prompt_tokens=app.state.count_tokens(prompt),
                include_usage=bool(req.stream_options and req.stream_options.include_usage),
            )
            return StreamingResponse(
                stream,
```

- The same for chat.

#### File 3 of 5 (edit this file): `folio/server/chat.py`

The chat stream does the same.

**1. Import** (lines 12–12)

```python
from folio.server.sse import sse_event, usage_chunk
```

- The shared usage builder.

**2. New parameters** (lines 45–54)

```python
async def chat_stream(
    engine: EngineClient,
    request_id: str,
    model: str,
    prompt: str,
    params: SamplingParams,
    *,
    prompt_tokens: int = 0,
    include_usage: bool = False,
) -> AsyncIterator[bytes]:
```

- The same two keyword arguments.

**3. Counting** (lines 70–73)

```python
    reason, completion_tokens = None, 0
    try:
        async for out in engine.generate(request_id, prompt, params):
            completion_tokens += len(out.new_token_ids)
```

- Adds each output's tokens.

**4. The usage chunk** (lines 81–92)

```python
    if include_usage:
        yield sse_event(
            usage_chunk(
                request_id,
                created,
                model,
                "chat.completion.chunk",
                prompt_tokens,
                completion_tokens,
            )
        )
    yield sse_event("[DONE]")
```

- Sent after the final empty chunk, before `[DONE]`.

#### File 4 of 5 (edit this file): `folio/server/schemas.py`

Requests can ask for a usage chunk.

**1. `StreamOptions`** (lines 22–23)

```python
class StreamOptions(BaseModel):
    include_usage: bool = False  # send a final chunk with token counts (OpenAI's option)
```

- OpenAI's `stream_options: {"include_usage": true}` asks for a final chunk with token counts.

**2. On completions** (lines 36–36)

```python
    stream_options: StreamOptions | None = None
```

- Optional; absent means no usage chunk.

**3. On chat** (lines 87–87)

```python
    stream_options: StreamOptions | None = None
```

- The same option.

#### File 5 of 5 (edit this file): `folio/server/sse.py`

The completion stream counts tokens and can end with usage.

**1. Counting and the usage chunk** (lines 19–46)

```python
async def completion_stream(
    engine: EngineClient,
    request_id: str,
    model: str,
    prompt: str,
    params: SamplingParams,
    *,
    prompt_tokens: int = 0,
    include_usage: bool = False,
) -> AsyncIterator[bytes]:
    """Yield one OpenAI text_completion chunk per engine output, then the [DONE] marker."""
    created = int(time.time())
    completion_tokens = 0
    try:
        async for out in engine.generate(request_id, prompt, params):
            completion_tokens += len(out.new_token_ids)
            yield sse_event(completion_chunk(request_id, created, model, out))
    except asyncio.CancelledError:
        # The client disconnected and the server cancelled us: free the request's work.
        await engine.abort(request_id)
        raise
    if include_usage:
        yield sse_event(
            usage_chunk(
                request_id, created, model, "text_completion", prompt_tokens, completion_tokens
            )
        )
    yield sse_event("[DONE]")
```

- Two new keyword arguments: the prompt's token count and whether to send usage.
- Each output's tokens are added up; if asked, a usage chunk goes out just before `[DONE]`.

**2. `usage_chunk`** (lines 49–82)

```python
def usage_chunk(
    request_id: str, created: int, model: str, obj: str, prompt_tokens: int, completion_tokens: int
) -> dict:
    """OpenAI's final usage chunk: token counts and an empty choices list."""
    return {
        "id": request_id,
        "object": obj,
        "created": created,
        "model": model,
        "choices": [],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def completion_chunk(request_id: str, created: int, model: str, out: RequestOutput) -> dict:
    """One OpenAI text_completion chunk for one engine output."""
    return {
        "id": request_id,
        "object": "text_completion",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "text": out.delta_text,
                "logprobs": None,
                "finish_reason": out.finish_reason,
            }
        ],
    }
```

- OpenAI's format: empty `choices` and a `usage` object with the three counts.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/bench/test_loadgen.py`

The usage chunk, concurrency and failures, against the in-process app.

**1. The usage chunk** (lines 1–23)

```python
import json

import httpx
from fastapi.testclient import TestClient

from folio.bench.loadgen import run_concurrent, send_request
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

PAYLOAD = {"model": "folio", "prompt": "Hi there", "max_tokens": 5}


def fake_app():
    return create_app(FakeEngine(delay_s=0.001), fake=True)


def test_usage_chunk():
    body = {**PAYLOAD, "stream": True, "stream_options": {"include_usage": True}}
    with TestClient(fake_app()) as client, client.stream("POST", "/v1/completions", json=body) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    usage = json.loads(lines[-2].removeprefix("data: "))
    assert usage["choices"] == [] and usage["usage"]["completion_tokens"] == 5
    assert lines[-1] == "data: [DONE]"
```

- The second-to-last line carries usage with empty choices.

**2. Ten requests, four at a time** (lines 26–34)

```python
async def test_concurrent_records():
    transport = httpx.ASGITransport(app=fake_app())
    records = await run_concurrent(
        "http://test", [PAYLOAD] * 10, concurrency=4, transport=transport
    )
    assert len(records) == 10
    for rec in records:
        assert rec.ok and len(rec.chunk_times) == 5 and rec.output_tokens == 5
        assert rec.chunk_times[0] >= rec.send_time
```

- `httpx.ASGITransport` sends requests straight into the app without a network. Every record has 5 timestamps and 5 tokens.

**3. Failures are recorded** (lines 37–43)

```python
async def test_failures_recorded():
    transport = httpx.ASGITransport(app=fake_app())
    async with httpx.AsyncClient(base_url="http://test", transport=transport) as client:
        bad = await send_request(client, "/v1/nope", PAYLOAD, "bad")
        good = await send_request(client, "/v1/completions", PAYLOAD, "good")
    assert not bad.ok and "404" in bad.error
    assert good.ok
```

- A request to a missing URL becomes a failed record with the error; the next request still works.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_loadgen.py -q
```

You should see:

```
3 passed
```

**2. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W4D2.md`: why the load generator records failures instead of raising them.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/app.py
  modified:   folio/server/chat.py
  modified:   folio/server/schemas.py
  modified:   folio/server/sse.py
Untracked files:
  folio/bench/loadgen.py
  notes/c/W4D2.md
  tests/bench/test_loadgen.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py folio/server/chat.py folio/server/schemas.py folio/server/sse.py folio/bench/loadgen.py notes/c/W4D2.md tests/bench/test_loadgen.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): add an async load generator; stream usage on request"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w4d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): add an async load generator; stream usage on request (C-W4-D2)" --body "Adds stream_options.include_usage to both streaming endpoints and folio/bench/loadgen.py (per-chunk timestamps, usage parsing, error capture, bounded concurrency)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does the server send when a stream requests include_usage?**

An extra chunk before `data: [DONE]` with empty choices and a usage object (prompt_tokens, completion_tokens, total_tokens).

**Q: Why must the load generator catch every exception per request?**

A benchmark sends hundreds of requests; under overload some will fail. Those failures are data (error rate) and mustn't abort the run or skew timings of the rest. Each failure is recorded with its error and counted.

**Q: What breaks if the httpx client's max_connections is lower than the concurrency?**

Extra requests wait inside the client for a free connection before being sent, but their send_time was already recorded, so TTFT includes client-side queueing that has nothing to do with the server.

**Q: Which SSE lines get a timestamp for a chat stream of 5 content pieces with include_usage?**

Only the 5 content chunks. The role chunk, the final empty-delta chunk, the usage chunk and [DONE] carry no text.

**Q: [Interview] How do you build an accurate client-side benchmark for a streaming API?**

Use an async client so many requests run concurrently without threads; reuse one connection pool sized above the concurrency; record a high-resolution timestamp at send time and on arrival of each content chunk; get exact token counts from the server (usage in the final chunk) rather than counting chunks; and record failures per request instead of aborting.

Needs: C-W4-D1 (RequestRecord and metrics)

Unblocks: C-W4-D3 (Poisson arrivals drive this client)

## C-W4-D3: Realistic arrivals: Poisson and bursts

Week 4, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Schedule requests the way real users arrive, randomly at an average rate, and send each on time however busy the server is.

### Before you start

- The load generator is merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w4d3-work
```

You should see:

```
Switched to a new branch 'c/w4d3-work'
```

### Step 1: Understand the idea (7 min)

**A Poisson process.** If requests arrive independently at an average rate of λ per second, the gaps between arrivals follow an **exponential distribution** with mean 1/λ. Draw gaps `g_i ~ Exponential(1/λ)` and arrival times are their running sum. At λ = 2 requests/s, gaps average 0.5 s, but individual gaps vary a lot: some under 0.1 s, some over 1.5 s. That randomness creates the short bursts and lulls real servers see.

**Why not send everything at once, or every 0.5 s?** All at once measures a worst-case burst, not steady service. A fixed interval never produces bursts, so queues never form and latency looks better than it will be. Poisson is the standard middle ground and what vLLM's `benchmark_serving` uses by default.

**Burstiness, the vLLM way.** vLLM generalizes the exponential to a **gamma distribution** with shape *k* (its `burstiness`) and scale θ = 1 / (λ·k). The mean gap stays 1/λ for any k. The variability changes: the coefficient of variation (std ÷ mean) of the gaps is **1/√k**.
- k = 1: exponential, CV = 1 (Poisson);
- k = 0.25: CV = 2, much burstier;
- k → ∞: CV → 0, nearly regular.

Comparing CV values connects to Folio's data: the Azure conversation trace you preprocessed has CV ≈ 1.09 (close to Poisson), while the Azure code trace has CV ≈ 13, far burstier than any gamma with a reasonable k. That's why Track C also replays real traces (BurstGPT next week).

**Seeds.** Use `numpy.random.default_rng(seed)`, a private generator, so the same seed gives the same arrival times on every run.

**Following the schedule.** `run_with_arrivals(payloads, arrival_times)` starts each request's task at `start + arrival_times[i]` using `await asyncio.sleep(...)`, without waiting for earlier requests to finish. That's an **open-loop** benchmark: load doesn't slow down when the server does, exactly as with real users. (A closed-loop benchmark, where each client waits for its reply before sending the next request, hides overload.)

### Step 2: Read (10 min)

Read: [vLLM: benchmarks/serve.py, get_request](https://github.com/vllm-project/vllm/blob/728ed0bb3b4bd1d9325d05284e4b21db4231f58c/vllm/benchmarks/serve.py#L455-L560) by vLLM project (GitHub) (code, checked 2026-11-29)

At commit 728ed0b: `get_request` (lines 455–560): the docstring on request rate and burstiness, and the gamma-distributed delay computation.

Look for:

- How `request_rate` and `burstiness` map to the gamma's shape and scale (theta = 1 / (rate × burstiness)).
- That arrival delays are precomputed, then slept on: open loop.
- The `inf` rate case (send everything at once).

### Step 3: Write the code (18 min)

#### File 1 of 2 (new file): `folio/bench/arrivals.py`

When each request should be sent.

**1. Imports** (lines 1–7)

```python
"""When requests arrive: Poisson (random, independent) or burstier gamma gaps, as vLLM does."""

from __future__ import annotations

import math

import numpy as np
```

- NumPy's random generator.

**2. `arrival_times`** (lines 10–22)

```python
def arrival_times(n: int, rate: float, seed: int = 0, burstiness: float = 1.0) -> list[float]:
    """Arrival time of each of n requests, in seconds from the start.

    rate: requests per second on average. burstiness 1.0 gives Poisson arrivals; smaller
    values give bursts and lulls with the same average. rate=inf sends everything at once.
    """
    if math.isinf(rate):
        return [0.0] * n
    if rate <= 0 or burstiness <= 0:
        raise ValueError("rate and burstiness must be positive")
    rng = np.random.default_rng(seed)
    gaps = rng.gamma(shape=burstiness, scale=1.0 / (rate * burstiness), size=n)
    return np.cumsum(gaps).tolist()
```

- Gaps between requests are drawn from a gamma distribution with mean 1/rate. With shape (`burstiness`) 1 that's exponential gaps: Poisson arrivals.
- Shape below 1 keeps the same average but clumps requests into bursts with quiet gaps: harder on a server.
- `np.cumsum` adds the gaps up into send times. A fixed seed gives the same schedule every run.

#### File 2 of 2 (edit this file): `folio/bench/loadgen.py`

You add the open-loop runner.

**1. `run_with_arrivals`** (lines 74–92)

```python
async def run_with_arrivals(
    base_url: str, payloads: list[dict], times: list[float], transport=None
) -> tuple[list[RequestRecord], float]:
    """Open loop: start request i at times[i], however busy the server is.

    Returns the records and the run's duration (from the start to the last response).
    """
    limits = httpx.Limits(max_connections=len(payloads) + 8)
    async with httpx.AsyncClient(
        base_url=base_url, transport=transport, timeout=600, limits=limits
    ) as client:
        start = time.perf_counter()

        async def one(i: int, payload: dict) -> RequestRecord:
            await asyncio.sleep(max(0.0, start + times[i] - time.perf_counter()))
            return await send_request(client, endpoint(payload), payload, f"req-{i}")

        records = await asyncio.gather(*(one(i, p) for i, p in enumerate(payloads)))
        return records, time.perf_counter() - start
```

- Each request sleeps until its scheduled time, then sends. Requests don't wait for each other: an **open loop**, like real users who don't wait for a slow server.
- Returns the records and the run's duration, for throughput.

### Step 4: Test it (16 min)

#### File 1 of 1 (new file): `tests/bench/test_arrivals.py`

The statistics, reproducibility and on-time sending.

**1. Average gap** (lines 1–16)

```python
import httpx
import numpy as np
import pytest

from folio.bench.arrivals import arrival_times
from folio.bench.loadgen import run_with_arrivals
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def gaps(times: list[float]) -> np.ndarray:
    return np.diff([0.0, *times])


def test_mean_gap():
    assert gaps(arrival_times(20_000, rate=4)).mean() == pytest.approx(0.25, rel=0.03)
```

- At 4 requests/s, 20,000 gaps average 0.25 s within 3%.

**2. Variability** (lines 19–22)

```python
@pytest.mark.parametrize("burstiness,cv", [(1.0, 1.0), (0.25, 2.0)])
def test_cv_poisson_and_bursty(burstiness, cv):
    g = gaps(arrival_times(20_000, rate=4, burstiness=burstiness))
    assert g.std() / g.mean() == pytest.approx(cv, rel=0.05)  # coefficient of variation
```

- The coefficient of variation (spread ÷ mean) is 1 for Poisson and 2 for burstiness 0.25.

**3. Seeds and infinite rate** (lines 25–31)

```python
def test_reproducible():
    assert arrival_times(10, 2, seed=7) == arrival_times(10, 2, seed=7)
    assert arrival_times(10, 2, seed=7) != arrival_times(10, 2, seed=8)


def test_infinite_rate_sends_at_once():
    assert arrival_times(3, float("inf")) == [0.0, 0.0, 0.0]
```

- Same seed, same times; `inf` sends everything at once.

**4. Requests go out on time** (lines 34–44)

```python
async def test_open_loop_schedule():
    app = create_app(FakeEngine(delay_s=0.02), fake=True)  # each reply takes about 0.1 s
    payload = {"model": "folio", "prompt": "Hi", "max_tokens": 5}
    schedule = [0.0, 0.1, 0.2, 0.3]
    records, duration = await run_with_arrivals(
        "http://test", [payload] * 4, schedule, transport=httpx.ASGITransport(app=app)
    )
    start = records[0].send_time
    for rec, planned in zip(records, schedule, strict=True):
        assert rec.send_time - start == pytest.approx(planned, abs=0.02)  # on time, not queued
    assert duration >= 0.3
```

- Replies take about 0.1 s, yet requests scheduled 0.1 s apart still start within 20 ms of their times.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_arrivals.py -q
```

You should see:

```
6 passed
```

**2. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W4D3.md`: the difference between open-loop and closed-loop benchmarks, and why open loop shows queueing that closed loop hides.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/loadgen.py
Untracked files:
  folio/bench/arrivals.py
  notes/c/W4D3.md
  tests/bench/test_arrivals.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/loadgen.py folio/bench/arrivals.py notes/c/W4D3.md tests/bench/test_arrivals.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): add Poisson and bursty arrival schedules and an open-loop runner"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w4d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): add Poisson and bursty arrival schedules and an open-loop runner (C-W4-D3)" --body "Adds arrival_times (Poisson and gamma bursts, seeded) and run_with_arrivals (open-loop sending on schedule)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What distribution do inter-arrival gaps follow in a Poisson process with rate λ?**

Exponential with mean 1/λ.

**Q: Why must a serving benchmark be open-loop?**

Real users keep arriving whether or not the server is slow. In a closed loop, each client waits for its reply before sending again, so a slow server automatically receives less load and queues never build, hiding overload and tail latency.

**Q: What breaks if each request sleeps 'gap_i' after the previous request *finishes*?**

The actual arrival rate drops whenever the server slows down, so the benchmark measures a lower, self-adjusting load and the latency at the intended rate is never observed.

**Q: Rate 2 req/s with burstiness 0.25. Mean gap and CV?**

Mean gap 0.5 s (rate unchanged); CV = 1/√0.25 = 2.

**Q: [Interview] How should request arrivals be generated for an LLM serving benchmark?**

Open-loop, at a target rate, with random inter-arrival gaps: exponential gaps (a Poisson process) by default, or gamma-distributed gaps to dial burstiness (CV = 1/√shape) at the same mean rate, with a fixed seed. Also replay real traces (e.g. BurstGPT, Azure) because production arrivals are often burstier than Poisson.

Needs: C-W4-D2 (load-generator client)

Unblocks: C-W5-D2 (request-rate sweeps)

## C-W4-D4: Percentiles, summaries and the results file

Week 4, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Summarize a run with means and percentiles, and save it in a standard results file that records the machine and the settings.

### Before you start

- Arrivals are merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w4d4-work
```

You should see:

```
Switched to a new branch 'c/w4d4-work'
```

### Step 1: Understand the idea (7 min)

**Percentiles.** The p-th percentile is the value below which p% of measurements fall. p50 (the median) is the typical request; p99 is the slowest 1%. Means hide the tail: 99 requests at 0.2 s and one at 20 s average 0.398 s, which describes nobody. Folio reports p50, p90 and p99 for TTFT, TPOT, ITL and E2E.

**Which percentile definition.** With finite samples, the percentile usually falls between two data points, and libraries interpolate differently. `numpy.percentile(x, q)` defaults to **linear** interpolation (method `"linear"`). For the values 1, 2, …, 100: p50 = 50.5 and p99 = 99.01. Always use the same method and state it in the results file, so numbers are comparable across runs.

**Sample size matters.** With 200 requests, only 2 lie above p99, so the p99 estimate is noisy. That's why Folio's protocol uses ≥ 200 requests and repeats each run (C-W6). ITL percentiles are computed over **all gaps from all requests** (thousands of samples), so they're more stable than per-request TPOT percentiles.

**The results file (`folio.results/v1`).** One JSON file per run:

```json
{
  "schema": "folio.results/v1",
  "name": "kv-cache-rate1",
  "created": "2026-12-03T14:05:00Z",
  "config": {"server": "...", "runner": "cached", "scheduler": "continuous", "rate": 1.0, "n": 50, "seed": 0},
  "environment": { ... folio.bench.env.environment() ... },
  "workload": { ... length_stats of the sampled requests ... },
  "summary": {"completed": 50, "failed": 0, "duration_s": 61.2,
              "output_tokens_per_s": 98.4, "requests_per_s": 0.82,
              "ttft_s": {"mean": …, "p50": …, "p90": …, "p99": …},
              "tpot_s": {…}, "itl_s": {…}, "e2e_s": {…},
              "percentile_method": "linear"},
  "requests": [ … one compact record per request … ]
}
```

Summaries go in `results/<name>.json` (committed); if the per-request list is large, write the full file to `results/raw/` (gitignored) and keep only the summary in the committed file. Every chart reads this format, so its schema is fixed today and versioned in the `schema` field.

### Step 2: Read (8 min)

Read: [numpy.percentile](https://numpy.org/doc/stable/reference/generated/numpy.percentile.html) by NumPy documentation (docs, checked 2026-11-29)

The parameters (especially `q` and `method`) and the "Notes" section describing the interpolation methods.

Look for:

- The `method` parameter and its default ('linear').
- How the Notes define the position between sorted samples.
- The difference between percentile (q in 0–100) and quantile (q in 0–1).

### Step 3: Write the code (20 min)

#### File 1 of 2 (edit this file): `folio/bench/metrics.py`

You add percentiles and a summary.

**1. Import** (lines 7–7)

```python
import numpy as np
```

- For percentiles.

**2. `pct`** (lines 59–69)

```python
def pct(values: list[float]) -> dict[str, float | None]:
    """Mean and the 50th, 90th and 99th percentiles (linear interpolation, numpy's default)."""
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p99": None}
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
    }
```

- Mean, median, p90 and p99. p99 is the latency only 1 in 100 requests exceeds: what an unlucky user experiences.

**3. `summarize`** (lines 72–82)

```python
def summarize(records: list[RequestRecord], duration_s: float) -> dict:
    """Run totals plus the distribution of every latency metric (seconds)."""
    ok = [r for r in records if r.ok]
    return {
        **aggregate(records, duration_s),
        "duration_s": duration_s,
        "ttft_s": pct([x for r in ok if (x := ttft(r)) is not None]),
        "tpot_s": pct([x for r in ok if (x := tpot(r)) is not None]),
        "e2e_s": pct([x for r in ok if (x := e2e(r)) is not None]),
        "itl_s": pct([gap for r in ok for gap in itls(r)]),  # over every gap, not per request
    }
```

- Run totals plus the distribution of each metric over successful requests.
- ITL is computed over every gap of every request, not per request, so long requests count in proportion to their length.
- `(x := ttft(r))` (the walrus operator) computes a value and names it inside the comprehension.

#### File 2 of 2 (new file): `folio/bench/results.py`

The results format every chart and experiment reads.

**1. Imports and the format name** (lines 1–13)

```python
"""Folio's results file format (folio.results/v1): a summary file plus a raw file."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from folio.bench.env import environment
from folio.bench.metrics import RequestRecord, summarize

SCHEMA = "folio.results/v1"
```

- A version name in every file means old files can be detected if the format changes.

**2. `write_results`** (lines 16–40)

```python
def write_results(
    name: str,
    config: dict,
    records: list[RequestRecord],
    duration_s: float,
    workload: dict | None = None,
    out_dir: str | Path = "results",
) -> Path:
    """Write results/<name>.json (small, committed) and results/raw/<name>.json (every request)."""
    out_dir = Path(out_dir)
    doc = {
        "schema": SCHEMA,
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "config": config,  # how the server was started: needed to interpret the numbers
        "environment": environment(),  # which machine produced them
        "workload": workload or {},
        "summary": summarize(records, duration_s),
    }
    (out_dir / "raw").mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    path.write_text(json.dumps(doc, indent=2) + "\n")
    raw = {**doc, "requests": [asdict(r) for r in records]}
    (out_dir / "raw" / f"{name}.json").write_text(json.dumps(raw) + "\n")
    return path
```

- The summary file records the settings (`config`), the machine (`environment()`), the workload and the summary. It's small and committed.
- The raw file adds every request's timestamps; it's big and gitignored.
- `asdict` turns each record into a plain dict for JSON.

**3. `read_results`** (lines 43–48)

```python
def read_results(path: str | Path) -> dict:
    """Load a results file, refusing files in another format."""
    doc = json.loads(Path(path).read_text())
    if doc.get("schema") != SCHEMA:
        raise ValueError(f"{path}: expected schema {SCHEMA!r}, got {doc.get('schema')!r}")
    return doc
```

- Refuses files in another format with a clear error.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/bench/test_results.py`

Percentiles, summaries and the file round trip.

**1. Percentiles** (lines 1–16)

```python
import json

import pytest

from folio.bench.metrics import RequestRecord, pct, summarize
from folio.bench.results import SCHEMA, read_results, write_results


def test_pct_linear():
    stats = pct([float(i) for i in range(1, 101)])
    assert stats["mean"] == 50.5 and stats["p50"] == 50.5
    assert stats["p90"] == pytest.approx(90.1) and stats["p99"] == pytest.approx(99.01)


def test_pct_empty():
    assert pct([]) == {"mean": None, "p50": None, "p90": None, "p99": None}
```

- Of 1 to 100: mean and median 50.5, p90 90.1, p99 99.01 (linear interpolation). An empty list gives `None`s.

**2. ITL over all gaps** (lines 19–23)

```python
def test_summarize_itl_over_all_gaps():
    a = RequestRecord("a", 0.0, chunk_times=[1.0, 1.1, 1.2], output_tokens=3)
    b = RequestRecord("b", 0.0, chunk_times=[1.0, 1.3], output_tokens=2)
    summary = summarize([a, b], duration_s=2.0)
    assert summary["itl_s"]["p50"] == pytest.approx(0.1)  # gaps 0.1, 0.1 and 0.3
```

- Three gaps across two requests: the median is 0.1.

**3. Files** (lines 26–44)

```python
def test_roundtrip(tmp_path):
    records = [RequestRecord(f"r{i}", 0.0, [0.5, 1.0], output_tokens=10) for i in range(3)]
    path = write_results("demo", {"runner": "cached"}, records, 2.0, out_dir=tmp_path)
    doc = read_results(path)
    assert doc["schema"] == SCHEMA and doc["summary"]["completed"] == 3
    raw = json.loads((tmp_path / "raw" / "demo.json").read_text())
    assert len(raw["requests"]) == 3


def test_wrong_schema(tmp_path):
    path = tmp_path / "x.json"
    path.write_text(json.dumps({"schema": "other"}))
    with pytest.raises(ValueError):
        read_results(path)


def test_all_failed():
    summary = summarize([RequestRecord("r", 0.0, ok=False, error="boom")], 1.0)
    assert summary["completed"] == 0 and summary["ttft_s"]["p50"] is None
```

- Write then read; the raw file has every request; another format is refused; an all-failed run has no percentiles.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_results.py -q
```

You should see:

```
6 passed
```

**2. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W4D4.md`: why benchmarks report p99 and not just the mean, and what the results file records about the machine.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/bench/metrics.py
Untracked files:
  folio/bench/results.py
  notes/c/W4D4.md
  tests/bench/test_results.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/metrics.py folio/bench/results.py notes/c/W4D4.md tests/bench/test_results.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): add percentile summaries and the folio.results/v1 file format"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w4d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): add percentile summaries and the folio.results/v1 file format (C-W4-D4)" --body "Adds pct and summarize (ITL over all gaps) and the folio.results/v1 format (summary + raw files, environment and config)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: numpy's default percentile method, and p99 of the values 1..100?**

Linear interpolation; p99 = 99.01.

**Q: Why compute ITL percentiles over all gaps from all requests rather than per request?**

Users feel individual stalls. Pooling every gap captures the distribution of stalls across the whole run with thousands of samples, so the p99 ITL is stable and reflects the worst pauses anyone saw. Per-request averages (TPOT) smooth stalls away.

**Q: What breaks if two runs use different percentile methods?**

Their p90/p99 values aren't comparable: differences may come from interpolation rather than the system. Recording the method in every results file prevents silent mismatches.

**Q: 99 requests at 0.2 s and one at 20 s. Mean and p50 latency?**

Mean = (99 × 0.2 + 20) / 100 = 0.398 s; p50 = 0.2 s. The mean describes no actual request.

**Q: [Interview] Why do latency SLOs use percentiles like p99 instead of averages?**

Averages hide the tail: a few very slow requests barely move the mean but ruin those users' experience, and users making many requests will hit the tail often (with 50 requests, ~40% chance of exceeding p99 at least once). Percentiles describe what fraction of requests meet a target; estimating p99 well needs enough samples and repeated runs.

Needs: C-W1-D5 (environment()), C-W4-D1 (metrics)

Unblocks: C-W4-D5 (baseline runs write results files), C-W5-D4 (charts read results files)

## C-W4-D5: First real numbers: no cache vs KV cache through the API

Week 4, day 5 · Must · learn 10 min, build 40 min

**Today's goal:** Turn the pieces into one benchmark command, and measure the KV cache's effect on TTFT and TPOT through the real server.

### Before you start

- The results file is merged.
- A's `CachedRunner` (A-W4-D4) is merged.

**1. Get the latest code**

Moves you to `main` and downloads everything your teammates merged since yesterday.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**2. Create today's branch**

Makes a new branch for today's work, so `main` stays clean until your PR is reviewed.

```bash
git switch -c c/w4d5-work
```

You should see:

```
Switched to a new branch 'c/w4d5-work'
```

### Step 1: Understand the idea (6 min)

**The experiment.** Same workload, same arrival schedule, same hardware; only the runner changes:
- **naive**: server started with `--runner nocache` (A-W3-D5's NoCacheRunner);
- **kv-cache**: server started with `--runner cached` (A-W4-D4's CachedRunner).

Both use B's engine (continuous scheduler, though each runner still runs one sequence per forward pass this week) and C's bridge.

**A benchmark CLI.** `python -m folio.bench.run --base-url http://localhost:8000 --name kv-cache-rate0.5 --n 30 --rate 0.5 --seed 0 --max-tokens-cap 64` does:
1. load and sample ShareGPT requests (C-W3-D4) with the seed;
2. cap `max_tokens` (`--max-tokens-cap`) so a CPU run finishes in minutes; record the cap in the config;
3. generate Poisson arrival times (C-W4-D3);
4. run open-loop (C-W4-D2/D3), then write a results file (C-W4-D4).

**Keep the comparison fair.** Same n, seed, rate and cap for both runs; warm the server up with a few requests first (not recorded); nothing else heavy running on the machine; record the runner in `config`. These rules become the written benchmark protocol in Week 6.

**What to expect.** Without a cache, every token recomputes the whole sequence, so TPOT grows with length and the server falls behind at rates it could otherwise sustain: queues build and TTFT climbs. With the cache, TPOT stays flat and the same rate is served comfortably. On a laptop CPU, choose a rate low enough that the cached server keeps up (e.g. 0.2–0.5 req/s), then use the *same* rate for naive. The Anyscale post's benchmark sections show how such comparisons are set up and reported.

**Output.** Two files, `results/naive-rate0.5.json` and `results/kv-cache-rate0.5.json`, and a short table in `results/README.md` (TTFT p50/p99, TPOT p50, output tokens/s). These are the first two points of the progression chart in Week 5.

**If ShareGPT isn't downloaded yet,** use `--synthetic` (fixed 128-token prompts, max_tokens 64) and say so in the results; the comparison is still valid.

### Step 2: Read (10 min)

Read: [How continuous batching enables 23x throughput in LLM inference while reducing p50 latency](https://www.anyscale.com/blog/continuous-batching-llm-inference) by Cade Daniel et al. (Anyscale blog) (article, checked 2026-11-29)

Sections "Benchmarking setup", "Experiments" (with "Hardware/model" and "Frameworks") and "Benchmarking results: Latency".

Look for:

- How the workload is defined (lengths, arrival pattern) and held fixed across systems.
- Which metrics they report and how latency is plotted against load.
- How they keep hardware and model identical across frameworks.

### Step 3: Write the code (16 min)

#### File 1 of 3 (new file): `folio/bench/run.py`

`python -m folio.bench.run` runs one benchmark and writes a results file.

**1. Imports** (lines 1–16)

```python
"""Run one benchmark against an OpenAI-compatible server and write a results file.

Run: python -m folio.bench.run --name kv-cache-rate0.5 --n 30 --rate 0.5
The server must already be running (python -m folio.server).
"""

from __future__ import annotations

import argparse
import asyncio
from pathlib import Path

from folio.bench.arrivals import arrival_times
from folio.bench.datasets import length_stats, load_sharegpt, sample
from folio.bench.loadgen import run_concurrent, run_with_arrivals
from folio.bench.results import write_results
```

- Everything from this week.

**2. The options** (lines 19–33)

```python
def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--name", required=True, help="results file name, e.g. kv-cache-rate0.5")
    ap.add_argument("--n", type=int, default=30, help="number of requests")
    ap.add_argument(
        "--rate", type=float, default=0.5, help="requests per second; inf = all at once"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--burstiness", type=float, default=1.0)
    ap.add_argument("--max-tokens-cap", type=int, default=64, help="keeps runs short on laptops")
    ap.add_argument("--synthetic", action="store_true", help="fixed prompts instead of ShareGPT")
    ap.add_argument("--warmup", type=int, default=3, help="requests sent first and not recorded")
    ap.add_argument("--out-dir", default="results")
    return ap.parse_args(argv)
```

- Name, request count, rate, seed, burstiness, a cap on answer length (to keep laptop runs short), synthetic prompts, warm-up requests.

**3. The requests** (lines 36–46)

```python
def build_payloads(args: argparse.Namespace) -> tuple[list[dict], dict]:
    """The requests to send, and a description of the workload for the results file."""
    if args.synthetic:
        payload = {"model": "folio", "prompt": "word " * 128, "max_tokens": args.max_tokens_cap}
        return [payload] * args.n, {"synthetic": True, "max_tokens": args.max_tokens_cap}
    picked = sample(load_sharegpt(), args.n, seed=args.seed)
    payloads = [
        {"model": "folio", "prompt": r.prompt, "max_tokens": min(r.max_tokens, args.max_tokens_cap)}
        for r in picked
    ]
    return payloads, {"dataset": "sharegpt", **length_stats(picked)}
```

- A seeded ShareGPT sample with answer lengths capped, or a fixed synthetic prompt; plus a description of the workload.

**4. `run`** (lines 49–58)

```python
def run(args: argparse.Namespace, transport=None) -> Path:
    payloads, workload = build_payloads(args)
    times = arrival_times(len(payloads), args.rate, seed=args.seed, burstiness=args.burstiness)
    if args.warmup:  # wake the server up: the first requests pay one-off costs
        asyncio.run(run_concurrent(args.base_url, payloads[: args.warmup], 1, transport))
    records, duration = asyncio.run(
        run_with_arrivals(args.base_url, payloads, times, transport=transport)
    )
    config = {k: v for k, v in vars(args).items() if k != "out_dir"}
    return write_results(args.name, config, records, duration, workload, out_dir=args.out_dir)
```

- Warm up (not recorded), send on the Poisson schedule, and write the results with the settings used. Taking a `transport` lets tests run it in-process.

**5. `main`** (lines 61–68)

```python
def main(argv: list[str] | None = None) -> Path:
    path = run(parse_args(argv))
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
```

- The command-line entry point.

#### File 2 of 3 (edit this file): `folio/server/__main__.py`

The server can run either runner.

**1. Import** (lines 14–14)

```python
from folio.model.runner import CachedRunner, NoCacheRunner
```

- Both runners.

**2. `--runner`** (lines 19–27)

```python
RUNNERS = {"nocache": NoCacheRunner, "cached": CachedRunner}


def build_real_app(model_dir: str, device: str = "cpu", runner: str = "cached") -> FastAPI:
    """Tokenizer + our Qwen2 + a model runner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = Qwen2ForCausalLM.from_pretrained(model_dir, dtype=dtype, device=device)
    engine = LLMEngine(RUNNERS[runner](model), tokenizer=tokenizer)
```

- A name-to-class table picks the runner.

**3. The option** (lines 35–35)

```python
    ap.add_argument("--runner", default="cached", choices=sorted(RUNNERS))
```

- `choices` rejects anything else with a helpful message.

**4. Passing it on** (lines 39–40)

```python
    app = build_real_app(args.model, args.device, args.runner)
    uvicorn.run(app, host=args.host, port=args.port)
```

- The chosen runner goes into the app.

#### File 3 of 3 (new file): `results/README.md`

Explains the results folder and records this week's comparison.

**1. The folder** (lines 1–4)

```markdown
# Results

Each benchmark run writes `results/<name>.json` (summary, committed) and
`results/raw/<name>.json` (every request, gitignored). See `folio/bench/results.py`.
```

- Summary files are committed; raw files aren't.

**2. The comparison** (lines 6–20)

```markdown
## Week 4 baseline: no cache vs KV cache through the API

`python -m folio.server --device mps --runner {nocache,cached}`, then
`python -m folio.bench.run --name baseline-<runner>-rate0.5 --n 10 --rate 0.5 --max-tokens-cap 64`.
ShareGPT prompts, Poisson arrivals at 0.5 requests/s, one request at a time (FIFO).
Example from an Apple laptop GPU (MPS), FP16:

| Runner | TTFT p50 | TTFT p99 | TPOT p50 | TPOT p99 | Output tokens/s |
|---|---|---|---|---|---|
| No cache | 4.46 s | 6.68 s | 42 ms | 102 ms | 16.9 |
| KV cache | 2.35 s | 4.32 s | 32 ms | 41 ms | 17.8 |

The cache cuts TPOT, most of all at p99, where long prompts make the uncached runner redo the
most work per token. TTFT falls too: with one request at a time, every request waits for the
ones before it, so a faster runner shortens the queue. Week 5 attacks that queue with batching.
```

- Use your laptop's numbers. The cache cuts TPOT, most at p99, and TTFT falls because the one-at-a-time queue drains faster.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/bench/test_run.py`

The whole command, end to end, in-process.

**1. The whole file** (lines 1–16)

```python
import httpx

from folio.bench.results import read_results
from folio.bench.run import parse_args, run
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def test_run_cli_synthetic(tmp_path):
    args = parse_args(
        ["--name", "smoke", "--synthetic", "--n", "5", "--rate", "inf", "--out-dir", str(tmp_path)]
    )
    transport = httpx.ASGITransport(app=create_app(FakeEngine(delay_s=0), fake=True))
    doc = read_results(run(args, transport=transport))
    assert doc["summary"]["completed"] == 5 and doc["summary"]["failed"] == 0
    assert doc["config"]["rate"] == float("inf")
```

- Five synthetic requests all at once against the fake app; the results file says 5 completed, 0 failed.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_run.py -q
```

You should see:

```
1 passed
```

**2. Start the server with the cache**

Use `cuda` on Colab or with an NVIDIA GPU, `cpu` elsewhere. Leave it running.

Mac:

```bash
python -m folio.server --device mps --runner cached
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner cached
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Benchmark it**

10 ShareGPT requests at 0.5 per second.

```bash
python -m folio.bench.run --name baseline-cached-rate0.5 --n 10 --rate 0.5
```

You should see:

```
wrote results/baseline-cached-rate0.5.json
```

**4. Repeat without the cache**

Stop the first server (Ctrl-C), start this one, then benchmark. Same rate and seed, so only the runner differs.

Mac:

```bash
python -m folio.server --device mps --runner nocache
python -m folio.bench.run --name baseline-nocache-rate0.5 --n 10 --rate 0.5
```

Windows (Git Bash):

```bash
python -m folio.server --device cpu --runner nocache
python -m folio.bench.run --name baseline-nocache-rate0.5 --n 10 --rate 0.5
```

**5. Run every check CI runs**

The whole test suite, the linter and the format check. If `ruff format --check` complains, run `ruff format .` and it fixes the formatting for you.

```bash
pytest -q
ruff check .
ruff format --check .
```

You should see:

```
... passed
All checks passed!
... files already formatted
```

### Step 5: Save and share your work (6 min)

**1. Write your notes**

In `notes/c/W4D5.md`: your two runs' TTFT and TPOT, and why TTFT improved even though the cache only speeds up decode steps.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/__main__.py
Untracked files:
  folio/bench/run.py
  notes/c/W4D5.md
  results/README.md
  results/baseline-cached-rate0.5.json
  results/baseline-nocache-rate0.5.json
  tests/bench/test_run.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/bench/run.py folio/server/__main__.py tests/bench/test_run.py results/README.md results/baseline-cached-rate0.5.json results/baseline-nocache-rate0.5.json notes/c/W4D5.md
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): add the benchmark CLI and a --runner switch; record the cache baseline"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w4d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): add the benchmark CLI and a --runner switch; record the cache baseline (C-W4-D5)" --body "Adds python -m folio.bench.run and --runner nocache|cached on the server; first baseline results (cache vs no cache) in results/."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What is the only thing that differs between the naive and kv-cache runs?**

The server's runner (nocache vs cached). Workload, seed, rate, max-tokens cap, scheduler and hardware are identical.

**Q: Why choose the request rate based on the cached server and then reuse it for naive?**

At a rate the faster system sustains, the slower one either keeps up (showing TPOT differences) or falls behind (showing queueing in TTFT). Using different rates per system would make the comparison meaningless.

**Q: What breaks if the first few requests of each run include model warm-up?**

Their TTFT includes one-time costs (lazy initialization, memory allocation, kernel selection), inflating p99 and distorting comparisons. Warm-up requests should run first and not be recorded.

**Q: Naive TPOT p50 is 180 ms, kv-cache 32 ms. Speedup in per-token speed?**

180 / 32 ≈ 5.6× faster token generation with the cache.

**Q: [Interview] How do you set up a fair before/after performance comparison for a serving optimization?**

Fix everything except the change: same hardware, model, workload sample and seed, arrival process and rate, output caps, warm-up procedure and software versions; record them all in the results file. Choose a load the improved system can sustain and run both at it; report percentiles of TTFT and TPOT and throughput, with repeats to show variance.

Needs: C-W3-D4 (ShareGPT loader), A-W4-D4 (CachedRunner), C-W4-D4 (results files)

Unblocks: C-W5-D4 (first two points of the progression chart)

## C-W4-D6: Integration: the cache, continuous batching and first numbers, tag v0.4

Week 4, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 4 PR, run everything on `main`, and compare numbers as a team. Then tag v0.4.

### Before you start

- Every PR from this week is approved, or nearly. Bring your notes for the teach-back.

**1. Get the latest code**

Moves you to `main` and downloads everything merged this week.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

### Step 1: Read (8 min)

Read: [Managing releases in a repository](https://docs.github.com/en/repositories/releasing-projects-on-github/managing-releases-in-a-repository) by GitHub Docs (docs, checked 2026-11-29)

Sections "About release management" and "Creating a release". Skip "Editing a release" and "Deleting a release".

Look for:

- How a release relates to a git tag.
- Writing release notes (and the auto-generate option).
- Attaching files (e.g. results JSON) to a release.

### Step 2: Merge the week and test it together (20 min)

**Week 4 milestone:** greedy output with the KV cache is token-identical to Hugging Face; continuous batching matches the simulator; the first benchmark numbers are in `results/`.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's cached runner and B's free hook before C's benchmark PR.

```bash
gh pr merge <number> --squash --delete-branch
```

**3. Get the latest code**

Downloads `main` with everyone's merged work.

```bash
git switch main
git pull
```

You should see:

```
Already up to date. (or a list of the files that changed)
```

**4. Reinstall**

Picks up any new dependencies added this week.

```bash
uv pip install -e ".[dev]"
```

**5. Run every test**

All the fast tests, then the tests that load the real model weights. Everything must pass on `main` before the teach-back.

```bash
pytest -q
pytest -q -m model
```

You should see:

```
... passed
```

### Step 3: Teach-back call (20 min)

About 6 minutes each.

- **A:** the sampler, the cache-aware forward pass, and the evidence: token-identical to Hugging Face, and the speedup table.
- **B:** the simulator, continuous batching, the step timeline (show a few lines), and the comparison table.
- **C:** the metrics, open-loop arrivals, the results file, and the cache vs no-cache numbers through the API.

### Step 4: Review a teammate's work (10 min)

A reviews B's continuous scheduler, B reviews C's load generator, C reviews A's cached runner.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.4` marks the end of Week 4, so anyone can come back to it with `git switch --detach v0.4`.

```bash
git tag -a v0.4 -m "Week 4 milestone"
git push origin v0.4
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.4 --title "Week 4" --generate-notes
```

### Step 6: Check yourself

**Q: Which three numbers would you quote from Week 4?**

The KV-cache speedup (TPOT naive vs cached), continuous vs static on workload_8 (204 vs 260 steps; mean completion 74.0 vs 154.4), and the baseline TTFT/TPOT percentiles from the results files.

**Q: Why attach results files to a release instead of only pasting numbers in the notes?**

The files carry the full configuration and environment, so anyone can check how numbers were produced, recompute summaries or plot them later. Pasted numbers lose that context.

**Q: The real server still runs one sequence per forward pass even with the continuous scheduler. What does that limit, and which week fixes it?**

Decode steps don't share weight reads across sequences, so throughput barely improves with more concurrent users. Week 5's packed runner (A) runs all scheduled sequences in one forward pass.

**Q: Where in the code does a finished request's KV cache get freed?**

The engine calls runner.free(seq) on finish or abort (B-W4-D3); CachedRunner.free drops the request's ContiguousKVCache and sampler state (A-W4-D4).

Needs: A-W4-D5 (cache speedup), B-W4-D5 (timing and aborts), C-W4-D5 (baseline numbers)

Unblocks: C-W5-D1 (Week 5 starts from v0.4)
