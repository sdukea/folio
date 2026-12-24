# Track C, week 3: Full model · static batching · real streaming

Milestone: A: full-model logits match HF · B: static batching passes · C: real model streams through the API

Days: C-W3-D1 asyncio essentials, and a channel for each request, C-W3-D2 The async bridge: the engine in a background loop, C-W3-D3 Starting the engine with the server, C-W3-D4 The ShareGPT loader: real requests for benchmarks, C-W3-D5 The real model behind the API, and handling disconnects, C-W3-D6 Integration: your own model through the API, tag v0.3

## C-W3-D1: asyncio essentials, and a channel for each request

Week 3, day 1 · Must · learn 20 min, build 36 min

**Today's goal:** Build `RequestStream`, the async queue that carries one request's outputs from the engine loop to its HTTP handler.

### Before you start

- Week 2 is merged and tagged v0.2.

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
git switch -c c/w3d1-work
```

You should see:

```
Switched to a new branch 'c/w3d1-work'
```

### Step 1: Understand the idea (7 min)

**The event loop.** asyncio runs many coroutines on one thread by switching between them whenever one *awaits* something: a network read, a sleep, a queue. Nothing runs in parallel; it just never sits idle waiting. That fits Folio's server: hundreds of HTTP streams mostly waiting for the next token.

**Coroutines and tasks.** An `async def` function returns a coroutine when called; it only runs when awaited or wrapped in a **task**: `asyncio.create_task(coro)` schedules it to run concurrently. The engine loop tomorrow is one long-running task; each HTTP request handler is another.

**Queues: the hand-off.** `asyncio.Queue` is a FIFO for passing items between coroutines:
- `await q.put(item)` (or `q.put_nowait(item)`) adds an item;
- `await q.get()` waits until an item is available, without blocking the loop.

So the engine task can drop each `RequestOutput` into the right request's queue, and that request's handler awaits `q.get()` and streams it. Each request gets its own queue; that's the core of the bridge.

**RequestStream.** A small wrapper with a clear protocol:

```python
stream = RequestStream(request_id)
stream.put(output)          # engine side, non-blocking
stream.finish()             # engine side: no more outputs
async for out in stream:    # server side: ends after finish()
    ...
```

Internally it's a queue plus a sentinel marking the end, and an `__aiter__`/`__anext__` that raises `StopAsyncIteration` when the sentinel arrives. It also records errors: if the engine fails, `stream.fail(exc)` makes the consumer raise instead of hanging forever.

**The golden rule.** Never call blocking code (a long computation, `time.sleep`, a synchronous model forward) directly in a coroutine: it freezes every other request. Tomorrow you'll run the engine's `step()` in a worker thread for exactly this reason.

### Step 2: Read (8 min)

Read: [asyncio Queues](https://docs.python.org/3/library/asyncio-queue.html) by Python documentation (docs, checked 2026-11-29)

Sections "Queue" and "Examples". Skip "Priority Queue", "LIFO Queue" and "Exceptions".

Look for:

- `put`, `get`, `put_nowait`, `get_nowait` and which ones block.
- `task_done` and `join` (and why Folio's streams don't need them).
- The worker example: several tasks consuming one queue.

### Step 3: Write the code (16 min)

**1. Update your install**

Only needed when `pyproject.toml` changed since you last installed. It's quick when nothing changed.

```bash
uv pip install -e ".[dev]"
```

#### File 1 of 2 (new file): `folio/server/streams.py`

The engine puts outputs in; the handler takes them out with `async for`.

**1. Imports and the end marker** (lines 1–9)

```python
"""A per-request async channel between the engine loop (producer) and an HTTP handler (consumer)."""

from __future__ import annotations

import asyncio

from folio.interfaces import RequestOutput

_END = object()  # a unique marker meaning "no more outputs"
```

- `_END` is a unique object meaning "no more outputs". Using `object()` means it can't be confused with any real output.

**2. The producer side** (lines 12–33)

```python
class RequestStream:
    """Outputs go in with put(); the handler reads them with `async for out in stream`."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self.finished = False

    def put(self, output: RequestOutput) -> None:
        self._queue.put_nowait(output)

    def finish(self) -> None:
        """No more outputs. Safe to call twice."""
        if not self.finished:
            self.finished = True
            self._queue.put_nowait(_END)

    def fail(self, exc: BaseException) -> None:
        """Make the consumer raise `exc` instead of waiting forever."""
        if not self.finished:
            self.finished = True
            self._queue.put_nowait(exc)
```

- An `asyncio.Queue` holds items until someone takes them; `put_nowait` adds without waiting.
- `finish` adds the end marker once; `fail` puts an exception in the queue so the handler raises instead of waiting forever.

**3. The consumer side** (lines 35–44)

```python
    def __aiter__(self) -> RequestStream:
        return self

    async def __anext__(self) -> RequestOutput:
        item = await self._queue.get()
        if item is _END:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item
```

- `__aiter__` and `__anext__` make the object usable with `async for`.
- `await self._queue.get()` waits, without blocking other requests, until an item arrives. The end marker stops the loop (`StopAsyncIteration`); an exception is raised in the handler.

#### File 2 of 2 (edit this file): `pyproject.toml`

One line lets you write `async def` tests without decorating each one.

**1. Auto mode** (lines 41–41)

```toml
asyncio_mode = "auto"
```

- pytest-asyncio runs every `async def test_...` in an event loop automatically.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/server/test_streams.py`

Order, errors, a concurrent producer, and finishing twice.

**1. A helper** (lines 1–11)

```python
import asyncio
import time

import pytest

from folio.interfaces import RequestOutput
from folio.server.streams import RequestStream


def out(i: int) -> RequestOutput:
    return RequestOutput("r", [i], str(i), finished=False)
```

- `out(i)` makes a small output.

**2. In order, then errors** (lines 14–30)

```python
async def test_in_order_then_stop():
    stream = RequestStream("r")
    for i in range(3):
        stream.put(out(i))
    stream.finish()
    assert [o.new_token_ids[0] async for o in stream] == [0, 1, 2]


async def test_fail_propagates():
    stream = RequestStream("r")
    stream.put(out(0))
    stream.fail(RuntimeError("boom"))
    received = []
    with pytest.raises(RuntimeError, match="boom"):
        async for o in stream:
            received.append(o)
    assert len(received) == 1
```

- An async list comprehension collects the stream; an error after one output arrives after that output.

**3. Producer and consumer at the same time** (lines 33–47)

```python
async def test_concurrent_producer():
    stream = RequestStream("r")

    async def producer():
        for i in range(5):
            await asyncio.sleep(0.03)  # waits without blocking the consumer
            stream.put(out(i))
        stream.finish()

    start = time.perf_counter()
    task = asyncio.create_task(producer())
    received = [o async for o in stream]
    await task
    assert len(received) == 5
    assert time.perf_counter() - start >= 0.05  # Windows timers can fire ~16 ms early
```

- `asyncio.create_task` starts the producer running alongside the test. It sleeps between outputs; the consumer receives them as they come, so the whole thing takes at least 50 ms.

**4. Finishing twice** (lines 50–55)

```python
async def test_finish_twice_is_harmless():
    stream = RequestStream("r")
    stream.put(out(0))
    stream.finish()
    stream.finish()
    assert len([o async for o in stream]) == 1
```

- Two `finish()` calls must not produce two end markers.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_streams.py -q
```

You should see:

```
4 passed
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

In `notes/c/W3D1.md`: what would happen if the producer used `time.sleep(0.01)` instead of `await asyncio.sleep(0.01)`. Try it.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   pyproject.toml
Untracked files:
  folio/server/streams.py
  notes/c/W3D1.md
  tests/server/test_streams.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add pyproject.toml folio/server/streams.py notes/c/W3D1.md tests/server/test_streams.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): add RequestStream, an async channel per request"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w3d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): add RequestStream, an async channel per request (C-W3-D1)" --body "Adds RequestStream (async queue with finish/fail and async iteration) and asyncio_mode = auto for async tests."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `await q.get()` do when the queue is empty?**

It suspends the current coroutine (without blocking the thread) until an item is put; meanwhile the event loop runs other coroutines.

**Q: Why does each request get its own queue instead of one shared queue for all outputs?**

Each HTTP handler only wants its own request's outputs. With one queue per request, the engine routes outputs by request id and each handler simply iterates its stream, with no filtering and no handler stealing another's items.

**Q: What breaks if the engine crashes and never calls finish() or fail() on a stream?**

The handler waits on `q.get()` forever: the client's connection hangs and the server leaks a coroutine per affected request. fail() exists so errors reach the client and the handler ends.

**Q: A producer task calls `time.sleep(1)` once. What happens to a `/health` request arriving during that second?**

It waits until the sleep finishes, because the event loop is blocked: no coroutine can run during a synchronous sleep.

**Q: [Interview] How does an asyncio server handle many concurrent streaming requests on one thread?**

Each request is a coroutine. Whenever it awaits I/O or a queue, the event loop switches to another ready coroutine, so many connections progress concurrently without threads. CPU-heavy or blocking work must be moved off the loop (to a thread or process), otherwise it stalls every request.

Needs: C-W2-D6 (Week 2 server)

Unblocks: C-W3-D2 (the bridge routes outputs into RequestStreams)

## C-W3-D2: The async bridge: the engine in a background loop

Week 3, day 2 · Must · learn 20 min, build 40 min

**Today's goal:** Connect B's synchronous engine to the async server: one background task owns the engine and runs its steps in a worker thread.

### Before you start

- `RequestStream` is merged.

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
git switch -c c/w3d2-work
```

You should see:

```
Switched to a new branch 'c/w3d2-work'
```

### Step 1: Understand the idea (7 min)

**Two worlds.**
- The **engine** (Track B) is plain synchronous Python: `add_request`, `step() -> list[RequestOutput]`, `abort`. One `step()` is one forward pass.
- The **server** is asyncio: handlers await streams.

Calling `engine.step()` directly inside a coroutine would freeze the event loop for the whole forward pass: no new requests accepted, no tokens streamed.

**`asyncio.to_thread`.** `outputs = await asyncio.to_thread(engine.step)` runs `step()` in a worker thread and suspends the loop task until it returns. Meanwhile the event loop keeps serving every other coroutine. (PyTorch releases Python's GIL inside its heavy operations, so the model really runs concurrently with the loop.)

**The loop task:**

```
while running:
    apply pending commands (new requests, aborts) to the engine
    if engine.has_unfinished():
        outputs = await asyncio.to_thread(engine.step)
        for out in outputs: route to streams[out.request_id]; finish it if out.finished
    else:
        await wake_event.wait(); wake_event.clear()      # sleep until a request arrives
```

**Thread safety, the subtle part.** While `step()` runs in the worker thread, it reads and modifies the engine's queues. If a handler called `engine.add_request` at the same moment from the event-loop thread, both threads would touch the same deque, a race condition. Fix: handlers **never** touch the engine. `generate()` puts a command on a pending list and sets the wake event; the loop task applies commands *between* steps, when no step is running. The engine is only ever used by one thread at a time.

**`generate()` from the server's point of view:**

```python
async def generate(self, request_id, prompt, params):
    stream = RequestStream(request_id)
    self.streams[request_id] = stream
    self.pending.append(("add", request_id, self.tokenizer.encode(prompt), params))
    self.wake.set()
    async for out in stream:
        yield out
```

This is the same shape as vLLM's `AsyncLLMEngine` (one background loop, per-request output queues).

### Step 2: Read (12 min)

Read: [Coroutines and Tasks](https://docs.python.org/3/library/asyncio-task.html) by Python documentation (docs, checked 2026-11-29)

Sections "Creating tasks", "Task cancellation" and "Running in threads" (asyncio.to_thread).

Look for:

- `create_task` and why you must keep a reference to the task.
- How cancellation is delivered (CancelledError at the next await).
- `asyncio.to_thread`: what it's for and the GIL caveat in its note.

### Step 3: Write the code (22 min)

#### File 1 of 1 (new file): `folio/server/bridge.py`

`AsyncEngine` implements the `EngineClient` protocol on top of B's engine.

**1. Imports** (lines 1–10)

```python
"""Bridge between Track B's synchronous engine and the asyncio HTTP server."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from folio.interfaces import Engine, RequestOutput, SamplingParams
from folio.server.streams import RequestStream
```

- `contextlib.suppress` ignores chosen exceptions in a `with` block.

**2. The design** (lines 13–26)

```python
class AsyncEngine:
    """Implements EngineClient. One background task owns the engine and runs its steps.

    Handlers never touch the engine: they leave commands in `pending`, and the loop applies
    them between steps. So the engine is only ever used by one thing at a time.
    """

    def __init__(self, engine: Engine, tokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer  # needs encode(text) -> list[int]
        self.streams: dict[str, RequestStream] = {}
        self.pending: list[tuple] = []
        self.wake = asyncio.Event()
        self._task: asyncio.Task | None = None
```

- **One owner:** only the background loop ever calls the engine. Handlers leave commands in `pending`, and the loop applies them between steps, so the engine is never used by two things at once and needs no locks.
- `wake` is an `asyncio.Event` that lets the loop sleep when there's no work and be woken by a new request.

**3. Starting and stopping** (lines 28–36)

```python
    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            # If the loop crashed, its error was already handed to every stream.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task
```

- `create_task` starts `_loop` running in the background.
- `stop` cancels it and waits. If the loop crashed, its error was already handed to every stream, so it's ignored here.

**4. Applying commands** (lines 38–45)

```python
    def _apply_pending(self) -> None:
        for cmd in self.pending:
            if cmd[0] == "add":
                _, request_id, prompt_ids, params = cmd
                self.engine.add_request(request_id, prompt_ids, params)
            else:  # ("abort", request_id)
                self.engine.abort(cmd[1])
        self.pending.clear()
```

- Adds and aborts that arrived since the last step, in order.

**5. The loop** (lines 47–71)

```python
    async def _loop(self) -> None:
        while True:
            self._apply_pending()
            if not self.engine.has_unfinished():
                if not self.pending:
                    self.wake.clear()
                    await self.wake.wait()  # sleep until generate() or abort() wakes us
                continue
            try:
                # step() takes milliseconds of computation; running it in a worker thread
                # keeps the event loop free to accept requests and stream tokens meanwhile.
                outputs = await asyncio.to_thread(self.engine.step)
            except Exception as exc:
                for stream in self.streams.values():
                    stream.fail(exc)  # wake every waiting handler with the error
                self.streams.clear()
                raise
            for out in outputs:
                stream = self.streams.get(out.request_id)
                if stream is None:
                    continue
                stream.put(out)
                if out.finished:
                    stream.finish()
                    del self.streams[out.request_id]
```

- With no work, it clears the event and sleeps until woken.
- `await asyncio.to_thread(self.engine.step)` runs a step in a worker thread. A step takes milliseconds of computation; running it here directly would freeze every other request meanwhile.
- Each output goes to its request's stream; a finished request's stream is closed and forgotten.
- If a step raises, every waiting handler gets the error instead of hanging.

**6. `generate` and `abort`** (lines 73–87)

```python
    async def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        if self._task is None or self._task.done():
            raise RuntimeError("the engine loop isn't running; was start() called?")
        stream = RequestStream(request_id)
        self.streams[request_id] = stream
        self.pending.append(("add", request_id, self.tokenizer.encode(prompt), params))
        self.wake.set()
        async for out in stream:
            yield out

    async def abort(self, request_id: str) -> None:
        self.pending.append(("abort", request_id))
        self.wake.set()
```

- `generate` creates the stream, leaves an "add" command with the tokenized prompt, wakes the loop, and yields outputs as they arrive.
- `abort` leaves an "abort" command. Neither touches the engine directly.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/server/test_bridge.py`

Concurrency, responsiveness, errors and aborts, with B's real engine and the fake model.

**1. Helpers** (lines 1–25)

```python
import asyncio

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams
from folio.server.bridge import AsyncEngine


class CharTokenizer:
    """A stand-in tokenizer: one id per character."""

    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


async def started(runner) -> AsyncEngine:
    bridge = AsyncEngine(LLMEngine(runner), CharTokenizer())
    await bridge.start()
    return bridge


async def collect(bridge, rid: str, max_tokens: int = 4) -> list:
    return [o async for o in bridge.generate(rid, "hi", SamplingParams(max_tokens=max_tokens))]
```

- `CharTokenizer` turns each character into an id: enough for the bridge, which only needs `encode`.

**2. Five requests at once** (lines 28–35)

```python
async def test_concurrent_requests():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    results = await asyncio.gather(*(collect(bridge, f"r{i}") for i in range(5)))
    await bridge.stop()
    for i, outs in enumerate(results):
        assert len(outs) == 4
        assert all(o.request_id == f"r{i}" for o in outs)
        assert outs[-1].finished and outs[-1].finish_reason == "length"
```

- `asyncio.gather` runs five consumers concurrently; each gets exactly its own 4 outputs.

**3. The server never freezes** (lines 38–52)

```python
async def test_loop_stays_responsive():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.001)
            ticks += 1

    task = asyncio.create_task(ticker())
    await collect(bridge, "r", max_tokens=5)
    task.cancel()
    await bridge.stop()
    assert ticks >= 10  # the event loop kept running while the engine stepped
```

- A ticker increments a counter every millisecond while generation runs. If steps blocked the event loop, it couldn't tick.

**4. Errors and aborts** (lines 55–78)

```python
class BrokenRunner(FakeModelRunner):
    def execute(self, sched):
        if len(self.history) == 1:
            raise RuntimeError("model crashed")
        return super().execute(sched)


async def test_engine_error_fails_streams():
    bridge = await started(BrokenRunner())
    with pytest.raises(RuntimeError, match="model crashed"):
        await asyncio.wait_for(collect(bridge, "r"), timeout=2)
    await bridge.stop()


async def test_abort():
    bridge = await started(FakeModelRunner(decode_s=0.01))
    outs = []
    async for out in bridge.generate("r", "hi", SamplingParams(max_tokens=100)):
        outs.append(out)
        if len(outs) == 2:
            await bridge.abort("r")
    await bridge.stop()
    assert outs[-1].finished and outs[-1].finish_reason == "abort"
    assert len(outs) < 100
```

- A runner that crashes on its second call: the consumer must get the error within 2 seconds (`wait_for`), not hang.
- Aborting after two outputs ends the stream with reason `abort`.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_bridge.py -q
```

You should see:

```
4 passed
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

In `notes/c/W3D2.md`: why only the background loop may call the engine, and what `to_thread` protects.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/server/bridge.py
  notes/c/W3D2.md
  tests/server/test_bridge.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/bridge.py notes/c/W3D2.md tests/server/test_bridge.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): bridge the synchronous engine into asyncio with a background loop"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w3d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): bridge the synchronous engine into asyncio with a background loop (C-W3-D2)" --body "Adds AsyncEngine: one background loop owns the engine, runs step() via to_thread, routes outputs to per-request streams, and fails streams on errors."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `await asyncio.to_thread(engine.step)` do?**

Runs engine.step() in a worker thread and suspends the calling coroutine until it returns, leaving the event loop free to run other coroutines meanwhile.

**Q: Why are new requests queued as commands instead of calling engine.add_request directly from the handler?**

engine.step() may be running in the worker thread at that moment, mutating the same queues. Applying commands only between steps, from the loop task, guarantees one thread touches the engine at a time, which avoids race conditions without locks.

**Q: What breaks if the loop calls engine.step() directly (no to_thread)?**

Each forward pass blocks the event loop: no new HTTP requests are accepted, health checks hang, and already-generated tokens aren't streamed until the step ends. Under load the server appears frozen.

**Q: Requests A and B are added while a step for C runs. When do A and B enter the engine?**

Right after C's step returns: the loop applies pending commands at the top of its next iteration, before the next step.

**Q: [Interview] How do you serve a synchronous, GPU-bound engine from an async web server?**

Run a single background loop task that owns the engine: it applies incoming requests and aborts between steps, runs each blocking step in a worker thread (asyncio.to_thread or an executor) or a separate process, and routes outputs to per-request async queues that HTTP handlers stream from. Handlers never touch the engine directly, avoiding races, and the event loop never blocks.

Needs: B-W2-D3 (LLMEngine), C-W3-D1 (RequestStream)

Unblocks: C-W3-D3 (the app starts this bridge on start-up)

## C-W3-D3: Starting the engine with the server

Week 3, day 3 · Must · learn 15 min, build 40 min

**Today's goal:** Start and stop the engine bridge together with the server using FastAPI's lifespan, and count prompt tokens with the real tokenizer.

### Before you start

- The bridge is merged.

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
git switch -c c/w3d3-work
```

You should see:

```
Switched to a new branch 'c/w3d3-work'
```

### Step 1: Understand the idea (7 min)

**Lifespan.** Some things must exist for the server's whole lifetime: the model in memory, the engine, its background loop task. FastAPI lets you write one async context manager:

```python
@asynccontextmanager
async def lifespan(app):
    await app.state.engine.start()      # before the first request
    yield                               # the server runs here
    await app.state.engine.stop()       # on shutdown
app = FastAPI(lifespan=lifespan)
```

Code before `yield` runs once at start-up; code after runs at shutdown. That's where Folio loads the model (seconds) and starts the engine loop, so the first request doesn't pay for it.

**Choosing the engine.** `create_app` grows options:
- `create_app(fake=True)`: Week 2's FakeEngine (no lifecycle needed);
- `create_app(engine=AsyncEngine(LLMEngine(FakeModelRunner(...)), tokenizer))`: the real engine and bridge, fake model;
- (C-W3-D5) the same with A's `NoCacheRunner` and the real tokenizer.

Endpoints don't change: they only see an `EngineClient`. That's the payoff of the protocol: FakeEngine and AsyncEngine are interchangeable.

**Tokenization moves into the bridge.** With FakeEngine, the prompt string was never tokenized. AsyncEngine encodes prompts to ids before handing them to the engine, and B's engine decodes outputs (W3-D4's incremental detokenizer when it merges; a plain `decode([id])` until then). Track C's `usage.prompt_tokens` becomes exact: the length of the encoded prompt.

**TestClient and lifespan.** `with TestClient(app) as client:` runs the lifespan (start-up on enter, shutdown on exit). Without the `with`, the lifespan never runs and the engine loop never starts, a classic test bug.

**Graceful shutdown.** `stop()` cancels the loop task and waits for it. Any stream still open should be failed or finished, so clients get a clean end rather than a dropped connection.

### Step 2: Read (8 min)

Read: [Lifespan Events](https://fastapi.tiangolo.com/advanced/events/) by FastAPI documentation (docs, checked 2026-11-29)

Sections "Use Case", "Lifespan", "Lifespan function" and "Async Context Manager". Skip "Alternative Events (deprecated)".

Look for:

- The ML-model example in "Use Case": exactly Folio's situation.
- What runs before and after `yield`.
- Passing the lifespan to `FastAPI(lifespan=...)`.

### Step 3: Write the code (20 min)

#### File 1 of 1 (edit this file): `folio/server/app.py`

You add a lifespan and smarter token counting.

**1. New imports** (lines 6–7)

```python
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
```

- `asynccontextmanager` turns a function with one `yield` into a start-up/shut-down pair.

**2. The fallback counter** (lines 28–30)

```python
def count_words(text: str) -> int:
    """Stand-in token counter for engines without a tokenizer (the FakeEngine)."""
    return len(text.split())
```

- Now only used by the fake engine, which has no tokenizer.

**3. The lifespan and the counter** (lines 33–63)

```python
def create_app(
    engine: EngineClient | None = None,
    *,
    fake: bool = False,
    count_tokens: Callable[[str], int] | None = None,
    renderer: Renderer | None = None,
) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient.

    If the engine has start() and stop() (like AsyncEngine), they run with the server.
    """
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    engine = engine if engine is not None else FakeEngine()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if hasattr(engine, "start"):
            await engine.start()
        try:
            yield  # the server handles requests while we're paused here
        finally:
            if hasattr(engine, "stop"):
                await engine.stop()

    app = FastAPI(title="Folio", version="0.3.0", lifespan=lifespan)
    app.state.engine = engine
    tokenizer = getattr(engine, "tokenizer", None)
    if count_tokens is None:
        count_tokens = (lambda t: len(tokenizer.encode(t))) if tokenizer else count_words
    app.state.count_tokens = count_tokens
```

- `lifespan` runs code before the server takes requests (before `yield`) and after it stops (after `yield`). `finally` makes sure `stop()` runs even if something fails.
- `hasattr(engine, "start")` checks whether the engine has a start method: the bridge does, the fake engine doesn't.
- If the engine has a tokenizer, prompt tokens are counted with it, so `usage` reports real numbers.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/server/test_lifespan.py`

The bridge starts and stops with the app, and real-engine requests work end to end.

**1. A real-engine app** (lines 1–18)

```python
import openai
from fastapi.testclient import TestClient

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import PlainRenderer


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]


def real_engine_app():
    bridge = AsyncEngine(LLMEngine(FakeModelRunner()), CharTokenizer())
    return create_app(bridge, renderer=PlainRenderer()), bridge
```

- B's `LLMEngine` with the fake model behind the bridge, with the hand-written chat renderer.

**2. Start and stop** (lines 21–25)

```python
def test_lifespan_starts_and_stops():
    app, bridge = real_engine_app()
    with TestClient(app):
        assert bridge._task is not None and not bridge._task.done()
    assert bridge._task.done()
```

- Inside `with TestClient(app)` the loop task is running; after the block it's done.

**3. Through the SDK** (lines 28–38)

```python
def test_stream_through_real_engine():
    app, _ = real_engine_app()
    with TestClient(app) as http:
        sdk = openai.OpenAI(base_url="http://testserver/v1", api_key="x", http_client=http)
        stream = sdk.chat.completions.create(
            model="folio", messages=[{"role": "user", "content": "Hi"}], max_tokens=5, stream=True
        )
        chunks = list(stream)
    contents = [c.choices[0].delta.content for c in chunks if c.choices[0].delta.content]
    assert len(contents) == 5
    assert chunks[-1].choices[0].finish_reason == "length"
```

- Five tokens requested, five content chunks received, reason `length`.

**4. Real token counts** (lines 41–45)

```python
def test_prompt_tokens_usage():
    app, _ = real_engine_app()
    with TestClient(app) as http:
        body = http.post("/v1/completions", json={"model": "folio", "prompt": "Hello"}).json()
    assert body["usage"]["prompt_tokens"] == 5  # CharTokenizer: one token per character
```

- "Hello" is 5 tokens with the one-per-character test tokenizer.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_lifespan.py -q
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

In `notes/c/W3D3.md`: what runs before and after the `yield` in the lifespan, and what would go wrong without it.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/app.py
Untracked files:
  notes/c/W3D3.md
  tests/server/test_lifespan.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py notes/c/W3D3.md tests/server/test_lifespan.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): start and stop the engine bridge with the app's lifespan"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w3d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): start and stop the engine bridge with the app's lifespan (C-W3-D3)" --body "Starts/stops engines with start()/stop() via the FastAPI lifespan; prompt token usage comes from the engine's tokenizer when there is one."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: When does code after `yield` in the lifespan run?**

Once, at server shutdown.

**Q: Why load the model and start the engine in the lifespan rather than on the first request?**

Loading takes seconds and must happen once. Doing it at start-up means the first user doesn't pay that latency, failures surface before the server accepts traffic, and the engine loop exists before any request needs it.

**Q: What breaks if a test uses `TestClient(app)` without `with`?**

The lifespan never runs, so engine.start() isn't called and the background loop doesn't exist. Requests are queued but never processed, and the test hangs.

**Q: Which line of the endpoints changed when switching FakeEngine to AsyncEngine?**

None: endpoints only use the EngineClient interface (generate and abort); only create_app's engine selection changed.

**Q: [Interview] How do you manage expensive resources like a model in a FastAPI service?**

Use the lifespan context manager: load the model and start background workers before yielding, store them on app.state for handlers, and release them after the yield on shutdown. This keeps one instance per process, avoids first-request latency and gives clean shutdown.

Needs: C-W3-D2 (AsyncEngine)

Unblocks: C-W3-D5 (swap the fake model for A's runner)

## C-W3-D4: The ShareGPT loader: real requests for benchmarks

Week 3, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Load the processed ShareGPT conversations, filter them like vLLM does, and sample the same requests every time.

### Before you start

- The lifespan work is merged.
- `python scripts/preprocess_data.py` has been run.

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
git switch -c c/w3d4-work
```

You should see:

```
Switched to a new branch 'c/w3d4-work'
```

### Step 1: Understand the idea (7 min)

**What ShareGPT is.** ~94,000 conversations people shared from ChatGPT, as JSON: each item has an `id` and a `conversations` list of turns with `from` ("human" or "gpt") and `value` (text). For serving benchmarks, the first human turn is the **prompt** and the first gpt turn's length tells us a realistic **output length**.

**Why filter.** Raw conversations include one-word prompts and essay-length ones. Benchmarks commonly keep requests that fit a small model's context and aren't trivially short. vLLM's `is_valid_sequence` (today's reading) uses:
- prompt and output at least **4** tokens;
- prompt at most **1,024** tokens;
- prompt + output at most **2,048** tokens.

Folio's `scripts/preprocess_data.py` already applies exactly this filter with Qwen's tokenizer and writes `data/processed/sharegpt.jsonl` (prompt, prompt_len, output_len). Comparing against vLLM's code confirms we're measuring the same thing other projects measure.

**Lengths in tokens, from the right tokenizer.** Prompt and output lengths are counted with Qwen2.5's tokenizer, not GPT's: the same text has different token counts in each. `output_len` becomes the request's `max_tokens`, so the engine generates a realistic amount of text even though our model's answer differs from ChatGPT's.

**Fixed-seed sampling.** `sample(n, seed=0)` uses `random.Random(seed).sample(...)`, a private generator, so two runs (or two teammates) send the identical request list. Never use the global `random` state in benchmarks: any other library call that uses it would change your sample.

**What the loader returns:** `BenchRequest(id, prompt, prompt_len, max_tokens)`. Plus `length_stats(requests)` giving count, mean, p50, p90 and p99 of prompt and output lengths, recorded in every results file so readers know what the workload looked like.

**If ShareGPT isn't downloaded** (642 MB), the loader raises a clear error pointing at `scripts/download_data.sh`. Tests use a 5-line fixture file in `tests/data/`.

### Step 2: Read (10 min)

Read: [vLLM: benchmarks/datasets/datasets.py (is_valid_sequence and ShareGPTDataset)](https://github.com/vllm-project/vllm/blob/728ed0bb3b4bd1d9325d05284e4b21db4231f58c/vllm/benchmarks/datasets/datasets.py#L340-L360) by vLLM project (GitHub) (code, checked 2026-11-29)

At commit 728ed0b: `is_valid_sequence` (lines 340–360) and `ShareGPTDataset` with its `sample` method (lines 1343–1430).

Look for:

- The four filter conditions and their default thresholds.
- How `sample` turns a conversation into a prompt and an expected output length.
- How the random seed is applied.

### Step 3: Write the code (20 min)

#### File 1 of 2 (new file): `folio/bench/datasets.py`

Turns the processed ShareGPT file into benchmark requests.

**1. Imports** (lines 1–10)

```python
"""Benchmark workloads: real requests to replay against the server."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
```

- `random` for reproducible sampling, `numpy` for percentiles.

**2. `BenchRequest`** (lines 13–18)

```python
@dataclass(frozen=True)
class BenchRequest:
    id: str
    prompt: str
    prompt_len: int  # tokens in the prompt
    max_tokens: int  # how long the real answer was: we ask for the same length
```

- `max_tokens` is the length of the real answer: the benchmark asks the server to generate that many tokens, so the workload matches real conversations.

**3. `is_valid`: vLLM's filter** (lines 21–31)

```python
def is_valid(
    prompt_len: int,
    output_len: int,
    min_len: int = 4,
    max_prompt: int = 1024,
    max_total: int = 2048,
) -> bool:
    """vLLM's benchmark filter: drop tiny requests and ones too long for the model's window."""
    if prompt_len < min_len or output_len < min_len:
        return False
    return prompt_len <= max_prompt and prompt_len + output_len <= max_total
```

- Drops conversations with fewer than 4 prompt or answer tokens, prompts over 1,024 tokens, and anything over 2,048 in total. Same rule as vLLM's benchmarks, so results are comparable.

**4. `load_sharegpt`** (lines 34–49)

```python
def load_sharegpt(path: str | Path = "data/processed/sharegpt.jsonl") -> list[BenchRequest]:
    """Read the file scripts/preprocess_data.py writes: one JSON object per line."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `bash scripts/download_data.sh` "
            "then `python scripts/preprocess_data.py`"
        )
    requests = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            requests.append(
                BenchRequest(row["id"], row["prompt"], row["prompt_len"], row["output_len"])
            )
    return requests
```

- One JSON object per line. If the file is missing, the error says exactly what to run.

**5. `sample`** (lines 52–54)

```python
def sample(requests: list[BenchRequest], n: int, seed: int = 0) -> list[BenchRequest]:
    """The same n requests every time for the same seed, so benchmarks are comparable."""
    return random.Random(seed).sample(requests, n)
```

- `random.Random(seed)` is a private random generator: the same seed always picks the same requests, so every benchmark run uses the same workload.

**6. `length_stats`** (lines 57–73)

```python
def length_stats(requests: list[BenchRequest]) -> dict:
    """Count, mean and percentiles of prompt and output lengths."""

    def summary(values: list[int]) -> dict:
        a = np.asarray(values)
        return {
            "mean": float(a.mean()),
            "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)),
        }

    return {
        "count": len(requests),
        "prompt": summary([r.prompt_len for r in requests]),
        "output": summary([r.max_tokens for r in requests]),
    }
```

- Mean and percentiles of prompt and answer lengths, for describing a workload.

**7. Print the real numbers** (lines 76–77)

```python
if __name__ == "__main__":
    print(json.dumps(length_stats(load_sharegpt()), indent=2))
```

- `python -m folio.bench.datasets` prints the stats of the full file.

#### File 2 of 2 (edit this file): `scripts/preprocess_data.py`

The preprocessing script now uses the same `is_valid`, so there's one definition of a valid request.

**1. Import** (lines 31–31)

```python
from folio.bench.datasets import is_valid
```

- The shared filter.

**2. Use it** (lines 72–72)

```python
        if is_valid(pl, ol)
```

- Replaces the old inline conditions.

### Step 4: Test it (14 min)

#### File 1 of 2 (new file): `tests/bench/test_datasets.py`

Boundaries of the filter, reproducible sampling, loading and stats.

**1. The filter's boundaries** (lines 1–22)

```python
from pathlib import Path

import pytest

from folio.bench.datasets import BenchRequest, is_valid, length_stats, load_sharegpt, sample

TINY = Path(__file__).parents[1] / "data" / "sharegpt_tiny.jsonl"


@pytest.mark.parametrize(
    "prompt_len,output_len,valid",
    [
        (3, 10, False),
        (4, 4, True),
        (1024, 4, True),
        (1025, 4, False),
        (1000, 1048, True),
        (1000, 1049, False),
    ],
)
def test_is_valid_boundaries(prompt_len, output_len, valid):
    assert is_valid(prompt_len, output_len) is valid
```

- Each case sits exactly at a limit: 4 tokens is allowed, 3 isn't; 1,024 is allowed, 1,025 isn't; a total of 2,048 is allowed, 2,049 isn't.

**2. Sampling and loading** (lines 25–43)

```python
def make(n: int) -> list[BenchRequest]:
    return [BenchRequest(str(i), f"p{i}", 10, 10) for i in range(n)]


def test_sample_reproducible():
    reqs = make(100)
    assert [r.id for r in sample(reqs, 10, seed=0)] == [r.id for r in sample(reqs, 10, seed=0)]
    assert sample(reqs, 10, seed=0) != sample(reqs, 10, seed=1)


def test_load_tiny():
    reqs = load_sharegpt(TINY)
    assert len(reqs) == 5
    assert reqs[0] == BenchRequest("a1", "What is the capital of France?", 8, 12)


def test_missing_file_explains_what_to_run(tmp_path):
    with pytest.raises(FileNotFoundError, match="preprocess_data.py"):
        load_sharegpt(tmp_path / "nope.jsonl")
```

- The same seed picks the same requests; a different seed picks different ones.
- `tmp_path` is a pytest fixture giving an empty temporary folder: a sure way to test a missing file.

**3. Stats** (lines 46–50)

```python
def test_length_stats():
    reqs = [BenchRequest(str(n), "", n, n) for n in [10, 20, 30, 40, 50]]
    stats = length_stats(reqs)
    assert stats["count"] == 5
    assert stats["prompt"]["mean"] == 30 and stats["prompt"]["p50"] == 30
```

- Lengths 10 to 50: mean and median 30.

#### File 2 of 2 (new file): `tests/data/sharegpt_tiny.jsonl`

A five-line sample in the processed format, so tests run without the real data.

**1. The whole file** (lines 1–5)

```
{"id": "a1", "prompt": "What is the capital of France?", "prompt_len": 8, "output_len": 12}
{"id": "b2", "prompt": "Write a haiku about autumn leaves.", "prompt_len": 9, "output_len": 20}
{"id": "c3", "prompt": "Explain recursion to a ten-year-old.", "prompt_len": 10, "output_len": 85}
{"id": "d4", "prompt": "List three uses for baking soda.", "prompt_len": 8, "output_len": 40}
{"id": "e5", "prompt": "Translate 'good morning' into Spanish.", "prompt_len": 10, "output_len": 6}
```

- One JSON object per line with the four fields the loader reads.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/bench/test_datasets.py -q
```

You should see:

```
10 passed
```

**2. Look at the real data**

Statistics of the full processed file.

```bash
python -m folio.bench.datasets
```

You should see:

```
{
  "count": 52129,
  "prompt": {"mean": 107.8, "p50": 28.0, "p90": 336.0, "p99": 919.0},
  "output": {"mean": 281.1, "p50": 251.0, ...}
}
```

**3. Run every check CI runs**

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

In `notes/c/W3D4.md`: the ShareGPT workload's median and p99 prompt and answer lengths, and why the benchmark uses the real answer length as max_tokens.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   scripts/preprocess_data.py
Untracked files:
  folio/bench/datasets.py
  notes/c/W3D4.md
  tests/bench/test_datasets.py
  tests/data/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add scripts/preprocess_data.py folio/bench/datasets.py notes/c/W3D4.md tests/bench/test_datasets.py tests/data
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(bench): load and sample ShareGPT benchmark requests"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w3d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(bench): load and sample ShareGPT benchmark requests (C-W3-D4)" --body "Adds folio/bench/datasets.py (BenchRequest, vLLM's is_valid filter, load_sharegpt, seeded sample, length_stats); preprocess_data.py now uses the shared filter."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What are vLLM's ShareGPT filter thresholds?**

Prompt and output at least 4 tokens; prompt at most 1,024; prompt + output at most 2,048.

**Q: Why count lengths with Qwen's tokenizer instead of reusing token counts from elsewhere?**

Different tokenizers split the same text into different numbers of tokens. Folio's memory use, step counts and filters all depend on Qwen tokens, so lengths must be measured with Qwen's tokenizer to be meaningful.

**Q: What breaks if `sample` uses the global `random` module after other code also calls `random`?**

The sample depends on how many random numbers other code consumed, so runs aren't reproducible: two benchmark runs send different requests and their results can't be compared.

**Q: A conversation has a 900-token prompt and a 1,200-token answer. Is it kept?**

No: 900 + 1,200 = 2,100 > 2,048.

**Q: [Interview] How do you build a realistic, reproducible workload for LLM serving benchmarks?**

Sample real prompts (e.g. ShareGPT's first user turns), use the reference answers' token lengths as max_tokens, filter to the model's context limits with the same thresholds other benchmarks use, count tokens with the target model's tokenizer, and sample with a fixed seed from a private RNG. Record the length distribution with every result.

Needs: C-W1-D3 (data scripts)

Unblocks: C-W4-D5 (baseline numbers use this workload), A-W8-D5 (WikiText-2 preprocessing)

## C-W3-D5: The real model behind the API, and handling disconnects

Week 3, day 5 · Must · learn 10 min, build 40 min

**Today's goal:** Serve Folio's own model through the API, and stop generating when a client disconnects.

### Before you start

- A's `NoCacheRunner` (A-W3-D5) and B's detokenizer (B-W3-D4) are merged. If A's isn't merged yet: `gh pr checkout <number>`.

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
git switch -c c/w3d5-work
```

You should see:

```
Switched to a new branch 'c/w3d5-work'
```

### Step 1: Understand the idea (6 min)

**Real-model mode.** A small entry point builds the full stack:

```
tokenizer = AutoTokenizer.from_pretrained(model_dir)
model     = Qwen2ForCausalLM.from_pretrained(model_dir)     # Track A
runner    = NoCacheRunner(model)                            # Track A, W3-D5
engine    = LLMEngine(runner, tokenizer=tokenizer)          # Track B
app       = create_app(engine=AsyncEngine(engine, tokenizer))
```

Run it with `python -m folio.server --model models/Qwen2.5-0.5B-Instruct`, then stream a chat reply with curl or the demo client. It's slow without a KV cache (each token recomputes the whole sequence), but it's Folio's own model answering through Folio's own API.

**Clients disconnect all the time.** A user closes the tab, a load generator times out, a phone loses signal. If the server keeps generating, it wastes compute on tokens nobody will read, and (from Week 6) holds KV-cache memory another user needs.

**How a disconnect shows up.** When the client goes away, Starlette stops consuming the `StreamingResponse` generator and **cancels** it: an `asyncio.CancelledError` is raised at the generator's current `await`. Handle it there:

```python
async def completion_stream(...):
    try:
        async for out in engine.generate(request_id, prompt, params):
            yield sse_event(chunk(out))
        yield sse_event("[DONE]")
    except asyncio.CancelledError:
        await engine.abort(request_id)      # free the engine's resources
        raise                               # always re-raise CancelledError
```

The abort travels through the bridge to Track B's engine, which marks the sequence FINISHED_ABORTED and removes it from the batch on the next step.

**Testing a disconnect.** Open a stream, read two chunks, then close the response early. Afterwards the engine must have no unfinished requests, and the runner's history must show the request stopped being scheduled.

### Step 2: Read (5 min)

Read: [Custom Response: StreamingResponse](https://fastapi.tiangolo.com/advanced/custom-response/#streamingresponse) by FastAPI documentation (docs, checked 2026-11-29)

Section "StreamingResponse" under "Available responses" (including its file-like objects example).

Look for:

- StreamingResponse takes an async generator (or iterator) and sends each yielded chunk.
- That the response is sent while the generator still runs, which is why cancellation can interrupt it.
- The `media_type` argument: Folio passes `text/event-stream`.

### Step 3: Write the code (20 min)

#### File 1 of 3 (new file): `folio/server/__main__.py`

`python -m folio.server` runs this file: it builds the real app and starts the web server.

**1. Imports** (lines 1–17)

```python
"""Serve the real model: python -m folio.server --model models/Qwen2.5-0.5B-Instruct"""

from __future__ import annotations

import argparse

import torch
import uvicorn
from fastapi import FastAPI
from transformers import AutoTokenizer

from folio.engine.engine import LLMEngine
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import NoCacheRunner
from folio.server.app import create_app
from folio.server.bridge import AsyncEngine
from folio.server.chat import ChatRenderer
```

- Every track's work is imported here: A's model and runner, B's engine, C's bridge and app.

**2. `build_real_app`: the whole stack** (lines 20–26)

```python
def build_real_app(model_dir: str, device: str = "cpu") -> FastAPI:
    """Tokenizer + our Qwen2 + NoCacheRunner + B's engine + C's async bridge, as one app."""
    dtype = torch.float32 if device == "cpu" else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = Qwen2ForCausalLM.from_pretrained(model_dir, dtype=dtype, device=device)
    engine = LLMEngine(NoCacheRunner(model), tokenizer=tokenizer)
    return create_app(AsyncEngine(engine, tokenizer), renderer=ChatRenderer(model_dir))
```

- Float32 on the CPU, float16 on a GPU.
- Tokenizer → Qwen2 model → `NoCacheRunner` → `LLMEngine` (with real detokenizing) → `AsyncEngine` → `create_app` with the real chat template.

**3. `main`: the command line** (lines 29–36)

```python
def main() -> None:
    ap = argparse.ArgumentParser(description="Folio's OpenAI-compatible server")
    ap.add_argument("--model", default="models/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--device", default="cpu", help="cpu, mps or cuda")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(build_real_app(args.model, args.device), host=args.host, port=args.port)
```

- `uvicorn.run` starts the web server in this process.

**4. Run `main`** (lines 39–40)

```python
if __name__ == "__main__":
    main()
```

- Runs `main()` when started with `python -m`.

#### File 2 of 3 (edit this file): `folio/server/chat.py`

The chat stream gets the same disconnect handling.

**1. Import** (lines 5–5)

```python
import asyncio
```

- For `CancelledError`.

**2. Catching the disconnect** (lines 64–71)

```python
    try:
        async for out in engine.generate(request_id, prompt, params):
            if out.delta_text:
                yield chunk({"content": out.delta_text})
            reason = out.finish_reason
    except asyncio.CancelledError:
        await engine.abort(request_id)  # the client disconnected
        raise
```

- Same pattern: abort, then re-raise.

#### File 3 of 3 (edit this file): `folio/server/sse.py`

The completion stream aborts the request if the client goes away.

**1. Import** (lines 5–5)

```python
import asyncio
```

- For `CancelledError`.

**2. Import the output type** (lines 10–10)

```python
from folio.interfaces import EngineClient, RequestOutput, SamplingParams
```

- Used in the new helper's signature.

**3. Catching the disconnect** (lines 24–31)

```python
    try:
        async for out in engine.generate(request_id, prompt, params):
            yield sse_event(completion_chunk(request_id, created, model, out))
    except asyncio.CancelledError:
        # The client disconnected and the server cancelled us: free the request's work.
        await engine.abort(request_id)
        raise
    yield sse_event("[DONE]")
```

- When a client disconnects, the server **cancels** the task running this generator, which raises `asyncio.CancelledError` inside it.
- We catch it, tell the engine to abort the request (freeing its work for other users), then `raise` again: cancellation must always continue upwards.

**4. The chunk builder** (lines 34–49)

```python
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

- The chunk dictionary moved into its own function, so the loop above stays short.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/server/test_disconnect.py`

A disconnect aborts the request, for both endpoints; and the real model streams.

**1. Setup** (lines 1–20)

```python
import asyncio
import contextlib
import json
from pathlib import Path

import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams, SequenceStatus
from folio.server.bridge import AsyncEngine
from folio.server.chat import chat_stream
from folio.server.sse import completion_stream

MODEL_DIR = Path("models/Qwen2.5-0.5B-Instruct")


class CharTokenizer:
    def encode(self, text: str) -> list[int]:
        return [ord(c) % 1000 for c in text]
```

- The same one-id-per-character tokenizer as before.

**2. Disconnect means abort** (lines 23–46)

```python
@pytest.mark.parametrize("stream_fn", [completion_stream, chat_stream], ids=["completion", "chat"])
async def test_disconnect_aborts_request(stream_fn):
    engine = LLMEngine(FakeModelRunner(decode_s=0.005))
    bridge = AsyncEngine(engine, CharTokenizer())
    await bridge.start()
    received = []

    async def handler():
        async for event in stream_fn(bridge, "r", "folio", "Hi", SamplingParams(max_tokens=200)):
            received.append(event)

    task = asyncio.create_task(handler())
    while len(received) < 2:
        await asyncio.sleep(0.005)
    task.cancel()  # exactly what the server does when the client goes away
    with contextlib.suppress(asyncio.CancelledError):
        await task
    for _ in range(40):  # give the engine loop a moment to process the abort
        if not engine.has_unfinished():
            break
        await asyncio.sleep(0.005)
    await bridge.stop()
    assert engine.seqs["r"].status is SequenceStatus.FINISHED_ABORTED
    assert engine.seqs["r"].num_output_tokens < 200
```

- Runs the stream like a handler would, waits for two events, then cancels the task: exactly what the server does when a client disconnects.
- Then waits briefly for the engine loop to process the abort, and checks the request is FINISHED_ABORTED long before its 200 tokens.

**3. The real model streams** (lines 49–69)

```python
@pytest.mark.model
def test_real_model_stream():
    if not (MODEL_DIR / "model.safetensors").exists():
        pytest.skip("weights not downloaded")
    from fastapi.testclient import TestClient

    from folio.server.__main__ import build_real_app

    body = {
        "model": "folio",
        "messages": [{"role": "user", "content": "Say hello."}],
        "max_tokens": 8,
        "stream": True,
    }
    with TestClient(build_real_app(str(MODEL_DIR))) as http:
        with http.stream("POST", "/v1/chat/completions", json=body) as r:
            lines = [line for line in r.iter_lines() if line.startswith("data: {")]
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines]
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert text.strip()  # the real model said something
    assert chunks[-1]["choices"][0]["finish_reason"] in {"length", "stop"}
```

- Builds the real app, asks for 8 tokens, and checks real text arrives and the stream ends properly.

**1. Run today's tests**

Includes the real-model test (about 10 seconds).

```bash
pytest tests/server/test_disconnect.py -q
```

You should see:

```
3 passed
```

**2. Start the real server**

Loads the real model (a few seconds), then listens on port 8000. Leave it running.

```bash
python -m folio.server
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Ask it something**

Your own model, end to end. On a laptop CPU, 24 tokens take a few seconds: no KV cache yet.

```bash
curl -N localhost:8000/v1/chat/completions -H 'content-type: application/json' -d '{"model":"folio","messages":[{"role":"user","content":"Explain in one sentence why the sky is blue."}],"max_tokens":24,"stream":true}'
```

You should see:

```
data: {..."delta":{"role":"assistant"}...}
data: {..."delta":{"content":"The"}...}
...
```

**4. Run every check CI runs**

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

In `notes/c/W3D5.md`: the reply your own model gave, how long it took, and what happens inside the server when you press Ctrl-C on curl.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/chat.py
  modified:   folio/server/sse.py
Untracked files:
  folio/server/__main__.py
  notes/c/W3D5.md
  tests/server/test_disconnect.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/chat.py folio/server/sse.py folio/server/__main__.py notes/c/W3D5.md tests/server/test_disconnect.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): serve the real model, and abort requests when clients disconnect"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w3d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): serve the real model, and abort requests when clients disconnect (C-W3-D5)" --body "Adds python -m folio.server (real Qwen2 + NoCacheRunner + LLMEngine + AsyncEngine) and aborts requests on client disconnect in both stream generators."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: How does a client disconnect reach the stream generator?**

Starlette cancels the response's generator, raising asyncio.CancelledError at its current await.

**Q: Why abort the engine request on disconnect instead of letting it finish?**

Nobody will read the remaining tokens, so finishing wastes compute that other users are waiting for, and (from Week 6) the request holds KV-cache blocks that could serve someone else.

**Q: What breaks if the CancelledError handler aborts but doesn't re-raise?**

The generator appears to end normally, so Starlette and asyncio may try to keep sending, log confusing errors, or not clean up the task properly. Cancellation must propagate.

**Q: Without a KV cache, why does each streamed token arrive more slowly than the previous one?**

Each step recomputes the entire sequence so far, which grows by one token per step, so step time grows linearly with the output length.

**Q: [Interview] How should an LLM server handle a client disconnecting mid-stream?**

Detect it (in ASGI, the streaming generator is cancelled, or poll request.is_disconnected()), then abort the request in the engine so it's removed from the batch and its KV-cache memory is freed, and re-raise the cancellation. Otherwise abandoned requests keep consuming GPU time and memory.

Needs: C-W3-D3 (lifespan and AsyncEngine), B-W3-D4 (the real-model server streams clean text), A-W3-D5 (NoCacheRunner (use A's branch until merged))

Unblocks: C-W4-D5 (naive baseline numbers), B-W5-D4 (continuous batching through the API), B-W8-D1 (disconnect detection)

## C-W3-D6: Integration: your own model through the API, tag v0.3

Week 3, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 3 PR, run everything on `main`, and demo Folio answering with its own model. Then tag v0.3.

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

### Step 1: Read (10 min)

Read: [Pro Git, 3.6 Git Branching: Rebasing](https://git-scm.com/book/en/v2/Git-Branching-Rebasing) by Scott Chacon and Ben Straub (git-scm.com) (docs, checked 2026-11-29)

Sections "The Basic Rebase", "The Perils of Rebasing" and "Rebase vs. Merge". Skip "More Interesting Rebases" and "Rebase When You Rebase".

Look for:

- What `git rebase main` does to your branch's commits.
- The one rule: don't rebase commits others have based work on.
- Why the team uses squash-merge and linear history on main.

### Step 2: Merge the week and test it together (20 min)

**Week 3 milestone:** A's model matches Hugging Face token for token; B's static batching works with pinned numbers; C's server streams the real model's answers through the OpenAI API.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. Merge A's runner and B's detokenizer before C's real-model server.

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

- **A:** the full model, the layer-by-layer comparison with Hugging Face (show the table), and greedy generation matching token for token.
- **B:** why batching works (show your table), static batching's wasted slots, the packed input format, and the detokenizer.
- **C:** the async bridge (one owner, `to_thread`), the lifespan, the ShareGPT loader, and a live demo: your own model answering through the API.

### Step 4: Review a teammate's work (10 min)

A reviews C's real-model server PR, B reviews A's runner PR, C reviews B's detokenizer PR.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.3` marks the end of Week 3, so anyone can come back to it with `git switch --detach v0.3`.

```bash
git tag -a v0.3 -m "Week 3 milestone"
git push origin v0.3
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.3 --title "Week 3" --generate-notes
```

### Step 6: Check yourself

**Q: Which three tracks' code runs when a chat request hits the real-model server?**

C (API, bridge), B (engine, scheduler, detokenizer, stop checks) and A (Qwen2 model and NoCacheRunner).

**Q: Why is rebasing a shared branch dangerous, but rebasing your own feature branch fine?**

Rebasing rewrites commits. If others built on the old commits, their history no longer matches and they must untangle it. Your own unpublished (or solo) feature branch has no dependants, so rewriting it before merging is safe.

**Q: What would make this week's integration fail even though every track's own tests pass?**

Mismatched assumptions at the interfaces: e.g. the runner returning tokens in a different order than sched.seqs, the engine expecting a tokenizer method C's code doesn't pass, or C's code expecting RequestOutput fields B doesn't set. The integration run catches these.

**Q: Why is the real-model server so slow this week, and which day fixes it?**

No KV cache: every token recomputes the whole sequence. A-W4-D2 to D4 add the cache; Week 5 adds batching in the real runner.

Needs: A-W3-D5 (NoCacheRunner), B-W3-D5 (static batching), C-W3-D5 (real model via the API)

Unblocks: C-W4-D1 (Week 4 starts from v0.3)
