# Track C, week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Days: C-W2-D1 FastAPI first steps: the app, /health and a fake engine, C-W2-D2 OpenAI-compatible requests and responses, C-W2-D3 Streaming with Server-Sent Events, C-W2-D4 Chat completions and Qwen's chat format, C-W2-D5 Testing with the official OpenAI SDK, C-W2-D6 Integration: merge the week, demo the stream, tag v0.2

## C-W2-D1: FastAPI first steps: the app, /health and a fake engine

Week 2, day 1 · Must · learn 19 min, build 38 min

**Today's goal:** Start Folio's HTTP server with a `/health` endpoint and a fake engine that streams a fixed reply.

### Before you start

- Week 1 is merged and tagged v0.1.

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
git switch -c c/w2d1-work
```

You should see:

```
Switched to a new branch 'c/w2d1-work'
```

### Step 1: Understand the idea (7 min)

**What a web API is, in Folio's terms.** A client (curl, the OpenAI SDK, the load generator) sends an HTTP request: a method (`GET`, `POST`), a path (`/v1/completions`) and usually a JSON body. The server runs a function for that method and path, and sends back a status code and a body. FastAPI maps each *path operation* (method + path) to a Python function with a decorator, and turns the function's return value into JSON.

```python
app = FastAPI()

@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}
```

FastAPI also generates an **OpenAPI schema** for every endpoint and serves interactive docs at `/docs`. That's handy for trying requests by hand.

**Why `async def`.** Folio's server spends most of its time waiting: for the engine to produce the next token, for a slow client to read the stream. With `async def`, one Python process can hold hundreds of open requests while waiting, instead of one thread per request. You'll go deeper into asyncio in Week 3.

**An app factory.** Instead of a module-level `app`, write `create_app(engine=None, *, fake=False) -> FastAPI`. Tests can build a fresh app with exactly the engine they want, and the real server builds one with the real engine. The engine is stored on `app.state.engine`, so every endpoint reaches it the same way.

**The FakeEngine.** It implements the `EngineClient` protocol from `interfaces.py`: `generate(...)` is an async generator yielding `RequestOutput`s. It streams the fixed reply `Hello from Folio!` in five pieces with a small delay between them, and respects `max_tokens`. Same idea as Track B's FakeModelRunner, one layer up: predictable output, realistic timing, no model needed.

**Running it.** `uvicorn folio.server.app:create_app --factory --reload` starts a dev server on port 8000. `curl localhost:8000/health` should print `{"status":"ok"}`.

### Step 2: Read (12 min)

Read: [First Steps (FastAPI tutorial)](https://fastapi.tiangolo.com/tutorial/first-steps/) by FastAPI documentation (docs, checked 2026-11-29)

The opening example and "Check it", "Interactive API docs", then "Recap, step by step" (Steps 1–5). Skip "OpenAPI" internals and the deployment sections.

Look for:

- The five steps: import, create the app, decorate a path operation, define the function, return content.
- `/docs`: the interactive page generated for every endpoint.
- Path vs operation (GET, POST): which one Folio's endpoints use and why (POST, because requests carry a JSON body).

### Step 3: Write the code (18 min)

#### File 1 of 2 (new file): `folio/server/app.py`

Builds the web app. A factory function (rather than one global app) lets tests create apps with different engines.

**1. Imports** (lines 1–8)

```python
"""Folio's OpenAI-compatible HTTP API."""

from __future__ import annotations

from fastapi import FastAPI

from folio.interfaces import EngineClient
from folio.server.fake_engine import FakeEngine
```

- `FastAPI` is the web framework: you write ordinary functions and it turns them into HTTP endpoints.

**2. `create_app`** (lines 11–22)

```python
def create_app(engine: EngineClient | None = None, *, fake: bool = False) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient."""
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    app = FastAPI(title="Folio", version="0.1.0")
    app.state.engine = engine if engine is not None else FakeEngine()

    @app.get("/health")
    async def health() -> dict:
        return {"status": "ok", "engine": type(app.state.engine).__name__}

    return app
```

- Refuses to build an app with no engine, unless `fake=True`.
- `app.state` is FastAPI's place for shared objects; every endpoint reaches the engine through it.
- `@app.get("/health")` makes the function below answer `GET /health`. FastAPI turns the returned dict into JSON. Monitoring tools call `/health` to check the server is up.

**3. `fake_app`** (lines 25–27)

```python
def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
```

- A zero-argument factory uvicorn can call from the command line.

#### File 2 of 2 (new file): `folio/server/fake_engine.py`

Implements the `EngineClient` protocol with a fixed reply, so the HTTP layer can be built before the real engine is connected.

**1. Imports and the reply** (lines 1–10)

```python
"""A stand-in engine for the HTTP layer, used until the real engine is connected (Week 3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from folio.interfaces import RequestOutput, SamplingParams

PIECES = ["Hello", " from", " Fol", "io", "!"]  # joins to "Hello from Folio!"
```

- `asyncio` is Python's toolkit for code that waits without blocking (see today's reading).
- `PIECES` are five pieces of text, as if the model produced five tokens.

**2. Settings** (lines 13–18)

```python
class FakeEngine:
    """Implements EngineClient: streams a fixed reply, one piece per 'token'."""

    def __init__(self, delay_s: float = 0.01) -> None:
        self.delay_s = delay_s
        self.aborted: set[str] = set()
```

- `delay_s` pauses between pieces, so streaming is visible. `aborted` remembers cancelled request ids.

**3. `generate`: an async generator** (lines 20–32)

```python
    async def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        pieces = PIECES[: params.max_tokens]
        cut_short = len(pieces) < len(PIECES)
        for i, piece in enumerate(pieces):
            await asyncio.sleep(self.delay_s)
            if request_id in self.aborted:
                yield RequestOutput(request_id, [], "", finished=True, finish_reason="abort")
                return
            last = i == len(pieces) - 1
            reason = ("length" if cut_short else "stop") if last else None
            yield RequestOutput(request_id, [i], piece, finished=last, finish_reason=reason)
```

- `async def` with `yield` inside makes an **async generator**: callers loop over it with `async for`, receiving one output at a time.
- `await asyncio.sleep(...)` pauses this request without blocking others; the server keeps handling other requests meanwhile.
- `PIECES[: params.max_tokens]` cuts the reply short if fewer tokens were requested; then the reason is `length` instead of `stop`.
- An abort ends the stream with one final output whose reason is `abort`.

**4. `abort`** (lines 34–35)

```python
    async def abort(self, request_id: str) -> None:
        self.aborted.add(request_id)
```

- Just records the id; `generate` checks it before each piece.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/server/test_app.py`

Tests the endpoint and the fake engine's three behaviours.

**1. A helper** (lines 1–22)

```python
import asyncio

import pytest
from fastapi.testclient import TestClient

from folio.interfaces import SamplingParams
from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine


def collect(engine, params, abort_after=None):
    """Run engine.generate to the end and return every output."""

    async def run():
        outs = []
        async for out in engine.generate("r", "Hi", params):
            outs.append(out)
            if abort_after is not None and len(outs) == abort_after:
                await engine.abort("r")
        return outs

    return asyncio.run(run())
```

- `collect` runs the async generator to the end. `asyncio.run(...)` runs async code from a normal (non-async) test function.
- It can abort after a given number of outputs.

**2. The endpoint** (lines 25–34)

```python
def test_health():
    with TestClient(create_app(fake=True)) as client:
        r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok", "engine": "FakeEngine"}


def test_needs_an_engine():
    with pytest.raises(ValueError):
        create_app()
```

- `TestClient` sends requests straight into the app, without a real network. `with` starts and stops the app cleanly.
- An app with no engine and no `fake=True` must raise.

**3. The fake's behaviours** (lines 37–53)

```python
def test_fake_full_reply():
    outs = collect(FakeEngine(delay_s=0), SamplingParams())
    assert "".join(o.delta_text for o in outs) == "Hello from Folio!"
    assert [o.finished for o in outs] == [False] * 4 + [True]
    assert outs[-1].finish_reason == "stop"


def test_fake_respects_max_tokens():
    outs = collect(FakeEngine(delay_s=0), SamplingParams(max_tokens=2))
    assert "".join(o.delta_text for o in outs) == "Hello from"
    assert outs[-1].finish_reason == "length"


def test_fake_abort():
    outs = collect(FakeEngine(delay_s=0), SamplingParams(), abort_after=1)
    assert len(outs) == 2
    assert outs[-1].finished and outs[-1].finish_reason == "abort"
```

- Full reply ends with `stop`; `max_tokens=2` ends with `length`; aborting after one piece ends with `abort`.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_app.py -q
```

You should see:

```
5 passed
```

**2. Start the server**

`--factory` tells uvicorn to call `fake_app()` to build the app; `--reload` restarts it whenever you save a file. Leave it running in its own terminal tab.

```bash
uvicorn folio.server.app:fake_app --factory --reload
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Call it**

In a second terminal. Then open http://localhost:8000/docs in a browser: FastAPI generates interactive documentation automatically.

```bash
curl localhost:8000/health
```

You should see:

```
{"status":"ok","engine":"FakeEngine"}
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

In `notes/c/W2D1.md`: what `async def`, `await` and `async for` each do, in one sentence each.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/server/app.py
  folio/server/fake_engine.py
  notes/c/W2D1.md
  tests/server/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py folio/server/fake_engine.py notes/c/W2D1.md tests/server
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): add the app factory, /health and a FakeEngine"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w2d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): add the app factory, /health and a FakeEngine (C-W2-D1)" --body "Adds create_app with GET /health and FakeEngine (an EngineClient streaming a fixed reply with stop/length/abort reasons)."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `@app.get("/health")` register?**

A path operation: GET requests to /health call the decorated function, and its return value is sent back as JSON.

**Q: Why build the app with a factory function instead of a module-level `app`?**

Each test can create an isolated app with exactly the engine it needs (fake, real, or a test double), and the production server can inject the real engine. A global app would share state between tests and hard-wire one engine.

**Q: What breaks if FakeEngine used `time.sleep` instead of `await asyncio.sleep`?**

`time.sleep` blocks the whole event loop: while one request sleeps, no other request (not even /health) can be served. Streaming many clients concurrently would stop working.

**Q: With delay_s = 0.02, how long does the full fake reply take?**

5 pieces × 20 ms = 100 ms, with the first piece after 20 ms (the fake's "TTFT").

**Q: [Interview] Why use an async web framework for an LLM serving API?**

LLM requests are long-lived and mostly waiting (on the engine to produce tokens, on clients to read streamed output). An async server multiplexes many such connections on one event loop without a thread per request, so hundreds of concurrent streams cost little. The compute-heavy model step runs separately (a background thread or process) so it never blocks the loop.

Needs: B-W1-D4 (EngineClient and RequestOutput in interfaces.py)

Unblocks: C-W2-D2 (request/response schemas plug into this app)

## C-W2-D2: OpenAI-compatible requests and responses

Week 2, day 2 · Must · learn 17 min, build 40 min

**Today's goal:** Define the OpenAI request and response formats with Pydantic and serve `POST /v1/completions`.

### Before you start

- Yesterday's app is merged.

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
git switch -c c/w2d2-work
```

You should see:

```
Switched to a new branch 'c/w2d2-work'
```

### Step 1: Understand the idea (7 min)

**Why match OpenAI exactly.** Almost every LLM tool (the official SDKs, LangChain, benchmark harnesses) speaks the OpenAI API. vLLM, TGI and Ollama all expose it for this reason. If Folio's JSON has the same shape, all of those tools work with zero changes, including Track C's own load generator later.

**The request (`POST /v1/completions`):**

```json
{"model": "folio", "prompt": "Once upon a time", "max_tokens": 16,
 "temperature": 0.7, "top_p": 0.8, "stop": ["\n\n"], "stream": false}
```

**The response:**

```json
{"id": "cmpl-3f2a…", "object": "text_completion", "created": 1764460800, "model": "folio",
 "choices": [{"index": 0, "text": " there was…", "logprobs": null, "finish_reason": "length"}],
 "usage": {"prompt_tokens": 4, "completion_tokens": 16, "total_tokens": 20}}
```

**Pydantic does the checking.** Declare a class with typed fields and constraints (`Field(16, ge=1)`), use it as the endpoint's parameter, and FastAPI parses the JSON body into it. A request with `max_tokens: 0` or `temperature: "hot"` never reaches your code: FastAPI answers **422 Unprocessable Entity** with an explanation. That's exactly the input checking an API needs, for free.

**Mapping onto the engine.** `CompletionRequest.to_sampling_params()` converts API fields to Folio's `SamplingParams`: `stop` may be a string, a list or null in OpenAI's API, but SamplingParams wants a tuple. This one method is the only place where API names and engine names meet, so API changes never leak into the engine.

**Non-streaming = collect the stream.** The endpoint calls `engine.generate(...)`, concatenates every `delta_text`, keeps the last `finish_reason`, counts output tokens for `usage`, and returns one `CompletionResponse`. (Streaming comes tomorrow and reuses the same generator.) Prompt tokens can't be counted exactly until the real tokenizer is wired in (Week 3), so the fake counts whitespace-separated words for now; mark it with a `TODO`.

### Step 2: Read (10 min)

Read: [Request Body (FastAPI tutorial)](https://fastapi.tiangolo.com/tutorial/body/) by FastAPI documentation (docs, checked 2026-11-29)

From the start through "Use the model": "Import Pydantic's BaseModel", "Create your data model", "Declare it as a parameter", "Results", "Automatic docs", "Editor support", "Use the model".

Look for:

- How a Pydantic class becomes the expected JSON body.
- What FastAPI does with invalid data (the automatic error response).
- Optional fields with defaults vs required fields.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/server/app.py`

You add the completions endpoint and a placeholder token counter.

**1. New imports** (lines 5–12)

```python
import uuid
from collections.abc import Callable

from fastapi import FastAPI

from folio.interfaces import EngineClient
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import CompletionChoice, CompletionRequest, CompletionResponse, Usage
```

- `uuid` makes unique ids; `Callable` types the counter function.

**2. A stand-in token counter** (lines 15–17)

```python
def count_words(text: str) -> int:
    """Stand-in token counter until the real tokenizer is connected in Week 3."""
    return len(text.split())
```

- Counts words until the real tokenizer arrives in Week 3. Clearly named so nobody mistakes it for real token counts.

**3. The factory takes a counter** (lines 20–31)

```python
def create_app(
    engine: EngineClient | None = None,
    *,
    fake: bool = False,
    count_tokens: Callable[[str], int] = count_words,
) -> FastAPI:
    """Build the API. fake=True uses FakeEngine; engine= plugs in any EngineClient."""
    if engine is None and not fake:
        raise ValueError("pass an engine, or fake=True")
    app = FastAPI(title="Folio", version="0.1.0")
    app.state.engine = engine if engine is not None else FakeEngine()
    app.state.count_tokens = count_tokens
```

- A parameter with a default, so tests and the real server can plug in different counters.

**4. `POST /v1/completions`** (lines 37–63)

```python
    @app.post("/v1/completions")
    async def completions(req: CompletionRequest) -> CompletionResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        text, n_tokens, reason = "", 0, None
        async for out in app.state.engine.generate(request_id, req.prompt, params):
            text += out.delta_text
            n_tokens += len(out.new_token_ids)
            reason = out.finish_reason
        prompt_tokens = app.state.count_tokens(req.prompt)
        return CompletionResponse(
            id=request_id,
            model=req.model,
            choices=[CompletionChoice(text=text, finish_reason=reason)],
            usage=Usage(
                prompt_tokens=prompt_tokens,
                completion_tokens=n_tokens,
                total_tokens=prompt_tokens + n_tokens,
            ),
        )

    return app


def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
```

- Annotating `req: CompletionRequest` makes FastAPI parse and validate the JSON body into that model.
- The id is `cmpl-` plus 12 random hex characters, OpenAI's style.
- It reads the engine's outputs to the end with `async for`, joining the text and counting tokens.
- Returning a `CompletionResponse` makes FastAPI send it as JSON.

#### File 2 of 2 (new file): `folio/server/schemas.py`

Pydantic models describe the JSON the API accepts and returns. FastAPI uses them to validate requests and document the API.

**1. Imports** (lines 1–10)

```python
"""OpenAI-compatible request and response models."""

from __future__ import annotations

import time
from typing import Literal

from pydantic import BaseModel, Field

from folio.interfaces import SamplingParams
```

- `BaseModel` is Pydantic's base class; `Field` adds limits such as "at least 1". `Literal` restricts a value to a few strings.

**2. `normalize_stop`** (lines 13–19)

```python
def normalize_stop(stop: str | list[str] | None) -> tuple[str, ...]:
    """OpenAI accepts one string, a list, or nothing. SamplingParams wants a tuple."""
    if stop is None:
        return ()
    if isinstance(stop, str):
        return (stop,)
    return tuple(stop)
```

- OpenAI lets `stop` be one string, a list, or missing; the engine wants a tuple.

**3. The request** (lines 22–42)

```python
class CompletionRequest(BaseModel):
    """The body of POST /v1/completions. Pydantic rejects bad values with HTTP 422."""

    model: str
    prompt: str
    max_tokens: int = Field(16, ge=1)  # OpenAI's default for /v1/completions
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None
    n: int = Field(1, ge=1, le=1)  # Folio returns one choice per request

    def to_sampling_params(self) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop=normalize_stop(self.stop),
            seed=self.seed,
        )
```

- Each annotated field is a JSON key. `Field(16, ge=1)` means default 16, must be ≥ 1. A request breaking a rule is answered with HTTP **422** and an explanation, before your code runs.
- `n` is limited to exactly 1: Folio returns one answer per request.
- `to_sampling_params` converts the web request into the engine's `SamplingParams`.

**4. The response parts** (lines 45–64)

```python
class Usage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class CompletionChoice(BaseModel):
    index: int = 0
    text: str
    logprobs: None = None
    finish_reason: Literal["stop", "length", "abort"] | None


class CompletionResponse(BaseModel):
    id: str
    object: Literal["text_completion"] = "text_completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[CompletionChoice]
    usage: Usage
```

- `Usage` reports token counts, which OpenAI clients display. `CompletionChoice` holds the text and finish reason; `logprobs` is always `None` (Folio doesn't compute them).
- `CompletionResponse` matches OpenAI's format: an id, the object type, a creation time (`default_factory` computes it when each response is made), the model name, choices and usage.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/server/test_completions.py`

Checks the response shape, the length limit, validation and stop normalization.

**1. A fixture** (lines 1–12)

```python
import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import normalize_stop


@pytest.fixture
def client():
    with TestClient(create_app(FakeEngine(delay_s=0))) as c:
        yield c
```

- `yield` inside a fixture gives the client to the test, then cleans up after it.

**2. The response shape** (lines 15–24)

```python
def test_completion_shape(client):
    r = client.post("/v1/completions", json={"model": "folio", "prompt": "Hi there"})
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "text_completion"
    assert body["id"].startswith("cmpl-")
    assert len(body["choices"]) == 1
    assert body["choices"][0]["text"] == "Hello from Folio!"
    usage = body["usage"]
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]
```

- The fields OpenAI clients rely on, and usage adding up.

**3. Stopping at max_tokens** (lines 27–30)

```python
def test_max_tokens_length(client):
    r = client.post("/v1/completions", json={"model": "folio", "prompt": "Hi", "max_tokens": 2})
    choice = r.json()["choices"][0]
    assert (choice["text"], choice["finish_reason"]) == ("Hello from", "length")
```

- Two tokens: "Hello from", reason `length`.

**4. Bad requests get HTTP 422** (lines 33–43)

```python
@pytest.mark.parametrize(
    "body",
    [
        {"model": "folio", "prompt": "Hi", "max_tokens": 0},
        {"model": "folio", "prompt": "Hi", "n": 2},
        {"model": "folio", "prompt": "Hi", "temperature": 3},
        {"model": "folio"},
    ],
)
def test_validation_errors(client, body):
    assert client.post("/v1/completions", json=body).status_code == 422
```

- Four invalid bodies, each rejected by Pydantic before reaching the engine.

**5. Stop normalization** (lines 46–49)

```python
def test_stop_normalization():
    assert normalize_stop("x") == ("x",)
    assert normalize_stop(["a", "b"]) == ("a", "b")
    assert normalize_stop(None) == ()
```

- All three accepted forms become tuples.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_completions.py -q
```

You should see:

```
8 passed
```

**2. Start the server**

`--factory` tells uvicorn to call `fake_app()` to build the app; `--reload` restarts it whenever you save a file. Leave it running in its own terminal tab.

```bash
uvicorn folio.server.app:fake_app --factory --reload
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Try it**

`-H` sets the content type; `-d` sends the JSON body.

```bash
curl localhost:8000/v1/completions -H 'content-type: application/json' -d '{"model":"folio","prompt":"Hi"}'
```

You should see:

```
{"id":"cmpl-...","object":"text_completion",...,"choices":[{"index":0,"text":"Hello from Folio!",...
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

In `notes/c/W2D2.md`: what happens, step by step, when a request with `max_tokens: 0` arrives.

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
  folio/server/schemas.py
  notes/c/W2D2.md
  tests/server/test_completions.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py folio/server/schemas.py notes/c/W2D2.md tests/server/test_completions.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): add OpenAI-compatible schemas and POST /v1/completions"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w2d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): add OpenAI-compatible schemas and POST /v1/completions (C-W2-D2)" --body "Adds OpenAI-compatible CompletionRequest/Response schemas (validated with Pydantic) and POST /v1/completions."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What HTTP status does FastAPI return when the body fails Pydantic validation?**

422 Unprocessable Entity, with a JSON description of which fields failed and why.

**Q: Why convert API requests to SamplingParams in one method instead of passing the request object to the engine?**

It keeps the engine independent of the HTTP API. OpenAI-specific details (stop as string or list, field names, defaults) are handled in one place; the engine only ever sees Folio's own types. Supporting another API format later means another converter, not engine changes.

**Q: What breaks for OpenAI SDK users if `object` were "completion" instead of "text_completion"?**

Strict clients and parsers that check the object type may reject or misparse the response. Compatibility depends on matching field names and values exactly, not just the general shape.

**Q: A request has `"stop": null`. What does `to_sampling_params().stop` contain?**

An empty tuple `()`: no stop strings.

**Q: [Interview] Why do self-hosted LLM servers implement the OpenAI API?**

It's the de facto standard interface: official SDKs, frameworks like LangChain and many evaluation and benchmark tools already speak it. Matching its request/response schema (including streaming chunks and finish reasons) lets users switch between providers or self-host by changing a base URL, with no client code changes.

Needs: B-W1-D2 (SamplingParams), C-W2-D1 (app factory and FakeEngine)

Unblocks: C-W2-D3 (streaming reuses CompletionRequest)

## C-W2-D3: Streaming with Server-Sent Events

Week 2, day 3 · Must · learn 17 min, build 40 min

**Today's goal:** Stream completions token by token with Server-Sent Events, exactly as OpenAI's API does.

### Before you start

- The completions endpoint is merged.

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
git switch -c c/w2d3-work
```

You should see:

```
Switched to a new branch 'c/w2d3-work'
```

### Step 1: Understand the idea (7 min)

**Intuition.** A normal HTTP response is a letter: you wait, then get the whole thing. SSE is a radio broadcast over the same HTTP connection. The server keeps the response open and sends short messages as they happen; the client reads them one by one. It's one-way (server → client), which is all token streaming needs, and it's plain HTTP, so curl, proxies and the OpenAI SDK all understand it. WebSockets would also work but add a second protocol for no benefit here.

**The wire format.** The response has `Content-Type: text/event-stream`. The body is a series of *events*. Each event is one or more `field: value` lines followed by a blank line. OpenAI-style streaming uses only the `data` field:

```
data: {"id":"cmpl-1","object":"text_completion","choices":[{"index":0,"text":"Hel","finish_reason":null}]}

data: {"id":"cmpl-1","object":"text_completion","choices":[{"index":0,"text":"lo","finish_reason":"stop"}]}

data: [DONE]

```

The blank line (`\n\n`) ends an event. Because `json.dumps` escapes newlines inside strings as `\n`, a generated newline can never break the framing.

**In FastAPI.** `StreamingResponse` takes an async generator and sends every chunk it yields straight to the client. Our generator loops over the engine's outputs, wraps each `delta_text` in a completion chunk, encodes it with `sse_event`, and finishes with `data: [DONE]`. The Week 1 `FakeEngine` yields canned text with a small delay, so you can see streaming work today, long before the real model is wired in (Week 3).

**In Folio.** `folio/server/sse.py` holds the encoder and the stream generator; `folio/server/app.py` picks streaming or a single JSON response based on the request's `stream` flag. Later, Track C's load generator timestamps each `data:` line as it arrives. That's how TTFT and TPOT are measured.

### Step 2: Read (10 min)

Read: [Using server-sent events](https://developer.mozilla.org/en-US/docs/Web/API/Server-sent_events/Using_server-sent_events) by MDN Web Docs (docs, checked 2026-11-26)

Section "Event stream format" with its subsections "Fields" and "Examples" (near the end of the page, after "Closing event streams").

Look for:

- What ends an event (a blank line) and what a comment line looks like (starts with `:`).
- The `data` field: multiple `data:` lines in one event are joined with newlines.
- The examples "Data-only messages" and "Mixing and matching": compare them with the OpenAI stream above.
- The required MIME type `text/event-stream`.

### Step 3: Write the code (20 min)

#### File 1 of 2 (edit this file): `folio/server/app.py`

When the request has `"stream": true`, the endpoint returns a stream instead of one JSON response.

**1. New import** (lines 9–9)

```python
from fastapi.responses import StreamingResponse
```

- `StreamingResponse` sends a response piece by piece.

**2. Import the stream** (lines 14–14)

```python
from folio.server.sse import completion_stream
```

- Today's function.

**3. Streaming when asked** (lines 39–48)

```python
    @app.post("/v1/completions", response_model=None)
    async def completions(req: CompletionRequest) -> CompletionResponse | StreamingResponse:
        request_id = f"cmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        if req.stream:
            return StreamingResponse(
                completion_stream(app.state.engine, request_id, req.model, req.prompt, params),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
```

- `response_model=None` and the `|` return type tell FastAPI the endpoint can return either kind of response.
- `media_type="text/event-stream"` is the SSE content type. `Cache-Control: no-cache` stops proxies from buffering the stream.

#### File 2 of 2 (new file): `folio/server/sse.py`

Encodes events in the SSE format and turns engine outputs into OpenAI stream chunks.

**1. Imports** (lines 1–9)

```python
"""Server-Sent Events encoding for OpenAI-compatible streaming."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator

from folio.interfaces import EngineClient, SamplingParams
```

- `json` encodes each chunk; `time` stamps the creation time.

**2. `sse_event`: one event** (lines 12–15)

```python
def sse_event(payload: dict | str) -> bytes:
    """Encode one SSE event: b'data: <compact JSON or raw string>' followed by a blank line."""
    text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    return f"data: {text}\n\n".encode()
```

- An SSE event is a line starting with `data: ` followed by a blank line. The blank line tells the client the event is complete.
- `separators=(",", ":")` writes compact JSON with no spaces, as OpenAI does. `.encode()` turns text into bytes for the network.

**3. `completion_stream`: engine outputs to chunks** (lines 18–39)

```python
async def completion_stream(
    engine: EngineClient, request_id: str, model: str, prompt: str, params: SamplingParams
) -> AsyncIterator[bytes]:
    """Yield one OpenAI text_completion chunk per engine output, then the [DONE] marker."""
    created = int(time.time())
    async for out in engine.generate(request_id, prompt, params):
        chunk = {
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
        yield sse_event(chunk)
    yield sse_event("[DONE]")
```

- For each engine output, it sends a chunk with the new text. `finish_reason` is `null` until the last chunk.
- The stream ends with `data: [DONE]`, which tells OpenAI clients there's nothing more.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/server/test_streaming.py`

Checks the event format, that the text reassembles, and where the finish reason appears.

**1. The event format** (lines 1–14)

```python
import json

from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine
from folio.server.sse import sse_event

BODY = {"model": "folio", "prompt": "Hi", "stream": True}


def test_sse_event_format():
    assert sse_event({"a": 1}) == b'data: {"a":1}\n\n'
    assert sse_event("[DONE]") == b"data: [DONE]\n\n"
```

- The exact bytes for a dict and for the `[DONE]` marker.

**2. Helpers** (lines 17–26)

```python
def stream_lines(body: dict) -> list[str]:
    """POST a streaming request and return its non-empty lines."""
    with TestClient(create_app(FakeEngine(delay_s=0))) as client:
        with client.stream("POST", "/v1/completions", json=body) as r:
            assert r.headers["content-type"].startswith("text/event-stream")
            return [line for line in r.iter_lines() if line]


def chunks(lines: list[str]) -> list[dict]:
    return [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
```

- `client.stream(...)` reads the response as it arrives; `iter_lines()` yields it line by line. Empty lines (event separators) are dropped.
- `chunks` parses every line but the last (`[DONE]`) as JSON.

**3. Two checks** (lines 29–38)

```python
def test_stream_reassembles_fake_text():
    lines = stream_lines(BODY)
    assert lines[-1] == "data: [DONE]"
    assert all(line.startswith("data: {") for line in lines[:-1])
    assert "".join(c["choices"][0]["text"] for c in chunks(lines)) == "Hello from Folio!"


def test_only_last_chunk_has_finish_reason():
    reasons = [c["choices"][0]["finish_reason"] for c in chunks(stream_lines(BODY))]
    assert reasons == [None] * 4 + ["stop"]
```

- The pieces join to the full reply; only the last chunk has a finish reason.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_streaming.py -q
```

You should see:

```
3 passed
```

**2. Start the server**

`--factory` tells uvicorn to call `fake_app()` to build the app; `--reload` restarts it whenever you save a file. Leave it running in its own terminal tab.

```bash
uvicorn folio.server.app:fake_app --factory --reload
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Watch it stream**

`-N` turns off curl's buffering, so each event appears as it arrives.

```bash
curl -N localhost:8000/v1/completions -H 'content-type: application/json' -d '{"model":"folio","prompt":"Hi","stream":true}'
```

You should see:

```
data: {"id":"cmpl-...","object":"text_completion",...,"text":"Hello",...}
...
data: [DONE]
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

In `notes/c/W2D3.md`: the exact bytes of one SSE event, and why the blank line matters.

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
  folio/server/sse.py
  notes/c/W2D3.md
  tests/server/test_streaming.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py folio/server/sse.py notes/c/W2D3.md tests/server/test_streaming.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): stream /v1/completions with Server-Sent Events"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w2d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): stream /v1/completions with Server-Sent Events (C-W2-D3)" --body "Adds SSE encoding and streaming for /v1/completions (OpenAI chunk format, finish_reason on the last chunk, then [DONE])."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What marks the end of one SSE event?**

A blank line: the event's last line is followed by `\n\n`.

**Q: Why does streaming matter for an LLM server even though total generation time is the same?**

Users perceive responsiveness by when output starts (TTFT), and can begin reading while the rest generates. Streaming also lets a benchmark measure TTFT and per-token latency; a single final response hides both.

**Q: What breaks if you send `text/plain` instead of `text/event-stream`?**

SSE clients (including the OpenAI SDK's streaming parser) expect `text/event-stream`. They may refuse the response or wait for it to finish, and some proxies buffer non-event-stream responses, so tokens no longer arrive incrementally.

**Q: The model generates the text `a\nb` as one delta. What exactly goes on the wire?**

`json.dumps` escapes the newline, so the payload contains the two characters `\` and `n`: `data: {..."text":"a\nb"...}` followed by a blank line. The event framing stays intact.

**Q: [Interview] How do LLM APIs stream tokens to clients, and why SSE rather than WebSockets?**

They keep one HTTP response open with `Content-Type: text/event-stream` and write each new piece of text as an event: a `data:` line carrying a small JSON chunk, then a blank line, ending with `data: [DONE]`. SSE fits because the traffic is one-way, it's ordinary HTTP (works through proxies, load balancers, curl), and clients get simple line-based parsing. WebSockets add a bidirectional protocol and upgrade handshake that token streaming doesn't need.

Needs: C-W2-D1 (app factory and FakeEngine), C-W2-D2 (CompletionRequest schema and the non-streaming path), B-W2-D4 (finish_reason values (lands Thursday; FakeEngine's canned 'stop'/'length' stand in until then))

Unblocks: C-W2-D4 (chat completions reuse the same stream generator), C-W4-D2 (the load generator timestamps each data: line)

## C-W2-D4: Chat completions and Qwen's chat format

Week 2, day 4 · Must · learn 19 min, build 40 min

**Today's goal:** Serve `POST /v1/chat/completions`: turn chat messages into Qwen's prompt format and stream replies in OpenAI's chat format.

### Before you start

- Streaming completions are merged.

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
git switch -c c/w2d4-work
```

You should see:

```
Switched to a new branch 'c/w2d4-work'
```

### Step 1: Understand the idea (7 min)

**Chat requests are lists of messages.**

```json
{"model": "folio", "stream": true,
 "messages": [{"role": "system", "content": "You are concise."},
              {"role": "user", "content": "What is a KV cache?"}]}
```

The model doesn't understand JSON. It was fine-tuned on text in one exact format, and it only behaves like an assistant if the prompt follows that format. For Qwen2.5 that's:

```
<|im_start|>system
You are concise.<|im_end|>
<|im_start|>user
What is a KV cache?<|im_end|>
<|im_start|>assistant
```

The final `<|im_start|>assistant\n` is the *generation prompt*: it tells the model it's its turn to speak. The model then writes its answer and ends with `<|im_end|>` (151645), which Folio treats as EOS.

**Don't hand-write the format.** The template ships with the tokenizer as a Jinja program. `tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)` renders it exactly, including a default system prompt when none is given. That's why the one-word "Hello!" became 31 tokens in Week 1. Hand-written formats drift from the training format in small ways (a missing newline, a different default system prompt) that quietly hurt output quality.

**Streaming chat chunks differ from completion chunks.** Each SSE event carries `"object": "chat.completion.chunk"` and a `delta` instead of `text`:

```
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant"},"finish_reason":null}]}
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":"Hello"},"finish_reason":null}]}
…
data: {"id":"chatcmpl-…","object":"chat.completion.chunk","choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}
data: [DONE]
```

The first chunk announces the role, content chunks follow, and the final chunk has an empty delta plus the finish reason. Non-streaming responses use `"object": "chat.completion"` with `message: {role, content}`.

**In Folio.** `folio/server/chat.py` renders messages to a prompt string (the tokenizer is loaded once, at app start-up). The endpoint then reuses the same engine `generate` call as `/v1/completions`, wrapping its outputs in chat-shaped chunks with yesterday's `sse_event`.

### Step 2: Read (12 min)

Read: [Chat templates](https://huggingface.co/docs/transformers/main/en/chat_templating) by Hugging Face Transformers documentation (docs, checked 2026-11-29)

From the top through "Using apply_chat_template" and "add_generation_prompt". Skip "continue_final_message" and "Model training".

Look for:

- What a chat template is and why each model has its own.
- `apply_chat_template` with `tokenize=False` vs `tokenize=True`.
- `add_generation_prompt`: what it appends and what happens without it.

### Step 3: Write the code (22 min)

#### File 1 of 3 (edit this file): `folio/server/app.py`

You add the chat endpoint, a renderer setting, and a shared `collect` helper.

**1. Import the chat pieces** (lines 12–12)

```python
from folio.server.chat import ChatRenderer, PlainRenderer, Renderer, chat_stream
```

- Renderers and the chat stream.

**2. Import the models** (lines 14–23)

```python
from folio.server.schemas import (
    ChatChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionChoice,
    CompletionRequest,
    CompletionResponse,
    Usage,
)
```

- One name per line, sorted.

**3. A renderer setting** (lines 37–37)

```python
    renderer: Renderer | None = None,
```

- Which renderer turns messages into a prompt.

**4. The default renderer** (lines 45–46)

```python
    is_fake = isinstance(app.state.engine, FakeEngine)  # needs no tokenizer files, so CI can run it
    app.state.renderer = renderer or (PlainRenderer() if is_fake else ChatRenderer())
```

- With the fake engine, use the hand-written format, which needs no downloaded files, so CI can run these tests.
- With a real engine, load the tokenizer's own template.

**5. Completions now use `collect`** (lines 62–68)

```python
        text, usage, reason = await collect(request_id, req.prompt, params)
        return CompletionResponse(
            id=request_id,
            model=req.model,
            choices=[CompletionChoice(text=text, finish_reason=reason)],
            usage=usage,
        )
```

- The collecting code moved into `collect` so both endpoints share it.

**6. `POST /v1/chat/completions`** (lines 70–90)

```python
    @app.post("/v1/chat/completions", response_model=None)
    async def chat_completions(
        req: ChatCompletionRequest,
    ) -> ChatCompletionResponse | StreamingResponse:
        request_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        params = req.to_sampling_params()
        prompt = app.state.renderer.render(req.messages)
        if req.stream:
            return StreamingResponse(
                chat_stream(app.state.engine, request_id, req.model, prompt, params),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache"},
            )
        text, usage, reason = await collect(request_id, prompt, params)
        message = ChatMessage(role="assistant", content=text)
        return ChatCompletionResponse(
            id=request_id,
            model=req.model,
            choices=[ChatChoice(message=message, finish_reason=reason)],
            usage=usage,
        )
```

- Renders the messages into one prompt string, then either streams with `chat_stream` or collects the whole reply into a `ChatCompletionResponse`.

**7. `collect`** (lines 92–112)

```python
    async def collect(request_id: str, prompt: str, params) -> tuple[str, Usage, str | None]:
        """Run a request to the end; return its text, token usage and finish reason."""
        text, n_tokens, reason = "", 0, None
        async for out in app.state.engine.generate(request_id, prompt, params):
            text += out.delta_text
            n_tokens += len(out.new_token_ids)
            reason = out.finish_reason
        prompt_tokens = app.state.count_tokens(prompt)
        usage = Usage(
            prompt_tokens=prompt_tokens,
            completion_tokens=n_tokens,
            total_tokens=prompt_tokens + n_tokens,
        )
        return text, usage, reason

    return app


def fake_app() -> FastAPI:
    """For `uvicorn folio.server.app:fake_app --factory`, until the real engine exists."""
    return create_app(fake=True)
```

- Runs a request to the end and returns its text, usage and finish reason.

#### File 2 of 3 (new file): `folio/server/chat.py`

Turns messages into the exact text Qwen was trained on, and streams OpenAI chat chunks.

**1. Imports and the default system prompt** (lines 1–13)

```python
"""Turn OpenAI chat messages into Qwen2.5's prompt format, and stream chat chunks."""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from typing import Protocol

from folio.interfaces import EngineClient, SamplingParams
from folio.server.schemas import ChatMessage
from folio.server.sse import sse_event

DEFAULT_SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
```

- Qwen's template adds this system message when the conversation has none.

**2. The renderer shape** (lines 16–17)

```python
class Renderer(Protocol):
    def render(self, messages: list[ChatMessage]) -> str: ...
```

- Anything with a `render(messages)` method.

**3. `PlainRenderer`: the format by hand** (lines 20–27)

```python
class PlainRenderer:
    """Qwen2.5's chat format written out by hand. Needs no tokenizer files (used in tests)."""

    def render(self, messages: list[ChatMessage]) -> str:
        if not messages or messages[0].role != "system":
            messages = [ChatMessage(role="system", content=DEFAULT_SYSTEM), *messages]
        turns = [f"<|im_start|>{m.role}\n{m.content}<|im_end|>\n" for m in messages]
        return "".join(turns) + "<|im_start|>assistant\n"
```

- Each turn becomes `<|im_start|>role` + newline + content + `<|im_end|>` + newline, and the prompt ends with `<|im_start|>assistant` + newline: the model's cue to reply.
- Needs no tokenizer files, so tests run on CI. A test proves it's identical to the real template.

**4. `ChatRenderer`: the real template** (lines 30–41)

```python
class ChatRenderer:
    """The model's own chat template, from its tokenizer files."""

    def __init__(self, model_dir: str = "models/Qwen2.5-0.5B-Instruct") -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(model_dir)

    def render(self, messages: list[ChatMessage]) -> str:
        return self.tok.apply_chat_template(
            [m.model_dump() for m in messages], tokenize=False, add_generation_prompt=True
        )
```

- Uses the tokenizer's built-in template via `apply_chat_template`. The import sits inside `__init__`, so importing the module doesn't load `transformers` unless you create one.

**5. `chat_stream`: OpenAI's chat stream** (lines 44–68)

```python
async def chat_stream(
    engine: EngineClient, request_id: str, model: str, prompt: str, params: SamplingParams
) -> AsyncIterator[bytes]:
    """OpenAI's chat stream: a role chunk, content chunks, an empty final chunk, then [DONE]."""
    created = int(time.time())

    def chunk(delta: dict, finish_reason: str | None = None) -> bytes:
        return sse_event(
            {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
            }
        )

    yield chunk({"role": "assistant"})
    reason = None
    async for out in engine.generate(request_id, prompt, params):
        if out.delta_text:
            yield chunk({"content": out.delta_text})
        reason = out.finish_reason
    yield chunk({}, reason)
    yield sse_event("[DONE]")
```

- The order OpenAI clients expect: first a chunk saying the role, then one chunk per piece of text, then an empty chunk carrying the finish reason, then `[DONE]`.
- `chunk` is a small inner function that builds one event.

#### File 3 of 3 (edit this file): `folio/server/schemas.py`

You add the chat request and response models at the end.

**1. One message** (lines 67–69)

```python
class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
```

- A role (system, user or assistant) and its text.

**2. The chat request** (lines 72–91)

```python
class ChatCompletionRequest(BaseModel):
    """The body of POST /v1/chat/completions."""

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: int | None = Field(None, ge=1)  # None: use Folio's default of 256
    temperature: float = Field(1.0, ge=0.0, le=2.0)
    top_p: float = Field(1.0, gt=0.0, le=1.0)
    stop: str | list[str] | None = None
    stream: bool = False
    seed: int | None = None

    def to_sampling_params(self) -> SamplingParams:
        return SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens or 256,
            stop=normalize_stop(self.stop),
            seed=self.seed,
        )
```

- `min_length=1`: at least one message.
- `max_tokens` may be missing; then Folio uses 256 (OpenAI's chat API has no small default).

**3. The chat response** (lines 94–106)

```python
class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: Literal["stop", "length", "abort"] | None


class ChatCompletionResponse(BaseModel):
    id: str
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: Usage
```

- OpenAI's non-streaming chat format: the reply is a `message` with role `assistant`.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/server/test_chat.py`

Checks the format, matches the real template, and tests both endpoint modes.

**1. Setup** (lines 1–19)

```python
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.chat import ChatRenderer, PlainRenderer
from folio.server.fake_engine import FakeEngine
from folio.server.schemas import ChatMessage

HELLO = [ChatMessage(role="user", content="Hello!")]
BODY = {"model": "folio", "messages": [{"role": "user", "content": "Hi"}]}


@pytest.fixture
def client():
    with TestClient(create_app(FakeEngine(delay_s=0), renderer=PlainRenderer())) as c:
        yield c
```

- A fixture builds an app with the plain renderer.

**2. The format** (lines 22–26)

```python
def test_plain_render_qwen_format():
    text = PlainRenderer().render(HELLO)
    assert text.startswith("<|im_start|>system\n")
    assert "<|im_start|>user\nHello!<|im_end|>\n" in text
    assert text.endswith("<|im_start|>assistant\n")
```

- Starts with the system turn, contains the user turn, ends with the assistant cue.

**3. Identical to the real template** (lines 29–39)

```python
@pytest.mark.skipif(
    not Path("models/Qwen2.5-0.5B-Instruct/tokenizer_config.json").exists(),
    reason="tokenizer files not downloaded",
)
@pytest.mark.parametrize(
    "messages",
    [HELLO, [ChatMessage(role="system", content="Be brief."), *HELLO]],
    ids=["default-system", "own-system"],
)
def test_plain_renderer_matches_the_real_template(messages):
    assert PlainRenderer().render(messages) == ChatRenderer().render(messages)
```

- With and without a custom system message. Skipped when the tokenizer files aren't downloaded (as on CI).

**4. The endpoint** (lines 42–63)

```python
def test_chat_stream_order(client):
    with client.stream("POST", "/v1/chat/completions", json={**BODY, "stream": True}) as r:
        lines = [line for line in r.iter_lines() if line]
    assert lines[-1] == "data: [DONE]"
    chunks = [json.loads(line.removeprefix("data: ")) for line in lines[:-1]]
    assert chunks[0]["choices"][0]["delta"] == {"role": "assistant"}
    assert chunks[-1]["choices"][0] == {"index": 0, "delta": {}, "finish_reason": "stop"}
    content = "".join(c["choices"][0]["delta"].get("content", "") for c in chunks)
    assert content == "Hello from Folio!"


def test_chat_non_streaming(client):
    body = client.post("/v1/chat/completions", json=BODY).json()
    assert body["object"] == "chat.completion"
    choice = body["choices"][0]
    assert choice["message"] == {"role": "assistant", "content": "Hello from Folio!"}
    assert choice["finish_reason"] == "stop"


def test_empty_messages_rejected(client):
    r = client.post("/v1/chat/completions", json={"model": "folio", "messages": []})
    assert r.status_code == 422
```

- The stream's order; the non-streaming reply; an empty message list gets HTTP 422.

**1. Run today's tests**

Includes the template comparison, since you have the tokenizer files.

```bash
pytest tests/server/test_chat.py -q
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

In `notes/c/W2D4.md`: the exact prompt text Qwen sees for one user message, and what each special marker means.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/server/app.py
  modified:   folio/server/schemas.py
Untracked files:
  folio/server/chat.py
  notes/c/W2D4.md
  tests/server/test_chat.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/server/app.py folio/server/schemas.py folio/server/chat.py notes/c/W2D4.md tests/server/test_chat.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(server): add /v1/chat/completions with Qwen's chat format"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w2d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(server): add /v1/chat/completions with Qwen's chat format (C-W2-D4)" --body "Adds /v1/chat/completions (streaming and not), PlainRenderer (proven identical to Qwen's template) and ChatRenderer."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `add_generation_prompt=True` append for Qwen2.5?**

`<|im_start|>assistant\n`: the start of the assistant's turn, so the model knows it should write the reply.

**Q: Why render with the tokenizer's template instead of building the string yourself?**

The model was fine-tuned on that exact format. The template encodes every detail (markers, newlines, the default system prompt), and small deviations silently degrade output quality. Using the shipped template guarantees the prompt matches training.

**Q: What happens if the generation prompt is missing?**

The prompt ends after the user's `<|im_end|>`. The model may continue the user's text, start a new user turn, or emit a turn marker first, rather than answering as the assistant.

**Q: List the chunks for a streamed reply "Hi!" produced in two pieces, "Hi" and "!".**

delta {role: assistant}; delta {content: "Hi"}; delta {content: "!"}; delta {} with finish_reason "stop"; then `data: [DONE]`.

**Q: [Interview] How does a chat API turn a list of messages into model input?**

The server applies the model's chat template: a model-specific format with special tokens marking each role's turn (for Qwen, <|im_start|>role … <|im_end|>), plus a generation prompt that opens the assistant's turn. The rendered text is tokenized and generated like any prompt; the model's end-of-turn token acts as EOS. Using the template that ships with the tokenizer keeps the prompt identical to the fine-tuning format.

Needs: B-W2-D1 (finish_reason comes from the FINISHED_* states), C-W2-D3 (sse_event and the streaming pattern)

Unblocks: C-W2-D5 (the OpenAI SDK's chat client is tested against this)

## C-W2-D5: Testing with the official OpenAI SDK

Week 2, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Prove compatibility the strongest way: the official OpenAI Python library must work against Folio unchanged.

### Before you start

- Chat completions are merged.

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
git switch -c c/w2d5-work
```

You should see:

```
Switched to a new branch 'c/w2d5-work'
```

### Step 1: Understand the idea (7 min)

**Three clients, three levels.**
- **curl** shows the raw wire format: `curl -N` prints each SSE event as it arrives. It's the quickest sanity check and what you'd use when debugging.
- **httpx** is the Python HTTP library FastAPI's `TestClient` is built on. It's what Track C's load generator will use (async, with streaming) to timestamp every chunk.
- **The OpenAI SDK** is what real users run. If it works unchanged, Folio is compatible in practice, not just on paper.

**Pointing the SDK at Folio.** The SDK takes a `base_url`. Any server that speaks the same API works:

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")
stream = client.chat.completions.create(model="folio", stream=True,
            messages=[{"role": "user", "content": "Hi"}])
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The SDK parses each SSE event into a typed chunk object. That parsing is the real test: if a field is missing or named differently, the SDK raises an error or returns `None` where you expected text.

**Testing with the SDK without starting a server.** FastAPI's `TestClient` is a subclass of `httpx.Client` that routes requests straight into the app in-process. The OpenAI SDK accepts a custom `http_client`, so:

```python
client = OpenAI(base_url="http://testserver/v1", api_key="x", http_client=TestClient(app))
```

runs the official SDK against Folio inside a normal pytest test: no ports, no threads, fast enough for CI.

**What the SDK's own README shows.** Its *Usage* section has the Chat Completions call above (OpenAI's newer Responses API is also there; Folio implements Chat Completions and Completions, which the SDK supports indefinitely). Its *Streaming responses* section shows the `stream=True` iteration pattern and the async client, which the load generator will mirror.

### Step 2: Read (8 min)

Read: [OpenAI Python API library: README](https://github.com/openai/openai-python#usage) by OpenAI (GitHub) (docs, checked 2026-11-29)

Sections "Usage" (the Chat Completions example) and "Streaming responses". Skip "Workload Identity Authentication", "Vision" and "Realtime API".

Look for:

- The Chat Completions example in "Usage": the call Folio must answer.
- "Streaming responses": iterating over events with `stream=True`.
- The async client in the same section, for the Week 4 load generator.

### Step 3: Write the code (16 min)

**1. Update your install**

Only needed when `pyproject.toml` changed since you last installed. It's quick when nothing changed.

```bash
uv pip install -e ".[dev]"
```

#### File 1 of 2 (edit this file): `pyproject.toml`

You add `openai` to the developer tools.

**1. The new dependency** (lines 24–24)

```toml
dev = ["pytest>=8", "pytest-asyncio", "ruff", "hypothesis", "jsonschema", "openai"]
```

- The SDK is only needed for tests and the demo, so it goes in `dev`, not the main dependencies. Reinstall after this change.

#### File 2 of 2 (new file): `scripts/demo_client.py`

A script that talks to a running Folio server exactly as any OpenAI app would.

**1. Usage and imports** (lines 1–11)

```python
"""Talk to a running Folio server with the official OpenAI Python SDK.

Start a server first: uvicorn folio.server.app:fake_app --factory
Then run:            python scripts/demo_client.py ["your question"]
"""

from __future__ import annotations

import sys

from openai import OpenAI
```

- The docstring says how to start the server first.

**2. Streaming and non-streaming** (lines 14–28)

```python
def main(question: str, base_url: str = "http://localhost:8000/v1") -> None:
    client = OpenAI(base_url=base_url, api_key="not-needed")  # Folio doesn't check keys
    messages = [{"role": "user", "content": question}]

    print("streaming: ", end="", flush=True)
    stream = client.chat.completions.create(model="folio", messages=messages, stream=True)
    for chunk in stream:
        delta = chunk.choices[0].delta.content
        if delta:
            print(delta, end="", flush=True)
    print()

    reply = client.chat.completions.create(model="folio", messages=messages)
    print("in one piece:", reply.choices[0].message.content)
    print("usage:", reply.usage)
```

- `OpenAI(base_url=...)` points the official client at Folio instead of OpenAI. The key is ignored, but the library requires one.
- With `stream=True` the client yields chunks; `delta.content` is `None` for the role and final chunks, so it's skipped.
- The second call gets the whole reply at once, with usage.

**3. Command line** (lines 31–32)

```python
if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "Hello!")
```

- Takes an optional question as the first argument.

### Step 4: Test it (18 min)

#### File 1 of 1 (new file): `tests/server/test_openai_sdk.py`

The SDK talks straight into the app, with no real network.

**1. Fixtures** (lines 1–22)

```python
"""The real test of OpenAI compatibility: the official SDK must work against our server."""

import openai
import pytest
from fastapi.testclient import TestClient

from folio.server.app import create_app
from folio.server.fake_engine import FakeEngine

MESSAGES = [{"role": "user", "content": "Hi"}]


@pytest.fixture
def http():
    with TestClient(create_app(FakeEngine(delay_s=0), fake=True)) as client:
        yield client


@pytest.fixture
def sdk(http):
    # TestClient is an httpx client, so the SDK can send requests straight into the app.
    return openai.OpenAI(base_url="http://testserver/v1", api_key="test", http_client=http)
```

- `TestClient` is an httpx client, and the OpenAI SDK accepts any httpx client: so the SDK's requests go straight into the app. `http://testserver` is TestClient's pretend address.

**2. Three SDK tests** (lines 25–40)

```python
def test_chat_streaming(sdk):
    chunks = list(sdk.chat.completions.create(model="folio", messages=MESSAGES, stream=True))
    text = "".join(c.choices[0].delta.content or "" for c in chunks)
    assert text == "Hello from Folio!"
    assert chunks[-1].choices[0].finish_reason == "stop"


def test_chat_non_streaming(sdk):
    reply = sdk.chat.completions.create(model="folio", messages=MESSAGES)
    assert reply.choices[0].message.content == "Hello from Folio!"
    assert reply.usage.completion_tokens == 5


def test_completions_streaming(sdk):
    stream = sdk.completions.create(model="folio", prompt="Hi", stream=True)
    assert "".join(c.choices[0].text for c in stream) == "Hello from Folio!"
```

- Chat streaming, chat without streaming, and completions streaming, all through the official library.

**3. Events really arrive separately** (lines 43–48)

```python
def test_raw_stream_has_separate_events(http):
    body = {"model": "folio", "messages": MESSAGES, "stream": True}
    with http.stream("POST", "/v1/chat/completions", json=body) as r:
        lines = [line for line in r.iter_lines() if line.startswith("data: ")]
    assert len(lines) == 8  # role + 5 content pieces + final empty chunk + [DONE]
    assert lines[-1] == "data: [DONE]"
```

- Eight `data:` lines: role, five pieces, the final empty chunk and `[DONE]`.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/server/test_openai_sdk.py -q
```

You should see:

```
4 passed
```

**2. Start the server**

`--factory` tells uvicorn to call `fake_app()` to build the app; `--reload` restarts it whenever you save a file. Leave it running in its own terminal tab.

```bash
uvicorn folio.server.app:fake_app --factory --reload
```

You should see:

```
Uvicorn running on http://127.0.0.1:8000
```

**3. Run the demo**

In a second terminal.

```bash
python scripts/demo_client.py "Hi there"
```

You should see:

```
streaming: Hello from Folio!
in one piece: Hello from Folio!
usage: CompletionUsage(completion_tokens=5, ...)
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

In `notes/c/W2D5.md`: why testing with the official SDK is stronger evidence than testing the JSON by hand.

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
  notes/c/W2D5.md
  scripts/demo_client.py
  tests/server/test_openai_sdk.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add pyproject.toml notes/c/W2D5.md scripts/demo_client.py tests/server/test_openai_sdk.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(server): check OpenAI compatibility with the official SDK; add a demo client"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin c/w2d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer A) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(server): check OpenAI compatibility with the official SDK; add a demo client (C-W2-D5)" --body "Adds SDK compatibility tests (chat and completions, streaming and not, through TestClient) and scripts/demo_client.py; openai joins the dev dependencies."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which two arguments point the OpenAI SDK at Folio?**

`base_url="http://localhost:8000/v1"` and any `api_key` string (Folio doesn't check it).

**Q: Why test with the official SDK rather than only with your own httpx tests?**

Your own tests check what you think the format is. The SDK checks what clients actually expect: it parses every field into typed objects, so naming or structure mismatches you didn't think of show up as failures.

**Q: What breaks if the final `data: [DONE]` line is missing?**

The SDK's stream iterator keeps waiting for more events (or errors when the connection closes), so the client hangs or raises even though all the text arrived.

**Q: How many SSE data lines does a streamed chat reply of 5 pieces produce?**

8: one role chunk, 5 content chunks, one final chunk with finish_reason, and `[DONE]`.

**Q: [Interview] How did you verify API compatibility?**

By running the official OpenAI Python SDK against our server in automated tests, using FastAPI's TestClient as the SDK's HTTP client so tests run in-process. We covered chat and completions, streaming and non-streaming, asserting the parsed text, finish reasons and usage, plus raw httpx tests that check the SSE framing itself.

Needs: C-W2-D4 (chat completions)

Unblocks: C-W4-D2 (the load generator follows the same streaming client pattern)

## C-W2-D6: Integration: merge the week, demo the stream, tag v0.2

Week 2, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 2 PR, run everything together on `main`, and teach your week to the team. Then tag v0.2.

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

Read: [Conventional Commits 1.0.0](https://www.conventionalcommits.org/en/v1.0.0/) by conventionalcommits.org (docs, checked 2026-11-29)

Sections "Summary" and "Examples" (stop at "Specification").

Look for:

- The `type(scope): description` structure.
- How breaking changes are marked (`!` or a `BREAKING CHANGE:` footer).
- The examples: compare them with your own commit messages from this week.

### Step 2: Merge the week and test it together (20 min)

**Week 2 milestone:** A's attention matches the reference head by head; B's engine serves many requests in order with the fake model; C's server streams OpenAI-compatible responses that the official SDK can read.

**1. See which pull requests are still open**

Lists this week's open PRs. Each one needs green CI and an approval before it can merge.

```bash
gh pr list
```

**2. Merge each approved pull request**

Replace `<number>` with the PR's number from the list. `--squash` turns the PR into one commit on `main`; `--delete-branch` cleans up. Merge in the order the PRs depend on each other. The three tracks touched different folders this week, so the order doesn't matter.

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

About 6 minutes each, with questions.

- **A:** the config and loader, RMSNorm matching Hugging Face bit for bit, RoPE (why positions become rotations), and grouped-query attention.
- **B:** the state machine, the fake runner, the engine loop, stop strings with hold-back, and the lifecycle table.
- **C:** the app factory, the OpenAI schemas, Server-Sent Events, the chat format, and the SDK tests. Demo it live with `curl -N`.

### Step 4: Review a teammate's work (10 min)

Review one teammate's PR from this week: A reviews C's chat PR, B reviews A's attention PR, C reviews B's stop-conditions PR. Read every file, batch your comments, then approve or request changes.

### Step 5: Tag the week

**1. Tag the milestone**

A tag is a permanent name for this exact commit. `v0.2` marks the end of Week 2, so anyone can come back to it with `git switch --detach v0.2`.

```bash
git tag -a v0.2 -m "Week 2 milestone"
git push origin v0.2
```

**2. Create the GitHub release**

Turns the tag into a release page that lists every PR merged this week.

```bash
gh release create v0.2 --title "Week 2" --generate-notes
```

### Step 6: Check yourself

**Q: Why can all three tracks finish Week 2 without depending on each other?**

Each builds against a fake that implements the shared protocol: B against FakeModelRunner (ModelRunner), C against FakeEngine (EngineClient), and A against HF's reference modules.

**Q: Why is a `feat(engine): …` commit message more useful than "update stuff"?**

The type and scope say what changed and where at a glance, make the history searchable, and let release notes be generated per type. With squash-merges, the PR title becomes that message, so it matters even more.

**Q: What breaks at integration if C's FakeEngine yields a different RequestOutput shape than B's engine will?**

The server code works against the fake but fails with the real engine (missing fields, different finish_reason values). Both must follow `interfaces.py` exactly; reviewing each other's fakes against it today prevents that.

**Q: Which Week 3 day first connects two tracks for real?**

C-W3-D3: the server is wired to A's real (no-cache) model through the async bridge.

Needs: A-W2-D5 (attention core), B-W2-D5 (lifecycle tests), C-W2-D5 (SDK tests)

Unblocks: C-W3-D1 (Week 3 starts from v0.2)
