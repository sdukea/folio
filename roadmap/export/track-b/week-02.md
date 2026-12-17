# Track B, week 2: Parallel start on fakes

Milestone: A: embed/RMSNorm/RoPE/attention match HF modules · B: fake engine serves many requests (FIFO) · C: curl + OpenAI SDK stream from FakeEngine

Days: B-W2-D1 The request lifecycle as a state machine, B-W2-D2 A fake model runner, so the engine can be built before the model exists, B-W2-D3 The engine loop: add requests, step, abort, B-W2-D4 Stop conditions: end-of-sequence, max_tokens and stop strings, B-W2-D5 Testing every lifecycle path with one table, B-W2-D6 Integration: merge the week, demo the stream, tag v0.2

## B-W2-D1: The request lifecycle as a state machine

Week 2, day 1 · Must · learn 19 min, build 38 min

**Today's goal:** Give `Sequence` its token counts and make illegal status changes impossible: every move is checked against a table.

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
git switch -c b/w2d1-work
```

You should see:

```
Switched to a new branch 'b/w2d1-work'
```

### Step 1: Understand the idea (7 min)

**Intuition.** Think of a busy restaurant. A party joins the *waiting* list, gets *seated*, and eats. If a huge booking arrives, the manager may ask them to give up the table and wait again (*preempted*). Eventually they *leave*: finished eating, ran out of time, or walked out. The rules are obvious to a person (nobody leaves before arriving, nobody returns after paying), but code needs them written down.

**Mechanics.** A `Sequence` holds one request's state:

- `prompt_token_ids` and `output_token_ids` (both lists of ints). nano-vllm keeps a single list with a boundary index; we keep two lists because it makes preemption by recompute simpler: on resume we re-run prefill over prompt + output so far.
- `status`: a `SequenceStatus`. Ours has more states than nano-vllm's three: `WAITING`, `RUNNING`, `PREEMPTED`, `FINISHED_STOPPED` (hit EOS or a stop string), `FINISHED_LENGTH` (hit `max_tokens`) and `FINISHED_ABORTED` (the client disconnected). The separate finish reasons map directly onto OpenAI's `finish_reason` field, which Track C needs.
- `block_table`: empty for now; Week 6 fills it.

**The rule table.** A transition is legal only if it appears in `ALLOWED_TRANSITIONS`:

```
WAITING   → RUNNING | FINISHED_ABORTED
RUNNING   → PREEMPTED | FINISHED_STOPPED | FINISHED_LENGTH | FINISHED_ABORTED
PREEMPTED → RUNNING | FINISHED_ABORTED
FINISHED_* → (nothing: terminal)
```

`set_status(new)` raises `InvalidTransition` for anything else. That one check turns a whole class of silent scheduler bugs into loud test failures.

**Numbers to keep in mind.** `num_tokens = len(prompt) + len(output)`. That count drives everything memory-related later: at 12,288 bytes of KV cache per token (Qwen2.5-0.5B, FP16), a 1,000-token sequence holds 12 MB of KV cache. That's why the scheduler watches these counts so closely.

**In Folio.** `Sequence` lives in `folio/interfaces.py` because all three tracks share it. Track C's server reads `status` to fill `finish_reason`, and Track A's runner reads the token ids.

### Step 2: Read (12 min)

Read: [nano-vllm: nanovllm/engine/sequence.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/sequence.py#L1-L71) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-26)

Lines 1–71 at commit bb823b3: `SequenceStatus` (line 8), `Sequence.__init__` and its properties (line 14 on), `append_token` (line 67). Stop before `__getstate__` (line 72).

Look for:

- How one `token_ids` list plus `num_prompt_tokens` gives both the prompt and the completion (the `prompt_token_ids` / `completion_token_ids` properties).
- Which fields change on every decode step (`append_token`) and which are fixed at creation.
- That the status enum has only 3 states. Write down one thing Folio needs that it can't express (e.g. *why* a request finished).
- `num_blocks` uses ceiling division. You'll reuse this in Week 6 with block_size 16 (nano-vllm uses 256).

### Step 3: Write the code (18 min)

#### File 1 of 1 (edit this file): `folio/interfaces.py`

You add a transition table between `SequenceStatus` and `Sequence`, and new methods inside `Sequence`.

**1. The error and the table** (lines 56–71)

```python
class InvalidTransition(Exception):
    """Raised when a Sequence is moved to a status the state machine forbids."""


S = SequenceStatus
FINISHED = frozenset({S.FINISHED_STOPPED, S.FINISHED_LENGTH, S.FINISHED_ABORTED})

# Every move a request may make. Anything else is a bug and raises InvalidTransition.
ALLOWED_TRANSITIONS: dict[SequenceStatus, frozenset[SequenceStatus]] = {
    S.WAITING: frozenset({S.RUNNING, S.FINISHED_ABORTED}),
    S.RUNNING: frozenset({S.PREEMPTED, S.FINISHED_STOPPED, S.FINISHED_LENGTH, S.FINISHED_ABORTED}),
    S.PREEMPTED: frozenset({S.RUNNING, S.FINISHED_ABORTED}),
    S.FINISHED_STOPPED: frozenset(),
    S.FINISHED_LENGTH: frozenset(),
    S.FINISHED_ABORTED: frozenset(),
}
```

- `class InvalidTransition(Exception)` makes a new kind of error, so tests and callers can catch exactly this mistake.
- `S = SequenceStatus` is just a short alias to keep the table readable.
- `ALLOWED_TRANSITIONS` maps each status to the set of statuses it may move to. A `frozenset` is a set that can't be changed.
- Eight legal moves in total: waiting can start or be aborted; running can be paused (preempted) or finish three ways; preempted can resume or be aborted; finished states go nowhere.

**2. Counting tokens** (lines 96–111)

```python
    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def all_token_ids(self) -> list[int]:
        """Prompt followed by output, as a new list: what a re-prefill after preemption reads."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        return self.status in FINISHED
```

- `num_prompt_tokens` and `num_output_tokens` are the two parts of `num_tokens`.
- `all_token_ids` returns prompt + output as a **new** list (`+` creates one), so a caller can't accidentally change the sequence's own lists. After a preemption (Week 7), these are the tokens to process again.
- `is_finished` checks membership in the `FINISHED` set.

**3. `set_status`: the only way to change status** (lines 113–117)

```python
    def set_status(self, new: SequenceStatus) -> None:
        """Move to `new`, or raise InvalidTransition if the state machine forbids it."""
        if new not in ALLOWED_TRANSITIONS[self.status]:
            raise InvalidTransition(f"{self.status.name} -> {new.name}")
        self.status = new
```

- Looks up the allowed next statuses; anything else raises `InvalidTransition` with a message like `WAITING -> FINISHED_LENGTH`. Bugs in the scheduler show up immediately instead of corrupting state.

**4. `append_token`** (lines 119–123)

```python
    def append_token(self, token_id: int) -> None:
        """Record one generated token. Only a running sequence can generate."""
        if self.status is not SequenceStatus.RUNNING:
            raise InvalidTransition(f"append_token while {self.status.name}")
        self.output_token_ids.append(token_id)
```

- Only a running sequence can produce tokens; anything else is a bug.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/engine/test_sequence.py`

Tests every legal move, a sample of illegal ones, and the counts.

**1. Setup** (lines 1–11)

```python
import pytest

from folio.interfaces import ALLOWED_TRANSITIONS, InvalidTransition, SamplingParams, Sequence
from folio.interfaces import SequenceStatus as S


def make_seq(prompt=(1, 2, 3)) -> Sequence:
    return Sequence("r0", prompt_token_ids=list(prompt), sampling_params=SamplingParams())


LEGAL = [(src, dst) for src, dsts in ALLOWED_TRANSITIONS.items() for dst in dsts]
```

- `LEGAL` builds a list of every (from, to) pair in the table with a nested comprehension: 8 pairs.

**2. All legal moves work** (lines 14–23)

```python
def test_eight_legal_moves():
    assert len(LEGAL) == 8


@pytest.mark.parametrize("src,dst", LEGAL, ids=lambda s: s.name)
def test_legal_transitions(src, dst):
    seq = make_seq()
    seq.status = src  # test setup only: jump straight to `src`
    seq.set_status(dst)
    assert seq.status is dst
```

- `ids=lambda s: s.name` makes pytest name each case like `RUNNING-PREEMPTED`, so a failure says which move broke.
- Setting `seq.status = src` directly is allowed **only in tests**, to jump straight to a starting state.

**3. Illegal moves raise, and change nothing** (lines 26–42)

```python
@pytest.mark.parametrize(
    "src,dst",
    [
        (S.WAITING, S.FINISHED_LENGTH),
        (S.FINISHED_STOPPED, S.RUNNING),
        (S.PREEMPTED, S.FINISHED_LENGTH),
        (S.FINISHED_ABORTED, S.WAITING),
        (S.RUNNING, S.WAITING),
    ],
    ids=lambda s: s.name,
)
def test_illegal_transitions(src, dst):
    seq = make_seq()
    seq.status = src
    with pytest.raises(InvalidTransition):
        seq.set_status(dst)
    assert seq.status is src
```

- Five moves that must never happen. After the error, the status must still be the old one.

**4. Counts, copies and the running rule** (lines 45–62)

```python
def test_token_counts():
    seq = make_seq()
    seq.set_status(S.RUNNING)
    seq.append_token(7)
    seq.append_token(8)
    assert (seq.num_prompt_tokens, seq.num_output_tokens, seq.num_tokens) == (3, 2, 5)
    assert seq.all_token_ids == [1, 2, 3, 7, 8]


def test_all_token_ids_is_a_copy():
    seq = make_seq()
    seq.all_token_ids.append(99)
    assert seq.num_tokens == 3


def test_append_requires_running():
    with pytest.raises(InvalidTransition):
        make_seq().append_token(5)
```

- Prompt of 3 plus 2 generated tokens gives 3 / 2 / 5.
- Appending to `all_token_ids` must not change the sequence: it's a copy.
- A waiting sequence can't generate.

**1. Run today's tests**

The parametrized tests count once per case.

```bash
pytest tests/engine/test_sequence.py -q
```

You should see:

```
16 passed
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

In `notes/b/W2D1.md`: draw the 8 legal moves, and give one bug the table would catch.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/interfaces.py
Untracked files:
  notes/b/W2D1.md
  tests/engine/
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/interfaces.py notes/b/W2D1.md tests/engine
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(interfaces): enforce legal Sequence state transitions"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w2d1-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(interfaces): enforce legal Sequence state transitions (B-W2-D1)" --body "Adds token counts, all_token_ids, is_finished, set_status and append_token to Sequence, with ALLOWED_TRANSITIONS enforcing the 8 legal moves."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which states can a PREEMPTED sequence move to?**

RUNNING (when it's rescheduled and re-prefilled) or FINISHED_ABORTED (if the client disconnects while it waits). Nothing else.

**Q: Why does Folio have three FINISHED_* states instead of one FINISHED like nano-vllm?**

The reason a request ended matters downstream: the API's `finish_reason` must say `stop` vs `length`, and aborted requests must free their memory without being counted as completed in benchmarks. One state would throw that information away.

**Q: What would break if `append_token` were allowed on a FINISHED sequence?**

A late decode step (e.g. one already in flight when the client aborted) could add tokens after the request ended. Token counts would drift, the server might stream text after `[DONE]`, and in Week 6 the sequence could try to grow its block table after its blocks were freed, corrupting another request's KV cache.

**Q: A sequence has a 1,000-token prompt and has generated 500 tokens. How much FP16 KV cache does it hold?**

1,500 tokens × 12,288 B = 18,432,000 B ≈ 17.6 MiB.

**Q: [Interview] How would you model the lifecycle of requests in an LLM serving engine, and how do you keep it correct?**

As an explicit state machine: WAITING → RUNNING → FINISHED, with a PREEMPTED state for requests whose memory was reclaimed. The legal transitions live in one table, and the only way to change status is a method that checks it, so illegal moves fail loudly in tests instead of corrupting scheduler queues. Separate terminal states record why a request finished (stop, length, abort), which the API and the metrics both need.

Needs: B-W1-D3 (the Sequence dataclass and SequenceStatus enum merged in Week 1)

Unblocks: B-W2-D2 (FakeModelRunner appends tokens through these methods), C-W2-D4 (finish_reason comes from the FINISHED_* states)

## B-W2-D2: A fake model runner, so the engine can be built before the model exists

Week 2, day 2 · Must · learn 20 min, build 36 min

**Today's goal:** Write `FakeModelRunner`: it behaves like Track A's model (one token per sequence per step) but is predictable and instant.

### Before you start

- Yesterday's state machine is merged.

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
git switch -c b/w2d2-work
```

You should see:

```
Switched to a new branch 'b/w2d2-work'
```

### Step 1: Understand the idea (7 min)

**The problem.** The engine's job is to decide which sequences run each step and to update them with new tokens. Testing that against the real model would be slow (seconds per step on CPU), non-deterministic across hardware, and blocked until Week 5. You need a test double.

**Kinds of test doubles** (Martin Fowler's terms):
- a **stub** returns canned answers;
- a **mock** is pre-programmed with expectations ("`execute` must be called exactly twice with these arguments") and fails the test if they're not met;
- a **fake** is a working implementation that takes a shortcut, like an in-memory database.

Mocks test *interactions*; fakes let you test *outcomes*. For an engine, outcomes are what matter: every request gets the right number of tokens, in order, and finishes with the right reason. Pinning exact call sequences with mocks would break every time the scheduler's internals change, even when behaviour stays correct. So Folio uses a fake.

**What FakeModelRunner does.** It implements the `ModelRunner` protocol from `interfaces.py`: `execute(sched) -> list[int]`, one new token per sequence. Its rules are simple and predictable:
- the next token is `(last token + 1) % vocab_size`, so a test can predict every output;
- a request can be scripted to emit EOS (151645) after *n* tokens;
- an optional delay per step models time: prefill costs `prefill_s_per_token × tokens`, decode a fixed `decode_s` per step;
- it records every `SchedulerOutput` it receives, so tests can also check *what was batched*.

**Why the delay matters.** Track C's load generator and metrics (Week 4) measure time to first token and per-token latency. With a fake that takes realistic time (e.g. 2 ms per prefill token, 25 ms per decode step, close to your Week 1 baseline), the whole serving stack can be exercised end to end long before the real model is plugged in.

### Step 2: Read (13 min)

Read: [Mocks Aren't Stubs](https://martinfowler.com/articles/mocksArentStubs.html) by Martin Fowler (article, checked 2026-11-29)

Sections "Regular Tests", "Tests with Mock Objects" and "The Difference Between Mocks and Stubs". Stop at "Classical and Mockist Testing".

Look for:

- The order-and-warehouse example: what the regular test checks vs what the mock test checks.
- The definitions of dummy, fake, stub, spy and mock.
- State verification vs behaviour verification. Folio's engine tests use state verification.

### Step 3: Write the code (16 min)

#### File 1 of 1 (new file): `folio/engine/fake_runner.py`

A **test double**: same shape as the real model runner, predictable output. The engine is built and tested against it until Week 5.

**1. Imports** (lines 1–7)

```python
"""A deterministic stand-in for Track A's model, used until the real model lands (Week 5)."""

from __future__ import annotations

import time

from folio.interfaces import SchedulerOutput
```

- `time.sleep` simulates how long a real forward pass would take.

**2. The settings** (lines 10–26)

```python
class FakeModelRunner:
    """Implements ModelRunner. The next token is always (last token + 1) % vocab_size."""

    def __init__(
        self,
        vocab_size: int = 151_936,
        eos_token_id: int = 151_645,
        eos_after: dict[str, int] | None = None,
        prefill_s_per_token: float = 0.0,
        decode_s: float = 0.0,
    ) -> None:
        self.vocab_size = vocab_size
        self.eos = eos_token_id
        self.eos_after = eos_after or {}  # request_id -> emit EOS as that output number
        self.prefill_s_per_token = prefill_s_per_token
        self.decode_s = decode_s
        self.history: list[SchedulerOutput] = []  # every call, for tests to inspect
```

- Every next token is the previous token + 1, wrapping at the vocabulary size. Tests can predict every output.
- `eos_after` scripts an end-of-sequence token for a request after a given number of outputs, to test stopping.
- `prefill_s_per_token` and `decode_s` add fake delays, so timing behaviour can be tested later.
- `history` records every call, so tests can check what the engine asked for.

**3. `execute`: one token per sequence** (lines 28–42)

```python
    def execute(self, sched: SchedulerOutput) -> list[int]:
        """Return one new token per scheduled sequence, after an optional fake delay."""
        self.history.append(sched)
        if sched.is_prefill:
            time.sleep(self.prefill_s_per_token * sched.num_batched_tokens)
        else:
            time.sleep(self.decode_s)
        tokens = []
        for seq in sched.seqs:
            stop_at = self.eos_after.get(seq.request_id)
            if stop_at is not None and seq.num_output_tokens + 1 >= stop_at:
                tokens.append(self.eos)
            else:
                tokens.append((seq.all_token_ids[-1] + 1) % self.vocab_size)
        return tokens
```

- Prefill costs time per prompt token; decode costs a fixed time per step. That mirrors the real model's costs.
- For each sequence: emit EOS if `eos_after` says so, otherwise last token + 1. `% self.vocab_size` wraps around.

### Step 4: Test it (14 min)

#### File 1 of 1 (new file): `tests/engine/test_fake_runner.py`

Checks the fake behaves exactly as documented.

**1. Helpers** (lines 1–18)

```python
import time

from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus


def running_seq(prompt, request_id="r") -> Sequence:
    seq = Sequence(request_id, prompt_token_ids=list(prompt), sampling_params=SamplingParams())
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def step(runner, seq, prefill=False) -> int:
    """One call for one sequence; append the token like the engine will."""
    sched = SchedulerOutput([seq], is_prefill=prefill, num_batched_tokens=1)
    token = runner.execute(sched)[0]
    seq.append_token(token)
    return token
```

- `running_seq` makes a sequence and moves it to RUNNING (through `set_status`, so the state machine is respected).
- `step` calls the runner once and appends the token, like the engine will.

**2. Five behaviours** (lines 21–48)

```python
def test_tokens_are_last_plus_one():
    runner, seq = FakeModelRunner(), running_seq([10, 11])
    assert [step(runner, seq) for _ in range(3)] == [12, 13, 14]


def test_eos_after():
    runner, seq = FakeModelRunner(eos_after={"r": 3}), running_seq([10, 11])
    assert [step(runner, seq) for _ in range(3)] == [12, 13, 151_645]


def test_wraps_at_vocab():
    runner, seq = FakeModelRunner(vocab_size=100), running_seq([99])
    assert step(runner, seq) == 0


def test_history_records_calls():
    runner, seq = FakeModelRunner(), running_seq([1])
    step(runner, seq)
    step(runner, seq)
    assert len(runner.history) == 2
    assert runner.history[0].seqs == [seq]


def test_prefill_delay():
    runner, seq = FakeModelRunner(prefill_s_per_token=0.001), running_seq([1])
    start = time.perf_counter()
    runner.execute(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=50))
    assert time.perf_counter() - start >= 0.05
```

- Prompt [10, 11] gives 12, 13, 14; `eos_after` turns the third into 151645; 99 wraps to 0 with a 100-token vocabulary; `history` has one entry per call.
- The delay test times a call with `time.perf_counter()`: 50 tokens × 1 ms must take at least 50 ms.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_fake_runner.py -q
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

In `notes/b/W2D2.md`: the difference between a fake and a mock, and why a fake suits the engine.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/fake_runner.py
  notes/b/W2D2.md
  tests/engine/test_fake_runner.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/fake_runner.py notes/b/W2D2.md tests/engine/test_fake_runner.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add a deterministic FakeModelRunner"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w2d2-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add a deterministic FakeModelRunner (B-W2-D2)" --body "Adds FakeModelRunner: deterministic (last + 1) tokens, scripted EOS, optional prefill/decode delays and a call history."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What's the difference between a fake and a mock?**

A fake is a working, simplified implementation (it really computes outputs). A mock is pre-programmed with expectations about how it will be called and fails the test if they aren't met.

**Q: Why are engine tests better written with a fake than with mocks?**

What matters is the outcome (correct tokens, order, finish reasons), not the exact sequence of internal calls. Mock-based tests break whenever the scheduler's internals change even if behaviour is still correct; fake-based tests only break when behaviour does.

**Q: What would break in Track C's Week 4 metrics if the fake returned tokens instantly?**

Every TTFT and per-token latency would be near zero, so the load generator, percentile code and charts couldn't be checked for realistic behaviour, and queueing effects would never appear.

**Q: With prefill_s_per_token = 0.002 and decode_s = 0.025, how long until a 100-token prompt's 10th output token?**

Prefill 100 × 2 ms = 0.2 s produces the first token; 9 more decode steps × 25 ms = 0.225 s. About 0.425 s in total.

**Q: [Interview] How did you test your scheduler without the real model?**

With a deterministic fake model runner that implements the same interface: next token = previous + 1, scripted EOS after n tokens, and configurable prefill/decode latency. Tests assert outcomes (tokens, finish reasons, order, what got batched) rather than call sequences, so they survive refactoring, and the fake's timing let us run the full HTTP stack and latency metrics before the model existed.

Needs: B-W2-D1 (Sequence methods)

Unblocks: B-W2-D3 (the engine loop runs against this fake), B-W5-D3 (swapped for A's real runner)

## B-W2-D3: The engine loop: add requests, step, abort

Week 2, day 3 · Must · learn 17 min, build 40 min

**Today's goal:** Build `LLMEngine` with a first-in, first-out scheduler: requests queue up, each `step()` runs one forward pass, and aborts work at any time.

### Before you start

- The fake runner is merged.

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
git switch -c b/w2d3-work
```

You should see:

```
Switched to a new branch 'b/w2d3-work'
```

### Step 1: Understand the idea (7 min)

**Three methods, one loop.**
- `add_request(request_id, prompt_token_ids, params)` creates a Sequence in WAITING and appends it to the waiting queue. Nothing runs yet.
- `step()` does exactly one forward pass: ask the scheduler what to run → call `runner.execute(...)` → append each new token → check whether anything finished → return a `RequestOutput` per sequence that ran.
- `abort(request_id)` marks a request FINISHED_ABORTED wherever it is. Its final output (with `finish_reason="abort"`) is emitted on the next `step()`, so callers only ever get outputs from `step()`.

**The FIFO scheduler, today.** At most one sequence runs at a time:

```
if nothing is running and the waiting queue isn't empty:
    seq = waiting.popleft(); seq.set_status(RUNNING)
    return SchedulerOutput([seq], is_prefill=True, num_batched_tokens=len(prompt))
if something is running:
    return SchedulerOutput([running], is_prefill=False, num_batched_tokens=1)
return None   # idle
```

The first step for a request is its prefill (all prompt tokens); after that every step is a decode of one token. That's the prefill/decode split from Week 1, made explicit in `SchedulerOutput.is_prefill`.

**Separation of concerns.** The scheduler decides; the engine executes and does the bookkeeping; the runner computes. Keeping them apart is what lets you replace the scheduler later (static → continuous → memory-aware → SLO-aware) without touching the rest. nano-vllm, today's reading, is organized the same way: `LLMEngine.step` calls `scheduler.schedule()`, runs the model, then `scheduler.postprocess()`.

**Timing stamps.** Record `first_token_time` when a sequence gets its first token and `finish_time` when it finishes (`time.monotonic()`). Track C computes TTFT and TPOT from these and from client-side times.

**Detokenization for now.** `RequestOutput.delta_text` needs text. Until real incremental detokenization (B-W3-D4), the engine takes a `detokenize: Callable[int, str]` and defaults to a stand-in like `lambda ids: "".join(f"<{i}>" for i in ids)`.

### Step 2: Read (10 min)

Read: [nano-vllm: llm_engine.py and scheduler.py](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/llm_engine.py#L43-L58) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `llm_engine.py` lines 43–58 (`add_request`, `step`, `is_finished`), then `scheduler.py` lines 8–31 (`Scheduler.__init__`, `is_finished`, `add`, the start of `schedule`) and 81–92 (`postprocess`).

Look for:

- How `step` is just three calls: schedule, run, postprocess.
- The two queues (`waiting`, `running`) as `deque`s.
- In `postprocess`: where the token is appended and when a sequence is finished and removed from `running`.

### Step 3: Write the code (22 min)

#### File 1 of 2 (new file): `folio/engine/engine.py`

The engine ties the scheduler and the model runner together.

**1. Imports** (lines 1–9)

```python
"""Folio's engine: one step() is one forward pass."""

from __future__ import annotations

import time
from collections.abc import Callable

from folio.engine.scheduler import FIFOScheduler
from folio.interfaces import ModelRunner, RequestOutput, SamplingParams, Sequence, SequenceStatus
```

- `Callable` types the optional detokenizer function.

**2. A placeholder detokenizer** (lines 12–14)

```python
def placeholder_detokenize(token_ids: list[int]) -> str:
    """Shows token ids as text until a real tokenizer is plugged in (Week 3)."""
    return "".join(f"<{i}>" for i in token_ids)
```

- Turns ids into text like `<12>` until Week 3 plugs in the real tokenizer.

**3. The engine's state** (lines 17–27)

```python
class LLMEngine:
    """Implements the Engine protocol: add requests, then call step() until done."""

    def __init__(
        self, runner: ModelRunner, detokenize: Callable[[list[int]], str] | None = None
    ) -> None:
        self.runner = runner
        self.detokenize = detokenize or placeholder_detokenize
        self.scheduler = FIFOScheduler()
        self.seqs: dict[str, Sequence] = {}
        self._aborted: list[Sequence] = []  # final outputs to report on the next step
```

- `seqs` maps request ids to sequences, so `abort("r2")` can find one.
- `_aborted` collects aborted requests whose final output hasn't been reported yet. The leading `_` means private: only the engine touches it.

**4. `add_request`** (lines 29–40)

```python
    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> None:
        seq = Sequence(request_id, prompt_token_ids=list(prompt_token_ids), sampling_params=params)
        if arrival_time is not None:
            seq.arrival_time = arrival_time
        self.seqs[request_id] = seq
        self.scheduler.add(seq)
```

- Creates the `Sequence`, optionally with a given arrival time (useful for replaying recorded traffic), registers it and queues it.

**5. `step`: one forward pass** (lines 42–63)

```python
    def step(self) -> list[RequestOutput]:
        """Run one forward pass and return one output per request that moved."""
        outputs = [self._final(seq, "abort") for seq in self._aborted]
        self._aborted.clear()
        sched = self.scheduler.schedule()
        if sched is None:
            return outputs
        tokens = self.runner.execute(sched)
        now = time.monotonic()
        for seq, token in zip(sched.seqs, tokens, strict=True):
            seq.append_token(token)
            if seq.first_token_time is None:
                seq.first_token_time = now
            text = self.detokenize([token])
            if seq.num_output_tokens >= seq.sampling_params.max_tokens:
                seq.set_status(SequenceStatus.FINISHED_LENGTH)
                seq.finish_time = now
                self.scheduler.finish(seq)
                outputs.append(RequestOutput(seq.request_id, [token], text, True, "length"))
            else:
                outputs.append(RequestOutput(seq.request_id, [token], text, False))
        return outputs
```

- First, report any aborts since the last step.
- Ask the scheduler what to run, run the model, and stamp the time once with `time.monotonic()`.
- `zip(..., strict=True)` pairs each sequence with its token, and raises if the counts differ: a runner bug.
- Each token is appended; the first one stamps `first_token_time` (Track C's TTFT). Reaching `max_tokens` finishes the request with reason `"length"`.

**6. `abort`** (lines 65–73)

```python
    def abort(self, request_id: str) -> None:
        """Cancel a request. Its final output arrives with the next step()."""
        seq = self.seqs.get(request_id)
        if seq is None or seq.is_finished:
            return
        seq.set_status(SequenceStatus.FINISHED_ABORTED)
        seq.finish_time = time.monotonic()
        self.scheduler.finish(seq)
        self._aborted.append(seq)
```

- Ignores unknown or already-finished requests (aborting twice is harmless). Otherwise it marks the request aborted, removes it from its queue, and reports it on the next step.

**7. `has_unfinished` and the final output** (lines 75–79)

```python
    def has_unfinished(self) -> bool:
        return bool(self._aborted) or any(not s.is_finished for s in self.seqs.values())

    def _final(self, seq: Sequence, reason: str) -> RequestOutput:
        return RequestOutput(seq.request_id, [], "", finished=True, finish_reason=reason)
```

- True while anything still needs a step, including unreported aborts.

#### File 2 of 2 (new file): `folio/engine/scheduler.py`

Decides which sequences run each step. Today the simplest possible policy: one at a time, in arrival order.

**1. Imports** (lines 1–7)

```python
"""Schedulers decide which sequences run in each engine step."""

from __future__ import annotations

from collections import deque

from folio.interfaces import SchedulerOutput, Sequence, SequenceStatus
```

- A `deque` (double-ended queue) removes from the front quickly, unlike a list.

**2. Two queues** (lines 10–15)

```python
class FIFOScheduler:
    """One request at a time, in arrival order. Week 3 replaces this with batching."""

    def __init__(self) -> None:
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
```

- `waiting` holds requests not started yet; `running` the one being generated.

**3. `add`** (lines 17–18)

```python
    def add(self, seq: Sequence) -> None:
        self.waiting.append(seq)
```

- New requests join the back of the queue.

**4. `schedule`: what runs this step** (lines 20–29)

```python
    def schedule(self) -> SchedulerOutput | None:
        """Decode the running sequence, or start (prefill) the next waiting one."""
        if self.running:
            return SchedulerOutput(self.running[:], is_prefill=False, num_batched_tokens=1)
        if self.waiting:
            seq = self.waiting.popleft()
            seq.set_status(SequenceStatus.RUNNING)
            self.running.append(seq)
            return SchedulerOutput([seq], is_prefill=True, num_batched_tokens=seq.num_tokens)
        return None
```

- If something is running, decode it: one new token, so `num_batched_tokens=1`. `self.running[:]` passes a copy of the list.
- Otherwise start the next waiting request: mark it RUNNING and prefill its whole prompt.
- `None` means there's nothing to do.

**5. `finish`** (lines 31–36)

```python
    def finish(self, seq: Sequence) -> None:
        """Forget a sequence that has finished or been aborted."""
        if seq in self.running:
            self.running.remove(seq)
        elif seq in self.waiting:
            self.waiting.remove(seq)
```

- Removes a finished or aborted sequence from whichever queue holds it.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_engine.py`

Runs the engine with the fake model and checks order, finishing and aborts.

**1. A helper** (lines 1–12)

```python
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import Engine, SamplingParams, SequenceStatus


def run_to_end(engine: LLMEngine, max_steps: int = 1000) -> list:
    outputs = []
    for _ in range(max_steps):
        if not engine.has_unfinished():
            break
        outputs += engine.step()
    return outputs
```

- `run_to_end` steps until nothing is left (with a safety limit, so a bug can't loop forever).

**2. It's an `Engine`** (lines 15–16)

```python
def test_engine_satisfies_protocol():
    assert isinstance(LLMEngine(FakeModelRunner()), Engine)
```

- The protocol from Week 1, checked with `isinstance`.

**3. One request, start to finish** (lines 19–29)

```python
def test_single_request():
    runner = FakeModelRunner()
    engine = LLMEngine(runner)
    engine.add_request("r", [10, 11], SamplingParams(max_tokens=3))
    outputs = run_to_end(engine)
    assert runner.history[0].is_prefill and not runner.history[1].is_prefill
    assert [o.new_token_ids[0] for o in outputs] == [12, 13, 14]
    assert outputs[-1].finished and outputs[-1].finish_reason == "length"
    assert not engine.has_unfinished()
    seq = engine.seqs["r"]
    assert seq.first_token_time is not None and seq.finish_time >= seq.first_token_time
```

- The first step is a prefill, the rest decodes; tokens 12, 13, 14; finishes with `length`; both timestamps set.

**4. First in, first out** (lines 32–37)

```python
def test_fifo_order():
    engine = LLMEngine(FakeModelRunner())
    for rid in ["r1", "r2", "r3"]:
        engine.add_request(rid, [1], SamplingParams(max_tokens=2))
    outputs = run_to_end(engine)
    assert [o.request_id for o in outputs] == ["r1", "r1", "r2", "r2", "r3", "r3"]
```

- Three requests run one after another: r1, r1, r2, r2, r3, r3.

**5. Aborting** (lines 40–61)

```python
def test_abort_waiting():
    runner = FakeModelRunner()
    engine = LLMEngine(runner)
    engine.add_request("r1", [1], SamplingParams(max_tokens=3))
    engine.add_request("r2", [1], SamplingParams(max_tokens=3))
    engine.step()  # r1 starts
    engine.abort("r2")
    outputs = engine.step()
    assert outputs[0].request_id == "r2" and outputs[0].finish_reason == "abort"
    run_to_end(engine)
    assert all(s.request_id != "r2" for sched in runner.history for s in sched.seqs)


def test_abort_running():
    engine = LLMEngine(FakeModelRunner())
    engine.add_request("r1", [1], SamplingParams(max_tokens=5))
    engine.add_request("r2", [1], SamplingParams(max_tokens=1))
    engine.step()
    engine.abort("r1")
    outputs = run_to_end(engine)
    assert [(o.request_id, o.finish_reason) for o in outputs] == [("r1", "abort"), ("r2", "length")]
    assert engine.seqs["r1"].status is SequenceStatus.FINISHED_ABORTED
```

- Aborting a waiting request reports it on the next step, and it never reaches the model (checked through `history`).
- Aborting the running request lets the next one start.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_engine.py -q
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

In `notes/b/W2D3.md`: trace three requests through five `step()` calls: what each call schedules and returns.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  folio/engine/engine.py
  folio/engine/scheduler.py
  notes/b/W2D3.md
  tests/engine/test_engine.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/scheduler.py notes/b/W2D3.md tests/engine/test_engine.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): add the engine loop with a FIFO scheduler and aborts"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w2d3-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): add the engine loop with a FIFO scheduler and aborts (B-W2-D3)" --body "Adds FIFOScheduler and LLMEngine (add_request, step, abort, has_unfinished) with TTFT/finish timestamps, tested with FakeModelRunner."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does one call to `step()` do?**

Asks the scheduler what to run, calls the model once, appends each new token, checks for finished sequences, and returns one RequestOutput per sequence that ran (plus any pending abort outputs).

**Q: Why is the scheduler a separate class from the engine?**

Folio swaps scheduling policies several times (FIFO → static → continuous → memory-aware → SLO-aware). With the decision logic isolated, each new policy is a new scheduler class; the engine's bookkeeping, the runner and the server stay untouched.

**Q: What breaks if abort sets the status but leaves the sequence in the running list?**

The next step decodes it again: `append_token` raises (not RUNNING), or tokens keep being generated and streamed after the client left, wasting compute and later its KV blocks.

**Q: With FIFO one-at-a-time, three requests each wanting 100 tokens and a 25 ms decode step: when does the third request get its first token?**

After the first two finish: about 2 × 100 steps × 25 ms = 5 s of waiting (plus prefills). Its TTFT is dominated by queueing, which is the problem batching fixes.

**Q: [Interview] Describe the core loop of an LLM serving engine.**

Requests are queued as sequences. Each engine step asks the scheduler which sequences to run (and whether it's a prefill or decode step), runs one forward pass for them, appends the sampled tokens, checks stop conditions (EOS, max tokens, stop strings), frees finished sequences' resources and emits incremental outputs. The scheduler policy is the part that changes between systems; the loop shape is the same.

Needs: B-W2-D2 (FakeModelRunner)

Unblocks: B-W2-D4 (stop conditions plug into step()), C-W3-D2 (the async bridge drives this engine)

## B-W2-D4: Stop conditions: end-of-sequence, max_tokens and stop strings

Week 2, day 4 · Must · learn 15 min, build 40 min

**Today's goal:** Stop requests for the right reason, and never stream text that turns out to be part of a stop string.

### Before you start

- The engine loop is merged.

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
git switch -c b/w2d4-work
```

You should see:

```
Switched to a new branch 'b/w2d4-work'
```

### Step 1: Understand the idea (7 min)

**Three ways to stop**, checked after every appended token, in this order:

1. **EOS:** the new token is 151645 (`<|im_end|>`) or 151643 (`<|endoftext|>`) → FINISHED_STOPPED, `finish_reason="stop"`. The EOS token itself is never shown to the user.
2. **max_tokens:** the request has produced `max_tokens` outputs → FINISHED_LENGTH, `"length"`.
3. **Stop strings:** the generated *text* contains one of `params.stop` (e.g. `"\nUser:"`) → FINISHED_STOPPED, `"stop"`. As in OpenAI's API, the stop string and anything after it are **not** returned.

**Why stop strings are tricky.** They're checked on text, but text arrives token by token. Suppose `stop = ["END"]` and the model emits tokens `" E"`, `"ND"`. After the first token you can't know yet whether `" E"` is the start of `"END"`. If you stream it immediately, the user sees text that should have been cut.

**The hold-back rule.** Keep the full generated text. After each token:
- if any stop string occurs in it, cut at the earliest occurrence, emit whatever before the cut hasn't been emitted yet, and finish;
- otherwise emit everything except the last `max(len(s) for s in stop) − 1` characters, which might be the start of a stop string. They're emitted later, or for good when the request finishes another way.

Worked example, stop = `["END"]` (hold back 2 characters):

| token | full text | emitted this step |
|---|---|---|
| `Hi` | `Hi` | (nothing yet: both characters are inside the 2-character hold-back) |
| ` there` | `Hi there` | `Hi the` |
| ` E` | `Hi there E` | `re` |
| `ND` | `Hi there END` | (stop found at index 9 → emit `" "` and finish) |

The user receives `Hi there ` and never sees `END`.

**Where it lives.** `folio/engine/stop.py` holds a small `StopChecker` per sequence that tracks the text and how much has been emitted. The engine calls it after `append_token` and uses its result for `delta_text`, the status and `finish_reason`.

### Step 2: Read (8 min)

Read: [nano-vllm: Scheduler.postprocess and LLMEngine.generate](https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/scheduler.py#L81-L92) by GeeeekExplorer (Xingkai Yu) on GitHub (code, checked 2026-11-29)

At commit bb823b3: `scheduler.py` lines 81–92 (`postprocess`: the EOS / max_tokens check) and `llm_engine.py` lines 60–90 (`generate`: how finished outputs are collected and decoded).

Look for:

- The single `if` that ends a sequence: EOS (unless `ignore_eos`) or `num_completion_tokens == max_tokens`.
- That nano-vllm has no stop strings at all. Note what Folio adds and why (OpenAI API compatibility).
- In `generate`: text is decoded once at the end, not streamed. Folio must stream, hence the hold-back rule.

### Step 3: Write the code (22 min)

#### File 1 of 2 (edit this file): `folio/engine/engine.py`

The engine creates a checker for every request and uses it in `step`.

**1. Import** (lines 9–9)

```python
from folio.engine.stop import StopChecker
```

- The new module.

**2. Statuses to API reasons** (lines 12–12)

```python
REASONS = {SequenceStatus.FINISHED_STOPPED: "stop", SequenceStatus.FINISHED_LENGTH: "length"}
```

- OpenAI's API says `"stop"` or `"length"`.

**3. One checker per request** (lines 31–31)

```python
        self._stops: dict[str, StopChecker] = {}
```

- Stored by request id.

**4. Created with the request** (lines 44–44)

```python
        self._stops[request_id] = StopChecker(params)
```

- Each request gets its own checker.

**5. Using it in `step`** (lines 60–85)

```python
            checker = self._stops[seq.request_id]
            text, finish = checker.update(token, self.detokenize([token]), seq.num_output_tokens)
            if finish is None:
                outputs.append(RequestOutput(seq.request_id, [token], text, False))
                continue
            seq.set_status(finish)
            seq.finish_time = now
            self.scheduler.finish(seq)
            outputs.append(RequestOutput(seq.request_id, [token], text, True, REASONS[finish]))
        return outputs

    def abort(self, request_id: str) -> None:
        """Cancel a request. Its final output arrives with the next step()."""
        seq = self.seqs.get(request_id)
        if seq is None or seq.is_finished:
            return
        seq.set_status(SequenceStatus.FINISHED_ABORTED)
        seq.finish_time = time.monotonic()
        self.scheduler.finish(seq)
        self._aborted.append(seq)

    def has_unfinished(self) -> bool:
        return bool(self._aborted) or any(not s.is_finished for s in self.seqs.values())

    def _final(self, seq: Sequence, reason: str) -> RequestOutput:
        return RequestOutput(seq.request_id, [], "", finished=True, finish_reason=reason)
```

- The checker decides what text to emit and whether to finish. If not finished, `continue` skips to the next sequence.
- When finished, the status changes, the time is stamped and the scheduler forgets the request.

#### File 2 of 2 (new file): `folio/engine/stop.py`

One `StopChecker` per request decides when to stop and which text is safe to show.

**1. End-of-sequence ids** (lines 1–7)

```python
"""When does a sequence stop, and how much of its text is safe to stream so far?"""

from __future__ import annotations

from folio.interfaces import SamplingParams, SequenceStatus

EOS_IDS = frozenset({151645, 151643})  # <|im_end|> and <|endoftext|>
```

- Qwen ends a reply with `<|im_end|>` (151645); `<|endoftext|>` (151643) also counts.

**2. The idea: hold back a little text** (lines 10–22)

```python
class StopChecker:
    """Feed it one token at a time. It returns the text that may be shown, and when to stop.

    With stop strings, the last (longest stop string - 1) characters are held back: they
    might be the start of a stop string, which must never reach the user.
    """

    def __init__(self, params: SamplingParams, eos_ids: frozenset[int] = EOS_IDS) -> None:
        self.params = params
        self.eos_ids = eos_ids
        self.text = ""  # all generated text so far (EOS excluded)
        self.emitted = 0  # how many characters of self.text were already returned
        self.hold = max((len(s) for s in params.stop), default=1) - 1
```

- Suppose the stop string is `END` and the model writes ` E`. That might become `END`, so ` E` can't be shown yet. The checker holds back the last (longest stop string − 1) characters: 2 for `END`.
- `text` is everything generated; `emitted` is how much of it was already returned.

**3. `update`: one token in, safe text out** (lines 24–36)

```python
    def update(
        self, token_id: int, token_text: str, num_output_tokens: int
    ) -> tuple[str, SequenceStatus | None]:
        """Returns (text to emit now, finish status or None if the sequence continues)."""
        if token_id in self.eos_ids:
            return self._flush(len(self.text)), SequenceStatus.FINISHED_STOPPED
        self.text += token_text
        found = [i for i in (self.text.find(s) for s in self.params.stop) if i != -1]
        if found:
            return self._flush(min(found)), SequenceStatus.FINISHED_STOPPED
        if num_output_tokens >= self.params.max_tokens:
            return self._flush(len(self.text)), SequenceStatus.FINISHED_LENGTH
        return self._flush(max(self.emitted, len(self.text) - self.hold)), None
```

- End-of-sequence: show everything held back and stop.
- Otherwise add the token's text and look for each stop string. `find` returns −1 when it's absent. If found, show only the text before it, and stop.
- Reaching `max_tokens` shows everything and stops with `FINISHED_LENGTH`.
- Otherwise show all but the held-back characters.

**4. `_flush`** (lines 38–42)

```python
    def _flush(self, upto: int) -> str:
        """Return the not-yet-emitted text up to character `upto`, and remember it was sent."""
        out = self.text[self.emitted : upto]
        self.emitted = max(self.emitted, upto)
        return out
```

- Returns the text between what was already shown and `upto`, then remembers the new position. `text[a : b]` is a slice.

### Step 4: Test it (12 min)

#### File 1 of 1 (new file): `tests/engine/test_stop.py`

The worked example, each way of finishing, and the engine end to end.

**1. A helper** (lines 1–12)

```python
from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.stop import StopChecker
from folio.interfaces import SamplingParams
from folio.interfaces import SequenceStatus as S

EOS = 151645


def feed(checker: StopChecker, texts: list[str]):
    """Feed ordinary tokens (id 1) with these texts; return every (emitted, status)."""
    return [checker.update(1, t, n) for n, t in enumerate(texts, start=1)]
```

- `feed` sends ordinary tokens with given texts and collects the results.

**2. The worked example** (lines 15–18)

```python
def test_worked_example():
    results = feed(StopChecker(SamplingParams(stop=("END",))), ["Hi", " there", " E", "ND"])
    assert [text for text, _ in results] == ["", "Hi the", "re", " "]
    assert results[-1][1] is S.FINISHED_STOPPED
```

- "Hi" → nothing yet (held back); " there" → "Hi the"; " E" → "re"; "ND" completes `END` → only " " before it, then stop.

**3. Every ending flushes held text** (lines 21–33)

```python
def test_eos_flushes_held_text():
    checker = StopChecker(SamplingParams(stop=("END",)))
    assert checker.update(1, "Hi", 1) == ("", None)
    assert checker.update(EOS, "", 2) == ("Hi", S.FINISHED_STOPPED)


def test_length_flushes_held_text():
    checker = StopChecker(SamplingParams(max_tokens=2, stop=("END",)))
    assert feed(checker, ["a", "bc"]) == [("", None), ("abc", S.FINISHED_LENGTH)]


def test_no_stop_strings_streams_immediately():
    assert feed(StopChecker(SamplingParams()), ["x", "y"]) == [("x", None), ("y", None)]
```

- End-of-sequence and `max_tokens` both release what was held; with no stop strings, nothing is held.

**4. Through the engine** (lines 36–45)

```python
def test_engine_reports_reasons():
    engine = LLMEngine(FakeModelRunner(eos_after={"eos": 2}))
    engine.add_request("eos", [1], SamplingParams(max_tokens=10))
    engine.add_request("len", [1], SamplingParams(max_tokens=3))
    outputs = []
    while engine.has_unfinished():
        outputs += engine.step()
    finals = {o.request_id: o.finish_reason for o in outputs if o.finished}
    assert finals == {"eos": "stop", "len": "length"}
    assert engine.seqs["eos"].num_output_tokens == 2
```

- One request ends by EOS (`stop`) after 2 tokens, another by length after 3.

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_stop.py -q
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

In `notes/b/W2D4.md`: work through the `END` example by hand, showing `text`, `emitted` and the returned text after each token.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Changes not staged for commit:
  modified:   folio/engine/engine.py
Untracked files:
  folio/engine/stop.py
  notes/b/W2D4.md
  tests/engine/test_stop.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add folio/engine/engine.py folio/engine/stop.py notes/b/W2D4.md tests/engine/test_stop.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "feat(engine): stop on EOS, max_tokens and stop strings"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w2d4-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "feat(engine): stop on EOS, max_tokens and stop strings (B-W2-D4)" --body "Adds StopChecker (EOS, max_tokens, stop strings with hold-back) and uses it in LLMEngine.step; finish reasons are 'stop' and 'length'."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: Which finish_reason does each stop condition produce?**

EOS → "stop"; a stop string → "stop"; max_tokens → "length". An abort → "abort".

**Q: Why hold back the last (longest stop − 1) characters instead of streaming every token immediately?**

A stop string can arrive split across tokens. If the start of it has already been streamed, it can't be taken back, and the user would see text that should have been cut. Holding back just enough characters guarantees the stop string never leaks.

**Q: What breaks if stop strings are searched for only in the newest token's text?**

Any stop string spanning two tokens (" E" + "ND") is never detected, so generation continues past it and the stop text is streamed to the user.

**Q: stop = ["\n\nUser:"] (7 characters). How many characters are held back while generating?**

6 (7 − 1).

**Q: [Interview] How would you implement stop sequences in a streaming LLM server?**

Track the full generated text per request. After each token, search the whole text for the earliest occurrence of any stop string. If found, truncate there, send the remaining unsent prefix and finish with reason "stop". Otherwise send everything except a tail of (longest stop length − 1) characters, which might be the beginning of a stop string; release it later or when the request ends another way. EOS tokens are excluded from the text and max-token limits end with reason "length".

Needs: B-W2-D3 (engine step loop)

Unblocks: C-W2-D3 (finish_reason values streamed by the server), B-W2-D5 (tested as part of the state-transition table)

## B-W2-D5: Testing every lifecycle path with one table

Week 2, day 5 · Must · learn 15 min, build 40 min

**Today's goal:** Describe seven request scenarios as data and run them all through one test, checking the engine's rules after every step.

### Before you start

- Stop conditions are merged.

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
git switch -c b/w2d5-work
```

You should see:

```
Switched to a new branch 'b/w2d5-work'
```

### Step 1: Understand the idea (7 min)

**Tables beat copy-paste.** Engine behaviour is a state machine: a request moves WAITING → RUNNING → FINISHED_* (or gets aborted, later preempted). The natural way to test it is a table: *given this request and this event, expect these outputs and this final state*. `@pytest.mark.parametrize` turns each row into its own test case with its own name in the report, so a failure says exactly which scenario broke.

```python
@pytest.mark.parametrize("scenario", SCENARIOS, ids=lambda s: s.name)
def test_lifecycle(scenario): ...
```

**What a scenario holds:** the prompt and `SamplingParams`, the fake's script (e.g. EOS after 2 tokens), optional events (abort request *r* after step *k*), and the expected result: number of output tokens, final status, `finish_reason`, and the order in which requests were served.

**The scenarios that matter:**

| name | setup | expected |
|---|---|---|
| length | max_tokens 3 | 3 tokens, FINISHED_LENGTH, "length" |
| eos | EOS after 2 | 1 visible token + EOS, FINISHED_STOPPED |
| stop-string | stop at a scripted string | text cut before it, "stop" |
| max-tokens-1 | max_tokens 1 | finishes on its prefill step |
| abort-waiting | abort before it starts | 0 tokens, never in runner history |
| abort-running | abort after 1 token | 1 token, FINISHED_ABORTED |
| fifo-3 | three requests | served in arrival order |

**Invariants: true at every step**, checked by a helper after each `step()`:
- at most one sequence is RUNNING (today's FIFO rule; this changes in Week 3);
- a finished sequence never appears in a later `SchedulerOutput`;
- every request produces exactly one output with `finished=True`.

Invariant checks catch bugs that scenario tests miss, because they run on every step of every scenario. In Week 7, the most important invariant becomes "memory never exceeds the cap".

**The milestone test.** Twenty requests with random prompt lengths and max_tokens (fixed seed) all finish, each with the right number of tokens, in FIFO order.

### Step 2: Read (8 min)

Read: [How to parametrize fixtures and test functions](https://docs.pytest.org/en/stable/how-to/parametrize.html) by pytest documentation (docs, checked 2026-11-29)

Section "@pytest.mark.parametrize: parametrizing test functions" (to the start of "Basic pytest_generate_tests example").

Look for:

- The basic decorator form and how each tuple becomes a test case.
- `ids=` for readable test names.
- Marking individual cases with `pytest.param(..., marks=...)`.
- Stacking decorators to get all combinations.

### Step 3: Write the code (24 min)

#### File 1 of 2 (new file): `tests/engine/helpers.py`

Helpers every engine test can import.

**1. Imports** (lines 1–8)

```python
"""Shared test helpers: run an engine to completion and check what must always be true."""

from __future__ import annotations

from collections.abc import Callable

from folio.engine.engine import LLMEngine
from folio.interfaces import RequestOutput, SequenceStatus
```

- `Callable` types the optional callback.

**2. `drain`: run until done** (lines 11–24)

```python
def drain(
    engine: LLMEngine,
    max_steps: int = 10_000,
    on_step: Callable[[int, LLMEngine], None] | None = None,
) -> list[RequestOutput]:
    """Call step() until no work is left. on_step(i, engine) runs before step i (from 0)."""
    outputs: list[RequestOutput] = []
    for i in range(max_steps):
        if on_step:
            on_step(i, engine)
        if not engine.has_unfinished():
            return outputs
        outputs += engine.step()
    raise AssertionError(f"engine still busy after {max_steps} steps")
```

- Calls `step()` until there's no work, collecting outputs. `on_step` lets a test act between steps, such as aborting at step 2.
- If the engine is still busy after 10,000 steps, something is stuck: the test fails instead of hanging.

**3. `check_invariants`: rules that must always hold** (lines 27–36)

```python
def check_invariants(engine: LLMEngine, outputs: list[RequestOutput]) -> None:
    """Rules that must hold after every step."""
    running = [s for s in engine.seqs.values() if s.status is SequenceStatus.RUNNING]
    assert len(running) <= 1, "the FIFO scheduler runs one request at a time"
    finals = [o.request_id for o in outputs if o.finished]
    assert len(finals) == len(set(finals)), "a request finished twice"
    for rid in finals:
        assert engine.seqs[rid].is_finished, f"{rid} reported finished but isn't"
    queued = [*engine.scheduler.waiting, *engine.scheduler.running]
    assert not any(s.is_finished for s in queued), "a finished request is still queued"
```

- An **invariant** is something true after every step, whatever happens. Checking them constantly catches bugs no single scenario would.
- At most one running request (it's the FIFO scheduler), no request finishes twice, a reported finish really is finished, and nothing finished is still queued.

#### File 2 of 2 (new file): `tests/engine/test_lifecycle.py`

Seven scenarios in a table, one test that runs them all, and a randomized test with 20 requests.

**1. Imports** (lines 1–10)

```python
import random
from dataclasses import dataclass

import pytest
from helpers import check_invariants, drain

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import SamplingParams
from folio.interfaces import SequenceStatus as S
```

- `from helpers import ...` works because pytest puts the test's own folder on the import path.

**2. A scenario is data** (lines 13–22)

```python
@dataclass
class Scenario:
    name: str
    prompt: list[int]
    params: SamplingParams
    eos_after: int | None = None
    abort_at_step: int | None = None
    expect_tokens: int = 0
    expect_status: S = S.FINISHED_LENGTH
    expect_reason: str = "length"
```

- Each `Scenario` says what to send and what to expect. Adding a case is one line.

**3. The seven scenarios** (lines 25–38)

```python
ABORT = {"expect_status": S.FINISHED_ABORTED, "expect_reason": "abort"}
STOP = {"expect_status": S.FINISHED_STOPPED, "expect_reason": "stop"}
SCENARIOS = [
    Scenario("length", [10, 11], SamplingParams(max_tokens=3), expect_tokens=3),
    Scenario("max-tokens-1", [10], SamplingParams(max_tokens=1), expect_tokens=1),
    Scenario("eos", [10], SamplingParams(max_tokens=10), eos_after=2, expect_tokens=2, **STOP),
    Scenario(
        "eos-first", [10], SamplingParams(max_tokens=10), eos_after=1, expect_tokens=1, **STOP
    ),
    Scenario("abort-waiting", [10], SamplingParams(), abort_at_step=0, expect_tokens=0, **ABORT),
    Scenario("abort-running", [10], SamplingParams(), abort_at_step=2, expect_tokens=2, **ABORT),
    # The fake emits 11, 12, 13, ... and the placeholder detokenizer shows them as "<11>" ...
    Scenario("stop-string", [10], SamplingParams(stop=("<13>",)), expect_tokens=3, **STOP),
]
```

- `**STOP` unpacks a dict of shared expectations into the call.
- Covered: normal length, `max_tokens=1`, end-of-sequence after 2 and after 1 token, aborting before the start and mid-way, and a stop string (the placeholder detokenizer shows token 13 as `<13>`).

**4. One test runs them all** (lines 41–58)

```python
@pytest.mark.parametrize("sc", SCENARIOS, ids=lambda s: s.name)
def test_lifecycle(sc: Scenario):
    runner = FakeModelRunner(eos_after={"r": sc.eos_after} if sc.eos_after else None)
    engine = LLMEngine(runner)
    engine.add_request("r", sc.prompt, sc.params)
    seen = []

    def on_step(i: int, eng: LLMEngine) -> None:
        if i == sc.abort_at_step:
            eng.abort("r")

    outputs = drain(engine, on_step=on_step)
    seen += outputs
    check_invariants(engine, seen)
    seq = engine.seqs["r"]
    assert seq.num_output_tokens == sc.expect_tokens
    assert seq.status is sc.expect_status
    assert outputs[-1].finished and outputs[-1].finish_reason == sc.expect_reason
```

- `on_step` aborts at the scenario's step. After draining, the invariants, token count, status and finish reason are checked.

**5. Twenty random requests** (lines 61–74)

```python
def test_twenty_requests():
    rng = random.Random(0)
    engine = LLMEngine(FakeModelRunner(vocab_size=1000))
    order, outputs = [], []
    for i in range(20):
        prompt = [rng.randrange(1000) for _ in range(rng.randint(1, 50))]
        engine.add_request(f"r{i}", prompt, SamplingParams(max_tokens=rng.randint(1, 20)))
        order.append(f"r{i}")
    while engine.has_unfinished():
        outputs += engine.step()
        check_invariants(engine, outputs)
    for seq in engine.seqs.values():
        assert seq.num_output_tokens == seq.sampling_params.max_tokens
    assert [o.request_id for o in outputs if o.finished] == order
```

- `random.Random(0)` gives the same "random" requests every run. Checks invariants after every step, that each request produced exactly `max_tokens`, and that they finished in arrival order.

### Step 4: Test it (10 min)

**1. Run today's tests**

Runs only today's tests.

```bash
pytest tests/engine/test_lifecycle.py -q
```

You should see:

```
8 passed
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

In `notes/b/W2D5.md`: one invariant of your own you'd add, and the bug it would catch.

**2. Check what changed**

Lists what you changed. New folders show as one line ending in `/`.

```bash
git status
```

You should see:

```
Untracked files:
  notes/b/W2D5.md
  tests/engine/helpers.py
  tests/engine/test_lifecycle.py
```

**3. Stage the files**

Tells Git which files go into the next commit.

```bash
git add notes/b/W2D5.md tests/engine/helpers.py tests/engine/test_lifecycle.py
```

**4. Commit**

Saves a snapshot with a message in the team's commit style: the kind of change, the area, then what it does.

```bash
git commit -m "test(engine): parametrized lifecycle scenarios with invariant checks"
```

**5. Push**

Uploads your branch to GitHub. `-u` links it, so later pushes on this branch need only `git push`.

```bash
git push -u origin b/w2d5-work
```

**6. Open the pull request**

Opens a PR into `main`. GitHub asks your reviewer (Developer C) automatically from CODEOWNERS, and CI starts.

```bash
gh pr create --title "test(engine): parametrized lifecycle scenarios with invariant checks (B-W2-D5)" --body "Adds drain/check_invariants helpers and a parametrized table of seven lifecycle scenarios plus a seeded 20-request test."
```

You should see:

```
https://github.com/sdukea/folio/pull/<number>
```

When CI is green and your reviewer approves, click **Squash and merge** on the PR page.

### Step 6: Check yourself

**Q: What does `ids=lambda s: s.name` change?**

Each parametrized case is reported with the scenario's name (e.g. `test_lifecycle[abort-running]`) instead of an index, so failures are self-explanatory.

**Q: Why check invariants after every step rather than only asserting the final result?**

Many bugs are transient: two sequences running at once for a single step, or a finished sequence scheduled once more, can still end in the right final state. Checking at every step catches them where they happen.

**Q: Which invariant would catch the abort bug where a sequence stays in the running list?**

"A finished sequence never appears in a later SchedulerOutput": the aborted (FINISHED_ABORTED) sequence would be scheduled again on the next step.

**Q: Add a scenario for "EOS on the very first token". What do you expect?**

eos_after = 1: zero visible text, one output token (the EOS) counted, FINISHED_STOPPED, finish_reason "stop".

**Q: [Interview] How do you test a stateful system like a request scheduler?**

Model it as a state machine and test it with a table of named scenarios (setup, events, expected final state and outputs) using parametrized tests, plus invariants checked after every step (e.g. finished requests are never rescheduled, resource accounting never goes negative). Later, property-based tests generate random request mixes and check the same invariants.

Needs: B-W2-D4 (stop conditions)

Unblocks: B-W2-D6 (Week 2 milestone: the fake engine serves many requests correctly)

## B-W2-D6: Integration: merge the week, demo the stream, tag v0.2

Week 2, day 6 · Must · learn 10 min, build 50 min

**Today's goal:** Merge every Week 2 PR, run everything together on `main`, and teach your week to the team.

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

### Step 5: Check yourself

**Q: Why can all three tracks finish Week 2 without depending on each other?**

Each builds against a fake that implements the shared protocol: B against FakeModelRunner (ModelRunner), C against FakeEngine (EngineClient), and A against HF's reference modules.

**Q: Why is a `feat(engine): …` commit message more useful than "update stuff"?**

The type and scope say what changed and where at a glance, make the history searchable, and let release notes be generated per type. With squash-merges, the PR title becomes that message, so it matters even more.

**Q: What breaks at integration if C's FakeEngine yields a different RequestOutput shape than B's engine will?**

The server code works against the fake but fails with the real engine (missing fields, different finish_reason values). Both must follow `interfaces.py` exactly; reviewing each other's fakes against it today prevents that.

**Q: Which Week 3 day first connects two tracks for real?**

C-W3-D3: the server is wired to A's real (no-cache) model through the async bridge.

Needs: A-W2-D5 (attention core), B-W2-D5 (lifecycle tests), C-W2-D5 (SDK tests)

Unblocks: B-W3-D1 (Week 3 starts from v0.2)
