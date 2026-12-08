"""The contract every ModelRunner must keep. The engine relies on each rule.

Add a runner to RUNNERS and every test here runs against it.
"""

from collections.abc import Callable

import pytest

from folio.engine.fake_runner import FakeModelRunner
from folio.interfaces import ModelRunner, SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.config import tiny_config
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import BatchedRunner, CachedRunner, NoCacheRunner, PagedRunner

VOCAB = tiny_config().vocab_size


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


RUNNERS: dict[str, Callable[[], ModelRunner]] = {
    "fake": lambda: FakeModelRunner(vocab_size=VOCAB),
    "nocache": lambda: NoCacheRunner(tiny_model()),
    "cached": lambda: CachedRunner(tiny_model()),
    "batched": lambda: BatchedRunner(tiny_model()),
    "paged": lambda: PagedRunner(tiny_model(), num_blocks=64, seed=0),
}


@pytest.fixture(params=sorted(RUNNERS))
def make_runner(request) -> Callable[[], ModelRunner]:
    """Each test runs once per runner. Calling the factory twice gives identical runners
    (the tiny model's random weights are seeded)."""
    return RUNNERS[request.param]


def make_seq(rid: str, prompt: list[int], max_tokens: int = 8) -> Sequence:
    params = SamplingParams(temperature=0, max_tokens=max_tokens)
    seq = Sequence(rid, prompt_token_ids=list(prompt), sampling_params=params)
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def step(runner: ModelRunner, seqs: list[Sequence], prefill: bool) -> list[int]:
    """One execute() call, appending each returned token to its sequence like the engine does."""
    tokens = sum(s.num_tokens for s in seqs) if prefill else len(seqs)
    out = runner.execute(SchedulerOutput(seqs, is_prefill=prefill, num_batched_tokens=tokens))
    for seq, token in zip(seqs, out, strict=True):
        seq.append_token(token)
    return out


def run_sequences(
    runner: ModelRunner,
    prompts: list[list[int]],
    max_tokens: int,
    join_at: dict[int, int] | None = None,
) -> list[list[int]]:
    """Generate max_tokens for every prompt. join_at maps a prompt index to the step it joins."""
    join_at = join_at or {}
    seqs = [make_seq(f"s{i}", p, max_tokens) for i, p in enumerate(prompts)]
    active: list[Sequence] = []
    for t in range(max_tokens + max(join_at.values(), default=0)):
        newcomers = [s for i, s in enumerate(seqs) if join_at.get(i, 0) == t]
        if newcomers:
            step(runner, newcomers, prefill=True)
            active += newcomers
        decoding = [s for s in active if s not in newcomers and s.num_output_tokens < max_tokens]
        if decoding:
            step(runner, decoding, prefill=False)
    return [s.output_token_ids for s in seqs]


def test_one_token_per_sequence(make_runner):
    out = step(make_runner(), [make_seq("a", [1, 2, 3]), make_seq("b", [4])], prefill=True)
    assert len(out) == 2 and all(0 <= t < VOCAB for t in out)


def test_prefill_then_decode(make_runner):
    (tokens,) = run_sequences(make_runner(), [[1, 2, 3]], max_tokens=6)
    assert len(tokens) == 6


def test_staggered_join(make_runner):
    outs = run_sequences(make_runner(), [[1, 2], [3, 4, 5], [6]], max_tokens=5, join_at={2: 3})
    assert [len(o) for o in outs] == [5, 5, 5]


def test_batch_independence(make_runner):
    alone = run_sequences(make_runner(), [[7, 8, 9]], max_tokens=6)[0]
    together = run_sequences(make_runner(), [[1, 2], [7, 8, 9], [3]], max_tokens=6)[1]
    assert alone == together  # a sequence's tokens don't depend on its neighbours


def test_real_runners_agree():
    model = tiny_model()
    prompts = [[1, 2, 3], [4, 5], [6, 7, 8, 9]]
    assert run_sequences(NoCacheRunner(model), prompts, 6) == run_sequences(
        CachedRunner(model), prompts, 6
    )
