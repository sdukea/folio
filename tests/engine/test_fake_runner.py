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
