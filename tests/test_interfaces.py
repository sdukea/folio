import dataclasses

import pytest

from folio.interfaces import (
    ModelRunner,
    RequestOutput,
    SamplingParams,
    SchedulerOutput,
    Sequence,
    SequenceStatus,
)


def test_sampling_defaults():
    p = SamplingParams()
    assert (p.temperature, p.top_p, p.top_k, p.max_tokens) == (1.0, 1.0, -1, 256)
    assert not p.is_greedy
    assert SamplingParams(temperature=0).is_greedy


@pytest.mark.parametrize(
    "bad",
    [
        {"temperature": -0.1},
        {"top_p": 0},
        {"top_p": 1.5},
        {"top_k": 0},
        {"top_k": -2},
        {"max_tokens": 0},
    ],
)
def test_sampling_validation(bad):
    with pytest.raises(ValueError):
        SamplingParams(**bad)


def test_sampling_params_are_frozen():
    p = SamplingParams()
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.temperature = 0.5


def test_status_finished():
    finished = {s for s in SequenceStatus if s.is_finished}
    assert finished == {
        SequenceStatus.FINISHED_STOPPED,
        SequenceStatus.FINISHED_LENGTH,
        SequenceStatus.FINISHED_ABORTED,
    }


def make_seq(request_id: str = "r") -> Sequence:
    return Sequence(request_id, prompt_token_ids=[1, 2], sampling_params=SamplingParams())


def test_sequence_defaults():
    s = make_seq()
    assert s.status is SequenceStatus.WAITING
    assert s.output_token_ids == [] and s.block_table == []
    assert s.first_token_time is None
    assert s.num_tokens == 2


def test_default_lists_are_independent():
    a, b = make_seq("a"), make_seq("b")
    a.output_token_ids.append(7)
    assert b.output_token_ids == []
    assert a.num_tokens == 3


def test_arrival_time_monotonic():
    first, second = make_seq("1"), make_seq("2")
    assert second.arrival_time >= first.arrival_time


class DummyRunner:
    def execute(self, sched: SchedulerOutput) -> list[int]:
        return [0 for _ in sched.seqs]


class NotARunner:
    def run(self, sched: SchedulerOutput) -> list[int]:
        return []


def test_model_runner_protocol():
    assert isinstance(DummyRunner(), ModelRunner)
    assert not isinstance(NotARunner(), ModelRunner)
    sched = SchedulerOutput(seqs=[make_seq()], is_prefill=True, num_batched_tokens=2)
    assert DummyRunner().execute(sched) == [0]


def test_request_output_defaults():
    out = RequestOutput("r", new_token_ids=[5], delta_text="hi", finished=False)
    assert out.finish_reason is None
