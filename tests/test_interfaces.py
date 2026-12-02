import dataclasses

import pytest

from folio.interfaces import SamplingParams, SequenceStatus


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
