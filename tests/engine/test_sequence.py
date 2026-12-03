import pytest

from folio.interfaces import ALLOWED_TRANSITIONS, InvalidTransition, SamplingParams, Sequence
from folio.interfaces import SequenceStatus as S


def make_seq(prompt=(1, 2, 3)) -> Sequence:
    return Sequence("r0", prompt_token_ids=list(prompt), sampling_params=SamplingParams())


LEGAL = [(src, dst) for src, dsts in ALLOWED_TRANSITIONS.items() for dst in dsts]


def test_eight_legal_moves():
    assert len(LEGAL) == 8


@pytest.mark.parametrize("src,dst", LEGAL, ids=lambda s: s.name)
def test_legal_transitions(src, dst):
    seq = make_seq()
    seq.status = src  # test setup only: jump straight to `src`
    seq.set_status(dst)
    assert seq.status is dst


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
