import pytest

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.policy import FCFS, SJF, make_policy
from folio.engine.scheduler import ContinuousScheduler
from folio.interfaces import SamplingParams, Sequence, SequenceStatus


def seq(rid: str, prompt_len: int, arrival: float) -> Sequence:
    s = Sequence(rid, prompt_token_ids=[1] * prompt_len, sampling_params=SamplingParams())
    s.arrival_time = arrival
    return s


def ids(seqs) -> list[str]:
    return [s.request_id for s in seqs]


def test_fcfs_keeps_arrival_order():
    queue = [seq("long", 300, 0.0), seq("short", 10, 1.0)]
    assert ids(FCFS().order(queue, now=2.0)) == ["long", "short"]


def test_sjf_shortest_first():
    queue = [seq("long", 300, 0.0), seq("short", 10, 0.0), seq("mid", 50, 0.0)]
    assert ids(SJF(aging_tokens_per_s=0).order(queue, now=0.0)) == ["short", "mid", "long"]


def test_sjf_aging_example():
    # 2,000 tokens after 19.5 s at 100 tokens/s ranks like a 50-token newcomer: 2000 - 1950 = 50
    old, new = seq("old", 2_000, 0.0), seq("new", 50, 19.5)
    sjf = SJF(aging_tokens_per_s=100)
    assert sjf.priority(old, now=19.5) == sjf.priority(new, now=19.5) == 50
    later = seq("later", 50, 20.0)  # half a second later, a 50-token newcomer comes second
    assert ids(sjf.order([later, old], now=20.0)) == ["old", "later"]


def test_preempted_go_first():
    victim = seq("victim", 500, 5.0)
    victim.set_status(SequenceStatus.RUNNING)
    victim.set_status(SequenceStatus.PREEMPTED)
    queue = [victim, seq("short", 5, 6.0)]
    assert ids(SJF().order(queue, now=6.0)) == ["victim", "short"]


def test_make_policy():
    assert isinstance(make_policy("fcfs"), FCFS)
    assert make_policy("sjf", 7.0).aging_tokens_per_s == 7.0
    with pytest.raises(ValueError, match="queue policy"):
        make_policy("lifo")
    with pytest.raises(ValueError):
        SJF(aging_tokens_per_s=-1)


class Clock:
    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t


def engine_with(policy, clock: Clock) -> LLMEngine:
    scheduler = ContinuousScheduler(max_num_seqs=1, queue_policy=policy)
    return LLMEngine(FakeModelRunner(vocab_size=256), scheduler=scheduler, clock=clock)


def admission_order(engine: LLMEngine, clock: Clock, max_steps: int = 1_000) -> list[str]:
    order: list[str] = []
    while engine.has_unfinished() and max_steps:
        engine.step()
        clock.t += 1.0
        max_steps -= 1
        order += [r for r in engine.timeline[-1].request_ids if r not in order]
    return order


@pytest.mark.parametrize(
    "policy, expected",
    [(FCFS(), ["long", "short", "mid"]), (SJF(0), ["short", "mid", "long"])],
)
def test_engine_admission_order(policy, expected):
    clock = Clock()
    engine = engine_with(policy, clock)
    for rid, n in [("long", 300), ("short", 10), ("mid", 50)]:  # all waiting before step 1
        engine.add_request(rid, [1] * n, SamplingParams(max_tokens=2))
    assert admission_order(engine, clock) == expected


def starts_within(aging: float, steps: int) -> bool:
    """A long prompt waits while a short request arrives every second: does it start?"""
    clock = Clock()
    engine = engine_with(SJF(aging), clock)
    engine.add_request("long", [1] * 300, SamplingParams(max_tokens=2))
    engine.add_request("s0", [1] * 10, SamplingParams(max_tokens=2))
    for i in range(1, steps):
        engine.add_request(f"s{i}", [1] * 10, SamplingParams(max_tokens=2))
        engine.step()
        clock.t += 1.0
        if engine.seqs["long"].status is not SequenceStatus.WAITING:
            return True
    return False


def test_aging_prevents_starvation():
    assert starts_within(aging=100, steps=30)
    assert not starts_within(aging=0, steps=30)  # pure SJF: the long prompt starves
