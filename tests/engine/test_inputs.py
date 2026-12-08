from helpers import check_step

from folio.engine.engine import LLMEngine
from folio.engine.fake_runner import FakeModelRunner
from folio.engine.inputs import make_inputs
from folio.engine.scheduler import StaticBatchScheduler
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams())
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def test_prefill_inputs():
    a, b = running("a", [1, 2, 3]), running("b", [4, 5])
    inputs = make_inputs(SchedulerOutput([a, b], is_prefill=True, num_batched_tokens=5))
    assert inputs.input_ids == [1, 2, 3, 4, 5]
    assert inputs.positions == [0, 1, 2, 0, 1]
    assert inputs.query_lens == [3, 2] and inputs.seq_lens == [3, 2]


def test_decode_inputs():
    a, b = running("a", [1, 2, 3]), running("b", [4, 5])
    a.append_token(7)
    b.append_token(9)
    inputs = make_inputs(SchedulerOutput([a, b], is_prefill=False, num_batched_tokens=2))
    assert inputs.input_ids == [7, 9]
    assert inputs.positions == [3, 2]  # the newest token's position in its own sequence
    assert inputs.seq_lens == [4, 3] and inputs.query_lens == [1, 1]


def test_token_budget():
    runner = FakeModelRunner()
    engine = LLMEngine(runner, scheduler=StaticBatchScheduler(4, max_num_batched_tokens=6))
    for i, n in enumerate([4, 3, 2]):
        engine.add_request(f"r{i}", list(range(1, n + 1)), SamplingParams(max_tokens=1))
    engine.step()
    assert [s.request_id for s in runner.history[0].seqs] == ["r0"]  # 4 + 3 > 6
    engine.step()
    assert [s.request_id for s in runner.history[1].seqs] == ["r1", "r2"]  # 3 + 2 fits


class CheckingRunner(FakeModelRunner):
    """Checks every step's inputs before producing tokens, exactly as the model would see them."""

    def execute(self, sched):
        check_step(sched)
        return super().execute(sched)


def test_step_invariants():
    runner = CheckingRunner()
    engine = LLMEngine(runner, scheduler=StaticBatchScheduler(4))
    for i, m in enumerate([3, 5, 2, 4, 6, 1]):
        engine.add_request(f"r{i}", list(range(1, i + 3)), SamplingParams(max_tokens=m))
    while engine.has_unfinished():
        engine.step()
    assert len(runner.history) == 5 + 6  # group 1 lasts 5 steps, group 2 lasts 6
