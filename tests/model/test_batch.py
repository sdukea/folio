import random

from folio.engine.inputs import make_inputs
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams())
    seq.set_status(SequenceStatus.RUNNING)
    return seq


def test_prefill_packing():
    a, b = running("a", [5, 6, 7]), running("b", [8, 9])
    batch = build_packed_batch(SchedulerOutput([a, b], is_prefill=True, num_batched_tokens=5))
    assert batch.input_ids.tolist() == [5, 6, 7, 8, 9]
    assert batch.positions.tolist() == [0, 1, 2, 0, 1]
    assert batch.meta.cu_query_lens.tolist() == [0, 3, 5]
    assert batch.last_token_index.tolist() == [2, 4]


def test_decode_packing():
    a, b = running("a", [5, 6, 7]), running("b", [8, 9])
    a.append_token(11)
    b.append_token(12)
    batch = build_packed_batch(SchedulerOutput([a, b], is_prefill=False, num_batched_tokens=2))
    assert batch.input_ids.tolist() == [11, 12]
    assert batch.positions.tolist() == [3, 2]
    assert batch.meta.cu_query_lens.tolist() == [0, 1, 2]
    assert batch.meta.seq_lens.tolist() == [4, 3]


def test_matches_make_inputs():
    rng = random.Random(0)
    seqs = [
        running(f"r{i}", [rng.randrange(100) for _ in range(rng.randint(1, 9))]) for i in range(5)
    ]
    sched = SchedulerOutput(
        seqs, is_prefill=True, num_batched_tokens=sum(s.num_tokens for s in seqs)
    )
    step, batch = make_inputs(sched), build_packed_batch(sched)
    assert batch.input_ids.tolist() == step.input_ids
    assert batch.positions.tolist() == step.positions
