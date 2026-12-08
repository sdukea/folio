import torch

from folio.cache.store import SeqCacheStore
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.batch import build_packed_batch
from folio.model.config import tiny_config
from folio.model.generate import generate_cached
from folio.model.loader import random_weights
from folio.model.qwen2 import Qwen2ForCausalLM


def tiny_model() -> Qwen2ForCausalLM:
    model = Qwen2ForCausalLM(tiny_config(), max_positions=128)
    model.load_state_dict(random_weights(tiny_config()), strict=True)
    return model.eval()


def running(rid: str, prompt: list[int]) -> Sequence:
    seq = Sequence(rid, prompt_token_ids=prompt, sampling_params=SamplingParams(temperature=0))
    seq.set_status(SequenceStatus.RUNNING)
    return seq


class PackedLoop:
    """Drives forward_packed by hand: prefill some sequences, decode the rest, greedily."""

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.store = SeqCacheStore(model.cfg)

    def step(self, seqs: list[Sequence], prefill: bool) -> SchedulerOutput:
        if prefill:
            for seq in seqs:
                self.store.add(seq.request_id, seq.num_tokens + 16)
        tokens = sum(s.num_tokens for s in seqs) if prefill else len(seqs)
        sched = SchedulerOutput(seqs, is_prefill=prefill, num_batched_tokens=tokens)
        batch = build_packed_batch(sched)
        logits = self.model.forward_packed(batch, self.store, [s.request_id for s in seqs])
        for seq, row in zip(seqs, logits, strict=True):
            seq.append_token(int(row.argmax()))
        return sched


PROMPTS = [[3, 4, 5, 6], [7], [8, 9, 10]]


@torch.no_grad()
def test_packed_decode_equals_solo():
    model = tiny_model()
    loop, seqs = PackedLoop(model), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    for _ in range(5):
        loop.step(seqs, prefill=False)
    for seq, prompt in zip(seqs, PROMPTS, strict=True):
        assert seq.output_token_ids == generate_cached(model, prompt, 6, eos_ids=frozenset())


@torch.no_grad()
def test_staggered_join():
    model = tiny_model()
    loop, seqs = PackedLoop(model), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    loop.step(seqs, prefill=False)
    late = running("late", [11, 12])
    loop.step([late], prefill=True)  # its own prefill while the others wait
    for _ in range(3):
        loop.step([*seqs, late], prefill=False)  # then everyone decodes together
    for seq in [*seqs, late]:
        expected = generate_cached(
            model, seq.prompt_token_ids, seq.num_output_tokens, eos_ids=frozenset()
        )
        assert seq.output_token_ids == expected


@torch.no_grad()
def test_decode_positions():
    loop, seqs = PackedLoop(tiny_model()), [running(f"r{i}", p) for i, p in enumerate(PROMPTS)]
    loop.step(seqs, prefill=True)
    batch = build_packed_batch(SchedulerOutput(seqs, is_prefill=False, num_batched_tokens=3))
    assert batch.positions.tolist() == (batch.meta.seq_lens - 1).tolist()
