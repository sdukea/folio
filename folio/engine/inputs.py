"""How a step's sequences become one flat batch of model inputs.

Track A's runner must build exactly these input ids and positions (as tensors).
"""

from __future__ import annotations

from dataclasses import dataclass

from folio.interfaces import SchedulerOutput


@dataclass
class StepInputs:
    input_ids: list[int]  # every token processed this step, all sequences back to back
    positions: list[int]  # each token's position in its own sequence
    seq_lens: list[int]  # each sequence's length after this step
    query_lens: list[int]  # tokens each sequence contributes this step


def make_inputs(sched: SchedulerOutput) -> StepInputs:
    ids, positions, seq_lens, query_lens = [], [], [], []
    for seq in sched.seqs:
        if sched.is_prefill:
            tokens = seq.all_token_ids  # the prompt (plus earlier output, after a preemption)
            ids += tokens
            positions += range(len(tokens))
            query_lens.append(len(tokens))
            seq_lens.append(len(tokens))
        else:  # decode: only the newest token goes in; the rest is (soon) in the KV cache
            ids.append(seq.all_token_ids[-1])
            positions.append(seq.num_tokens - 1)
            query_lens.append(1)
            seq_lens.append(seq.num_tokens)
    if len(ids) != sched.num_batched_tokens:
        raise ValueError(f"{len(ids)} tokens built, scheduler said {sched.num_batched_tokens}")
    return StepInputs(ids, positions, seq_lens, query_lens)
