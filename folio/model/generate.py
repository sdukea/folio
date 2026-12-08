"""Greedy generation with Folio's own model: no KV cache yet, so every step reruns everything."""

from __future__ import annotations

import torch

from folio.model.qwen2 import Qwen2ForCausalLM

EOS_IDS = frozenset({151645, 151643})


@torch.no_grad()
def greedy_generate(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: frozenset[int] = EOS_IDS,
) -> list[int]:
    """Append the most likely next token until EOS or max_new_tokens. Returns the new tokens."""
    device = model.model.embed_tokens.weight.device
    ids = list(prompt_ids)
    new: list[int] = []
    for _ in range(max_new_tokens):
        tensor = torch.tensor(ids, device=device)
        logits = model(tensor, torch.arange(len(ids), device=device))  # the whole sequence again
        token = int(logits[-1].argmax())  # only the last position predicts the next token
        if token in eos_ids:
            break
        ids.append(token)
        new.append(token)
    return new
