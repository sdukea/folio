"""Greedy generation with Folio's own model: no KV cache yet, so every step reruns everything."""

from __future__ import annotations

import torch

from folio.cache.contiguous import ContiguousKVCache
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


@torch.no_grad()
def generate_cached(
    model: Qwen2ForCausalLM,
    prompt_ids: list[int],
    max_new_tokens: int,
    eos_ids: frozenset[int] = EOS_IDS,
) -> list[int]:
    """Greedy generation with a KV cache: one prefill, then one token per forward pass."""
    weight = model.model.embed_tokens.weight
    cfg = model.cfg
    cache = ContiguousKVCache(
        cfg.num_hidden_layers,
        len(prompt_ids) + max_new_tokens,
        cfg.num_key_value_heads,
        cfg.head_dim,
        dtype=weight.dtype,
        device=weight.device,
    )
    ids = torch.tensor(prompt_ids, device=weight.device)
    positions = torch.arange(len(prompt_ids), device=weight.device)
    new: list[int] = []
    for _ in range(max_new_tokens):
        logits = model(ids, positions, cache=cache, last_only=True)
        token = int(logits[-1].argmax())
        if token in eos_ids:
            break
        new.append(token)
        ids = torch.tensor([token], device=weight.device)  # from now on, only the new token
        positions = positions[-1:] + 1
    return new


def first_divergence(a: list[int], b: list[int]) -> int | None:
    """Index of the first position where two token lists differ, or None if they match."""
    for i, (x, y) in enumerate(zip(a, b, strict=False)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))
