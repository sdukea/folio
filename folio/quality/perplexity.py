"""Perplexity through the KV cache: what does a KV precision cost in quality?

    perplexity = exp(mean negative log-likelihood of each next token)

Every scored token is fed in by a decode step that reads the keys and values of all earlier
tokens back from the paged pool, so the pool's precision affects every prediction, exactly as
when serving. Lower is better; a model that guessed uniformly over Qwen's vocabulary would
score 151,936.
"""

from __future__ import annotations

import math

import torch

from folio.engine.blocks import num_blocks_for
from folio.interfaces import SamplingParams, SchedulerOutput, Sequence, SequenceStatus
from folio.model.qwen2 import Qwen2ForCausalLM
from folio.model.runner import PagedRunner


def window_nll(runner: PagedRunner, token_ids: list[int], prefill: int) -> list[float]:
    """Negative log-likelihood of each token after the first `prefill`, from everything before it.

    The first `prefill` tokens go in as one prefill step, like a prompt. Every later token is
    fed in by a decode step with the true token (teacher forcing), not the model's own choice.
    """
    seq = Sequence("ppl", list(token_ids[:prefill]), SamplingParams(max_tokens=len(token_ids)))
    seq.set_status(SequenceStatus.RUNNING)
    logits = runner.logits(SchedulerOutput([seq], is_prefill=True, num_batched_tokens=prefill))
    nll = []
    targets = token_ids[prefill:]
    for i, token in enumerate(targets):
        log_probs = torch.log_softmax(logits[0].float(), dim=-1)
        nll.append(-log_probs[token].item())
        if i + 1 < len(targets):  # the last token's own prediction isn't needed
            seq.append_token(token)
            step = SchedulerOutput([seq], is_prefill=False, num_batched_tokens=1)
            logits = runner.logits(step)
    runner.free(seq)  # gives the blocks back for the next window
    return nll


def kv_perplexity(
    model: Qwen2ForCausalLM,
    token_ids: list[int],
    kv_dtype: str = "auto",
    window: int = 512,
    prefill: int = 64,
    max_windows: int | None = None,
    key_scales: torch.Tensor | None = None,
) -> dict:
    """Perplexity over consecutive, non-overlapping windows of token_ids."""
    if not 0 < prefill < window:
        raise ValueError(f"need 0 < prefill < window, got prefill={prefill}, window={window}")
    starts = range(0, len(token_ids) - window + 1, window)
    windows = [token_ids[s : s + window] for s in starts][:max_windows]
    if not windows:
        raise ValueError(f"{len(token_ids)} tokens is less than one window of {window}")
    runner = PagedRunner(
        model, num_blocks=num_blocks_for(window) + 1, kv_dtype=kv_dtype, key_scales=key_scales
    )
    nll = [x for w in windows for x in window_nll(runner, w, prefill)]
    mean = sum(nll) / len(nll)
    return {
        "kv_dtype": kv_dtype,
        "calibrated": key_scales is not None,
        "perplexity": math.exp(mean),
        "mean_nll": mean,
        "tokens_scored": len(nll),
        "windows": len(windows),
        "window": window,
        "prefill": prefill,
    }
