"""Model runners: they implement folio.interfaces.ModelRunner for B's engine."""

from __future__ import annotations

import torch

from folio.interfaces import SchedulerOutput
from folio.model.qwen2 import Qwen2ForCausalLM


class NoCacheRunner:
    """Recomputes each sequence from scratch every step. Correct but slow: Week 4's baseline."""

    def __init__(self, model: Qwen2ForCausalLM) -> None:
        self.model = model
        self.device = model.model.embed_tokens.weight.device

    @torch.no_grad()
    def execute(self, sched: SchedulerOutput) -> list[int]:
        """One greedy token per scheduled sequence, one sequence at a time."""
        tokens = []
        for seq in sched.seqs:
            ids = torch.tensor(seq.all_token_ids, device=self.device)
            logits = self.model(ids, torch.arange(len(ids), device=self.device))
            tokens.append(int(logits[-1].argmax()))
        return tokens
