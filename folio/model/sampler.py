"""Turn logits into next tokens: greedy, temperature, top-k and top-p, with per-request seeds."""

from __future__ import annotations

import torch

from folio.interfaces import SamplingParams


def apply_top_k(logits: torch.Tensor, k: int) -> torch.Tensor:
    """Keep only the k highest scores; the rest become -inf (probability 0)."""
    if k <= 0 or k >= logits.shape[-1]:
        return logits
    kth_best = torch.topk(logits, k).values[..., -1, None]
    return logits.masked_fill(logits < kth_best, float("-inf"))


def apply_top_p(logits: torch.Tensor, p: float) -> torch.Tensor:
    """Keep the smallest set of tokens whose probabilities add up to at least p (nucleus)."""
    if p >= 1.0:
        return logits
    sorted_logits, order = torch.sort(logits, descending=False)  # least likely first
    cumulative = sorted_logits.softmax(-1).cumsum(-1)
    remove = cumulative <= (1 - p)  # the unlikely tail that together has at most 1 - p
    remove[..., -1] = False  # always keep the most likely token
    remove = remove.scatter(-1, order, remove)  # back to the original token order
    return logits.masked_fill(remove, float("-inf"))


class Sampler:
    """Picks one token per row of logits. Each request gets its own random generator."""

    def __init__(self) -> None:
        self.generators: dict[str, torch.Generator] = {}

    def _generator(self, request_id: str, seed: int | None) -> torch.Generator:
        if request_id not in self.generators:
            gen = torch.Generator()
            if seed is None:
                gen.seed()  # a fresh random seed
            else:
                gen.manual_seed(seed)  # the same seed always gives the same choices
            self.generators[request_id] = gen
        return self.generators[request_id]

    @torch.no_grad()
    def sample(
        self, logits: torch.Tensor, params: list[SamplingParams], request_ids: list[str]
    ) -> list[int]:
        """logits: [N, vocab]. Returns N token ids, one per request."""
        tokens = []
        for row, sp, rid in zip(logits.float().cpu(), params, request_ids, strict=True):
            if sp.is_greedy:
                tokens.append(int(row.argmax()))
                continue
            row = row / sp.temperature
            row = apply_top_p(apply_top_k(row, sp.top_k), sp.top_p)
            probs = row.softmax(-1)
            gen = self._generator(rid, sp.seed)
            tokens.append(int(torch.multinomial(probs, 1, generator=gen)))
        return tokens

    def free(self, request_id: str) -> None:
        """Forget a finished request's generator."""
        self.generators.pop(request_id, None)
