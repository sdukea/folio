import math

import torch

from folio.interfaces import SamplingParams
from folio.model.sampler import Sampler, apply_top_k, apply_top_p


def log(probs: list[float]) -> torch.Tensor:
    return torch.tensor([math.log(p) for p in probs])


def test_greedy_is_argmax():
    logits = torch.randn(4, 50, generator=torch.Generator().manual_seed(0))
    tokens = Sampler().sample(logits, [SamplingParams(temperature=0)] * 4, list("abcd"))
    assert tokens == logits.argmax(-1).tolist()


def test_top_k_keeps_k():
    out = apply_top_k(torch.tensor([1.0, 4.0, 3.0, 2.0]), 2)
    assert torch.isinf(out).tolist() == [True, False, False, True]


def test_top_p_worked_example():
    out = apply_top_p(log([0.5, 0.3, 0.15, 0.05]), 0.8)
    torch.testing.assert_close(out.softmax(-1), torch.tensor([0.625, 0.375, 0.0, 0.0]))


def test_top_k_one_is_greedy():
    logits = torch.randn(1, 50, generator=torch.Generator().manual_seed(1))
    sampler, params = Sampler(), [SamplingParams(temperature=1.0, top_k=1)]
    assert all(sampler.sample(logits, params, ["r"]) == [int(logits.argmax())] for _ in range(10))


def test_seed_reproducible():
    logits = log([0.4, 0.3, 0.2, 0.1])[None]
    params = [SamplingParams(seed=42)]

    def draws():
        sampler = Sampler()
        return [sampler.sample(logits, params, ["r"])[0] for _ in range(20)]

    assert draws() == draws()


def test_frequencies():
    sampler, params = Sampler(), [SamplingParams(seed=0)]
    logits = log([0.5, 0.3, 0.2])[None]
    counts = torch.zeros(3)
    for _ in range(10_000):
        counts[sampler.sample(logits, params, ["r"])[0]] += 1
    torch.testing.assert_close(counts / 10_000, torch.tensor([0.5, 0.3, 0.2]), atol=0.02, rtol=0)


def test_free_forgets_generator():
    sampler = Sampler()
    sampler.sample(log([0.5, 0.5])[None], [SamplingParams(seed=1)], ["r"])
    sampler.free("r")
    assert "r" not in sampler.generators
