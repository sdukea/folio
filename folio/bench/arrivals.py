"""When requests arrive: Poisson (random, independent) or burstier gamma gaps, as vLLM does."""

from __future__ import annotations

import math

import numpy as np


def arrival_times(n: int, rate: float, seed: int = 0, burstiness: float = 1.0) -> list[float]:
    """Arrival time of each of n requests, in seconds from the start.

    rate: requests per second on average. burstiness 1.0 gives Poisson arrivals; smaller
    values give bursts and lulls with the same average. rate=inf sends everything at once.
    """
    if math.isinf(rate):
        return [0.0] * n
    if rate <= 0 or burstiness <= 0:
        raise ValueError("rate and burstiness must be positive")
    rng = np.random.default_rng(seed)
    gaps = rng.gamma(shape=burstiness, scale=1.0 / (rate * burstiness), size=n)
    return np.cumsum(gaps).tolist()
