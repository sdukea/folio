"""SLO attainment and goodput: how much traffic the server handles while keeping its promises.

An SLO (service-level objective) here is a pair of limits a request must meet: time to first
token and time per output token. Goodput is the highest request rate at which a target share
of requests (90% by default) meets both, as in the DistServe paper.
"""

from __future__ import annotations

from folio.bench.metrics import RequestRecord, tpot, ttft


def attains(r: RequestRecord, ttft_slo_s: float, tpot_slo_s: float) -> bool:
    t1, t2 = ttft(r), tpot(r)
    if not r.ok or t1 is None:  # failed, or never produced a token: always a miss
        return False
    return t1 <= ttft_slo_s and (t2 is None or t2 <= tpot_slo_s)  # 1-token replies have no TPOT


def slo_attainment(records: list[RequestRecord], ttft_slo_s: float, tpot_slo_s: float) -> float:
    """The share of requests that met both limits (0.0 to 1.0)."""
    if not records:
        return 0.0
    return sum(attains(r, ttft_slo_s, tpot_slo_s) for r in records) / len(records)


def goodput_from_sweep(points: list[tuple[float, float]], goal: float = 0.9) -> float | None:
    """points: (rate, attainment) sorted by rate. The highest rate meeting the goal.

    Between the last passing and the first failing rate, the crossing is linearly interpolated.
    If every rate passes, the highest one is returned: the true goodput is at least that.
    None if even the lowest rate misses the goal.
    """
    if not points or points[0][1] < goal:
        return None
    for (r1, a1), (r2, a2) in zip(points, points[1:], strict=False):
        if a2 < goal:  # the goal is crossed between r1 and r2
            return r1 + (a1 - goal) / (a1 - a2) * (r2 - r1)
    return points[-1][0]
