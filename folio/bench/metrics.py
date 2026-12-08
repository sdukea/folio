"""Per-request and per-run serving metrics, computed from raw timestamps."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class RequestRecord:
    """Everything the client saw for one request. All times are seconds on the same clock."""

    request_id: str
    send_time: float
    chunk_times: list[float] = field(default_factory=list)  # arrival of each chunk with text
    output_tokens: int = 0
    prompt_tokens: int = 0
    ok: bool = True
    error: str | None = None


def ttft(r: RequestRecord) -> float | None:
    """Time to first token: how long the user stared at an empty screen."""
    return r.chunk_times[0] - r.send_time if r.ok and r.chunk_times else None


def e2e(r: RequestRecord) -> float | None:
    """End-to-end latency: from sending to the last chunk."""
    return r.chunk_times[-1] - r.send_time if r.ok and r.chunk_times else None


def tpot(r: RequestRecord) -> float | None:
    """Time per output token after the first: the average speed text appears."""
    if not r.ok or r.output_tokens < 2 or not r.chunk_times:
        return None
    return (r.chunk_times[-1] - r.chunk_times[0]) / (r.output_tokens - 1)


def itls(r: RequestRecord) -> list[float]:
    """Inter-token latencies: the gap before every chunk after the first."""
    if not r.ok:
        return []
    return [b - a for a, b in zip(r.chunk_times, r.chunk_times[1:], strict=False)]


def aggregate(records: list[RequestRecord], duration_s: float) -> dict[str, float]:
    """Totals for a whole run."""
    ok = [r for r in records if r.ok]
    tokens = sum(r.output_tokens for r in ok)
    return {
        "completed": len(ok),
        "failed": len(records) - len(ok),
        "output_tokens_per_s": tokens / duration_s if duration_s > 0 else 0.0,
        "requests_per_s": len(ok) / duration_s if duration_s > 0 else 0.0,
    }


def pct(values: list[float]) -> dict[str, float | None]:
    """Mean and the 50th, 90th and 99th percentiles (linear interpolation, numpy's default)."""
    if not values:
        return {"mean": None, "p50": None, "p90": None, "p99": None}
    a = np.asarray(values, dtype=float)
    return {
        "mean": float(a.mean()),
        "p50": float(np.percentile(a, 50)),
        "p90": float(np.percentile(a, 90)),
        "p99": float(np.percentile(a, 99)),
    }


def summarize(records: list[RequestRecord], duration_s: float) -> dict:
    """Run totals plus the distribution of every latency metric (seconds)."""
    ok = [r for r in records if r.ok]
    return {
        **aggregate(records, duration_s),
        "duration_s": duration_s,
        "ttft_s": pct([x for r in ok if (x := ttft(r)) is not None]),
        "tpot_s": pct([x for r in ok if (x := tpot(r)) is not None]),
        "e2e_s": pct([x for r in ok if (x := e2e(r)) is not None]),
        "itl_s": pct([gap for r in ok for gap in itls(r)]),  # over every gap, not per request
    }
