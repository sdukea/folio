"""Benchmark workloads: real requests to replay against the server."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class BenchRequest:
    id: str
    prompt: str
    prompt_len: int  # tokens in the prompt
    max_tokens: int  # how long the real answer was: we ask for the same length


def is_valid(
    prompt_len: int,
    output_len: int,
    min_len: int = 4,
    max_prompt: int = 1024,
    max_total: int = 2048,
) -> bool:
    """vLLM's benchmark filter: drop tiny requests and ones too long for the model's window."""
    if prompt_len < min_len or output_len < min_len:
        return False
    return prompt_len <= max_prompt and prompt_len + output_len <= max_total


def load_sharegpt(path: str | Path = "data/processed/sharegpt.jsonl") -> list[BenchRequest]:
    """Read the file scripts/preprocess_data.py writes: one JSON object per line."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run `bash scripts/download_data.sh` "
            "then `python scripts/preprocess_data.py`"
        )
    requests = []
    with path.open() as f:
        for line in f:
            row = json.loads(line)
            requests.append(
                BenchRequest(row["id"], row["prompt"], row["prompt_len"], row["output_len"])
            )
    return requests


def sample(requests: list[BenchRequest], n: int, seed: int = 0) -> list[BenchRequest]:
    """The same n requests every time for the same seed, so benchmarks are comparable."""
    return random.Random(seed).sample(requests, n)


def length_stats(requests: list[BenchRequest]) -> dict:
    """Count, mean and percentiles of prompt and output lengths."""

    def summary(values: list[int]) -> dict:
        a = np.asarray(values)
        return {
            "mean": float(a.mean()),
            "p50": float(np.percentile(a, 50)),
            "p90": float(np.percentile(a, 90)),
            "p99": float(np.percentile(a, 99)),
        }

    return {
        "count": len(requests),
        "prompt": summary([r.prompt_len for r in requests]),
        "output": summary([r.max_tokens for r in requests]),
    }


if __name__ == "__main__":
    print(json.dumps(length_stats(load_sharegpt()), indent=2))
