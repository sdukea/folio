"""Turn a memory cap into a number of KV blocks.

    cap = weights + activation reserve + KV pool
    KV pool = cap - weights - reserve, rounded down to whole blocks

Example (Qwen2.5-0.5B, FP16, --memory 2GiB, reserve 256MiB):
    2,147,483,648 - 988,065,536 - 268,435,456 = 890,982,656 B of KV
    890,982,656 // 196,608 B per block = 4,531 blocks = 72,496 tokens
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import torch

# KB, MB and GB are powers of 10 (what disks and cloud prices use);
# KiB, MiB and GiB are powers of 2 (what memory chips and PyTorch report).
_UNITS = {
    "b": 1,
    "kb": 10**3,
    "mb": 10**6,
    "gb": 10**9,
    "kib": 2**10,
    "mib": 2**20,
    "gib": 2**30,
}


def parse_size(s: str) -> int:
    """'2GiB' -> 2,147,483,648; '2GB' -> 2,000,000,000; '123' -> 123 bytes."""
    m = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([a-zA-Z]*)\s*", s)
    if not m:
        raise ValueError(f"can't parse size {s!r}")
    value, unit = float(m.group(1)), (m.group(2).lower() or "b")
    if unit not in _UNITS:
        raise ValueError(
            f"unknown unit {m.group(2)!r} in {s!r}; use B, KB, MB, GB, KiB, MiB or GiB"
        )
    return int(value * _UNITS[unit])


@dataclass(frozen=True)
class MemoryBudget:
    """Where the bytes of a memory cap go. Only what is left after weights and reserve is KV."""

    cap_bytes: int
    weight_bytes: int
    activation_reserve_bytes: int  # room for one step's temporary tensors (largest prefill)

    @property
    def kv_bytes(self) -> int:
        return self.cap_bytes - self.weight_bytes - self.activation_reserve_bytes

    def num_blocks(self, block_bytes: int) -> int:
        return max(0, self.kv_bytes // block_bytes)

    def report(self, block_bytes: int) -> dict[str, int]:
        """Every term, for GET /v1/engine/config and the results files."""
        return {
            "cap_bytes": self.cap_bytes,
            "weight_bytes": self.weight_bytes,
            "activation_reserve_bytes": self.activation_reserve_bytes,
            "kv_bytes": self.kv_bytes,
            "num_blocks": self.num_blocks(block_bytes),
        }

    def check(self, min_blocks: int, block_bytes: int) -> None:
        """Refuse to start if fewer than min_blocks of KV fit, naming every term of the cap."""
        have = self.num_blocks(block_bytes)
        if have >= min_blocks:
            return
        mib = 2**20
        short = (min_blocks - have) * block_bytes / mib
        raise ValueError(
            f"memory cap too small: cap {self.cap_bytes / mib:,.0f} MiB"
            f" - weights {self.weight_bytes / mib:,.0f} MiB"
            f" - reserve {self.activation_reserve_bytes / mib:,.0f} MiB"
            f" leaves {self.kv_bytes / mib:,.0f} MiB of KV = {have} blocks;"
            f" at least {min_blocks} needed ({short:,.1f} MiB short)"
        )


def weight_bytes(model: torch.nn.Module) -> int:
    """Bytes of every parameter. parameters() yields a tied tensor once, so it is counted once."""
    return sum(p.numel() * p.element_size() for p in model.parameters())
