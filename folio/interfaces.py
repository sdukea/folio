"""Shared contracts between Track A (model), Track B (engine) and Track C (serving).

Changing anything here needs a PR approved by all three developers.
"""

from __future__ import annotations

import enum
import time
from dataclasses import dataclass, field


@dataclass(frozen=True)
class SamplingParams:
    """How to pick tokens and when to stop. Mirrors the OpenAI request fields."""

    temperature: float = 1.0  # 0.0 means greedy: always pick the most likely token
    top_p: float = 1.0  # 1.0 disables nucleus sampling
    top_k: int = -1  # -1 disables top-k
    max_tokens: int = 256
    stop: tuple[str, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if not 0 < self.top_p <= 1:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.top_k == 0 or self.top_k < -1:
            raise ValueError(f"top_k must be -1 (off) or >= 1, got {self.top_k}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0


class SequenceStatus(enum.Enum):
    """Where a request is in its life. See the state diagram in docs/design.md."""

    WAITING = enum.auto()
    RUNNING = enum.auto()
    PREEMPTED = enum.auto()
    FINISHED_STOPPED = enum.auto()
    FINISHED_LENGTH = enum.auto()
    FINISHED_ABORTED = enum.auto()

    @property
    def is_finished(self) -> bool:
        return self.name.startswith("FINISHED_")


@dataclass
class Sequence:
    """One request in flight. Owned by Track B; read by A (token ids) and C (status, timing)."""

    request_id: str
    prompt_token_ids: list[int]
    sampling_params: SamplingParams
    output_token_ids: list[int] = field(default_factory=list)
    status: SequenceStatus = SequenceStatus.WAITING
    block_table: list[int] = field(default_factory=list)  # physical KV block ids (Week 6)
    arrival_time: float = field(default_factory=time.monotonic)
    first_token_time: float | None = None
    finish_time: float | None = None
    num_preemptions: int = 0
    ttft_slo_s: float | None = None  # latency targets used by Week 9's scheduling policies
    tpot_slo_s: float | None = None

    @property
    def num_tokens(self) -> int:
        """Prompt plus everything generated so far."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)
