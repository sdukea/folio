"""Shared contracts between Track A (model), Track B (engine) and Track C (serving).

Changing anything here needs a PR approved by all three developers.
"""

from __future__ import annotations

import enum
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable

import torch


@dataclass(frozen=True)
class SamplingParams:
    """How to pick tokens and when to stop. Mirrors the OpenAI request fields."""

    temperature: float = 1.0  # 0.0 means greedy: always pick the most likely token
    top_p: float = 1.0  # 1.0 disables nucleus sampling
    top_k: int = -1  # -1 disables top-k
    max_tokens: int = 256
    stop: tuple[str, ...] = ()
    seed: int | None = None
    ignore_eos: bool = False  # keep going past EOS until max_tokens (benchmarks need exact lengths)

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


class InvalidTransition(Exception):
    """Raised when a Sequence is moved to a status the state machine forbids."""


S = SequenceStatus
FINISHED = frozenset({S.FINISHED_STOPPED, S.FINISHED_LENGTH, S.FINISHED_ABORTED})

# Every move a request may make. Anything else is a bug and raises InvalidTransition.
ALLOWED_TRANSITIONS: dict[SequenceStatus, frozenset[SequenceStatus]] = {
    S.WAITING: frozenset({S.RUNNING, S.FINISHED_ABORTED}),
    S.RUNNING: frozenset({S.PREEMPTED, S.FINISHED_STOPPED, S.FINISHED_LENGTH, S.FINISHED_ABORTED}),
    S.PREEMPTED: frozenset({S.RUNNING, S.FINISHED_ABORTED}),
    S.FINISHED_STOPPED: frozenset(),
    S.FINISHED_LENGTH: frozenset(),
    S.FINISHED_ABORTED: frozenset(),
}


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
    token_times: list[float] = field(default_factory=list)  # when each output token was made
    finish_time: float | None = None
    num_preemptions: int = 0
    recomputed_tokens: int = 0  # tokens prefilled again because a preemption dropped their KV
    ttft_slo_s: float | None = None  # latency targets, for SLO attainment (C-W6-D5, B-W8-D2)
    tpot_slo_s: float | None = None

    @property
    def num_tokens(self) -> int:
        """Prompt plus everything generated so far."""
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_output_tokens(self) -> int:
        return len(self.output_token_ids)

    @property
    def all_token_ids(self) -> list[int]:
        """Prompt followed by output, as a new list: what a re-prefill after preemption reads."""
        return self.prompt_token_ids + self.output_token_ids

    @property
    def is_finished(self) -> bool:
        return self.status in FINISHED

    def set_status(self, new: SequenceStatus) -> None:
        """Move to `new`, or raise InvalidTransition if the state machine forbids it."""
        if new not in ALLOWED_TRANSITIONS[self.status]:
            raise InvalidTransition(f"{self.status.name} -> {new.name}")
        self.status = new

    def append_token(self, token_id: int) -> None:
        """Record one generated token. Only a running sequence can generate."""
        if self.status is not SequenceStatus.RUNNING:
            raise InvalidTransition(f"append_token while {self.status.name}")
        self.output_token_ids.append(token_id)


@dataclass
class SchedulerOutput:
    """The scheduler's decision for one engine step."""

    seqs: list[Sequence]  # the sequences that run this step, in batch order
    is_prefill: bool  # prefill steps and decode steps run separately
    num_batched_tokens: int  # tokens processed this step, across all sequences
    preempted: list[Sequence] = field(default_factory=list)


@dataclass
class RequestOutput:
    """What the engine reports for one request after one step; what Track C streams."""

    request_id: str
    new_token_ids: list[int]
    delta_text: str
    finished: bool
    finish_reason: str | None = None  # "stop" | "length" | "abort" | None while running


@dataclass
class AttnMetadata:
    """How one packed batch is laid out, for Track A's batched attention (Week 5)."""

    is_prefill: bool
    seq_lens: torch.Tensor  # int32 [num_seqs]: each sequence's length after this step
    query_lens: torch.Tensor  # int32 [num_seqs]: tokens each sequence adds this step
    cu_query_lens: torch.Tensor  # int32 [num_seqs + 1]: where each sequence starts in the row
    slot_mapping: torch.Tensor | None = None  # int64 [T]: each new token's slot in the paged pool


@runtime_checkable
class ModelRunner(Protocol):
    """Track A. Runs the model. B's FakeModelRunner (Week 2) has the same shape."""

    def execute(self, sched: SchedulerOutput) -> list[int]:
        """Run one forward pass for sched.seqs and return one new token id per sequence."""
        ...


@runtime_checkable
class Engine(Protocol):
    """Track B. Synchronous: one step() is one forward pass."""

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> None: ...

    def step(self) -> list[RequestOutput]: ...

    def abort(self, request_id: str) -> None: ...

    def has_unfinished(self) -> bool: ...


@runtime_checkable
class EngineClient(Protocol):
    """Track C. The async face of the engine, used by the HTTP server."""

    def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]: ...

    async def abort(self, request_id: str) -> None: ...
