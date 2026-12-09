"""Folio's engine: one step() is one forward pass."""

from __future__ import annotations

import time
from collections.abc import Callable

from folio.engine.blocks import num_blocks_for
from folio.engine.detok import IncrementalDetokenizer
from folio.engine.scheduler import FIFOScheduler, Scheduler
from folio.engine.stop import StopChecker
from folio.engine.timeline import StepRecord
from folio.interfaces import ModelRunner, RequestOutput, SamplingParams, Sequence, SequenceStatus

REASONS = {SequenceStatus.FINISHED_STOPPED: "stop", SequenceStatus.FINISHED_LENGTH: "length"}


class RequestTooLarge(ValueError):
    """This request can never run here, however long it waits. The server answers HTTP 400."""


class QueueFull(RuntimeError):
    """Too many requests are already waiting. The server answers HTTP 429: try again soon."""


def placeholder_detokenize(token_ids: list[int]) -> str:
    """Shows token ids as text until a real tokenizer is plugged in (Week 3)."""
    return "".join(f"<{i}>" for i in token_ids)


class LLMEngine:
    """Implements the Engine protocol: add requests, then call step() until done."""

    def __init__(
        self,
        runner: ModelRunner,
        detokenize: Callable[[list[int]], str] | None = None,
        *,
        scheduler: Scheduler | None = None,
        tokenizer=None,
        clock: Callable[[], float] = time.monotonic,
        max_model_len: int | None = None,
        max_waiting: int | None = None,
    ) -> None:
        self.runner = runner
        self.max_model_len = max_model_len  # most tokens (prompt + output) one request may have
        self.max_waiting = max_waiting  # longest waiting queue before new requests get 429
        self.clock = clock  # every timestamp comes from here, so tests can use a fake clock
        self.detokenize = detokenize or placeholder_detokenize
        self.tokenizer = tokenizer  # if given, real text is streamed instead of placeholders
        self.scheduler = scheduler or FIFOScheduler()
        if hasattr(self.scheduler, "clock"):  # one clock for arrivals and the queue policy
            self.scheduler.clock = clock
        self.seqs: dict[str, Sequence] = {}
        self._aborted: list[Sequence] = []  # final outputs to report on the next step
        self._stops: dict[str, StopChecker] = {}
        self._detoks: dict[str, IncrementalDetokenizer] = {}
        self.timeline: list[StepRecord] = []  # one record per forward pass
        self._last_step_s = 0.0

    def add_request(
        self,
        request_id: str,
        prompt_token_ids: list[int],
        params: SamplingParams,
        arrival_time: float | None = None,
    ) -> None:
        self.check_request(len(prompt_token_ids), params)
        seq = Sequence(request_id, prompt_token_ids=list(prompt_token_ids), sampling_params=params)
        seq.arrival_time = self.clock() if arrival_time is None else arrival_time
        self.seqs[request_id] = seq
        self._stops[request_id] = StopChecker(params)
        if self.tokenizer is not None:
            self._detoks[request_id] = IncrementalDetokenizer(self.tokenizer, seq.prompt_token_ids)
        self.scheduler.add(seq)

    def check_request(self, prompt_len: int, params: SamplingParams) -> None:
        """Raise RequestTooLarge if this request could never finish, even with the server idle."""
        total = prompt_len + params.max_tokens
        if self.max_model_len is not None and total > self.max_model_len:
            raise RequestTooLarge(
                f"{prompt_len} prompt + {params.max_tokens} max_tokens = {total} tokens; "
                f"this server allows at most {self.max_model_len} (max_model_len)"
            )
        bm = getattr(self.scheduler, "block_manager", None)
        if bm is None:
            return  # memory is not limited
        num_blocks, bs = bm.allocator.num_blocks, bm.block_size
        admit_limit = num_blocks - bm.watermark_blocks  # admission keeps the watermark free
        admit = num_blocks_for(bm.tokens_to_admit(prompt_len), bs)
        if admit > admit_limit or num_blocks_for(total, bs) > num_blocks:
            raise RequestTooLarge(
                f"{total} tokens (prompt {prompt_len} + max_tokens {params.max_tokens}) don't fit "
                f"the KV capacity of {num_blocks} blocks = {num_blocks * bs} tokens"
            )

    def check_queue(self, queued: int = 0) -> None:
        """Raise QueueFull if max_waiting requests already wait (queued: added, not yet seen)."""
        waiting = len(self.scheduler.waiting) + queued
        if self.max_waiting is not None and waiting >= self.max_waiting:
            raise QueueFull(f"{waiting} requests are already waiting (max_waiting)")

    def step(self) -> list[RequestOutput]:
        """Run one forward pass and return one output per request that moved."""
        outputs = [self._final(seq, "abort") for seq in self._aborted]
        self._aborted.clear()
        sched = self.scheduler.schedule()
        if sched is None:
            return outputs
        for seq in sched.preempted:  # their KV is gone; the runner may hold some of it too
            preempt = getattr(self.runner, "preempt", None)
            if preempt is not None:
                preempt(seq)
        started = self.clock()
        tokens = self.runner.execute(sched)
        now = self.clock()
        self._last_step_s = now - started
        for seq, token in zip(sched.seqs, tokens, strict=True):
            seq.append_token(token)
            seq.token_times.append(now)
            if seq.first_token_time is None:
                seq.first_token_time = now
            checker = self._stops[seq.request_id]
            token_text = self._token_text(seq, token)
            text, finish = checker.update(token, token_text, seq.num_output_tokens)
            if finish is None:
                outputs.append(RequestOutput(seq.request_id, [token], text, False))
                continue
            seq.set_status(finish)
            seq.finish_time = now
            self._release(seq)
            outputs.append(RequestOutput(seq.request_id, [token], text, True, REASONS[finish]))
        finished = tuple(o.request_id for o in outputs if o.finished and o.finish_reason != "abort")
        self.timeline.append(
            StepRecord(
                step=len(self.timeline) + 1,
                kind="P" if sched.is_prefill else "D",
                request_ids=tuple(s.request_id for s in sched.seqs),
                finished=finished,
                preempted=tuple(s.request_id for s in sched.preempted),
            )
        )
        return outputs

    def abort(self, request_id: str) -> None:
        """Cancel a request. Its final output arrives with the next step()."""
        seq = self.seqs.get(request_id)
        if seq is None or seq.is_finished:
            return
        seq.set_status(SequenceStatus.FINISHED_ABORTED)
        seq.finish_time = self.clock()
        self._release(seq)
        self._aborted.append(seq)

    def stats(self) -> dict[str, int | float]:
        """A snapshot for monitoring: queue sizes, step counts, and the latest step."""
        last = self.timeline[-1] if self.timeline else None
        return {
            "running": len(self.scheduler.running),
            "waiting": len(self.scheduler.waiting),
            "finished": sum(1 for s in self.seqs.values() if s.is_finished),
            "steps": len(self.timeline),
            "prefill_steps": sum(1 for r in self.timeline if r.kind == "P"),
            "decode_steps": sum(1 for r in self.timeline if r.kind == "D"),
            "last_batch_size": len(last.request_ids) if last else 0,
            "last_step_s": self._last_step_s,
            "preemptions": sum(s.num_preemptions for s in self.seqs.values()),
            "recomputed_tokens": sum(s.recomputed_tokens for s in self.seqs.values()),
        }

    def has_unfinished(self) -> bool:
        return bool(self._aborted) or any(not s.is_finished for s in self.seqs.values())

    def _release(self, seq: Sequence) -> None:
        """A request is done: free its scheduler slot and whatever the runner holds for it."""
        self.scheduler.finish(seq)
        free = getattr(self.runner, "free", None)  # runners with a KV cache define free()
        if free is not None:
            free(seq)

    def _token_text(self, seq: Sequence, token: int) -> str:
        detok = self._detoks.get(seq.request_id)
        return detok.add(token) if detok else self.detokenize([token])

    def _final(self, seq: Sequence, reason: str) -> RequestOutput:
        return RequestOutput(seq.request_id, [], "", finished=True, finish_reason=reason)


def request_metrics(seq: Sequence) -> dict[str, float | None]:
    """Engine-side latency of one finished request, from its timestamps (None if undefined)."""
    ttft = seq.first_token_time - seq.arrival_time if seq.first_token_time is not None else None
    e2e = seq.finish_time - seq.arrival_time if seq.finish_time is not None else None
    tpot = None
    if seq.num_output_tokens >= 2 and seq.first_token_time is not None and seq.finish_time:
        tpot = (seq.finish_time - seq.first_token_time) / (seq.num_output_tokens - 1)
    return {"ttft_s": ttft, "e2e_s": e2e, "tpot_s": tpot}
