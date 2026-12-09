"""A stand-in engine for the HTTP layer, used until the real engine is connected (Week 3)."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from folio.interfaces import RequestOutput, SamplingParams

PIECES = ["Hello", " from", " Fol", "io", "!"]  # joins to "Hello from Folio!"


class FakeEngine:
    """Implements EngineClient: streams a fixed reply, one piece per 'token'."""

    def __init__(self, delay_s: float = 0.01) -> None:
        self.delay_s = delay_s
        self.aborted: set[str] = set()

    async def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        pieces = PIECES[: params.max_tokens]
        cut_short = len(pieces) < len(PIECES)
        for i, piece in enumerate(pieces):
            await asyncio.sleep(self.delay_s)
            if request_id in self.aborted:
                yield RequestOutput(request_id, [], "", finished=True, finish_reason="abort")
                return
            last = i == len(pieces) - 1
            reason = ("length" if cut_short else "stop") if last else None
            yield RequestOutput(request_id, [i], piece, finished=last, finish_reason=reason)

    async def abort(self, request_id: str) -> None:
        self.aborted.add(request_id)

    def stats(self) -> dict:
        """Fixed numbers in the real engine's format, so clients can be tested."""
        return {
            "running": 0,
            "waiting": 0,
            "finished": 0,
            "steps": 0,
            "prefill_steps": 0,
            "decode_steps": 0,
            "last_batch_size": 0,
            "last_step_s": 0.0,
            "preemptions": 0,
            "recomputed_tokens": 0,
        }
