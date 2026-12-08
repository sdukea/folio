"""A per-request async channel between the engine loop (producer) and an HTTP handler (consumer)."""

from __future__ import annotations

import asyncio

from folio.interfaces import RequestOutput

_END = object()  # a unique marker meaning "no more outputs"


class RequestStream:
    """Outputs go in with put(); the handler reads them with `async for out in stream`."""

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self._queue: asyncio.Queue = asyncio.Queue()
        self.finished = False

    def put(self, output: RequestOutput) -> None:
        self._queue.put_nowait(output)

    def finish(self) -> None:
        """No more outputs. Safe to call twice."""
        if not self.finished:
            self.finished = True
            self._queue.put_nowait(_END)

    def fail(self, exc: BaseException) -> None:
        """Make the consumer raise `exc` instead of waiting forever."""
        if not self.finished:
            self.finished = True
            self._queue.put_nowait(exc)

    def __aiter__(self) -> RequestStream:
        return self

    async def __anext__(self) -> RequestOutput:
        item = await self._queue.get()
        if item is _END:
            raise StopAsyncIteration
        if isinstance(item, BaseException):
            raise item
        return item
