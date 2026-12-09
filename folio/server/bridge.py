"""Bridge between Track B's synchronous engine and the asyncio HTTP server."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator

from folio.interfaces import Engine, RequestOutput, SamplingParams
from folio.server.streams import RequestStream


class AsyncEngine:
    """Implements EngineClient. One background task owns the engine and runs its steps.

    Handlers never touch the engine: they leave commands in `pending`, and the loop applies
    them between steps. So the engine is only ever used by one thing at a time.
    """

    def __init__(self, engine: Engine, tokenizer) -> None:
        self.engine = engine
        self.tokenizer = tokenizer  # needs encode(text) -> list[int]
        self.streams: dict[str, RequestStream] = {}
        self.pending: list[tuple] = []
        self.wake = asyncio.Event()
        self._task: asyncio.Task | None = None

    async def start(self) -> None:
        self._task = asyncio.create_task(self._loop())

    async def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            # If the loop crashed, its error was already handed to every stream.
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._task

    def _apply_pending(self) -> None:
        for cmd in self.pending:
            if cmd[0] == "add":
                _, request_id, prompt_ids, params = cmd
                try:
                    self.engine.add_request(request_id, prompt_ids, params)
                except ValueError as exc:  # rejected: fail this request, keep serving the rest
                    stream = self.streams.pop(request_id, None)
                    if stream is not None:
                        stream.fail(exc)
            else:  # ("abort", request_id)
                self.engine.abort(cmd[1])
        self.pending.clear()

    async def _loop(self) -> None:
        while True:
            self._apply_pending()
            if not self.engine.has_unfinished():
                if not self.pending:
                    self.wake.clear()
                    await self.wake.wait()  # sleep until generate() or abort() wakes us
                continue
            try:
                # step() takes milliseconds of computation; running it in a worker thread
                # keeps the event loop free to accept requests and stream tokens meanwhile.
                outputs = await asyncio.to_thread(self.engine.step)
            except Exception as exc:
                for stream in self.streams.values():
                    stream.fail(exc)  # wake every waiting handler with the error
                self.streams.clear()
                raise
            for out in outputs:
                stream = self.streams.get(out.request_id)
                if stream is None:
                    continue
                stream.put(out)
                if out.finished:
                    stream.finish()
                    del self.streams[out.request_id]

    def check(self, prompt: str, params: SamplingParams) -> None:
        """Raise RequestTooLarge or QueueFull now, before the HTTP response starts.

        Safe from a handler: it only reads the engine's settings and its queue length.
        """
        check_request = getattr(self.engine, "check_request", None)
        if check_request is not None:
            check_request(len(self.tokenizer.encode(prompt)), params)
        check_queue = getattr(self.engine, "check_queue", None)
        if check_queue is not None:
            check_queue(queued=sum(1 for cmd in self.pending if cmd[0] == "add"))

    async def generate(
        self, request_id: str, prompt: str, params: SamplingParams
    ) -> AsyncIterator[RequestOutput]:
        if self._task is None or self._task.done():
            raise RuntimeError("the engine loop isn't running; was start() called?")
        stream = RequestStream(request_id)
        self.streams[request_id] = stream
        self.pending.append(("add", request_id, self.tokenizer.encode(prompt), params))
        self.wake.set()
        async for out in stream:
            yield out

    async def abort(self, request_id: str) -> None:
        self.pending.append(("abort", request_id))
        self.wake.set()

    def stats(self) -> dict:
        """The engine's statistics (read-only, so safe to call while a step runs)."""
        return self.engine.stats()
