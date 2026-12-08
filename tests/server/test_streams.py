import asyncio
import time

import pytest

from folio.interfaces import RequestOutput
from folio.server.streams import RequestStream


def out(i: int) -> RequestOutput:
    return RequestOutput("r", [i], str(i), finished=False)


async def test_in_order_then_stop():
    stream = RequestStream("r")
    for i in range(3):
        stream.put(out(i))
    stream.finish()
    assert [o.new_token_ids[0] async for o in stream] == [0, 1, 2]


async def test_fail_propagates():
    stream = RequestStream("r")
    stream.put(out(0))
    stream.fail(RuntimeError("boom"))
    received = []
    with pytest.raises(RuntimeError, match="boom"):
        async for o in stream:
            received.append(o)
    assert len(received) == 1


async def test_concurrent_producer():
    stream = RequestStream("r")

    async def producer():
        for i in range(5):
            await asyncio.sleep(0.03)  # waits without blocking the consumer
            stream.put(out(i))
        stream.finish()

    start = time.perf_counter()
    task = asyncio.create_task(producer())
    received = [o async for o in stream]
    await task
    assert len(received) == 5
    assert time.perf_counter() - start >= 0.05  # Windows timers can fire ~16 ms early


async def test_finish_twice_is_harmless():
    stream = RequestStream("r")
    stream.put(out(0))
    stream.finish()
    stream.finish()
    assert len([o async for o in stream]) == 1
