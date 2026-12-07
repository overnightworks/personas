"""The held call times: a hanging request ends its own bound and no other request's bound of the same length."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, cast

import pytest

from tests.support.fakes import FakeClock, HeldCallTimes

if TYPE_CHECKING:
    from tests.support.wire import Reply

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

CALL_SECONDS = 5.0


async def test_a_hang_ends_only_one_of_two_concurrent_bounds_of_one_length():
    clock = FakeClock()
    hang = HeldCallTimes(clock).hangs_past(CALL_SECONDS)

    async def bounded_wait() -> None:
        async with clock.timeout(CALL_SECONDS):
            await asyncio.Event().wait()

    first, second = (asyncio.create_task(bounded_wait()) for _ in range(2))
    await asyncio.sleep(0)
    hanging = asyncio.create_task(hang(cast("Reply", None)))
    done, pending = await asyncio.wait({first, second}, timeout=1, return_when=asyncio.FIRST_COMPLETED)
    await asyncio.sleep(0)
    for each in (first, second, hanging):
        each.cancel()

    assert (done, pending) == ({first}, {second})
    assert isinstance(next(iter(done)).exception(), TimeoutError)
