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


async def test_a_hang_of_the_newer_of_two_requests_of_one_length_ends_only_the_newer_ones_bound():
    clock = FakeClock()
    held = HeldCallTimes(clock)
    release = asyncio.Event()

    async def answers_when_released(reply: Reply) -> None:
        await release.wait()

    async def bounded_wait() -> None:
        async with clock.timeout(CALL_SECONDS):
            await asyncio.Event().wait()

    older, newer = (asyncio.create_task(bounded_wait()) for _ in range(2))
    await asyncio.sleep(0)
    requests = [
        asyncio.create_task(held.answers_under(CALL_SECONDS, answers_when_released)(cast("Reply", None))),
        asyncio.create_task(held.hangs_past(CALL_SECONDS)(cast("Reply", None))),
    ]
    done, pending = await asyncio.wait({older, newer}, timeout=1, return_when=asyncio.FIRST_COMPLETED)
    await asyncio.sleep(0)
    for each in (older, newer, *requests):
        each.cancel()

    assert (done, pending) == ({newer}, {older})
    assert isinstance(next(iter(done)).exception(), TimeoutError)
