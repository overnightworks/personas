"""The bounded waits of the test support: each ends in an assertion naming what was waited for."""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

POLL_SECONDS = 0.05


async def until(condition: Callable[[], bool | Awaitable[bool]], why: str, limit_seconds: float) -> None:
    """Returns once the condition holds; fails after the limit, naming what was waited for."""

    async def polled() -> None:
        while True:
            holds = condition()
            if inspect.isawaitable(holds):
                holds = await holds
            if holds:
                return
            await asyncio.sleep(POLL_SECONDS)

    await bounded(polled(), why, limit_seconds)


async def until_changed(changed: asyncio.Event, reached: Callable[[], bool], why: str, limit_seconds: float) -> None:
    """Returns once ``reached`` holds, looking again each time ``changed`` is set; fails after the limit."""

    async def looked_at() -> None:
        while not reached():
            changed.clear()
            await changed.wait()

    await bounded(looked_at(), why, limit_seconds)


async def until_notified(
    condition: asyncio.Condition, reached: Callable[[], bool], why: str, limit_seconds: float
) -> None:
    """Returns once ``reached`` holds, looking again each time the condition is notified; fails after the limit."""

    async def looked_at() -> None:
        async with condition:
            await condition.wait_for(reached)

    await bounded(looked_at(), why, limit_seconds)


async def until_set(event: asyncio.Event, why: str, limit_seconds: float) -> None:
    """Returns once the event is set; fails after the limit."""
    await bounded(event.wait(), why, limit_seconds)


async def bounded[Result](awaited: Awaitable[Result], why: str, limit_seconds: float) -> Result:
    """Returns what ``awaited`` returns; fails after the limit, naming what was waited for."""
    try:
        async with asyncio.timeout(limit_seconds):
            return await awaited
    except TimeoutError:
        raise AssertionError(f"never happened: {why}") from None
