"""The one bounded wait of the test support: it ends in an assertion naming what was waited for."""

from __future__ import annotations

import asyncio
import inspect
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

POLL_SECONDS = 0.05
WAIT_LIMIT_SECONDS = 60
"""A process imports the runner and talks to Postgres before it logs anything, which a loaded machine slows."""


async def until(
    condition: Callable[[], bool | Awaitable[bool]], why: str, limit_seconds: float = WAIT_LIMIT_SECONDS
) -> None:
    """Returns once the condition holds; fails after the limit, naming what was waited for."""
    try:
        async with asyncio.timeout(limit_seconds):
            while True:
                holds = condition()
                if inspect.isawaitable(holds):
                    holds = await holds
                if holds:
                    return
                await asyncio.sleep(POLL_SECONDS)
    except TimeoutError:
        raise AssertionError(f"never happened: {why}") from None
