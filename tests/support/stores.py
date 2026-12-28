"""One store over a database of its own, closed with it: what a test builds that needs a store beside no other."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

from sqlalchemy.ext.asyncio import create_async_engine

from personas.database import connected

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable

    from sqlalchemy.ext.asyncio import AsyncEngine

    from personas.config import DatabaseTarget
    from personas.database import Database


@asynccontextmanager
async def store_over[Store](
    target: DatabaseTarget,
    build: Callable[[Database], Store],
    engine_factory: Callable[..., AsyncEngine] = create_async_engine,
) -> AsyncGenerator[Store]:
    """The store ``build`` makes over the target's database, which is closed at the end."""
    async with connected(target, engine_factory) as database:
        yield build(database)
