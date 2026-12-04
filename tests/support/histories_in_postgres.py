"""The histories a runner test holds, which every write also reaches in the real store, record included."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tests.support.hopin import LIMIT_SECONDS
from tests.support.ownership import KeptHistories

if TYPE_CHECKING:
    from collections.abc import Callable

    from personas.entries import HistoryDelta, KeptTurns
    from personas.memory import PostgresHistoryStore


@dataclass
class HistoriesInPostgres(KeptHistories):
    """The histories a runner test holds, which every write also reaches in the real store, record included."""

    postgres: PostgresHistoryStore | None = None
    owned: dict[str, int] = field(default_factory=dict[str, int])
    _wrote: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    async def until_written(self, holds: Callable[[], bool]) -> None:
        """Returns once ``holds`` is true after a write, or at once when it already is."""
        async with asyncio.timeout(LIMIT_SECONDS):
            while not holds():
                self._wrote.clear()
                await self._wrote.wait()

    async def take_over(self, client_id: str) -> int:
        assert self.postgres is not None
        self.owned[client_id] = await self.postgres.take_over(client_id)
        return await super().take_over(client_id)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        assert self.postgres is not None
        await self.postgres.write(client_id, self.owned[client_id], delta, turns)
        await super().write(client_id, generation, delta, turns)
        self._wrote.set()
