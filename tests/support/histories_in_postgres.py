"""The histories a runner test holds, which every write also reaches in the real store, record included."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from tests.support.ownership import KeptHistories

if TYPE_CHECKING:
    from personas.entries import HistoryDelta, KeptTurns
    from personas.history_store import PostgresHistoryStore


@dataclass
class HistoriesInPostgres(KeptHistories):
    """The histories a runner test holds, which every write also reaches in the real store, record included."""

    postgres: PostgresHistoryStore | None = None
    owned: dict[str, int] = field(default_factory=dict[str, int])
    may_write: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    def __post_init__(self) -> None:
        self.may_write.set()

    async def take_over(self, client_id: str) -> int:
        assert self.postgres is not None
        self.owned[client_id] = await self.postgres.take_over(client_id)
        return await super().take_over(client_id)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        assert self.postgres is not None
        await self.may_write.wait()
        await self.postgres.write(client_id, self.owned[client_id], delta, turns)
        await super().write(client_id, generation, delta, turns)
