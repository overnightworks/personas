"""The ownership of a runner that no other pod competes with, and agent histories kept in memory."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from itertools import takewhile
from typing import TYPE_CHECKING

from personas.entries import Entry, HistoryDelta, KeptHistory, KeptTurns, UntoldEntry
from personas.failures import StaleGenerationError
from personas.ownership import taken_over
from tests.support.hopin import LIMIT_SECONDS
from tests.support.waiting import until_changed

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from typing import NoReturn

    from personas.ownership import ServeAgent

NOTHING_KEPT = KeptHistory(0, (), 0, ())


class SchemaAtHead:
    """A database whose schema is at its head."""

    async def require_head(self) -> None:
        return None


def _set_event() -> asyncio.Event:
    event = asyncio.Event()
    event.set()
    return event


@dataclass
class KeptHistories:
    """Each agent's history as a test sets it, his generation renewed at each takeover, every delta written, in order,
    and the turns written last; a write under a generation not current is refused. A test holds the writes by clearing
    ``may_write``."""

    kept: dict[str, KeptHistory] = field(default_factory=dict[str, KeptHistory])
    generations: dict[str, int] = field(default_factory=dict[str, int])
    written: list[tuple[str, HistoryDelta]] = field(default_factory=list[tuple[str, HistoryDelta]])
    turns: dict[str, KeptTurns] = field(default_factory=dict[str, KeptTurns])
    may_write: asyncio.Event = field(default_factory=_set_event, repr=False)
    _wrote: asyncio.Event = field(default_factory=asyncio.Event, repr=False)

    async def until_written(self, holds: Callable[[], bool]) -> None:
        """Returns once ``holds`` is true after a write, or at once when it already is."""
        await until_changed(self._wrote, holds, "the written histories to hold", LIMIT_SECONDS)

    def entries(self) -> list[Entry]:
        """Every entry written, in order."""
        return [entry for _, delta in self.written for entry in history_gained(delta)]

    def recorded(self) -> list[tuple[int, Entry]]:
        """Every entry written for the record, in order, with the ordinal it was handed."""
        return [
            (delta.kept_first + offset, entry) for _, delta in self.written for offset, entry in enumerate(delta.kept)
        ]

    def untold(self) -> list[tuple[int, UntoldEntry]]:
        """Every decision written for the record, in order, with the position it was handed; one handed again is
        listed once, as the record keeps it."""
        positioned = {
            delta.untold_first + offset: decision
            for _, delta in self.written
            for offset, decision in enumerate(delta.untold)
        }
        return sorted(positioned.items())

    def untold_of[Untold: UntoldEntry](self, kind: type[Untold]) -> list[Untold]:
        """The decisions of one kind written for the record, in order."""
        return [each for _, each in self.untold() if isinstance(each, kind)]

    async def until_untold[Untold: UntoldEntry](self, kind: type[Untold], count: int) -> list[Untold]:
        """The decisions of one kind written for the record, once ``count`` were."""
        await self.until_written(lambda: len(self.untold_of(kind)) >= count)
        return self.untold_of(kind)

    async def take_over(self, client_id: str) -> int:
        self.generations[client_id] = self.generations.get(client_id, 0) + 1
        return self.generations[client_id]

    async def load(self, client_id: str) -> KeptHistory:
        return self.kept.get(client_id, NOTHING_KEPT)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        await self.may_write.wait()
        await self._take(client_id, generation, delta, turns)

    async def _take(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        """Takes a write the gate let through."""
        if generation != self.generations.get(client_id):
            raise StaleGenerationError
        if delta is not None:
            self.written.append((client_id, delta))
            self.kept[client_id] = _kept_after(self.kept.get(client_id, NOTHING_KEPT), delta)
        self.turns[client_id] = turns
        self._wrote.set()


def history_gained(delta: HistoryDelta) -> tuple[Entry, ...]:
    """The entries the delta hands the record that its history holds: those from ``left_out`` on."""
    return delta.kept[max(delta.left_out - delta.kept_first, 0) :]


def _kept_after(kept: KeptHistory, delta: HistoryDelta) -> KeptHistory:
    """What the store keeps of a history once it took ``delta``: the entries and turns it held that the delta does not
    drop, then the delta's; an entry it holds is never written again."""
    held = kept.entries[delta.left_out - kept.first :]
    written = max(kept.first + len(kept.entries) - max(delta.kept_first, delta.left_out), 0)
    entries = (*held, *history_gained(delta)[written:])
    told = (*kept.told[: delta.first_told - kept.first_told], *delta.told)
    dropped = sum(1 for _ in takewhile(lambda turn: turn.through <= delta.left_out, told))
    return KeptHistory(delta.left_out, entries, kept.first_told + dropped, told[dropped:])


class AllAgentsOwned:
    """Serves every agent without a lock and without a grace, his history kept in ``histories``."""

    def __init__(self, histories: KeptHistories | None = None) -> None:
        self.histories = histories or KeptHistories()

    async def serve(
        self, client_ids: Sequence[str], serve_agent: ServeAgent, contending: Callable[[], None]
    ) -> NoReturn:
        contending()
        async with asyncio.TaskGroup() as group:
            for each in client_ids:
                group.create_task(serve_agent(await taken_over(self.histories, each)))
            while True:
                await asyncio.Event().wait()
