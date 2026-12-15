"""What a loop keeps of the lines it reads, and the one report of a store's outage."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Protocol

from personas.failures import StoreUnavailableError
from personas.recall import LookupBounds
from personas.reporting import StoreOutage

if TYPE_CHECKING:
    from collections.abc import Callable

    from agents.member import PlaceRef

    from personas.config import MemoryTarget
    from personas.entries import WindowRead
    from personas.recall import EntrySearch, Hit
    from personas.reporting import Event


class LineStore(Protocol):
    """Keeps the lines of the windows the loops read that no history took, and searches the record; it owns the time
    one write or read may take."""

    async def keep(self, read: WindowRead) -> None:
        """Keeps the lines above the place's read-through mark that the read did not take into his history, with who
        was there; raises ``StoreUnavailableError`` when it cannot now."""
        ...

    async def search(self, search: EntrySearch) -> tuple[Hit, ...]:
        """The entries the search asks for, each with the id of its row, newest first; raises
        ``StoreUnavailableError`` when it cannot answer now."""
        ...


@dataclass(frozen=True)
class Recollection:
    """What a configuration with a memory gives a loop: the store, the bounds of a turn's lookup in it and the days it
    keeps what it holds, which bound his history and his lookups as they bound the sweep."""

    store: LineStore
    lookup: LookupBounds
    keep_days: float

    @classmethod
    def of(cls, store: LineStore, target: MemoryTarget) -> Recollection:
        """The store under the lookup bounds and the keep period of the configuration's memory table."""
        return cls(store, LookupBounds(target.lookup_calls, target.lookup_bytes), target.keep_days)


class Remembering:
    """One loop's way to the store: it keeps each window it reads and searches what is kept for a turn's lookup,
    within the ``memory``'s bounds.

    Without a memory there is nothing kept, and no turn looks. A store that fails a write or a search is reported once
    per outage, shared by both, and the loop goes on without memory meanwhile; the report goes through
    ``report_state``, which names the loop's agent and app.
    """

    def __init__(
        self,
        memory: Recollection | None,
        report_state: Callable[[Event, str | None], None],
    ) -> None:
        self.memory = memory
        self._outage = StoreOutage(report_state)
        self._not_kept: dict[tuple[PlaceRef, str], frozenset[int]] = {}

    async def keep(self, read: WindowRead) -> None:
        """Hands a window to the store, if there is one; its failure is reported once and never reaches the app.

        The seqs a read took into his history stay with the visit until a keep of it succeeds, so the retry does not
        keep them again as lines no history took.
        """
        if self.memory is None or not read.window.entries:
            return
        visit = (read.place, read.window.generation)
        read = replace(read, taken=read.taken | self._not_kept.get(visit, frozenset()))
        try:
            await self.memory.store.keep(read)
        except StoreUnavailableError as unavailable:
            self._not_kept[visit] = read.taken
            self._outage.failed(unavailable.code)
        else:
            self._not_kept.pop(visit, None)
            self._outage.answered()

    async def search(self, memory: Recollection, search: EntrySearch) -> tuple[Hit, ...] | None:
        """The hits a turn's lookup asked for in the ``memory`` the loop was given, or ``None`` after the report of a
        store that could not answer. The caller passes the memory it already holds, so no turn narrows ``self.memory``.

        A defect of the store leaves as itself and ends the runner, except an ``AgentRowsDefectError``, which stops this
        agent alone.
        """
        try:
            found = await memory.store.search(search)
        except StoreUnavailableError as unavailable:
            self._outage.failed(unavailable.code)
            return None
        self._outage.answered()
        return found
