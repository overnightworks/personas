"""A store of lines the tests of the loop script: what it keeps, finds and fails with."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from personas.remembering import Recollection
from tests.support.fakes import memory_target
from tests.support.history import hits_found
from tests.support.hopin import LIMIT_SECONDS
from tests.support.waiting import until_notified, until_set

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from personas.entries import ToldEntry, WindowRead
    from personas.failures import StoreUnavailableError
    from personas.recall import EntrySearch, Hit
    from personas.sweep import Swept


class ScriptedStore:
    """Keeps what it is handed, or fails with the failure it is told to, or waits for a release first; it answers a
    search with the lines it is told to give, the row id of each its position from one, or fails with the failure it is
    told to."""

    def __init__(self) -> None:
        self.kept: list[WindowRead] = []
        self.failure: StoreUnavailableError | None = None
        self.searches: list[EntrySearch] = []
        self.found: tuple[ToldEntry, ...] = ()
        self.search_failure: Exception | None = None
        self.on_search_failure: Callable[[], None] = lambda: None
        self.waiting = asyncio.Event()
        self.release: asyncio.Event | None = None
        self.attempts = 0
        self._attempted = asyncio.Condition()

    async def until_waiting(self) -> None:
        await until_set(self.waiting, "the store to wait", LIMIT_SECONDS)

    async def until_attempts(self, count: int) -> None:
        await until_notified(
            self._attempted, lambda: self.attempts >= count, f"{count} attempt(s) to keep", LIMIT_SECONDS
        )

    async def keep(self, read: WindowRead) -> None:
        async with self._attempted:
            self.attempts += 1
            self._attempted.notify_all()
        if self.release is not None:
            self.waiting.set()
            await self.release.wait()
        if self.failure is not None:
            raise self.failure
        self.kept.append(read)

    async def search(self, search: EntrySearch) -> tuple[Hit, ...]:
        self.searches.append(search)
        if self.search_failure is not None:
            self.on_search_failure()
            raise self.search_failure
        return hits_found(self.found)

    async def erase_before(self, first_read_before: datetime) -> Swept:
        raise AssertionError("a test about the loop swept")

    def seqs_kept(self) -> list[int]:
        return [line.seq for read in self.kept for line in read.window.entries]


def stored_in(runner, store: ScriptedStore, **memory_fields) -> None:
    """The runner keeps and looks up through the scripted store, as a configuration with a memory table does."""
    target = replace(memory_target(), **memory_fields)
    runner.memory = Recollection.of(store, target)
    runner.config = replace(runner.config, memory=target)
