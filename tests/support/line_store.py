"""The real store of the lines, which tells a test what it has kept."""

from __future__ import annotations

import asyncio
from collections import Counter
from typing import TYPE_CHECKING

from personas.memory import PostgresLineStore
from tests.support.hopin import LIMIT_SECONDS
from tests.support.waiting import until_changed

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from personas.entries import WindowRead


class ObservedStore(PostgresLineStore):
    """The real store, which tells which lines it has kept and how many writes have finished, in all and per agent,
    whatever way they ended."""

    def __init__(self, target: DatabaseTarget) -> None:
        super().__init__(target)
        self.finished = 0
        self._finished_by_client_id = Counter[str]()
        self._kept_texts: set[str] = set()
        self._finishing = asyncio.Event()

    async def keep(self, read: WindowRead) -> None:
        try:
            await super().keep(read)
            self._kept_texts.update(line.text for line in read.window.entries)
        finally:
            self.finished += 1
            self._finished_by_client_id[read.client_id] += 1
            self._finishing.set()

    async def until_kept(self, text: str) -> None:
        """Returns once a window that holds the line of this text has been kept."""
        await until_changed(
            self._finishing, lambda: text in self._kept_texts, f"the line {text!r} to be kept", LIMIT_SECONDS
        )

    async def until_finished(self, count: int) -> None:
        await until_changed(self._finishing, lambda: self.finished >= count, f"{count} keep(s) finished", LIMIT_SECONDS)

    async def until_finished_for(self, client_id: str) -> None:
        await until_changed(
            self._finishing,
            lambda: bool(self._finished_by_client_id[client_id]),
            f"a keep finished for client {client_id}",
            LIMIT_SECONDS,
        )
