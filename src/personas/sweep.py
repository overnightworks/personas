"""The sweep: the task that removes what the agents kept longer than the keep period, beside the loops: the entries and
answered turns of their histories and the record's entries."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from personas.failures import StoreUnavailableError
from personas.recall import SECONDS_PER_MINUTE, swept_before
from personas.reporting import Event, StateChange, StoreOutage

if TYPE_CHECKING:
    from datetime import datetime

    from personas.clock import Clock
    from personas.config import MemoryTarget
    from personas.reporting import Reporter


@dataclass(frozen=True)
class Swept:
    """What one sweep removed: entries of the record, and the entries and answered turns of his history; and how many
    of the rows and turns that left are ones whose people ids cannot be read."""

    entries: int
    history: int
    turns: int
    unreadable: int = 0


class SweptStore(Protocol):
    """What the sweep asks of the store."""

    async def erase_before(self, first_read_before: datetime) -> Swept:
        """Deletes, of each agent it locks, the prefix of his history that was first read before the time, the answered
        turns it ended and every entry of the record that entered before it and that no history holds, whatever their
        columns hold, frees the people no row and no answered turn names any more, and returns how many left;
        ``StoreUnavailableError`` when it cannot now."""
        ...


async def sweep_memory(store: SweptStore, memory: MemoryTarget, clock: Clock, report: Reporter) -> None:
    """Sweeps once and then after every ``sweep_minutes``; it ends when nothing is ever swept or after the first
    sweep when the minutes are infinite. A store that cannot be reached is reported once per outage."""
    outage = StoreOutage(lambda event, code: report(StateChange(event, None, None, code)))
    while (cutoff := swept_before(clock.wall(), memory.keep_days)) is not None:
        try:
            removed = await store.erase_before(cutoff)
        except StoreUnavailableError as unavailable:
            outage.failed(unavailable.code)
        else:
            outage.answered()
            if removed.entries or removed.history or removed.turns:
                report(
                    StateChange(
                        Event.SWEPT,
                        None,
                        None,
                        entries=removed.entries,
                        history=removed.history,
                        turns=removed.turns,
                        unreadable=removed.unreadable or None,
                    )
                )
        if math.isinf(memory.sweep_minutes):
            return
        await clock.sleep(memory.sweep_minutes * SECONDS_PER_MINUTE)
