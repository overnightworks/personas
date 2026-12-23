"""The memory's lines and its erase: the lines of the windows the loops read that no history took, which
``PostgresLineStore`` keeps and searches with the rest of the record, and ``PostgresMemory``, which erases everything
the agents keep.

A line is identified by the agent, the app, the place, the visit and its ``seq``, and a place's read-through mark says
how far its visit is kept, so reading a window again keeps only what is past it and the time of the first read stands.
The history stores in ``history_store``, the connection and the migration in ``database``. No database error reaches a
log or a traceback with a parameter or a row in it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from decimal import Decimal
from itertools import batched, chain
from typing import TYPE_CHECKING, Final, cast

from agents.member import PlaceRef
from sqlalchemy import Text, case, delete, func, literal, select, text, true
from sqlalchemy.dialects.postgresql import insert

from personas.database import PostgresStore
from personas.entries import ReadMark, Visit, WindowRead, lines_past
from personas.failures import STORE_DEFECT_CODE, AgentRowsDefectError
from personas.history_store import HISTORY_HELD, cut_delete_and_free_aged, renewed, turns_carried
from personas.people import people_deleted, people_ids, stamp_columns_of, stamps_read
from personas.recall import Hit
from personas.record_columns import RECORD_ROWS_PER_STATEMENT, record_values
from personas.record_search import line_seq, recorded_entries
from personas.record_words import LINE_KIND, SIMPLE_CONFIGURATION
from personas.stored import entry_from_stored, untold_line_rows, untold_lines
from personas.sweep import Swept
from personas.tables import (
    AGENT_OWNER,
    ANSWERED_TURNS,
    HISTORY_ENTRIES,
    KEPT_ENTRIES,
    PEOPLE,
    READ_MARKS,
    without_nul,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from datetime import datetime

    from agents.member import PlaceEntry, PlaceWindow
    from sqlalchemy import ColumnElement, Insert, Table
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.entries import ToldEntry
    from personas.recall import EntrySearch

LINES_PER_KEEP: Final = 250
"""The most lines one keep transaction takes, so that a window of thousands of lines, each naming people the record has
not met, keeps in transactions that each stay far below the default ``write_seconds``."""


@dataclass(frozen=True)
class KeptVisit:
    """What one agent keeps of one visit: how many lines, and the first and the last time one of them was first read."""

    client_id: str
    visit: Visit
    lines: int
    first_read_at: datetime
    last_read_at: datetime


@dataclass(frozen=True)
class MemoryErased:
    entries: int
    kept_entries: int
    answered_turns: int


async def _owner_held(connection: AsyncConnection, client_id: str) -> None:
    """Share-locks the agent's owner row until the transaction ends, which an erase's renewal waits for."""
    await connection.execute(
        select(AGENT_OWNER.c.client_id).where(AGENT_OWNER.c.client_id == client_id).with_for_update(read=True)
    )


async def _place_held(connection: AsyncConnection, place: dict[str, str]) -> None:
    """Takes the place's transaction-scoped advisory lock."""
    await connection.execute(
        text("SELECT pg_advisory_xact_lock(hashtextextended(:place, 0))"),
        {"place": json.dumps([place["client_id"], place["app"], place["place_kind"], place["place_id"]])},
    )


async def _read_mark(connection: AsyncConnection, place: dict[str, str]) -> ReadMark | None:
    """The place's read-through mark, locked until the transaction ends."""
    row = (
        await connection.execute(
            select(READ_MARKS.c.generation, READ_MARKS.c.seq)
            .where(*(READ_MARKS.c[name] == value for name, value in place.items()))
            .with_for_update()
        )
    ).first()
    return None if row is None else ReadMark(row.generation, int(row.seq))


def _marked(place: dict[str, str], generation: str, seq: int) -> Insert:
    """The mark moved to the seq; within one visit it never moves back."""
    marked = insert(READ_MARKS).values(place | {"generation": generation, "seq": seq})
    same_visit = READ_MARKS.c.generation == marked.excluded.generation
    return marked.on_conflict_do_update(
        index_elements=[READ_MARKS.c.client_id, READ_MARKS.c.app, READ_MARKS.c.place_kind, READ_MARKS.c.place_id],
        set_={
            "generation": marked.excluded.generation,
            "seq": case((same_visit, func.greatest(READ_MARKS.c.seq, marked.excluded.seq)), else_=marked.excluded.seq),
        },
    )


async def _held_line_seqs(
    connection: AsyncConnection, place: dict[str, str], generation: str, lines: tuple[PlaceEntry, ...]
) -> frozenset[int]:
    """The seqs of the lines (ascending) that the record holds a line row of, told or not."""
    held = select(line_seq(KEPT_ENTRIES)).where(
        *(KEPT_ENTRIES.c[name] == value for name, value in place.items()),
        KEPT_ENTRIES.c.generation == generation,
        KEPT_ENTRIES.c.kind == LINE_KIND,
        line_seq(KEPT_ENTRIES).between(Decimal(lines[0].seq), Decimal(lines[-1].seq)),
    )
    return frozenset(int(seq) for seq in (await connection.execute(held)).scalars())


class PostgresLineStore(PostgresStore):
    """Keeps the lines of the windows the loops read that no history took, and searches the record."""

    async def keep(self, read: WindowRead) -> None:
        """Keeps the window's lines above its place's read-through mark that no history took as rows of the record
        without an ordinal and moves the mark past all of them, or raises ``StoreUnavailableError`` or
        ``StoreDefectError`` with a code. The lines go ``LINES_PER_KEEP`` at a time, each batch in its own transaction
        that moves the mark, so a failed keep keeps the batches before it, and a batch leaves out the lines the record
        holds."""
        place = {
            "client_id": read.client_id,
            "app": read.app,
            "place_kind": without_nul(read.place.kind),
            "place_id": without_nul(read.place.id),
        }
        window = read.window.model_copy(update={"generation": without_nul(read.window.generation)})
        more = True
        while more:
            more = await self._keep_batch(place, read, window)

    async def _keep_batch(self, place: dict[str, str], read: WindowRead, window: PlaceWindow) -> bool:
        """Keeps the next batch of lines past the mark and answers whether lines remain.

        The locks come in one order: the agent's owner row first, so an erase waits for this keep and would otherwise
        miss the people row it adds; the place's advisory lock; then the mark row and the people rows, in
        ``(iss, sub)`` order as an erase locks them, so no two deadlock.

        Its rows are those of a record kept beyond his history: the runner has a line store only with a ``[memory]``.
        """
        async with self._bounded_transaction() as connection:
            await _owner_held(connection, read.client_id)
            await _place_held(connection, place)
            mark = await _read_mark(connection, place)
            past = lines_past(window, mark)
            if not past:
                return False
            pending = untold_lines(read, past, await _held_line_seqs(connection, place, window.generation, past))
            batch = pending[:LINES_PER_KEEP]
            rows = untold_line_rows(read, window.generation, batch)
            ids = await people_ids(connection, read.client_id, chain.from_iterable(row.principals() for row in rows))
            for rows_of_statement in batched(rows, RECORD_ROWS_PER_STATEMENT, strict=False):
                await connection.execute(
                    insert(KEPT_ENTRIES).values(
                        [
                            record_values(read.client_id, row, ids, keeping_record=True, in_history=False)
                            for row in rows_of_statement
                        ]
                    )
                )
            more = len(batch) < len(pending)
            await connection.execute(_marked(place, window.generation, (batch if more else past)[-1].seq))
            return more

    async def search(self, search: EntrySearch) -> tuple[Hit, ...]:
        """The entries of the agent's place that hold every word of the text, each with the id of its row, newest first,
        at most the rows asked for: those of the record below the ordinal, of every kind, and its lines no turn was
        told that were first read before the time, each with the stamp and the ``derived_from`` its row names. A text
        without a word matches every entry.

        It raises as a write does: ``StoreUnavailableError`` or ``StoreDefectError`` with a code, never the text
        searched for; a row no write made, or one that names a person no ``people`` row holds, is an
        ``AgentRowsDefectError``, which stops this agent alone.
        """
        words = func.plainto_tsquery(SIMPLE_CONFIGURATION, literal(without_nul(search.text), Text))
        try:
            async with self._bounded_transaction(repeatable_read=True) as connection:
                stored = (await connection.execute(recorded_entries(search, words))).all()
                stamps = await stamps_read(connection, search.client_id, [stamp_columns_of(row) for row in stored])
            return tuple(
                Hit(row.id, cast("ToldEntry", entry_from_stored(row.entry)), stamp, derived_from)
                for row, (stamp, derived_from) in zip(stored, stamps, strict=True)
            )
        except ValueError:
            raise AgentRowsDefectError(STORE_DEFECT_CODE) from None

    async def kept_visits(self, client_id: str | None) -> tuple[KeptVisit, ...]:
        """Every agent's visits, or those of one agent, ordered by agent and first read; no line's content."""
        visit = (
            KEPT_ENTRIES.c.client_id,
            KEPT_ENTRIES.c.app,
            KEPT_ENTRIES.c.place_kind,
            KEPT_ENTRIES.c.place_id,
            KEPT_ENTRIES.c.generation,
        )
        first_read_at = func.min(KEPT_ENTRIES.c.at)
        statement = (
            select(*visit, func.count(), first_read_at, func.max(KEPT_ENTRIES.c.at))
            .where(KEPT_ENTRIES.c.kind == LINE_KIND)
            .group_by(*visit)
            .order_by(KEPT_ENTRIES.c.client_id, first_read_at, *visit[1:])
        )
        if client_id is not None:
            statement = statement.where(KEPT_ENTRIES.c.client_id == client_id)
        async with self._bounded_transaction() as connection:
            rows = (await connection.execute(statement)).all()
        return tuple(
            KeptVisit(agent, Visit(app, PlaceRef(kind=kind, id=place_id), generation), count, first, last)
            for agent, app, kind, place_id, generation, count, first, last in rows
        )

    async def erase_before(self, first_read_before: datetime) -> Swept:
        """Deletes, in one transaction and of the agents whose owner rows it locks, the prefix of each history that was
        first read before the time with the answered turns it ended, and every entry of the record that entered before
        it and whose row holds no ``history_json``, frees their people that no row and no answered turn names any
        more, and returns how many of each left."""
        async with self._bounded_transaction() as connection:
            entries, history, turns, unreadable = await cut_delete_and_free_aged(connection, first_read_before)
            return Swept(entries, history, turns, unreadable)


class PostgresMemory(PostgresStore):
    """Everything the agents keep in the database, as ``personas memory erase`` deletes it: their history entries,
    record and answered turns, all of them or none.

    An erase renews the generation of each agent it erases in the same transaction, so his owner's next write is
    refused: the owner stops him and takes him over again from the erased history, instead of writing back what it
    still holds in memory. His kept turns stay and come along to the renewed generation, so where reading his places
    stands holds across the erase."""

    async def erase_agent(self, client_id: str) -> MemoryErased:
        """Deletes the agent's history and record, and the people they name, in one transaction, renewing his
        generation, and returns how much."""
        return await self._erase(lambda table: table.c.client_id == client_id)

    async def erase_all(self) -> MemoryErased:
        """Deletes every agent's history, record and people in one transaction, renewing every generation, and
        returns how much; the schema stays."""
        return await self._erase(lambda _: true())

    async def _erase(self, erased: Callable[[Table], ColumnElement[bool]]) -> MemoryErased:
        """Erases, in one transaction, the rows ``erased`` selects of each table. The history entries it counts are the
        record's rows that held ``history_json``; the rows of ``history_entries``, which a release before this one
        wrote, leave uncounted."""
        record = delete(KEPT_ENTRIES).where(erased(KEPT_ENTRIES)).returning(HISTORY_HELD.label("held")).cte("erased")
        counts = select(func.count().filter(record.c.held), func.count()).select_from(record)
        turns = delete(ANSWERED_TURNS).where(erased(ANSWERED_TURNS))
        async with self._bounded_transaction() as connection:
            await connection.execute(renewed(erased(AGENT_OWNER)))
            await connection.execute(turns_carried(erased(AGENT_OWNER)))
            # The renewal above waited for every keep in flight, so the people delete sees the people each added.
            await people_deleted(connection, erased(PEOPLE))
            await connection.execute(delete(HISTORY_ENTRIES).where(erased(HISTORY_ENTRIES)))
            entries, kept_entries = (await connection.execute(counts)).one()
            return MemoryErased(entries, kept_entries, (await connection.execute(turns)).rowcount)
