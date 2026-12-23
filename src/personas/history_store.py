"""Each agent's history and the generation that fences it: the entries and answered turns his history holds, the record
of every entry it took, and the turns he keeps, written by the pod that owns him."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import partial
from itertools import batched, chain
from typing import TYPE_CHECKING, Final

from sqlalchemy import and_, delete, func, select, update
from sqlalchemy.dialects.postgresql import insert

from personas.database import PostgresStore
from personas.entries import NO_TURNS_KEPT, KeptHistory
from personas.failures import STORE_DEFECT_CODE, AgentRowsDefectError, OrdinalReusedError, StaleGenerationError
from personas.people import (
    PRINTED_LISTENERS,
    PRINTED_STAMP_COLUMNS,
    STAMP_COLUMNS,
    parties_column,
    parties_read,
    people_freed,
    people_ids,
    people_listed,
    people_listed_printed,
    people_named,
    people_named_printed,
    principals_read,
    stamp_columns_of,
    stamps_mapped,
    unnamed_people_freed,
)
from personas.record_columns import RECORD_ROWS_PER_STATEMENT, record_values
from personas.stored import (
    HISTORY_ONLY_KINDS,
    entry_restored,
    history_begins,
    history_first,
    kept_beyond_history,
    record_rows,
    stored_turn,
    stored_turns,
    turn_from_stored,
    turns_from_stored,
    untold_rows,
)
from personas.tables import AGENT_OWNER, AGENT_TURNS, ANSWERED_TURNS, HISTORY_ENTRIES, KEPT_ENTRIES

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping, Sequence
    from datetime import datetime

    from agents.turn import Principal
    from sqlalchemy import ColumnElement, Select, Update
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.config import DatabaseTarget
    from personas.entries import Entry, HistoryDelta, KeptTurns
    from personas.stored import RecordRow

_RENEWED_GENERATION: Final = AGENT_OWNER.c.generation + 1
"""An agent's next generation, which a takeover and an erase both set: every write under the one before is refused."""


@dataclass(frozen=True)
class KeptAgentHistory:
    """What one agent's history holds: how many entries and answered turns, and the time of its first and last entry."""

    client_id: str
    entries: int
    answered_turns: int
    first_at: datetime
    last_at: datetime


@dataclass(frozen=True)
class KeptRecord:
    """What the record holds of one agent's entries of one kind: how many, and the time of the first and the last."""

    client_id: str
    kind: str
    entries: int
    first_at: datetime
    last_at: datetime


def _turn_rows(client_id: str, delta: HistoryDelta, ids: Mapping[Principal, int]) -> list[dict[str, object]]:
    return [
        {
            "client_id": client_id,
            "ordinal": ordinal,
            "through": turn.through,
            "turn": json.dumps(stored_turn(turn)),
            "listeners": parties_column(turn.listeners, ids),
        }
        for ordinal, turn in enumerate(delta.told, start=delta.first_told)
    ]


class PostgresHistoryStore(PostgresStore):
    """Keeps each agent's history and turns: his entries by ordinal, his answered turns and his kept turns, written by
    the pod that owns him.

    A pod that takes an agent over renews his generation, and every write carries the writer's; one whose generation
    is no longer current is refused and changes nothing, so a pod that lost an agent cannot write over his new owner.

    Every entry his history takes is a row of the record while his history holds it. ``keeping_record`` says whether
    the runner keeps the record beyond his history: its rows are then kept, except those of a skill and a load, and
    otherwise they leave with the cut. A row the record holds is never written again, so a cut stands.
    """

    def __init__(self, target: DatabaseTarget, *, keeping_record: bool) -> None:
        super().__init__(target)
        self._keeping_record = keeping_record

    async def take_over(self, client_id: str) -> int:
        """Renews the agent's generation and returns it: every write with an older one is refused from now on. His kept
        turns come along when they are of the generation before; older ones are dropped, so he resumes without any.

        It writes nothing of his history: the record holds it already, and ``load`` reads it from there. With a record
        kept, every row his history holds is kept from now on.
        """
        statement = (
            insert(AGENT_OWNER)
            .values(client_id=client_id, generation=1)
            .on_conflict_do_update(index_elements=[AGENT_OWNER.c.client_id], set_={"generation": _RENEWED_GENERATION})
            .returning(AGENT_OWNER.c.generation)
        )
        async with self._bounded_transaction() as connection:
            generation = (await connection.execute(statement)).scalar_one()
            await connection.execute(turns_carried(AGENT_OWNER.c.client_id == client_id))
            await connection.execute(
                delete(AGENT_TURNS).where(AGENT_TURNS.c.client_id == client_id, AGENT_TURNS.c.generation != generation)
            )
            if self._keeping_record:
                await connection.execute(_marked_kept(client_id))
            return generation

    async def generation(self, client_id: str) -> int | None:
        """The agent's current generation; none before his first owner took him."""
        statement = select(AGENT_OWNER.c.generation).where(AGENT_OWNER.c.client_id == client_id)
        async with self._bounded_transaction() as connection:
            return (await connection.execute(statement)).scalar_one_or_none()

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        """Writes the delta, if any, and the turns in one transaction while ``generation`` is the agent's current one,
        or raises ``StaleGenerationError`` and writes nothing. It cuts his history at the later of the delta's first
        entry and the store's, so a delta written again brings back nothing a cut removed while the record holds a row
        at or after that cut."""
        async with self._bounded_transaction() as connection:
            # The row lock holds a take-over, a sweep and a second write of his back until this write has committed,
            # and so does the line keep of ``PostgresLineStore``, the record's second writer when the runner keeps it:
            # it adds rows and the people they name, which this write's cut must see.
            current = (
                select(AGENT_OWNER.c.generation)
                .where(AGENT_OWNER.c.client_id == client_id, AGENT_OWNER.c.generation == generation)
                .with_for_update()
            )
            if (await connection.execute(current)).first() is None:
                raise StaleGenerationError
            stored = json.dumps(stored_turns(turns), ensure_ascii=False)
            await connection.execute(
                insert(AGENT_TURNS)
                .values(client_id=client_id, turns=stored, generation=generation)
                .on_conflict_do_update(
                    index_elements=[AGENT_TURNS.c.client_id], set_={"turns": stored, "generation": generation}
                )
            )
            if delta is not None:
                await self._append(connection, client_id, generation, delta)

    async def _kept_rows(
        self,
        connection: AsyncConnection,
        client_id: str,
        first: int,
        entries: Sequence[Entry],
        left_out: int,
        before: int,
    ) -> list[tuple[RecordRow, bool]]:
        """The rows of ``entries``, the first of them at the ordinal ``first``, that the record has to write, each with
        whether his history holds its entry, which it does from the ordinal ``before`` on, where the write cuts it.
        ``left_out`` is the delta's own first entry, at or below ``before``.

        A row the record holds is never written again. An entry below ``left_out`` left his history before this write
        and is written only when the record keeps it; one from ``left_out`` up to ``before`` left by a cut the store
        already made, and stays gone. An ordinal the record holds with another time or kind is no entry written again,
        but one an erase by an older release left behind: it raises ``OrdinalReusedError``, and the transaction takes
        nothing.
        """
        rows = record_rows(first, entries)
        if not rows:
            return []
        held = select(KEPT_ENTRIES.c.ordinal, KEPT_ENTRIES.c.at, KEPT_ENTRIES.c.kind).where(
            KEPT_ENTRIES.c.client_id == client_id,
            KEPT_ENTRIES.c.ordinal.between(first, first + len(rows) - 1),
        )
        held_as: dict[int, tuple[datetime, str]] = {
            ordinal: (at, kind) for ordinal, at, kind in await connection.execute(held)
        }
        numbered = list(enumerate(rows, start=first))
        if any(held_as.get(ordinal, (row.at, row.kind)) != (row.at, row.kind) for ordinal, row in numbered):
            raise OrdinalReusedError(STORE_DEFECT_CODE)
        return [
            (row, ordinal >= before)
            for ordinal, row in numbered
            if ordinal not in held_as
            and (
                ordinal >= before
                or (ordinal < left_out and kept_beyond_history(row.kind, keeping_record=self._keeping_record))
            )
        ]

    async def _insert_kept(
        self,
        connection: AsyncConnection,
        client_id: str,
        rows: Sequence[tuple[RecordRow, bool]],
        ids: Mapping[Principal, int],
    ) -> None:
        """Inserts the rows of told entries in bounded batches."""
        values = [
            record_values(client_id, row, ids, keeping_record=self._keeping_record, in_history=in_history)
            for row, in_history in rows
        ]
        for batch in batched(values, RECORD_ROWS_PER_STATEMENT, strict=False):
            await connection.execute(insert(KEPT_ENTRIES).values(batch))

    async def _insert_untold(
        self,
        connection: AsyncConnection,
        client_id: str,
        rows: Sequence[RecordRow],
        ids: Mapping[Principal, int],
        owner_generation: int,
    ) -> None:
        """Inserts the decisions no turn is told in bounded batches, keeping each once under the key of its owner's
        generation and position."""
        for batch in batched(rows, RECORD_ROWS_PER_STATEMENT, strict=False):
            await connection.execute(
                insert(KEPT_ENTRIES)
                .values(
                    [
                        record_values(
                            client_id,
                            row,
                            ids,
                            owner_generation,
                            keeping_record=self._keeping_record,
                            in_history=False,
                        )
                        for row in batch
                    ]
                )
                .on_conflict_do_nothing(
                    index_elements=[
                        KEPT_ENTRIES.c.client_id,
                        KEPT_ENTRIES.c.owner_generation,
                        KEPT_ENTRIES.c.untold_seq,
                    ]
                )
            )

    async def _append(self, connection: AsyncConnection, client_id: str, generation: int, delta: HistoryDelta) -> None:
        # Read under the owner lock: a sweep may have cut past the delta's own first entry since it was made.
        begins = select(
            select(func.min(KEPT_ENTRIES.c.ordinal))
            .where(KEPT_ENTRIES.c.client_id == client_id, HISTORY_HELD)
            .scalar_subquery(),
            _record_last(client_id).scalar_subquery(),
        )
        before = max(delta.left_out, history_begins(*(await connection.execute(begins)).one()))
        kept = await self._kept_rows(connection, client_id, delta.kept_first, delta.kept, delta.left_out, before)
        untold = untold_rows(delta.untold_first, delta.untold)
        # The people of the kept and untold rows and of the turns' listeners are resolved together before any row is
        # inserted, so the locks are taken in one order.
        listening = (party.principal for turn in delta.told for party in turn.listeners or ())
        ids = await people_ids(
            connection,
            client_id,
            chain(chain.from_iterable(row.principals() for row in chain((row for row, _ in kept), untold)), listening),
        )
        await self._insert_kept(connection, client_id, kept, ids)
        await self._insert_untold(connection, client_id, untold, ids, generation)
        if delta.told:
            await connection.execute(
                insert(ANSWERED_TURNS).values(_turn_rows(client_id, delta, ids)).on_conflict_do_nothing()
            )
        left = await history_left(connection, client_id, before)
        if left.unreadable:
            # Raising takes the whole write back.
            raise AgentRowsDefectError(STORE_DEFECT_CODE)
        await people_freed(connection, client_id, left.people)

    async def load(self, client_id: str) -> KeptHistory:
        """The agent's history and turns as one committed write left them, read in one snapshot: his history is the rows
        of the record that hold their ``history_json``, with the people they name. A history with no entry left resumes
        after the last row the record holds, so that its next entry never takes an ordinal the record holds.

        His people and his turns' listeners are read together. A hole in those rows, a row above them without its JSON,
        a person no ``people`` row holds and a stored value no write made raise an ``AgentRowsDefectError``.
        """
        held = (
            select(KEPT_ENTRIES.c.ordinal, KEPT_ENTRIES.c.history_json, *STAMP_COLUMNS)
            .where(KEPT_ENTRIES.c.client_id == client_id, HISTORY_HELD)
            .order_by(KEPT_ENTRIES.c.ordinal)
        )
        told = (
            select(ANSWERED_TURNS.c.ordinal, ANSWERED_TURNS.c.turn, ANSWERED_TURNS.c.listeners)
            .where(ANSWERED_TURNS.c.client_id == client_id)
            .order_by(ANSWERED_TURNS.c.ordinal)
        )
        kept_turns = select(AGENT_TURNS.c.turns).where(AGENT_TURNS.c.client_id == client_id)
        try:
            async with self._bounded_transaction(repeatable_read=True) as connection:
                rows = (await connection.execute(held)).all()
                last = (await connection.execute(_record_last(client_id))).scalar_one()
                turn_rows = (await connection.execute(told)).all()
                turns = (await connection.execute(kept_turns)).scalar_one_or_none()
                stamp_rows = [stamp_columns_of(row) for row in rows]
                named = set[int]().union(
                    *(people_named(*row) for row in stamp_rows), *(people_listed(row.listeners) for row in turn_rows)
                )
                principals = await principals_read(connection, client_id, named)
            stamps = stamps_mapped(stamp_rows, principals)
            return KeptHistory(
                history_first([row.ordinal for row in rows], last),
                tuple(
                    entry_restored(json.loads(row.history_json), stamp, derived_from)
                    for row, (stamp, derived_from) in zip(rows, stamps, strict=True)
                ),
                turn_rows[0].ordinal if turn_rows else 0,
                tuple(
                    turn_from_stored(json.loads(row.turn), parties_read(row.listeners, principals)) for row in turn_rows
                ),
                NO_TURNS_KEPT if turns is None else turns_from_stored(json.loads(turns)),
            )
        except ValueError:
            raise AgentRowsDefectError(STORE_DEFECT_CODE) from None

    async def kept_histories(self, client_id: str | None) -> tuple[KeptAgentHistory, ...]:
        """Every agent's history, or that of one agent, ordered by agent; no entry's content."""
        turns = (
            select(ANSWERED_TURNS.c.client_id, func.count().label("answered"))
            .group_by(ANSWERED_TURNS.c.client_id)
            .subquery()
        )
        statement = (
            select(
                KEPT_ENTRIES.c.client_id,
                func.count(),
                func.coalesce(func.max(turns.c.answered), 0),
                func.min(KEPT_ENTRIES.c.at),
                func.max(KEPT_ENTRIES.c.at),
            )
            .where(HISTORY_HELD)
            .outerjoin(turns, turns.c.client_id == KEPT_ENTRIES.c.client_id)
            .group_by(KEPT_ENTRIES.c.client_id)
            .order_by(KEPT_ENTRIES.c.client_id)
        )
        if client_id is not None:
            statement = statement.where(KEPT_ENTRIES.c.client_id == client_id)
        async with self._bounded_transaction() as connection:
            rows = (await connection.execute(statement)).all()
        return tuple(KeptAgentHistory(*row) for row in rows)

    async def kept_records(self, client_id: str | None) -> tuple[KeptRecord, ...]:
        """What the record holds, per agent and kind, or of one agent, ordered by agent and kind; no entry's content."""
        statement = (
            select(
                KEPT_ENTRIES.c.client_id,
                KEPT_ENTRIES.c.kind,
                func.count(),
                func.min(KEPT_ENTRIES.c.at),
                func.max(KEPT_ENTRIES.c.at),
            )
            .group_by(KEPT_ENTRIES.c.client_id, KEPT_ENTRIES.c.kind)
            .order_by(KEPT_ENTRIES.c.client_id, KEPT_ENTRIES.c.kind)
        )
        if client_id is not None:
            statement = statement.where(KEPT_ENTRIES.c.client_id == client_id)
        async with self._bounded_transaction() as connection:
            rows = (await connection.execute(statement)).all()
        return tuple(KeptRecord(*row) for row in rows)


HISTORY_HELD: Final = KEPT_ENTRIES.c.history_json.is_not(None)
"""A row of the record whose entry his history holds."""

_KEPT_UNMARKED: Final = and_(KEPT_ENTRIES.c.kind.not_in(HISTORY_ONLY_KINDS), ~KEPT_ENTRIES.c.kept)
"""A row of a kind a record keeps (not a skill read or a tool load) that no owner with a record has marked kept."""


def _record_last(client_id: str) -> Select[int | None]:
    """The highest ordinal the record holds of the agent, or none."""
    return select(func.max(KEPT_ENTRIES.c.ordinal)).where(KEPT_ENTRIES.c.client_id == client_id)


def _marked_kept(client_id: str) -> Update:
    """Marks as kept every row of the agent his history holds, except a skill and a load."""
    return (
        update(KEPT_ENTRIES)
        .where(KEPT_ENTRIES.c.client_id == client_id, HISTORY_HELD, _KEPT_UNMARKED)
        .values(kept=True)
    )


def _people_named_by(stamps: Iterable[Sequence[str | None]], listeners: Iterable[str | None]) -> tuple[set[int], int]:
    """The people the rows and turns that left named, and how many of those rows and turns are ones whose people ids
    cannot be read, whose people are not among them."""
    readings = chain(
        (partial(people_named_printed, *stamp) for stamp in stamps),
        (partial(people_listed_printed, each) for each in listeners),
    )
    named: set[int] = set()
    unreadable = 0
    for reading in readings:
        try:
            named |= reading()
        except ValueError:
            unreadable += 1
    return named, unreadable


@dataclass(frozen=True)
class CutLeft:
    """What a cut took of one agent's history: how many entries and answered turns, the people the deleted rows and
    turns named, and how many of those rows and turns are ones whose people ids cannot be read."""

    entries: int
    turns: int
    people: set[int]
    unreadable: int


async def _record_left(
    connection: AsyncConnection, client_id: str, before: int
) -> tuple[int, Sequence[Sequence[str | None]]]:
    """Lets the record's rows go of the entries before the ordinal ``before``: the rows his history held that the record
    does not keep are deleted, and the others lose their ``history_json`` and stay. Returns how many rows that were and
    the ``PRINTED_STAMP_COLUMNS`` of the deleted rows. A row without ``history_json`` is no concern of the cut."""
    held_before = and_(KEPT_ENTRIES.c.client_id == client_id, KEPT_ENTRIES.c.ordinal < before, HISTORY_HELD)
    deleted = (
        await connection.execute(
            delete(KEPT_ENTRIES).where(held_before, ~KEPT_ENTRIES.c.kept).returning(*PRINTED_STAMP_COLUMNS)
        )
    ).all()
    cleared = await connection.execute(
        update(KEPT_ENTRIES).where(held_before, KEPT_ENTRIES.c.kept).values(history_json=None)
    )
    return len(deleted) + cleared.rowcount, deleted


async def history_left(connection: AsyncConnection, client_id: str, before: int) -> CutLeft:
    """Deletes the answered turns whose message ends at or before the ordinal ``before``, lets the record go of the
    entries before it, deletes their rows of ``history_entries``, which only a release before this one wrote, and
    returns what left his history: the entries are the record's rows that held ``history_json``. It frees no person:
    its caller does, or refuses the cut."""
    turns = (
        await connection.execute(
            delete(ANSWERED_TURNS)
            .where(ANSWERED_TURNS.c.client_id == client_id, ANSWERED_TURNS.c.through <= before)
            .returning(PRINTED_LISTENERS)
        )
    ).all()
    entries, stamps = await _record_left(connection, client_id, before)
    await connection.execute(
        delete(HISTORY_ENTRIES).where(HISTORY_ENTRIES.c.client_id == client_id, HISTORY_ENTRIES.c.ordinal < before)
    )
    named, unreadable = _people_named_by(stamps, (listeners for (listeners,) in turns))
    return CutLeft(entries, len(turns), named, unreadable)


async def _cut_rounded(connection: AsyncConnection, client_id: str, ordinal: int) -> int:
    """The ordinal at which the agent's answered message that holds the entry before ``ordinal`` ends, or ``ordinal``
    itself when no answered turn ends at or after it, but no later than the first row from ``ordinal`` on that his
    history holds, of a kind a record keeps, and no owner with a record has marked kept: its owner keeps no record, so
    it waits for one that does. A skill read and a tool load are never kept, so they do not stop it."""
    end = select(func.min(ANSWERED_TURNS.c.through)).where(
        ANSWERED_TURNS.c.client_id == client_id, ANSWERED_TURNS.c.through >= ordinal
    )
    unmarked = select(func.min(KEPT_ENTRIES.c.ordinal)).where(
        KEPT_ENTRIES.c.client_id == client_id, KEPT_ENTRIES.c.ordinal >= ordinal, HISTORY_HELD, _KEPT_UNMARKED
    )
    ends = (await connection.execute(end)).scalar_one()
    if ends is None:
        return ordinal
    first_unmarked = (await connection.execute(unmarked)).scalar_one()
    return ends if first_unmarked is None else min(ends, first_unmarked)


async def cut_delete_and_free_aged(
    connection: AsyncConnection, first_read_before: datetime
) -> tuple[int, int, int, int]:
    """Cuts from each agent's history the prefix of entries that ends before the first one first read, seen or done at
    or after the time, rounded up to the end of the answered message that holds the newest entry before it, with the
    answered turns it ended, deletes every row of the record that entered before the time and that no history holds,
    frees every person of those agents that no row and no answered turn names any more, and returns how many rows of
    the record, entries and answered turns left, and how many of the rows and turns that left are ones whose people ids
    cannot be read. A row or turn leaves whatever its columns hold. Only the agents whose owner rows it locked lose
    anything.

    His entries are the record's rows that hold ``history_json``. A pod that loads the history then tells the messages
    the pod that cut it by age told; the cut stops short of an in-period entry whose row is of a kind a record keeps
    and that no owner with a record has marked kept, which a runner without a record wrote and its next owner keeps
    first. An aged entry leaves whatever its row. The prefix is cut by ordinal, never by ``at`` alone, so an entry out
    of time order behind a newer one stays and the ordinals that stay have no gap; an agent whose every entry is older
    loses all of them.
    """
    first_ordinal = func.min(KEPT_ENTRIES.c.ordinal)
    first_inside = func.min(KEPT_ENTRIES.c.ordinal).filter(KEPT_ENTRIES.c.at >= first_read_before)
    cut = func.coalesce(first_inside, func.max(KEPT_ENTRIES.c.ordinal) + 1)
    aged_cuts = (
        select(KEPT_ENTRIES.c.client_id, cut)
        .where(HISTORY_HELD)
        .group_by(KEPT_ENTRIES.c.client_id)
        .having(cut > first_ordinal)
    )
    aged_unheld = and_(KEPT_ENTRIES.c.at < first_read_before, ~HISTORY_HELD)
    with_aged_unheld = select(KEPT_ENTRIES.c.client_id).where(aged_unheld).distinct()
    aged = {client_id for client_id, _ in (await connection.execute(aged_cuts)).all()}
    aged.update((await connection.execute(with_aged_unheld)).scalars())
    if not aged:
        return 0, 0, 0, 0
    # An owner's write holds his row. The lock waits for one under way and holds the next back, so that the cuts read
    # after it, and the rounding that follows each, see the history as it stays until the sweep commits, and a person
    # freed below is one no write names. One statement takes every lock, in one order.
    owners = (
        select(AGENT_OWNER.c.client_id)
        .where(AGENT_OWNER.c.client_id.in_(aged))
        .order_by(AGENT_OWNER.c.client_id)
        .with_for_update()
    )
    locked = (await connection.execute(owners)).scalars().all()
    cuts = (await connection.execute(aged_cuts.where(KEPT_ENTRIES.c.client_id.in_(locked)))).all()
    left = [
        await history_left(connection, client_id, await _cut_rounded(connection, client_id, before))
        for client_id, before in cuts
    ]
    # The cuts come first, so that the rows whose entries they took are no longer held here.
    entries, unreadable = await _rows_left(connection, and_(aged_unheld, KEPT_ENTRIES.c.client_id.in_(locked)))
    history = sum(cut.entries for cut in left)
    turns = sum(cut.turns for cut in left)
    if entries or history or turns:
        await unnamed_people_freed(connection, locked)
    return entries, history, turns, unreadable + sum(cut.unreadable for cut in left)


async def _rows_left(connection: AsyncConnection, leaving: ColumnElement[bool]) -> tuple[int, int]:
    """Deletes the rows of the record ``leaving`` selects and returns how many they were, and how many of them are
    rows whose people ids cannot be read."""
    deleted = (await connection.execute(delete(KEPT_ENTRIES).where(leaving).returning(*PRINTED_STAMP_COLUMNS))).all()
    _, unreadable = _people_named_by(deleted, ())
    return len(deleted), unreadable


def renewed(owners: ColumnElement[bool]) -> Update:
    """Renews the generation of each agent ``owners`` selects; an agent never taken has none to renew."""
    return update(AGENT_OWNER).where(owners).values(generation=_RENEWED_GENERATION)


def turns_carried(owners: ColumnElement[bool]) -> Update:
    """Carries the kept turns of each agent ``owners`` selects to his renewed generation, when they are of the one just
    before it.

    A release that keeps no turns renews the generation without carrying them and writes his history past them, so
    turns of any older generation no longer say where reading his places stands.
    """
    return (
        update(AGENT_TURNS)
        .where(
            AGENT_TURNS.c.client_id == AGENT_OWNER.c.client_id,
            AGENT_TURNS.c.generation == AGENT_OWNER.c.generation - 1,
            owners,
        )
        .values(generation=AGENT_OWNER.c.generation)
    )
