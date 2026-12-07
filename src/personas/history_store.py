"""Each agent's history and the generation that fences it: the entries and answered turns his history holds, the record
of every entry it took, and the turns he keeps, written by the pod that owns him."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from itertools import batched, chain
from typing import TYPE_CHECKING, Final

from sqlalchemy import Text, and_, delete, exists, func, literal, null, select, union_all, update
from sqlalchemy.dialects.postgresql import JSONB, insert

from personas.database import PostgresStore
from personas.entries import NO_TURNS_KEPT, KeptHistory, entry_time
from personas.failures import (
    STORE_DEFECT_CODE,
    OrdinalReusedError,
    StaleGenerationError,
    StoreDefectError,
)
from personas.people import people_freed, people_ids, people_named
from personas.record_columns import RECORD_ROWS_PER_STATEMENT, record_values
from personas.stored import (
    HISTORY_ONLY_KINDS,
    STORED_KIND_KEY,
    entry_from_stored,
    record_rows,
    stored_entry,
    stored_turn,
    stored_turns,
    turn_from_stored,
    turns_from_stored,
    untold_rows,
)
from personas.tables import AGENT_OWNER, AGENT_TURNS, ANSWERED_TURNS, HISTORY_ENTRIES, KEPT_ENTRIES

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from datetime import datetime

    from agents.turn import Principal
    from sqlalchemy import ColumnElement, Update
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.config import DatabaseTarget
    from personas.entries import Entry, HistoryDelta, KeptTurns
    from personas.stored import RecordRow

_RENEWED_GENERATION: Final = AGENT_OWNER.c.generation + 1
"""An agent's next generation, which a takeover and an erase both set: every write under the one before is refused."""


class _Source(StrEnum):
    """The table one row of the statement of ``load`` comes from."""

    ENTRY = "entry"
    TURN = "turn"
    RECORD = "record"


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


def _entry_rows(client_id: str, delta: HistoryDelta) -> list[dict[str, object]]:
    return [
        {"client_id": client_id, "ordinal": ordinal, "at": entry_time(entry), "entry": json.dumps(stored_entry(entry))}
        for ordinal, entry in enumerate(delta.entries, start=delta.first)
    ]


def _turn_rows(client_id: str, delta: HistoryDelta) -> list[dict[str, object]]:
    return [
        {"client_id": client_id, "ordinal": ordinal, "through": turn.through, "turn": json.dumps(stored_turn(turn))}
        for ordinal, turn in enumerate(delta.told, start=delta.first_told)
    ]


class PostgresHistoryStore(PostgresStore):
    """Keeps each agent's history and turns: his entries by ordinal, his answered turns and his kept turns, written by
    the pod that owns him.

    A pod that takes an agent over renews his generation, and every write carries the writer's; one whose generation
    is no longer current is refused and changes nothing, so a pod that lost an agent cannot write over his new owner.

    Every entry his history takes is a row of the record while his history holds it. ``keeping_record`` says whether
    the runner keeps the record beyond his history: its rows are then kept, except those of a skill and a load, and
    otherwise they leave with the cut.
    """

    def __init__(self, target: DatabaseTarget, *, keeping_record: bool) -> None:
        super().__init__(target)
        self._keeping_record = keeping_record

    async def take_over(self, client_id: str) -> int:
        """Renews the agent's generation and returns it: every write with an older one is refused from now on. His kept
        turns come along when they are of the generation before; older ones are dropped, so he resumes without any.

        What his history holds goes into the record in the same transaction, whatever wrote it: the entries the record
        lacks are added, those it holds from a release that kept no ``history_json`` are brought to it, and what it
        holds below his history's first entry leaves it, so that every write after the takeover finds the record as his
        history was loaded. With a record kept, every row his history holds is kept from now on.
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
            history = await _kept_history(connection, client_id)
            rows = await self._kept_rows(connection, client_id, history.first, history.entries, history.first)
            ids = await people_ids(connection, client_id, chain.from_iterable(row.principals() for row, _ in rows))
            await self._insert_kept(connection, client_id, rows, ids)
            await _record_left(connection, client_id, history.first)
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
        or raises ``StaleGenerationError`` and writes nothing. Writing a delta again changes nothing."""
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

    def _keeps(self, row: RecordRow) -> bool:
        """Whether the record keeps the row once his history lets it go."""
        return self._keeping_record and row.kind not in HISTORY_ONLY_KINDS

    async def _kept_rows(
        self, connection: AsyncConnection, client_id: str, first: int, entries: Sequence[Entry], left_out: int
    ) -> list[tuple[RecordRow, bool]]:
        """The rows of ``entries``, the first of them at the ordinal ``first``, that the record has to write, each with
        whether his history holds its entry, which it does from the ordinal ``left_out`` on.

        A row the record holds with its ``history_json`` is written already. An unkept row of an entry his history no
        longer holds is never written. An ordinal the record holds with another time or kind is no entry written
        again, but one an erase by an older release left behind: it raises ``OrdinalReusedError``, and the transaction
        takes nothing.
        """
        rows = record_rows(first, entries)
        if not rows:
            return []
        held = select(
            KEPT_ENTRIES.c.ordinal, KEPT_ENTRIES.c.at, KEPT_ENTRIES.c.kind, KEPT_ENTRIES.c.history_json.is_not(None)
        ).where(
            KEPT_ENTRIES.c.client_id == client_id,
            KEPT_ENTRIES.c.ordinal.between(first, first + len(rows) - 1),
        )
        held_as: dict[int, tuple[datetime, str]] = {}
        written: set[int] = set()
        for ordinal, at, kind, with_history_json in await connection.execute(held):
            held_as[ordinal] = (at, kind)
            if with_history_json:
                written.add(ordinal)
        numbered = list(enumerate(rows, start=first))
        if any(held_as.get(ordinal, (row.at, row.kind)) != (row.at, row.kind) for ordinal, row in numbered):
            raise OrdinalReusedError(STORE_DEFECT_CODE)
        return [
            (row, ordinal >= left_out)
            for ordinal, row in numbered
            if ordinal not in written and (ordinal >= left_out or self._keeps(row))
        ]

    async def _insert_kept(
        self,
        connection: AsyncConnection,
        client_id: str,
        rows: Sequence[tuple[RecordRow, bool]],
        ids: Mapping[Principal, int],
    ) -> None:
        """Inserts the rows of told entries in bounded batches, keyed by ordinal. A row the record holds without its
        ``history_json`` takes the entry and ``history_json`` of the new one, whose party columns and ``derived_from``
        the held row keeps."""
        values = [
            record_values(client_id, row, ids, kept=self._keeps(row), in_history=in_history) for row, in_history in rows
        ]
        for batch in batched(values, RECORD_ROWS_PER_STATEMENT, strict=False):
            added = insert(KEPT_ENTRIES).values(batch)
            await connection.execute(
                added.on_conflict_do_update(
                    index_elements=[KEPT_ENTRIES.c.client_id, KEPT_ENTRIES.c.ordinal],
                    set_={"entry": added.excluded.entry, "history_json": added.excluded.history_json},
                    where=and_(KEPT_ENTRIES.c.history_json.is_(None), added.excluded.history_json.is_not(None)),
                )
            )

    @staticmethod
    async def _insert_untold(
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
                    [record_values(client_id, row, ids, owner_generation, kept=True, in_history=False) for row in batch]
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
        kept = await self._kept_rows(connection, client_id, delta.kept_first, delta.kept, delta.left_out)
        untold = untold_rows(delta.untold_first, delta.untold)
        # The people of both kept and untold rows are resolved together before any row is inserted, so the locks are
        # taken in one order.
        ids = await people_ids(
            connection,
            client_id,
            chain.from_iterable(row.principals() for row in chain((row for row, _ in kept), untold)),
        )
        await self._insert_kept(connection, client_id, kept, ids)
        await self._insert_untold(connection, client_id, untold, ids, generation)
        if delta.entries:
            await connection.execute(
                insert(HISTORY_ENTRIES).values(_entry_rows(client_id, delta)).on_conflict_do_nothing()
            )
        if delta.told:
            await connection.execute(
                insert(ANSWERED_TURNS).values(_turn_rows(client_id, delta)).on_conflict_do_nothing()
            )
        await history_left(connection, client_id, delta.left_out)

    async def load(self, client_id: str) -> KeptHistory:
        """The agent's history and turns as one committed write left them; a stored value that is no entry, answered
        turn or kept turns is a ``StoreDefectError``. A history with no entry left resumes after the last entry the
        record holds, so that its next entry never takes an ordinal the record holds."""
        async with self._bounded_transaction() as connection:
            return await _kept_history(connection, client_id)

    async def kept_histories(self, client_id: str | None) -> tuple[KeptAgentHistory, ...]:
        """Every agent's history, or that of one agent, ordered by agent; no entry's content."""
        turns = (
            select(ANSWERED_TURNS.c.client_id, func.count().label("answered"))
            .group_by(ANSWERED_TURNS.c.client_id)
            .subquery()
        )
        statement = (
            select(
                HISTORY_ENTRIES.c.client_id,
                func.count(),
                func.coalesce(func.max(turns.c.answered), 0),
                func.min(HISTORY_ENTRIES.c.at),
                func.max(HISTORY_ENTRIES.c.at),
            )
            .outerjoin(turns, turns.c.client_id == HISTORY_ENTRIES.c.client_id)
            .group_by(HISTORY_ENTRIES.c.client_id)
            .order_by(HISTORY_ENTRIES.c.client_id)
        )
        if client_id is not None:
            statement = statement.where(HISTORY_ENTRIES.c.client_id == client_id)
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


async def _kept_history(connection: AsyncConnection, client_id: str) -> KeptHistory:
    """The agent's history and turns as the committed writes left them, read in one snapshot."""
    # One statement reads the three tables in one snapshot: separate ones would let a write commit between them.
    stored = union_all(
        select(literal(_Source.ENTRY, Text).label("source"), HISTORY_ENTRIES.c.ordinal, HISTORY_ENTRIES.c.entry).where(
            HISTORY_ENTRIES.c.client_id == client_id
        ),
        select(literal(_Source.TURN, Text), ANSWERED_TURNS.c.ordinal, ANSWERED_TURNS.c.turn).where(
            ANSWERED_TURNS.c.client_id == client_id
        ),
        select(literal(_Source.RECORD, Text), func.max(KEPT_ENTRIES.c.ordinal), null().cast(Text)).where(
            KEPT_ENTRIES.c.client_id == client_id
        ),
    ).subquery()
    statement = select(stored).order_by(stored.c.source, stored.c.ordinal)
    kept_turns = select(AGENT_TURNS.c.turns).where(AGENT_TURNS.c.client_id == client_id)
    rows = (await connection.execute(statement)).all()
    # The fence leaves no writer of his but this pod after its takeover, so a second statement reads what the first
    # did.
    turns = (await connection.execute(kept_turns)).scalar_one_or_none()
    entry_rows = [(ordinal, value) for source, ordinal, value in rows if source == _Source.ENTRY]
    turn_rows = [(ordinal, value) for source, ordinal, value in rows if source == _Source.TURN]
    (record_last,) = (ordinal for source, ordinal, _ in rows if source == _Source.RECORD)
    record_end = 0 if record_last is None else record_last + 1
    try:
        return KeptHistory(
            entry_rows[0][0] if entry_rows else record_end,
            tuple(entry_from_stored(json.loads(value)) for _, value in entry_rows),
            turn_rows[0][0] if turn_rows else 0,
            tuple(turn_from_stored(json.loads(value)) for _, value in turn_rows),
            NO_TURNS_KEPT if turns is None else turns_from_stored(json.loads(turns)),
        )
    except ValueError:
        raise StoreDefectError(STORE_DEFECT_CODE) from None


def _marked_kept(client_id: str) -> Update:
    """Marks as kept every row of the agent his history holds, except a skill and a load."""
    return (
        update(KEPT_ENTRIES)
        .where(
            KEPT_ENTRIES.c.client_id == client_id,
            KEPT_ENTRIES.c.history_json.is_not(None),
            KEPT_ENTRIES.c.kind.not_in(HISTORY_ONLY_KINDS),
            ~KEPT_ENTRIES.c.kept,
        )
        .values(kept=True)
    )


async def _record_left(connection: AsyncConnection, client_id: str, before: int) -> None:
    """Lets the record's rows go of the entries before the ordinal ``before``: the rows his history held that the record
    does not keep are deleted, and the people only they named are freed; the others lose their ``history_json`` and
    stay. A row without ``history_json`` is no concern of the cut."""
    held_before = and_(
        KEPT_ENTRIES.c.client_id == client_id,
        KEPT_ENTRIES.c.ordinal < before,
        KEPT_ENTRIES.c.history_json.is_not(None),
    )
    deleted = await connection.execute(
        delete(KEPT_ENTRIES)
        .where(held_before, ~KEPT_ENTRIES.c.kept)
        .returning(
            KEPT_ENTRIES.c.speaker_id,
            KEPT_ENTRIES.c.audience,
            KEPT_ENTRIES.c.present,
            KEPT_ENTRIES.c.origin,
            KEPT_ENTRIES.c.derived_from,
        )
    )
    await connection.execute(update(KEPT_ENTRIES).where(held_before, KEPT_ENTRIES.c.kept).values(history_json=None))
    await people_freed(connection, client_id, set[int]().union(*(people_named(*row) for row in deleted)))


async def history_left(connection: AsyncConnection, client_id: str, before: int) -> tuple[int, int]:
    """Deletes the agent's history entries before the ordinal ``before`` and the answered turns whose message ends at or
    before it, lets the record go of those entries, and returns how many entries and turns left his history."""
    await _record_left(connection, client_id, before)
    entries = await connection.execute(
        delete(HISTORY_ENTRIES).where(HISTORY_ENTRIES.c.client_id == client_id, HISTORY_ENTRIES.c.ordinal < before)
    )
    turns = await connection.execute(
        delete(ANSWERED_TURNS).where(ANSWERED_TURNS.c.client_id == client_id, ANSWERED_TURNS.c.through <= before)
    )
    return entries.rowcount, turns.rowcount


async def _cut_rounded(connection: AsyncConnection, client_id: str, ordinal: int) -> int:
    """The ordinal at which the agent's answered message that holds the entry before ``ordinal`` ends, or ``ordinal``
    itself when no answered turn ends at or after it, but no later than the first entry from ``ordinal`` on that the
    record holds no kept row for: its owner keeps no record, so it waits for one that does. A skill read and a tool load
    are never kept, so they do not stop it."""
    end = select(func.min(ANSWERED_TURNS.c.through)).where(
        ANSWERED_TURNS.c.client_id == client_id, ANSWERED_TURNS.c.through >= ordinal
    )
    recorded = exists().where(
        KEPT_ENTRIES.c.client_id == HISTORY_ENTRIES.c.client_id,
        KEPT_ENTRIES.c.ordinal == HISTORY_ENTRIES.c.ordinal,
        KEPT_ENTRIES.c.kept,
    )
    unrecorded = select(func.min(HISTORY_ENTRIES.c.ordinal)).where(
        HISTORY_ENTRIES.c.client_id == client_id,
        HISTORY_ENTRIES.c.ordinal >= ordinal,
        ~recorded,
        HISTORY_ENTRIES.c.entry.cast(JSONB)[STORED_KIND_KEY].astext.not_in(HISTORY_ONLY_KINDS),
    )
    ends = (await connection.execute(end)).scalar_one()
    if ends is None:
        return ordinal
    first_unrecorded = (await connection.execute(unrecorded)).scalar_one()
    return ends if first_unrecorded is None else min(ends, first_unrecorded)


async def history_aged(connection: AsyncConnection, first_read_before: datetime) -> tuple[int, int]:
    """Deletes from each agent's history the prefix of entries that ends before the first one first read, seen or done
    at or after the time, rounded up to the end of the answered message that holds the newest entry before it, with the
    answered turns it ended, and returns how many entries and turns left. A pod that loads the history then tells the
    messages the pod that cut it by age told; the cut stops short of an in-period entry the record holds no kept row
    for, which a runner without a record wrote and its next owner keeps first. An aged entry leaves whatever its row.

    The prefix is cut by ordinal, never by ``at`` alone, so an entry out of time order behind a newer one stays and the
    ordinals that stay have no gap; an agent whose every entry is older loses all of them.
    """
    first_ordinal = func.min(HISTORY_ENTRIES.c.ordinal)
    first_inside = func.min(HISTORY_ENTRIES.c.ordinal).filter(HISTORY_ENTRIES.c.at >= first_read_before)
    cut = func.coalesce(first_inside, func.max(HISTORY_ENTRIES.c.ordinal) + 1)
    aged_cuts = (
        select(HISTORY_ENTRIES.c.client_id, cut).group_by(HISTORY_ENTRIES.c.client_id).having(cut > first_ordinal)
    )
    aged = sorted(client_id for client_id, _ in (await connection.execute(aged_cuts)).all())
    if not aged:
        return 0, 0
    # An owner's write holds his row. The lock waits for one under way and holds the next back, so that the cuts read
    # after it, and the rounding that follows each, see the history as it stays until the sweep commits.
    await connection.execute(
        select(AGENT_OWNER.c.client_id)
        .where(AGENT_OWNER.c.client_id.in_(aged))
        .order_by(AGENT_OWNER.c.client_id)
        .with_for_update()
    )
    cuts = (await connection.execute(aged_cuts.where(HISTORY_ENTRIES.c.client_id.in_(aged)))).all()
    left = [
        await history_left(connection, client_id, await _cut_rounded(connection, client_id, before))
        for client_id, before in cuts
    ]
    return sum(entries for entries, _ in left), sum(turns for _, turns in left)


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
