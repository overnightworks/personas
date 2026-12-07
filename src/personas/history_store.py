"""Each agent's history and the generation that fences it: the entries and answered turns his history holds, the record
of every entry it took, and the turns he keeps, written by the pod that owns him."""

from __future__ import annotations

import json
from dataclasses import dataclass
from enum import StrEnum
from itertools import batched, chain
from typing import TYPE_CHECKING, Final

from sqlalchemy import Text, delete, exists, func, literal, null, select, union_all, update
from sqlalchemy.dialects.postgresql import JSONB, insert

from personas.database import PostgresStore
from personas.entries import NO_TURNS_KEPT, KeptHistory, entry_time
from personas.failures import (
    STORE_DEFECT_CODE,
    OrdinalReusedError,
    StaleGenerationError,
    StoreDefectError,
)
from personas.people import people_ids
from personas.record_columns import RECORD_ROWS_PER_STATEMENT, record_values
from personas.stored import (
    STORED_KIND_KEY,
    UNRECORDED_KINDS,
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

    from personas.entries import HistoryDelta, KeptTurns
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
    """

    async def take_over(self, client_id: str) -> int:
        """Renews the agent's generation and returns it: every write with an older one is refused from now on. His kept
        turns come along when they are of the generation before; older ones are dropped, so he resumes without any."""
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
            # The shared row lock holds a take-over back until this write has committed.
            current = (
                select(AGENT_OWNER.c.generation)
                .where(AGENT_OWNER.c.client_id == client_id, AGENT_OWNER.c.generation == generation)
                .with_for_update(read=True)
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

    @staticmethod
    async def _unheld_kept(connection: AsyncConnection, client_id: str, delta: HistoryDelta) -> list[RecordRow]:
        """The entries the delta hands over that the record lacks. An ordinal the record holds with another time or kind
        is no entry written again, but one an erase by an older release left behind: it raises ``OrdinalReusedError``,
        and the transaction takes nothing."""
        rows = record_rows(delta.kept_first, delta.kept)
        if not rows:
            return []
        held = select(KEPT_ENTRIES.c.ordinal, KEPT_ENTRIES.c.at, KEPT_ENTRIES.c.kind).where(
            KEPT_ENTRIES.c.client_id == client_id,
            KEPT_ENTRIES.c.ordinal.between(rows[0].ordinal, rows[-1].ordinal),
        )
        held_as = {ordinal: (at, kind) for ordinal, at, kind in await connection.execute(held)}
        if any(held_as.get(row.ordinal, (row.at, row.kind)) != (row.at, row.kind) for row in rows):
            raise OrdinalReusedError(STORE_DEFECT_CODE)
        return [row for row in rows if row.ordinal not in held_as]

    @staticmethod
    async def _insert_record(
        connection: AsyncConnection,
        client_id: str,
        rows: Sequence[RecordRow],
        ids: Mapping[Principal, int],
        owner_generation: int | None = None,
    ) -> None:
        """Inserts ``rows`` into the record in bounded batches, keeping each row once under its key.

        Rows with an ``owner_generation`` are decisions no turn is told, keyed by generation and position; the others
        are told entries, keyed by ordinal.
        """
        key = (
            [KEPT_ENTRIES.c.client_id, KEPT_ENTRIES.c.ordinal]
            if owner_generation is None
            else [KEPT_ENTRIES.c.client_id, KEPT_ENTRIES.c.owner_generation, KEPT_ENTRIES.c.untold_seq]
        )
        for batch in batched(rows, RECORD_ROWS_PER_STATEMENT, strict=False):
            await connection.execute(
                insert(KEPT_ENTRIES)
                .values([record_values(client_id, row, ids, owner_generation) for row in batch])
                .on_conflict_do_nothing(index_elements=key)
            )

    @classmethod
    async def _append(cls, connection: AsyncConnection, client_id: str, generation: int, delta: HistoryDelta) -> None:
        kept = await cls._unheld_kept(connection, client_id, delta)
        untold = untold_rows(delta.untold_first, delta.untold)
        # The people of both kept and untold rows are resolved together before any row is inserted, so the locks are
        # taken in one order.
        ids = await people_ids(
            connection, client_id, chain.from_iterable(row.principals() for row in chain(kept, untold))
        )
        await cls._insert_record(connection, client_id, kept, ids)
        await cls._insert_record(connection, client_id, untold, ids, generation)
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
        # One statement reads the three tables in one snapshot: separate ones would let a write commit between them.
        stored = union_all(
            select(
                literal(_Source.ENTRY, Text).label("source"), HISTORY_ENTRIES.c.ordinal, HISTORY_ENTRIES.c.entry
            ).where(HISTORY_ENTRIES.c.client_id == client_id),
            select(literal(_Source.TURN, Text), ANSWERED_TURNS.c.ordinal, ANSWERED_TURNS.c.turn).where(
                ANSWERED_TURNS.c.client_id == client_id
            ),
            select(literal(_Source.RECORD, Text), func.max(KEPT_ENTRIES.c.ordinal), null().cast(Text)).where(
                KEPT_ENTRIES.c.client_id == client_id
            ),
        ).subquery()
        statement = select(stored).order_by(stored.c.source, stored.c.ordinal)
        kept_turns = select(AGENT_TURNS.c.turns).where(AGENT_TURNS.c.client_id == client_id)
        async with self._bounded_transaction() as connection:
            rows = (await connection.execute(statement)).all()
            # The fence leaves no writer of his but this pod after its takeover, so a second statement reads what the
            # first did.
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


async def history_left(connection: AsyncConnection, client_id: str, before: int) -> tuple[int, int]:
    """Deletes the agent's history entries before the ordinal ``before`` and the answered turns whose message ends at or
    before it, and returns how many of each."""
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
    record holds no row for, so that no entry waiting for the record leaves with the aged ones."""
    end = select(func.min(ANSWERED_TURNS.c.through)).where(
        ANSWERED_TURNS.c.client_id == client_id, ANSWERED_TURNS.c.through >= ordinal
    )
    recorded = exists().where(
        KEPT_ENTRIES.c.client_id == HISTORY_ENTRIES.c.client_id, KEPT_ENTRIES.c.ordinal == HISTORY_ENTRIES.c.ordinal
    )
    unrecorded = select(func.min(HISTORY_ENTRIES.c.ordinal)).where(
        HISTORY_ENTRIES.c.client_id == client_id,
        HISTORY_ENTRIES.c.ordinal >= ordinal,
        ~recorded,
        HISTORY_ENTRIES.c.entry.cast(JSONB)[STORED_KIND_KEY].astext.not_in(UNRECORDED_KINDS),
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
    messages the pod that cut it by age told; the cut stops short of an entry the record holds no row for, which the
    next owner keeps in the record first.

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
    # An owner's write holds his row shared. The lock waits for one under way and holds the next back, so that the cuts
    # read after it, and the rounding that follows each, see the history as it stays until the sweep commits.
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
