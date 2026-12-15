"""The people table's one owner: the accounts an agent's entries name, once per agent, and how the stamps name them.

A stamp names a person by the id of her row here, never by her account, so the record holds no account and deleting her
rows leaves none in it. ``party_columns`` and ``derived_column`` write a row's names, ``stamps_read`` reads them back.
Every statement that writes locks people rows in ``(iss, sub)`` order, so a keep and an erase that meet at the same
people cannot deadlock.
"""

from __future__ import annotations

from contextlib import contextmanager
from itertools import batched
from typing import TYPE_CHECKING, Final, cast

from agents.member_party import Parties, Party, PartyKind
from agents.turn import Principal
from sqlalchemy import BigInteger, and_, any_, bindparam, delete, exists, func, literal_column, or_, select
from sqlalchemy.dialects.postgresql import ARRAY, insert

from personas.entries import Stamp
from personas.failures import STORE_DEFECT_CODE, AgentRowsDefectError
from personas.tables import KEPT_ENTRIES, PEOPLE, without_nul

if TYPE_CHECKING:
    from collections.abc import Collection, Generator, Iterable, Mapping, Sequence

    from sqlalchemy import ColumnElement
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.entries import DerivedFrom

ACCOUNTS_PER_STATEMENT: Final = 1000
"""The most accounts one statement adds, which keeps its parameters below the driver's limit."""


async def people_ids(
    connection: AsyncConnection, client_id: str, principals: Iterable[Principal]
) -> dict[Principal, int]:
    """The id of each account in ``principals``, in the agent's ``people`` rows, which the call adds and row-locks until
    its transaction ends; one call resolves a whole keep, so its rows are locked in one order."""
    stored = {principal: (without_nul(principal.iss), without_nul(principal.sub)) for principal in principals}
    if not stored:
        return {}
    ids: dict[tuple[str, str], int] = {}
    # The chunks run in sorted order, so the rows are locked in one order across them.
    for chunk in batched(sorted(set(stored.values())), ACCOUNTS_PER_STATEMENT, strict=False):
        added = insert(PEOPLE).values([{"client_id": client_id, "iss": iss, "sub": sub} for iss, sub in chunk])
        # DO UPDATE rather than DO NOTHING: only it returns the rows already there and locks them.
        statement = added.on_conflict_do_update(
            index_elements=[PEOPLE.c.client_id, PEOPLE.c.iss, PEOPLE.c.sub], set_={"sub": added.excluded.sub}
        ).returning(PEOPLE.c.id, PEOPLE.c.iss, PEOPLE.c.sub)
        ids |= {(iss, sub): person for person, iss, sub in (await connection.execute(statement)).all()}
    return {principal: ids[account] for principal, account in stored.items()}


def party_columns(stamp: Stamp, ids: Mapping[Principal, int]) -> dict[str, object]:
    """The four stamp columns of a row: each party as ``{"people_id", "kind"}``, null where the app gave none."""
    return {
        "speaker_id": None if stamp.speaker is None else _party_record(stamp.speaker, ids),
        "audience": _party_records(stamp.audience, ids),
        "present": _party_records(stamp.present, ids),
        "origin": None if stamp.origin is None else _party_record(stamp.origin, ids),
    }


def derived_column(derived_from: DerivedFrom, ids: Mapping[Principal, int]) -> list[int] | None:
    """The ``derived_from`` column of a row: the people ids of the accounts, null where they are unknown."""
    return None if derived_from is None else [ids[principal] for principal in derived_from]


def _party_record(party: Party, ids: Mapping[Principal, int]) -> dict[str, object]:
    return {"people_id": ids[party.principal], "kind": party.kind.value}


def _party_records(parties: Parties | None, ids: Mapping[Principal, int]) -> list[dict[str, object]] | None:
    return None if parties is None else [_party_record(party, ids) for party in parties]


async def people_deleted(connection: AsyncConnection, owned: ColumnElement[bool]) -> None:
    """Deletes the ``people`` rows ``owned`` selects, taking their locks in ``(iss, sub)`` order first."""
    # The C collation orders by code point, as the keep's sort does, whatever collation the database has.
    locked = (
        select(PEOPLE.c.id)
        .where(owned)
        .order_by(PEOPLE.c.iss.collate("C"), PEOPLE.c.sub.collate("C"))
        .with_for_update()
    )
    await connection.execute(delete(PEOPLE).where(PEOPLE.c.id.in_(locked)))


type PartyRecord = Mapping[str, int | str]
"""A party as ``party_columns`` wrote it."""

type StampColumns = tuple[
    PartyRecord | None,
    Iterable[PartyRecord] | None,
    Iterable[PartyRecord] | None,
    PartyRecord | None,
    Iterable[int] | None,
]
"""A row's ``speaker_id``, ``audience``, ``present``, ``origin`` and ``derived_from``, in ``people_named``'s order."""

STAMP_COLUMNS: Final = (
    KEPT_ENTRIES.c.speaker_id,
    KEPT_ENTRIES.c.audience,
    KEPT_ENTRIES.c.present,
    KEPT_ENTRIES.c.origin,
    KEPT_ENTRIES.c.derived_from,
)
"""The columns of a ``StampColumns``, in its order: every statement that reads them selects these."""


def stamp_columns_of(row: Sequence[object]) -> StampColumns:
    """The ``StampColumns`` of a row whose select ended with ``STAMP_COLUMNS``."""
    return cast("StampColumns", tuple(row[-len(STAMP_COLUMNS) :]))


def people_named(
    speaker_id: PartyRecord | None,
    audience: Iterable[PartyRecord] | None,
    present: Iterable[PartyRecord] | None,
    origin: PartyRecord | None,
    derived_from: Iterable[int] | None,
) -> set[int]:
    """The ids of the people a row's party columns and ``derived_from`` name, as ``party_columns`` and
    ``derived_column`` wrote them; a column they did not write raises a ``ValueError``."""
    with _columns_of_ours():
        parties = [speaker_id, origin, *(audience or ()), *(present or ())]
        return {_people_id(party) for party in parties if party is not None} | set(_derived_ids(derived_from))


def _people_id(party: PartyRecord) -> int:
    return _person_id(party["people_id"])


def _person_id(person: object) -> int:
    if type(person) is not int:
        raise TypeError("A people id is not an integer")
    return person


def _derived_ids(derived_from: Iterable[int] | None) -> list[int]:
    """The ids of a ``derived_from`` column, which ``derived_column`` writes as a list or leaves null."""
    if derived_from is None:
        return []
    if not isinstance(derived_from, list):
        raise TypeError("derived_from is not a list")
    return [_person_id(person) for person in cast("list[object]", derived_from)]


async def stamps_read(
    connection: AsyncConnection, client_id: str, rows: Sequence[StampColumns]
) -> tuple[tuple[Stamp, DerivedFrom], ...]:
    """The stamp and the ``derived_from`` each row of the agent's record names, as ``party_columns`` and
    ``derived_column`` wrote them, reading the ``people`` rows of all of them in one statement. A row with null columns
    reads as unstamped and unknown. It raises ``AgentRowsDefectError`` when a column names a person that has no row, and
    ``ValueError`` when a column is not one of theirs.

    A person missing from the ``people`` read is a defect only when the rows and the people come from one snapshot, so
    the connection's transaction must be ``REPEATABLE READ``: at ``READ COMMITTED`` a delete that commits between the
    two statements would make an intact store read as a defect."""
    named = set[int]().union(*(people_named(*row) for row in rows))
    principals = await _principals_of(connection, client_id, named)
    with _columns_of_ours():
        return tuple((_stamp_read(row, principals), _derived_read(row[4], principals)) for row in rows)


@contextmanager
def _columns_of_ours() -> Generator[None]:
    try:
        yield
    except (KeyError, TypeError) as error:
        raise ValueError("A column is not one party_columns and derived_column write") from error


async def _principals_of(connection: AsyncConnection, client_id: str, ids: Collection[int]) -> dict[int, Principal]:
    if not ids:
        return {}
    # One array parameter, however many people the rows name, where one parameter each would pass the driver's limit.
    wanted = bindparam("ids", list(ids), type_=ARRAY(BigInteger))
    statement = select(PEOPLE.c.id, PEOPLE.c.iss, PEOPLE.c.sub).where(
        PEOPLE.c.client_id == client_id, PEOPLE.c.id == any_(wanted)
    )
    principals = {
        person: Principal(iss=iss, sub=sub) for person, iss, sub in (await connection.execute(statement)).all()
    }
    if len(principals) < len(ids):
        raise AgentRowsDefectError(STORE_DEFECT_CODE)
    return principals


def _stamp_read(columns: StampColumns, principals: Mapping[int, Principal]) -> Stamp:
    speaker_id, audience, present, origin, _ = columns
    return Stamp(
        None if speaker_id is None else _party_read(speaker_id, principals),
        _parties_read(audience, principals),
        _parties_read(present, principals),
        None if origin is None else _party_read(origin, principals),
    )


def _party_read(record: PartyRecord, principals: Mapping[int, Principal]) -> Party:
    return Party(principal=principals[_people_id(record)], kind=PartyKind(record["kind"]))


def _parties_read(records: Iterable[PartyRecord] | None, principals: Mapping[int, Principal]) -> Parties | None:
    return None if records is None else tuple(_party_read(record, principals) for record in records)


def _derived_read(derived_from: Iterable[int] | None, principals: Mapping[int, Principal]) -> DerivedFrom:
    return None if derived_from is None else tuple(principals[person] for person in _derived_ids(derived_from))


def _named_by_a_row(person: ColumnElement[int]) -> ColumnElement[bool]:
    """Whether a row of the record names the person: in the party columns, or in ``derived_from``."""
    as_party = func.jsonb_build_object(literal_column("'people_id'"), person)
    return or_(
        KEPT_ENTRIES.c.speaker_id.contains(as_party),
        KEPT_ENTRIES.c.origin.contains(as_party),
        KEPT_ENTRIES.c.audience.contains(func.jsonb_build_array(as_party)),
        KEPT_ENTRIES.c.present.contains(func.jsonb_build_array(as_party)),
        KEPT_ENTRIES.c.derived_from.contains(func.jsonb_build_array(person)),
    )


async def people_freed(connection: AsyncConnection, client_id: str, people: set[int]) -> None:
    """Deletes those of the agent's ``people`` that no row left in his record names, rows of decisions no turn is told
    and lines no history took included."""
    if not people:
        return
    named = exists().where(KEPT_ENTRIES.c.client_id == client_id, _named_by_a_row(PEOPLE.c.id))
    await people_deleted(connection, and_(PEOPLE.c.client_id == client_id, PEOPLE.c.id.in_(people), ~named))
