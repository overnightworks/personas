"""The people table's one owner: the accounts an agent's entries and answered turns name, once per agent, and how they
name them.

A stamp and a turn's listeners name a person by the id of her row here, never by her account, so neither the record nor
a turn holds an account and deleting her rows leaves none in them. ``party_columns``, ``derived_column`` and
``parties_column`` write the names, ``stamps_read`` and ``parties_read`` read them back, and a person is freed only once
no row of the record and no answered turn names her. Every statement that writes locks people rows in ``(iss, sub)``
order, so a keep and an erase that meet at the same people cannot deadlock.
"""

from __future__ import annotations

import json
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import batched, groupby
from typing import TYPE_CHECKING, Any, Final, cast

from agents.member import Parties, Party, PartyKind
from agents.turn import Principal
from sqlalchemy import (
    BigInteger,
    Numeric,
    Text,
    and_,
    any_,
    bindparam,
    delete,
    exists,
    func,
    literal_column,
    or_,
    select,
    union_all,
)
from sqlalchemy import cast as sql_cast
from sqlalchemy.dialects.postgresql import ARRAY, insert

from personas.entries import Stamp
from personas.failures import STORE_DEFECT_CODE, AgentRowsDefectError
from personas.tables import ANSWERED_TURNS, KEPT_ENTRIES, PEOPLE, without_nul

if TYPE_CHECKING:
    from collections.abc import Callable, Collection, Generator, Iterable, Mapping, Sequence

    from sqlalchemy import Column, ColumnElement, Table
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.entries import DerivedFrom

ACCOUNTS_PER_STATEMENT: Final = 1000
"""The most accounts one statement adds, which keeps its parameters below the driver's limit."""

_ID_END: Final = 2**63
"""One past the highest integer the ``id`` of a ``people`` row holds, a ``bigint``."""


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
        "audience": parties_column(stamp.audience, ids),
        "present": parties_column(stamp.present, ids),
        "origin": None if stamp.origin is None else _party_record(stamp.origin, ids),
    }


def derived_column(derived_from: DerivedFrom, ids: Mapping[Principal, int]) -> list[int] | None:
    """The ``derived_from`` column of a row: the people ids of the accounts, null where they are unknown."""
    return None if derived_from is None else [ids[principal] for principal in derived_from]


def _party_record(party: Party, ids: Mapping[Principal, int]) -> dict[str, object]:
    return {"people_id": ids[party.principal], "kind": party.kind.value}


def parties_column(parties: Parties | None, ids: Mapping[Principal, int]) -> list[dict[str, object]] | None:
    """A column of party records, one per party, null where they are unknown."""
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


def _a_party(person: ColumnElement[int]) -> ColumnElement[object]:
    return func.jsonb_build_object(literal_column("'people_id'"), person)


def _listed_party(person: ColumnElement[int]) -> ColumnElement[object]:
    return func.jsonb_build_array(_a_party(person))


def _listed_id(person: ColumnElement[int]) -> ColumnElement[object]:
    return func.jsonb_build_array(person)


_IDS_OF_PARTIES: Final = '[*].people_id ? (@.type() == "number")'
"""What follows a column in the JSON path to every id it names, when it holds one party record or a list of them. In
lax mode a record reads as a list of one and whatever holds no number is passed over, so no value a column holds is a
database error."""

_IDS_LISTED: Final = '[*] ? (@.type() == "number")'
"""As ``_IDS_OF_PARTIES``, for a column that lists ids."""


@dataclass(frozen=True)
class _NamingColumn:
    """A column that names people, with both ways the database answers who is still named: ``containing`` is what the
    column contains when it names one person, and ``ids`` the rest of the JSON path to every id it names."""

    column: Column[Any]
    containing: Callable[[ColumnElement[int]], ColumnElement[object]]
    ids: str


_NAMING_COLUMNS: Final = (
    _NamingColumn(KEPT_ENTRIES.c.speaker_id, _a_party, _IDS_OF_PARTIES),
    _NamingColumn(KEPT_ENTRIES.c.audience, _listed_party, _IDS_OF_PARTIES),
    _NamingColumn(KEPT_ENTRIES.c.present, _listed_party, _IDS_OF_PARTIES),
    _NamingColumn(KEPT_ENTRIES.c.origin, _a_party, _IDS_OF_PARTIES),
    _NamingColumn(KEPT_ENTRIES.c.derived_from, _listed_id, _IDS_LISTED),
    _NamingColumn(ANSWERED_TURNS.c.listeners, _listed_party, _IDS_OF_PARTIES),
)
"""Every column that names people, those of a row of the record first, in the order of ``StampColumns``."""

STAMP_COLUMNS: Final = tuple(naming.column for naming in _NAMING_COLUMNS if naming.column.table is KEPT_ENTRIES)
"""The columns of a ``StampColumns``, in its order: every select of them takes these."""

PRINTED_STAMP_COLUMNS: Final = tuple(sql_cast(column, Text) for column in STAMP_COLUMNS)
"""``STAMP_COLUMNS`` as the database prints them, which a delete returns: the driver decodes none of them, so a value
Python cannot decode, an integer of more than 4300 digits, fails no statement: ``people_named_printed`` refuses it."""

PRINTED_LISTENERS: Final = sql_cast(ANSWERED_TURNS.c.listeners, Text)
"""The ``listeners`` of an answered turn, printed as ``PRINTED_STAMP_COLUMNS`` are."""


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
        singles = {_people_id(party) for party in (speaker_id, origin) if party is not None}
        return singles | people_listed(audience) | people_listed(present) | set(_derived_ids(derived_from))


def people_listed(records: Iterable[PartyRecord] | None) -> set[int]:
    """The ids of the people a column of party records names, as ``parties_column`` wrote it; a column it did not write
    raises a ``ValueError``."""
    with _columns_of_ours():
        return {_people_id(record) for record in _list_column(records) or ()}


def people_named_printed(*columns: str | None) -> set[int]:
    """As ``people_named``, of a row of ``PRINTED_STAMP_COLUMNS``; a column that cannot be decoded raises a
    ``ValueError`` too."""
    return people_named(*(None if column is None else json.loads(column) for column in columns))


def people_listed_printed(listeners: str | None) -> set[int]:
    """As ``people_listed``, of ``PRINTED_LISTENERS``; a column that cannot be decoded raises a ``ValueError`` too."""
    return people_listed(None if listeners is None else json.loads(listeners))


def _people_id(party: PartyRecord) -> int:
    return _person_id(party["people_id"])


def _person_id(person: object) -> int:
    if type(person) is not int or not -_ID_END <= person < _ID_END:
        raise TypeError("A people id is no integer the id of a people row can be")
    return person


def _list_column[Item](column: Iterable[Item] | None) -> list[Item] | None:
    """A column that ``parties_column`` or ``derived_column`` wrote as a list or left null. Any other value raises a
    ``TypeError``, an empty one too: it would read as nobody, which only an empty list means."""
    if column is None or isinstance(column, list):
        return column
    raise TypeError("A list column holds no list")


def _derived_ids(derived_from: Iterable[int] | None) -> list[int]:
    """The ids of a ``derived_from`` column, none where it is null."""
    return [_person_id(person) for person in _list_column(derived_from) or ()]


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
    return stamps_mapped(rows, await principals_read(connection, client_id, named))


def stamps_mapped(
    rows: Sequence[StampColumns], principals: Mapping[int, Principal]
) -> tuple[tuple[Stamp, DerivedFrom], ...]:
    """The stamp and the ``derived_from`` of each row, whose people ``principals`` holds; a column that is not one of
    ``party_columns`` and ``derived_column``'s raises a ``ValueError``."""
    with _columns_of_ours():
        return tuple((_stamp_read(row, principals), _derived_read(row[4], principals)) for row in rows)


def parties_read(records: Iterable[PartyRecord] | None, principals: Mapping[int, Principal]) -> Parties | None:
    """The parties a column of party records names, whose people ``principals`` holds; null stays unknown."""
    with _columns_of_ours():
        return _parties_read(records, principals)


@contextmanager
def _columns_of_ours() -> Generator[None]:
    try:
        yield
    except (KeyError, TypeError) as error:
        raise ValueError("A column is not one party_columns and derived_column write") from error


async def principals_read(connection: AsyncConnection, client_id: str, ids: Collection[int]) -> dict[int, Principal]:
    """The account of each person ``ids`` names, in one statement. It raises ``AgentRowsDefectError`` when one has no
    row, so the connection's transaction must be ``REPEATABLE READ``, as ``stamps_read``'s must."""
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
    listed = _list_column(records)
    return None if listed is None else tuple(_party_read(record, principals) for record in listed)


def _derived_read(derived_from: Iterable[int] | None, principals: Mapping[int, Principal]) -> DerivedFrom:
    return None if derived_from is None else tuple(principals[person] for person in _derived_ids(derived_from))


def _named_in(table: Table, client_id: str, person: ColumnElement[int]) -> ColumnElement[bool]:
    """Whether one of the agent's rows in ``table`` names the person."""
    return exists().where(
        table.c.client_id == client_id,
        or_(
            *(
                naming.column.contains(naming.containing(person))
                for naming in _NAMING_COLUMNS
                if naming.column.table is table
            )
        ),
    )


async def people_freed(connection: AsyncConnection, client_id: str, people: set[int]) -> None:
    """Deletes those of the agent's ``people`` that no row left in his record and no answered turn names, rows of
    decisions no turn is told and lines no history took included."""
    if not people:
        return
    tables = dict.fromkeys(naming.column.table for naming in _NAMING_COLUMNS)
    await people_deleted(
        connection,
        and_(
            PEOPLE.c.client_id == client_id,
            PEOPLE.c.id.in_(people),
            *(~_named_in(table, client_id, PEOPLE.c.id) for table in tables),
        ),
    )


async def unnamed_people_freed(connection: AsyncConnection, client_ids: Sequence[str]) -> None:
    """Deletes every one of these agents' ``people`` that no column of a row left in his record and of no answered turn
    of his names, as far as the column can be read. It asks for no name of what left, so no value a column holds stops
    it. It reads all of the agents' rows, which is too dear for every write: ``people_freed`` asks only about
    the people it is given."""
    agents = bindparam("agents", list(client_ids), type_=ARRAY(Text))
    # The columns of one table that share a path are read in one scan of it.
    scans = groupby(_NAMING_COLUMNS, key=lambda naming: (naming.column.table, naming.ids))
    ids = union_all(
        *(
            # The ids are compared as numeric: a stored number need not be one a bigint holds.
            select(
                table.c.client_id,
                sql_cast(
                    func.jsonb_path_query(
                        func.jsonb_build_array(*(naming.column for naming in columns)),
                        literal_column(f"'lax $[*]{path}'"),
                    ),
                    Numeric,
                ).label("id"),
            ).where(table.c.client_id == any_(agents))
            for (table, path), columns in scans
        )
    ).subquery()
    # Materialized, so that the columns are read once and not once per person.
    named = select(ids.c.client_id, ids.c.id).distinct().cte("named").prefix_with("MATERIALIZED")
    listed = exists().where(named.c.client_id == PEOPLE.c.client_id, named.c.id == PEOPLE.c.id)
    await people_deleted(connection, and_(PEOPLE.c.client_id == any_(agents), ~listed))
