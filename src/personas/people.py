"""The people table's one owner: the accounts an agent's entries name, once per agent, and how the stamps name them.

A stamp names a person by the id of her row here, never by her account, so the record holds no account and deleting her
rows leaves none in it. Every statement locks people rows in ``(iss, sub)`` order, so a keep and an erase that meet at
the same people cannot deadlock.
"""

from __future__ import annotations

from itertools import batched
from typing import TYPE_CHECKING, Final

from sqlalchemy import and_, delete, exists, func, literal_column, or_, select
from sqlalchemy.dialects.postgresql import insert

from personas.tables import KEPT_ENTRIES, PEOPLE, without_nul

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from agents.member_party import Parties, Party
    from agents.turn import Principal
    from sqlalchemy import ColumnElement
    from sqlalchemy.ext.asyncio import AsyncConnection

    from personas.entries import DerivedFrom, Stamp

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


def people_named(
    speaker_id: Mapping[str, int] | None,
    audience: Iterable[Mapping[str, int]] | None,
    present: Iterable[Mapping[str, int]] | None,
    origin: Mapping[str, int] | None,
    derived_from: Iterable[int] | None,
) -> set[int]:
    """The ids of the people a row's party columns and ``derived_from`` name, as ``party_columns`` and
    ``derived_column`` wrote them."""
    parties = [speaker_id, origin, *(audience or ()), *(present or ())]
    return {party["people_id"] for party in parties if party is not None} | set(derived_from or ())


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
