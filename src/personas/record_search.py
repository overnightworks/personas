"""The SQL of a lookup: the record's entries in a search's room that hold its words, of the person and the time it
names."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import Numeric, and_, func, or_, select, true, tuple_
from sqlalchemy import cast as sql_cast

from personas.people import STAMP_COLUMNS
from personas.record_words import LINE_KIND, entry_seq, entry_words, line_of
from personas.tables import KEPT_ENTRIES, without_nul

if TYPE_CHECKING:
    from decimal import Decimal

    from sqlalchemy import Cast, ColumnElement, FromClause, Select

    from personas.recall import EntrySearch


def line_seq(entries: FromClause) -> Cast[Decimal]:
    """The ``seq`` of a record row that holds a line."""
    return sql_cast(entry_seq(entries.c.entry), Numeric(asdecimal=True))


def _in_room(entries: FromClause, search: EntrySearch) -> tuple[ColumnElement[bool], ...]:
    """Whether a record row is one of the search's agent, app and place."""
    return (
        entries.c.client_id == search.client_id,
        entries.c.app == search.app,
        entries.c.place_kind == without_nul(search.place.kind),
        entries.c.place_id == without_nul(search.place.id),
    )


def _not_held_as_told_line(search: EntrySearch) -> ColumnElement[bool]:
    """Whether no told row of the room has the visit and ``seq`` of the row of the enclosing select, which a line
    that a history took and a read kept again as well would otherwise leave twice. A row without a visit or a ``seq``
    is held by none."""
    told = KEPT_ENTRIES.alias("told")
    told_seq = line_seq(told)
    # Uncorrelated, so Postgres hashes the room's told lines once per search; a correlated EXISTS under the ``or``
    # runs once per untold line over the whole room. ``NOT IN`` matches nothing against a null, hence none on
    # either side.
    held = select(told.c.generation, told_seq).where(
        told.c.ordinal.is_not(None),
        told.c.kind == LINE_KIND,
        *_in_room(told, search),
        told.c.generation.is_not(None),
        told_seq.is_not(None),
    )
    seq = line_seq(KEPT_ENTRIES)
    return or_(
        KEPT_ENTRIES.c.generation.is_(None),
        seq.is_(None),
        tuple_(KEPT_ENTRIES.c.generation, seq).not_in(held),
    )


def recorded_entries(
    search: EntrySearch, words: ColumnElement[object]
) -> Select[int, object, object, object, object, object, object]:
    """The id, JSON, party columns and ``derived_from`` of the record's entries in the search's room that hold the
    words, newest first: those below the search's ordinal and the lines no turn was told that were first read before
    its time, unless a told row holds the line, none older than the time the search names or as new as its end, and
    with a person only the lines of those named so."""
    before_his_history = or_(
        KEPT_ENTRIES.c.ordinal < search.first_ordinal,
        and_(
            KEPT_ENTRIES.c.ordinal.is_(None),
            KEPT_ENTRIES.c.kind == LINE_KIND,
            KEPT_ENTRIES.c.at < search.first_read_before,
            _not_held_as_told_line(search),
        ),
    )
    not_older = KEPT_ENTRIES.c.at >= search.not_older_than if search.not_older_than is not None else true()
    not_newer = KEPT_ENTRIES.c.at < search.before if search.before is not None else true()
    of_the_person = (
        line_of(KEPT_ENTRIES.c.kind, KEPT_ENTRIES.c.entry, without_nul(search.person))
        if search.person is not None
        else true()
    )
    return (
        select(KEPT_ENTRIES.c.id, KEPT_ENTRIES.c.entry, *STAMP_COLUMNS)
        .where(
            *_in_room(KEPT_ENTRIES, search),
            before_his_history,
            not_older,
            not_newer,
            of_the_person,
            or_(func.numnode(words) == 0, entry_words(KEPT_ENTRIES.c.kind, KEPT_ENTRIES.c.entry).bool_op("@@")(words)),
        )
        .order_by(KEPT_ENTRIES.c.at.desc(), KEPT_ENTRIES.c.ordinal.desc().nulls_last(), KEPT_ENTRIES.c.id.desc())
        .limit(search.rows)
    )
