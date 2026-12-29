"""The SQL of a lookup: the record's entries in a search's room that hold its words, of the person and the time it
names."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlalchemy import Numeric, and_, exists, func, or_, select, true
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


def _held_as_told_line() -> ColumnElement[bool]:
    """Whether the record holds a told row of the same visit and ``seq`` as the row of the enclosing select, which a
    line that a history took and a read kept again as well would leave twice."""
    told = KEPT_ENTRIES.alias("told")
    return exists().where(
        told.c.ordinal.is_not(None),
        told.c.kind == LINE_KIND,
        told.c.client_id == KEPT_ENTRIES.c.client_id,
        told.c.app == KEPT_ENTRIES.c.app,
        told.c.place_kind == KEPT_ENTRIES.c.place_kind,
        told.c.place_id == KEPT_ENTRIES.c.place_id,
        told.c.generation == KEPT_ENTRIES.c.generation,
        line_seq(told) == line_seq(KEPT_ENTRIES),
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
            ~_held_as_told_line(),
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
            KEPT_ENTRIES.c.client_id == search.client_id,
            KEPT_ENTRIES.c.app == search.app,
            KEPT_ENTRIES.c.place_kind == without_nul(search.place.kind),
            KEPT_ENTRIES.c.place_id == without_nul(search.place.id),
            before_his_history,
            not_older,
            not_newer,
            of_the_person,
            or_(func.numnode(words) == 0, entry_words(KEPT_ENTRIES.c.kind, KEPT_ENTRIES.c.entry).bool_op("@@")(words)),
        )
        .order_by(KEPT_ENTRIES.c.at.desc(), KEPT_ENTRIES.c.ordinal.desc().nulls_last(), KEPT_ENTRIES.c.id.desc())
        .limit(search.rows)
    )
