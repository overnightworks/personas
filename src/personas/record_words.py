"""The words of a record row as Postgres full text: the part of each kind of entry that a lookup matches, and whose
line a lookup of a person matches."""

from __future__ import annotations

from functools import reduce
from typing import TYPE_CHECKING, Final

from sqlalchemy import Text, and_, case, func, literal, literal_column, or_
from sqlalchemy.dialects.postgresql import JSONB, TSVECTOR

from personas.entries import ActDone, KeptLine, SaidAloud, ViewSeen
from personas.stored import (
    ARGUMENTS_PATH,
    KIND_OF_ENTRY,
    NAME_PATH,
    OUTCOME_TEXT_PATH,
    SEQ_PATH,
    TEXT_PATH,
    TOOL_PATH,
    VIEW_STATE_PATH,
)

if TYPE_CHECKING:
    from sqlalchemy import ColumnElement

SIMPLE_CONFIGURATION: Final = literal_column("'simple'::regconfig", Text)
"""Postgres full text without stemming or stop words: a word is what the parser makes of the text, lower case."""

LINE_KIND: Final = KIND_OF_ENTRY[KeptLine]
_TEXT_KINDS: Final = (LINE_KIND, KIND_OF_ENTRY[SaidAloud])
_VIEW_KIND: Final = KIND_OF_ENTRY[ViewSeen]
_CALL_KIND: Final = KIND_OF_ENTRY[ActDone]
_JSON_VALUES: Final = literal_column("""'["string", "numeric", "boolean"]'::jsonb""", JSONB)
"""The kinds of JSON value a word is taken from; ``jsonb_to_tsvector`` takes no key with them."""
_NO_OBJECT: Final = literal_column("'{}'::jsonb", JSONB)


def _words_of(text: ColumnElement[object]) -> ColumnElement[object]:
    return func.to_tsvector(SIMPLE_CONFIGURATION, func.coalesce(text, ""), type_=TSVECTOR)


def _values_of(document: ColumnElement[object]) -> ColumnElement[object]:
    return func.jsonb_to_tsvector(
        SIMPLE_CONFIGURATION, func.coalesce(document, _NO_OBJECT), _JSON_VALUES, type_=TSVECTOR
    )


def at_path(entry: ColumnElement[object], path: tuple[str, ...]) -> ColumnElement[object]:
    """The value of the row's JSON at ``path``, one subscript per key."""
    return reduce(lambda document, key: document[key], path, entry)


def entry_seq(entry: ColumnElement[object]) -> ColumnElement[str]:
    """The ``seq`` of the row's JSON, as text."""
    return at_path(entry, SEQ_PATH).astext


def line_of(kind: ColumnElement[str], entry: ColumnElement[object], person: str) -> ColumnElement[bool]:
    """Whether the row is a line whose name equals ``person`` or holds every word of it, in any case. ``person``
    without a word, an emoji alone, matches by equality only."""
    name = at_path(entry, NAME_PATH).astext
    wanted = literal(person, Text)
    return and_(
        kind == LINE_KIND,
        or_(
            func.lower(name) == func.lower(wanted),
            _words_of(name).bool_op("@@")(func.plainto_tsquery(SIMPLE_CONFIGURATION, wanted)),
        ),
    )


def entry_words(kind: ColumnElement[str], entry: ColumnElement[object]) -> ColumnElement[object]:
    """The words of a record row, each in its kind's own text: a line's and a sentence's text, a view's state values,
    and a call's tool name, its arguments' values and its result's text. Never a key, a kind, an app or a place.

    ``entry`` is the row's JSON column, whose subscripts are the JSON paths of the stored entries.
    """
    call = (
        _words_of(at_path(entry, TOOL_PATH).astext)
        .op("||")(_values_of(at_path(entry, ARGUMENTS_PATH)))
        .op("||")(_words_of(at_path(entry, OUTCOME_TEXT_PATH).astext))
    )
    return case(
        (kind.in_(_TEXT_KINDS), _words_of(at_path(entry, TEXT_PATH).astext)),
        (kind == _VIEW_KIND, _values_of(at_path(entry, VIEW_STATE_PATH))),
        (kind == _CALL_KIND, call),
        else_=_words_of(literal("")),
    )
