"""The schema as the stores read and write it: one ``Table`` per table of the memory, which the migrations create.

Only ``memory``, ``history_store``, ``record_columns`` and ``people`` build statements over them; the pure core imports
none of this.
"""

from __future__ import annotations

from typing import Any, Final

from sqlalchemy import (
    BigInteger,
    Boolean,
    Column,
    DateTime,
    MetaData,
    Numeric,
    PrimaryKeyConstraint,
    Table,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB

NUL: Final = "\x00"
REPLACEMENT: Final = "�"


def without_nul(value: str) -> str:
    """Postgres refuses U+0000 in text, and a line of a call may carry it."""
    return value.replace(NUL, REPLACEMENT)


def _stamp_columns() -> tuple[Column[Any], ...]:
    """Who spoke, received and was present at an entry, and where it came from: party records naming a ``people`` row,
    each null where the app gave none."""
    return tuple(Column(name, JSONB(none_as_null=True)) for name in ("speaker_id", "audience", "present", "origin"))


LINES: Final = Table(
    "lines",
    MetaData(),
    Column("client_id", Text),
    Column("app", Text),
    Column("place_kind", Text),
    Column("place_id", Text),
    Column("generation", Text),
    # The wire bounds a line's seq only from below; the migration's check refuses a fraction.
    Column("seq", Numeric()),
    Column("first_read_at", DateTime(timezone=True)),
    Column("speaker", Text),
    Column("kind", Text),
    Column("text", Text),
    Column("own", Boolean),
    Column("spoken", Boolean),
    Column("cut", Boolean),
    Column("act", Boolean),
    *_stamp_columns(),
    PrimaryKeyConstraint("client_id", "app", "place_kind", "place_id", "generation", "seq"),
)

HISTORY_ENTRIES: Final = Table(
    "history_entries",
    MetaData(),
    Column("client_id", Text),
    Column("ordinal", BigInteger),
    Column("at", DateTime(timezone=True)),
    Column("entry", Text),
    PrimaryKeyConstraint("client_id", "ordinal"),
)
KEPT_ENTRIES: Final = Table(
    "kept_entries",
    MetaData(),
    Column("id", BigInteger, primary_key=True),
    Column("client_id", Text),
    Column("ordinal", BigInteger),
    Column("at", DateTime(timezone=True)),
    Column("kind", Text),
    Column("app", Text),
    Column("place_kind", Text),
    Column("place_id", Text),
    Column("generation", Text),
    Column("own", Boolean),
    Column("speaker", Text),
    Column("entry", JSONB),
    # The owner's generation and the position among the decisions his mind took under it, of a decision no turn is told.
    Column("owner_generation", BigInteger),
    Column("untold_seq", BigInteger),
    # The people ids of the accounts whose words or views the request that yielded the entry held, null where that is
    # unknown, which an entry no request yielded also is.
    Column("derived_from", JSONB(none_as_null=True)),
    *_stamp_columns(),
)
ANSWERED_TURNS: Final = Table(
    "answered_turns",
    MetaData(),
    Column("client_id", Text),
    Column("ordinal", BigInteger),
    Column("through", BigInteger),
    Column("turn", Text),
    PrimaryKeyConstraint("client_id", "ordinal"),
)
AGENT_TURNS: Final = Table(
    "agent_turns",
    MetaData(),
    Column("client_id", Text, primary_key=True),
    Column("turns", Text),
    Column("generation", BigInteger),
)
AGENT_OWNER: Final = Table(
    "agent_owner",
    MetaData(),
    Column("client_id", Text, primary_key=True),
    Column("generation", BigInteger),
)

PEOPLE: Final = Table(
    "people",
    MetaData(),
    Column("id", BigInteger, primary_key=True),
    Column("client_id", Text),
    Column("iss", Text),
    Column("sub", Text),
)
READ_MARKS: Final = Table(
    "read_marks",
    MetaData(),
    Column("client_id", Text),
    Column("app", Text),
    Column("place_kind", Text),
    Column("place_id", Text),
    Column("generation", Text),
    Column("seq", Numeric()),
    PrimaryKeyConstraint("client_id", "app", "place_kind", "place_id"),
)
