"""The schema as the stores read and write it: one ``Table`` per table of the memory, which the migrations create.

Only ``memory`` and ``people`` build statements over them; the pure core imports none of this.
"""

from __future__ import annotations

from typing import Final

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
