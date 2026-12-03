"""The circle: who each entry's agent met, once per agent, who spoke, received and was present at each entry, and where
each place's reading stands."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0007"
down_revision = "0006"

_STAMPED_TABLES = ("kept_entries", "lines")
_STAMPS = ("speaker_id", "audience", "present", "origin")


def upgrade() -> None:
    # Expand only: a pod one revision behind writes rows without the columns, which stay null, and ignores both tables.
    # A null stamp means the app gave none; the stamps hold people ids and kinds, never an account.
    op.create_table(
        "people",
        sa.Column("id", sa.BigInteger, sa.Identity(), primary_key=True),
        sa.Column("client_id", sa.Text, nullable=False),
        sa.Column("iss", sa.Text, nullable=False),
        sa.Column("sub", sa.Text, nullable=False),
    )
    op.create_index("people_client_iss_sub", "people", ["client_id", "iss", "sub"], unique=True)
    for table in _STAMPED_TABLES:
        for stamp in _STAMPS:
            op.add_column(table, sa.Column(stamp, postgresql.JSONB))
    # The mark is the highest seq kept of one visit; it holds no content, so an erase and the sweep leave it.
    op.create_table(
        "read_marks",
        sa.Column("client_id", sa.Text, nullable=False),
        sa.Column("app", sa.Text, nullable=False),
        sa.Column("place_kind", sa.Text, nullable=False),
        sa.Column("place_id", sa.Text, nullable=False),
        sa.Column("generation", sa.Text, nullable=False),
        sa.Column("seq", sa.Numeric(), nullable=False),
        sa.PrimaryKeyConstraint("client_id", "app", "place_kind", "place_id"),
    )
