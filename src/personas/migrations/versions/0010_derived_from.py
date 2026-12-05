"""A column that says whose words or views the request that yielded an entry held: a list of people ids, null where
they are unknown."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0010"
down_revision = "0009"


def upgrade() -> None:
    # Expand only: a pod one revision behind writes rows without the column, which stays null, and null says the
    # request's people are unknown. Nothing is copied or dropped.
    op.add_column("kept_entries", sa.Column("derived_from", JSONB))
