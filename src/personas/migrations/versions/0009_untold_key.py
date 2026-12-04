"""The record's own key for the decisions no turn is told: the generation of the owner that took one and its position
among the ones his mind took under it."""

import sqlalchemy as sa
from alembic import op

revision = "0009"
down_revision = "0008"


def upgrade() -> None:
    # Expand only: a pod one revision behind writes rows without the columns, which stay null, and Postgres keeps a
    # row with a null out of the unique index, so no row of a release before this one or of a told entry reaches it.
    # Nothing is copied or dropped.
    op.add_column("kept_entries", sa.Column("owner_generation", sa.BigInteger))
    op.add_column("kept_entries", sa.Column("untold_seq", sa.BigInteger))
    op.create_index(
        "kept_entries_client_untold", "kept_entries", ["client_id", "owner_generation", "untold_seq"], unique=True
    )
