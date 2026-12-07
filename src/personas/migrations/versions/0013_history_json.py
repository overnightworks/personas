"""The record holds his whole history: the stored form of each entry his history holds, and whether the record keeps it
beyond his history."""

import sqlalchemy as sa
from alembic import op

revision = "0013"
down_revision = "0012"


def upgrade() -> None:
    # Expand only: a pod one revision behind writes rows without the columns, which stay null and true, and reads
    # neither. ``kept`` is true for every row that exists, since only a runner that kept the record wrote one.
    # Nothing is copied or dropped.
    op.add_column("kept_entries", sa.Column("history_json", sa.Text))
    op.add_column("kept_entries", sa.Column("kept", sa.Boolean, nullable=False, server_default=sa.true()))
    op.create_index(
        "kept_entries_client_history",
        "kept_entries",
        ["client_id", "ordinal"],
        postgresql_where=sa.text("history_json IS NOT NULL"),
    )
