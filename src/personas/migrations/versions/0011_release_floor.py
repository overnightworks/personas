"""The release floor: one row that holds the oldest revision a release may still run against."""

import sqlalchemy as sa
from alembic import op

revision = "0011"
down_revision = "0010"


def upgrade() -> None:
    # Expand only: a release that does not know the table ignores it. The constant key and the check admit one row, and
    # a migration that makes an older release unsafe raises the floor with one update in the transaction of its change.
    op.create_table(
        "release_floor",
        sa.Column("only_row", sa.Boolean, primary_key=True, server_default=sa.true()),
        sa.Column("revision", sa.Text, nullable=False),
        sa.CheckConstraint("only_row", name="release_floor_one_row"),
    )
    op.execute(sa.text("INSERT INTO release_floor (revision) VALUES (:revision)").bindparams(revision=revision))
