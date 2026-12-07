"""The lines table is emptied: what only it still holds is copied into the record first."""

import sqlalchemy as sa
from alembic import context, op

revision = "0012"
down_revision = "0011"


def upgrade() -> None:
    # No release since 0008 writes ``lines``, but one before it may have written after 0008 ran: those rows reach the
    # record through 0008's own statement, and the table is emptied in the same transaction. A release at 0008 to 0011
    # only deletes from the table, which is harmless on an empty one, so the release floor stays. The table itself is
    # dropped by a later migration.
    copy = context.script.get_revision("0008").module.COPY_LINES_THE_RECORD_LACKS
    op.execute(copy)
    op.execute(sa.text("DELETE FROM lines"))
