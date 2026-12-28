"""The ``history_entries`` table is dropped: a release that names it may not start."""

import sqlalchemy as sa
from alembic import context, op

revision = "0018"
down_revision = "0017"

# Migration 0017 checked against the record the rows it deleted; nothing checked a row that is here now.
ROWS_PER_AGENT = sa.text("SELECT client_id, count(*) FROM history_entries GROUP BY client_id ORDER BY client_id")


def refuse_a_held_row() -> None:
    held = op.get_bind().execute(ROWS_PER_AGENT).all()
    if held:
        refusal = context.config.attributes["refusal"]
        raise refusal(
            "migration 0018 drops history_entries and needs it to hold no row; rows in it: "
            + "; ".join(f"agent {client_id}: {rows}" for client_id, rows in held)
            + ". This is a defect: report it first; the release runbook says what follows"
        )


def upgrade() -> None:
    # The lock comes first, so that a row an open transaction writes is counted once it commits.
    op.execute(sa.text("LOCK TABLE history_entries IN ACCESS EXCLUSIVE MODE"))
    refuse_a_held_row()
    op.drop_table("history_entries")
    # A release before 0017 names the table in its erase.
    op.execute(sa.text("UPDATE release_floor SET revision = :floor").bindparams(floor=down_revision))
