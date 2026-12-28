"""The ``history_entries`` table is emptied: a release at this revision names it nowhere."""

import sqlalchemy as sa
from alembic import context, op

revision = "0017"
down_revision = "0016"

# His history is the record's rows alone, so a row of the table may leave once the record has a row at its place. Such a
# row holds no ``history_json`` once his history let the entry go.
ENTRIES_WITHOUT_A_ROW = sa.text(
    """
    SELECT h.client_id, count(*) AS without_row
    FROM history_entries AS h
    WHERE NOT EXISTS (
        SELECT 1 FROM kept_entries AS k WHERE k.client_id = h.client_id AND k.ordinal = h.ordinal
    )
    GROUP BY h.client_id
    ORDER BY h.client_id
    """
)


def upgrade() -> None:
    # The lock comes first: a write, a cut and an erase hold an owner row while they add or delete rows of the table.
    op.execute(context.script.get_revision("0016").module.OWNERS_LOCKED)
    missing = op.get_bind().execute(ENTRIES_WITHOUT_A_ROW).all()
    if missing:
        refusal = context.config.attributes["refusal"]
        raise refusal(
            "migration 0017 empties history_entries and needs the record to hold a row for each of its rows; without"
            " one: "
            + "; ".join(f"agent {client_id}: {without_row}" for client_id, without_row in missing)
            + ". This is a defect: report it first; the release runbook says what follows"
        )
    op.execute(sa.text("DELETE FROM history_entries"))
    # A release before 0016 writes rows here that no cut and no erase of this release reaches.
    op.execute(sa.text("UPDATE release_floor SET revision = :floor").bindparams(floor=down_revision))
