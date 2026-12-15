"""The record holds his history and the lines table is dropped: a release at this revision loads his history from the
record's rows alone."""

import sqlalchemy as sa
from alembic import context, op

revision = "0014"
down_revision = "0013"

# Every history entry has a row of the record that holds its JSON, and every such row has its entry. The release before
# this one wrote both from one entry; a row on one side only is a history it never took over, or a record it never
# filled.
MISMATCHED_AGENTS = sa.text(
    """
    SELECT coalesce(h.client_id, k.client_id) AS client_id,
           count(*) FILTER (WHERE k.ordinal IS NULL) AS history_without_record,
           count(*) FILTER (WHERE h.ordinal IS NULL) AS record_without_history
    FROM history_entries AS h
    FULL OUTER JOIN (SELECT client_id, ordinal FROM kept_entries WHERE history_json IS NOT NULL) AS k
      ON k.client_id = h.client_id AND k.ordinal = h.ordinal
    WHERE h.ordinal IS NULL OR k.ordinal IS NULL
    GROUP BY 1
    ORDER BY 1
    """
)
# A sentence whose stored entry lacks ``derived_persons`` was written by the rule before the sets of people: its column
# holds an account set that the load would otherwise tell as a known one. The match is on the text, with no cast.
UNKNOWN_DERIVED_SETS = sa.text(
    """
    UPDATE kept_entries AS k SET derived_from = NULL
    FROM history_entries AS h
    WHERE h.client_id = k.client_id AND h.ordinal = k.ordinal
      AND k.kind = 'speech' AND k.history_json IS NOT NULL AND k.derived_from IS NOT NULL
      AND strpos(h.entry, '"derived_persons": ') = 0
    """
)


def upgrade() -> None:
    # The lock comes first, so that a release that still deletes from ``lines`` waits for the commit.
    op.execute(sa.text("LOCK TABLE lines IN ACCESS EXCLUSIVE MODE"))
    mismatched = op.get_bind().execute(MISMATCHED_AGENTS).all()
    if mismatched:
        refusal = context.config.attributes["refusal"]
        raise refusal(
            "migration 0014 needs every history entry to have its record row and the reverse; found "
            + "; ".join(
                f"agent {client_id}: {without_record} entries without a row, {without_entry} rows without an entry"
                for client_id, without_record, without_entry in mismatched
            )
            + ". Serve each agent once with the release before this one, or erase it with personas memory erase"
            " --agent, and migrate again"
        )
    op.execute(UNKNOWN_DERIVED_SETS)
    # A release before 0012 may have written ``lines`` since; the copy is lossless and takes only what the record lacks.
    op.execute(context.script.get_revision("0008").module.COPY_LINES_THE_RECORD_LACKS)
    op.drop_table("lines")
    # A release that does not keep ``history_json`` would let this one load a wrong history.
    op.execute(sa.text("UPDATE release_floor SET revision = :floor").bindparams(floor=down_revision))
