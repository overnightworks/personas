"""The people nothing names leave, and a row of the record holds its entry's JSON only with an ordinal: a release at
this revision frees no person an answered turn names."""

import sqlalchemy as sa
from alembic import op

revision = "0016"
down_revision = "0015"

# A write, a keep, a cut, the sweep and an erase each hold an owner row while they add or free people: with every one
# locked, in the order the sweep takes them, no row that names a person is under way.
OWNERS_LOCKED = sa.text("SELECT client_id FROM agent_owner ORDER BY client_id FOR UPDATE")
# A person goes when no row of the agent's record names him, in its party columns or ``derived_from``, and no answered
# turn of his lists him. The locks are taken in the order every other delete of people takes them.
UNNAMED_PEOPLE_LEAVE = sa.text(
    """
    DELETE FROM people WHERE id IN (
        SELECT p.id FROM people AS p
        WHERE NOT EXISTS (
            SELECT 1 FROM kept_entries AS k
            WHERE k.client_id = p.client_id AND (
                k.speaker_id @> jsonb_build_object('people_id', p.id)
                OR k.origin @> jsonb_build_object('people_id', p.id)
                OR k.audience @> jsonb_build_array(jsonb_build_object('people_id', p.id))
                OR k.present @> jsonb_build_array(jsonb_build_object('people_id', p.id))
                OR k.derived_from @> jsonb_build_array(p.id)
            )
        )
        AND NOT EXISTS (
            SELECT 1 FROM answered_turns AS t
            WHERE t.client_id = p.client_id
              AND t.listeners @> jsonb_build_array(jsonb_build_object('people_id', p.id))
        )
        ORDER BY p.iss COLLATE "C", p.sub COLLATE "C"
        FOR UPDATE
    )
    """
)


def upgrade() -> None:
    op.execute(OWNERS_LOCKED)
    op.create_check_constraint(
        "kept_entries_history_has_ordinal", "kept_entries", "history_json IS NULL OR ordinal IS NOT NULL"
    )
    op.execute(UNNAMED_PEOPLE_LEAVE)
    # A release before the one before this may free a person only an answered turn names, whose agent no release then
    # loads.
    op.execute(sa.text("UPDATE release_floor SET revision = :floor").bindparams(floor=down_revision))
