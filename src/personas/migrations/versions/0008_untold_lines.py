"""The record takes the lines no turn was told: every row of ``lines`` the record lacks is copied into it."""

import sqlalchemy as sa
from alembic import op

revision = "0008"
down_revision = "0007"

_COPY_LINES_THE_RECORD_LACKS = sa.text(
    """
    INSERT INTO kept_entries
        (client_id, ordinal, at, kind, app, place_kind, place_id, generation, own, speaker, entry,
         speaker_id, audience, present, origin)
    SELECT
        l.client_id, NULL, l.first_read_at, 'line', l.app, l.place_kind, l.place_id, l.generation, l.own,
        CASE WHEN l.own THEN NULL ELSE l.speaker END,
        jsonb_build_object(
            'entry', 'line',
            'visit', jsonb_build_object(
                'app', l.app,
                'place', jsonb_build_object('kind', l.place_kind, 'id', l.place_id),
                'generation', l.generation),
            'seq', l.seq,
            'first_read_at', to_char(t.utc, 'YYYY-MM-DD"T"HH24:MI:SS')
                || CASE WHEN t.utc = date_trunc('second', t.utc) THEN '' ELSE to_char(t.utc, '.US') END || 'Z',
            'name', l.speaker,
            'kind', l.kind,
            'text', l.text,
            'own', l.own,
            'spoken', l.spoken,
            'cut', l.cut,
            'act', l.act,
            'stamp', jsonb_build_object('speaker', NULL, 'audience', NULL, 'present', NULL, 'origin', NULL)),
        l.speaker_id, l.audience, l.present, l.origin
    FROM lines AS l
    CROSS JOIN LATERAL (SELECT l.first_read_at AT TIME ZONE 'UTC' AS utc) AS t
    WHERE NOT EXISTS (
        SELECT 1 FROM kept_entries AS k
        WHERE k.client_id = l.client_id
          AND k.kind = 'line'
          AND k.app = l.app
          AND k.place_kind = l.place_kind
          AND k.place_id = l.place_id
          AND k.generation = l.generation
          AND (k.entry ->> 'seq')::numeric = l.seq)
    """
)


def upgrade() -> None:
    # Data only, and only adds: a release before this one keeps writing, sweeping and erasing ``lines``, which keeps
    # every row, and skips the copies, whose ordinal is null, in its recall. Dropping the table is a later migration.
    # A copy has the JSON of a line the record takes, its first read written as the record writes a time (no fraction
    # for a whole second), with its stamp columns copied as they are and that time as its time; a row the record
    # holds as a told line is not copied again.
    op.execute(_COPY_LINES_THE_RECORD_LACKS)
