"""A column that says who listened to an answered turn: party records naming people rows, null where that is
unknown."""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects.postgresql import JSONB

revision = "0015"
down_revision = "0014"


def upgrade() -> None:
    # Expand only: a release the floor admits writes turns without the column, which stays null, and reads none; null
    # says the circle is unknown. Nothing is copied or dropped, and the release floor stays where it is.
    op.add_column("answered_turns", sa.Column("listeners", JSONB))
