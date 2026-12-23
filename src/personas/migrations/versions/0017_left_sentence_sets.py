"""A sentence that has left his history holds no ``derived_from``: its column may hold an account set of an earlier
rule, which a lookup would hand on as a known one."""

import sqlalchemy as sa
from alembic import context, op

revision = "0017"
down_revision = "0016"

# The earlier rule named agent accounts and left out the persons behind an agent's line. Once a sentence has left his
# history nothing tells which rule wrote its column: a release may have written its entry again in the newer form and
# kept the column. Unknown is the safe value for every such sentence.
LEFT_SENTENCE_SETS = sa.text(
    "UPDATE kept_entries SET derived_from = NULL"
    " WHERE kind = 'speech' AND history_json IS NULL AND derived_from IS NOT NULL"
)


def upgrade() -> None:
    freeing = context.script.get_revision("0016").module
    op.execute(freeing.OWNERS_LOCKED)
    op.execute(LEFT_SENTENCE_SETS)
    # A person only those sets named leaves with them.
    op.execute(freeing.UNNAMED_PEOPLE_LEAVE)
