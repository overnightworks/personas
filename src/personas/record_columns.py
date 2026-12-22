"""A record row as the columns ``kept_entries`` takes."""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Final

from personas.people import derived_column, party_columns
from personas.stored import kept_beyond_history
from personas.tables import REPLACEMENT, without_nul

if TYPE_CHECKING:
    from collections.abc import Mapping

    from agents.turn import Principal
    from pydantic import JsonValue

    from personas.stored import RecordRow

RECORD_ROWS_PER_STATEMENT: Final = 1000
"""The most rows one keep statement inserts, of the record, which keeps its parameters below the
driver's limit."""


_UNSTORABLE: Final = re.compile("[\x00\ud800-\udfff]")
"""What no jsonb value holds: U+0000 and a lone surrogate, which JSON writes as an escape Postgres refuses."""


def _storable(value: JsonValue) -> JsonValue:
    """The JSON value with every string, a key included, free of what jsonb refuses."""
    if isinstance(value, str):
        return _UNSTORABLE.sub(REPLACEMENT, value)
    if isinstance(value, list):
        return [_storable(each) for each in value]
    if isinstance(value, dict):
        return {_UNSTORABLE.sub(REPLACEMENT, key): _storable(each) for key, each in value.items()}
    return value


def _nullable_text(value: str | None) -> str | None:
    return None if value is None else without_nul(value)


def record_values(
    client_id: str,
    row: RecordRow,
    ids: Mapping[Principal, int],
    owner_generation: int | None = None,
    *,
    keeping_record: bool,
    in_history: bool,
) -> dict[str, object]:
    """The row's columns: ``keeping_record`` says whether the record is kept beyond his history, and ``in_history``
    whether his history holds the entry now, which its ``history_json`` then carries."""
    return {
        "client_id": client_id,
        "ordinal": row.ordinal,
        "at": row.at,
        "kind": row.kind,
        "app": without_nul(row.app),
        "place_kind": None if row.place is None else without_nul(row.place.kind),
        "place_id": None if row.place is None else without_nul(row.place.id),
        "generation": _nullable_text(row.generation),
        "own": row.own,
        "speaker": _nullable_text(row.speaker),
        "entry": _storable(row.entry),
        "owner_generation": owner_generation,
        "untold_seq": row.untold_seq,
        "derived_from": derived_column(row.derived_from, ids),
        "history_json": json.dumps(row.entry) if in_history else None,
        "kept": kept_beyond_history(row.kind, keeping_record=keeping_record),
    } | party_columns(row.stamp, ids)
