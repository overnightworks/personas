"""What the store gives a turn, and when it sweeps: the lookup's declaration, the room it reads, its argument and its
result, and the period after which a kept line is swept. Pure values with no process, network or clock."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Final

from agents.member import PlaceRef, PlaceView, Spoken
from agents.tools import ToolDeclaration, ToolEffect
from agents.turn import MAX_EVENT_BYTES

from personas.entries import (
    ENTRY_SEPARATOR,
    UNSTAMPED,
    ActDone,
    KeptLine,
    SaidAloud,
    Unanswered,
    ViewSeen,
    Visit,
    entry_time,
    newest_that_fit,
    told_bytes,
    told_entry,
    told_json,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from agents.turn import JsonObject

    from personas.entries import DerivedFrom, History, Stamp, ToldEntry

SECONDS_PER_MINUTE: Final = 60
SECONDS_PER_DAY: Final = 24 * 3600

RECALL_TOOL: Final = "recall"
TEXT_PARAMETER: Final = "text"
SCOPE_TEXT: Final = "lines, views, calls and sentences of this room, before your history"
LOOKUPS_SPENT_TEXT: Final = "no more lookups in this turn"
STORE_DID_NOT_ANSWER_TEXT: Final = "the memory did not answer"
RECALL_DECLARATION: Final = ToolDeclaration(
    name=RECALL_TOOL,
    description=(
        "Looks up what happened earlier in this room, before your history: its lines, the views you saw, your calls"
        " with their results and your sentences. Give a few words that every entry you want holds exactly as written,"
        " or an empty text for the newest entries."
    ),
    parameters={
        "type": "object",
        "properties": {TEXT_PARAMETER: {"type": "string", "description": "The words to look for."}},
        "required": [TEXT_PARAMETER],
        "additionalProperties": False,
    },
    effect=ToolEffect.READ_ONLY,
)

_LONG_AGO: Final = datetime.min.replace(tzinfo=UTC)
_SMALLEST_ROOM: Final = PlaceRef(kind="k", id="i")
# One empty entry of each kind: the least a hit can take of a result, whichever kind it is.
_SMALLEST_ENTRIES: Final[tuple[ToldEntry, ...]] = (
    KeptLine(Visit("a", _SMALLEST_ROOM, ""), 0, _LONG_AGO, "", "", "", own=False, spoken=False, cut=False, act=False),
    ViewSeen("a", _SMALLEST_ROOM, PlaceView(revision=0, awaits_you=False, state={}, traceparent=None), _LONG_AGO),
    ActDone("a", "", {}, Unanswered(""), _LONG_AGO),
    SaidAloud("a", _SMALLEST_ROOM, "", Spoken(spoken=True), _LONG_AGO),
)


@dataclass(frozen=True)
class LookupBounds:
    """What ``[memory]`` allows a turn's lookups: how many, and the bytes of one result, which are also the longest
    ``text`` a lookup accepts."""

    calls: int
    result_bytes: int


@dataclass(frozen=True)
class EntrySearch:
    """What the store is asked: the entries of this agent's room, every visit, that hold the words of ``text``, newest
    first, at most ``rows`` of them: those of the record whose ordinal is below ``first_ordinal`` and its lines no
    turn was told that were first read before ``first_read_before``, none of them older than ``not_older_than``."""

    client_id: str
    app: str
    place: PlaceRef
    text: str = field(repr=False)
    first_ordinal: int
    first_read_before: datetime
    rows: int
    not_older_than: datetime | None


def _result_json(told: list[list[object]], *, older_dropped: bool, too_large: int) -> str:
    return told_json({"scope": SCOPE_TEXT, "older_dropped": older_dropped, "too_large": too_large, "entries": told})


# The least a result holds: its scope and flags with no entry. A smaller bound holds no result at all.
SMALLEST_RESULT_BYTES: Final = len(_result_json([], older_dropped=False, too_large=0).encode())


def _room_for_entries(result_bytes: int, *, older_dropped: bool, too_large: int) -> int:
    """What is left of a result's bytes for entries and their separators, counting the separator the first entry
    lacks."""
    envelope = len(_result_json([], older_dropped=older_dropped, too_large=too_large).encode())
    return min(result_bytes, MAX_EVENT_BYTES) - envelope + len(ENTRY_SEPARATOR)


def _search_rows(result_bytes: int) -> int:
    """One more than the smallest entries that fit the result, so that no entry that fits is missed."""
    smallest = min(told_bytes(told_entry(each)) for each in _SMALLEST_ENTRIES) + len(ENTRY_SEPARATOR)
    return _room_for_entries(result_bytes, older_dropped=True, too_large=0) // smallest + 1


def line_search(
    client_id: str,
    app: str,
    place: PlaceRef,
    history: History,
    text: str,
    result_bytes: int,
    admitted_at: datetime,
    not_older_than: datetime | None,
) -> EntrySearch:
    """The room is the turn's own: this agent's, in the admission's app and place, whatever the model asked.

    ``result_bytes`` is at least ``SMALLEST_RESULT_BYTES``, which the configuration enforces.

    Only what the history does not tell is given: the record's entries below the first ordinal the admitted history
    still holds, and its lines no turn was told that were first read before that entry, or before ``admitted_at`` when
    the age cut left the history empty. No row older than ``not_older_than`` is given: the sweep deletes it.
    """
    return EntrySearch(
        client_id,
        app,
        place,
        text,
        history.left_out,
        entry_time(history.entries[0]) if history.entries else admitted_at,
        _search_rows(result_bytes),
        not_older_than,
    )


def search_text(arguments: JsonObject, longest_bytes: int) -> str | None:
    """The ``text`` of a lookup, or nothing when it is missing, no string or longer than ``longest_bytes``."""
    text = arguments.get(TEXT_PARAMETER)
    if not isinstance(text, str):
        return None
    try:
        size = len(text.encode())
    except UnicodeEncodeError:
        return None
    return text if size <= longest_bytes else None


def text_refused_text(longest_bytes: int) -> str:
    return f"{TEXT_PARAMETER}: give a string of at most {longest_bytes} bytes"


@dataclass(frozen=True)
class Hit:
    """An entry a search found and the id of the record's row that holds it, with the ``stamp`` and the
    ``derived_from`` the row names, which no word of a lookup's result tells."""

    id: int
    entry: ToldEntry
    stamp: Stamp = field(default=UNSTAMPED, repr=False)
    derived_from: DerivedFrom = field(default=None, repr=False)


@dataclass(frozen=True)
class LookedUp:
    """What a lookup shows: its result's ``text`` and the ``hits`` that text holds, newest first."""

    text: str
    hits: tuple[Hit, ...]


def lookup_result(hits_newest_first: Sequence[Hit], result_bytes: int) -> LookedUp:
    """The result of a lookup: its scope, the newest hits that fit ``result_bytes`` and the wire's bound for one
    result, in the history's form, whether more matched, and how many hits are too large to be shown at all."""
    told = [told_entry(each.entry) for each in hits_newest_first]
    alone = _room_for_entries(result_bytes, older_dropped=True, too_large=len(told))
    shown = [
        (hit, each)
        for hit, each in zip(hits_newest_first, told, strict=True)
        if told_bytes(each) + len(ENTRY_SEPARATOR) <= alone
    ]
    too_large = len(told) - len(shown)
    sizes = [told_bytes(each) + len(ENTRY_SEPARATOR) for _, each in shown]
    capped = len(told) >= _search_rows(result_bytes)
    if not capped and newest_that_fit(
        sizes, _room_for_entries(result_bytes, older_dropped=False, too_large=too_large)
    ) == len(shown):
        return _looked_up(shown, older_dropped=False, too_large=too_large)
    fitting = newest_that_fit(sizes, _room_for_entries(result_bytes, older_dropped=True, too_large=too_large))
    kept = fitting if capped or fitting < len(shown) else len(shown) - 1
    return _looked_up(shown[: max(kept, 0)], older_dropped=True, too_large=too_large)


def _looked_up(shown: Sequence[tuple[Hit, list[object]]], *, older_dropped: bool, too_large: int) -> LookedUp:
    text = _result_json([each for _, each in shown], older_dropped=older_dropped, too_large=too_large)
    return LookedUp(text, tuple(hit for hit, _ in shown))


def swept_before(now: datetime, keep_days: float) -> datetime | None:
    """The time before which what an agent kept is swept, and his history cut, at ``now``, or nothing when the period
    reaches any entry."""
    earliest = datetime.min.replace(tzinfo=now.tzinfo)
    seconds = keep_days * SECONDS_PER_DAY
    if seconds >= (now - earliest).total_seconds():
        return None
    return now - timedelta(seconds=seconds)
