"""What the store gives a turn, and when it sweeps: the lookup's declaration, the room it reads, its arguments and its
result, and the period after which a kept line is swept. Pure values with no process, network or clock."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import TYPE_CHECKING, Final

from agents.member import PlaceRef, PlaceView, Spoken
from agents.tools import ToolDeclaration, ToolEffect
from agents.turn import MAX_EVENT_BYTES

from personas.entries import (
    ENTRY_SEPARATOR,
    ActDone,
    KeptLine,
    LookupRefusal,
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

    from personas.entries import History, ToldEntry

SECONDS_PER_MINUTE: Final = 60
SECONDS_PER_DAY: Final = 24 * 3600

RECALL_TOOL: Final = "recall"
TEXT_PARAMETER: Final = "text"
PERSON_PARAMETER: Final = "person"
SINCE_PARAMETER: Final = "since"
UNTIL_PARAMETER: Final = "until"
_PARAMETERS: Final = (TEXT_PARAMETER, PERSON_PARAMETER, SINCE_PARAMETER, UNTIL_PARAMETER)
# A name the model made up is told back to it, cut to this many characters.
_NAMED_CHARACTERS: Final = 40
SCOPE_TEXT: Final = "lines, views, calls and sentences of this room, before your history"
LOOKUPS_SPENT_TEXT: Final = "no more lookups in this turn"
STORE_DID_NOT_ANSWER_TEXT: Final = "the memory did not answer"
RECALL_DECLARATION: Final = ToolDeclaration(
    name=RECALL_TOOL,
    description=(
        "Looks up what happened earlier in this room, before your history: its lines, the views you saw, your calls"
        " with their results and your sentences, newest first. Give a few words that every entry you want holds"
        " exactly as written, or an empty text for all of them. For what someone said on one day, give an empty text,"
        " the name as person and that day as both since and until. When older_dropped is true, look again with until"
        " set to the time of the last entry you got."
    ),
    parameters={
        "type": "object",
        "properties": {
            TEXT_PARAMETER: {"type": "string", "description": "The words to look for, or an empty text."},
            PERSON_PARAMETER: {
                "type": "string",
                "description": (
                    "Only lines of people whose name holds these words. Leave it out for everyone. If nothing is found,"
                    " look again without it: the entries show the names."
                ),
            },
            SINCE_PARAMETER: {
                "type": "string",
                "description": "The first day (YYYY-MM-DD) or time (as `at` gives it) you want, in UTC.",
            },
            UNTIL_PARAMETER: {
                "type": "string",
                "description": "The last day or time you want, in the same form; it is included.",
            },
        },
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
    ``text`` or ``person`` a lookup accepts."""

    calls: int
    result_bytes: int


@dataclass(frozen=True)
class LookupAsked:
    """What a lookup asks for: the words of ``text`` and, where given, the lines of ``person`` and the entries from
    ``since`` to just before ``before``."""

    text: str = field(repr=False)
    person: str | None = field(default=None, repr=False)
    since: datetime | None = field(default=None, repr=False)
    before: datetime | None = field(default=None, repr=False)


@dataclass(frozen=True)
class LookupRefused:
    """Why a lookup's arguments cannot be used, and what the model is told to give instead."""

    refusal: LookupRefusal
    why: str


@dataclass(frozen=True)
class EntrySearch:
    """What the store is asked: the entries of this agent's room, every visit, that hold the words of ``text``, newest
    first, at most ``rows`` of them: those of the record whose ordinal is below ``first_ordinal`` and its lines no
    turn was told that were first read before ``first_read_before``, none of them older than ``not_older_than`` or as
    new as ``before``; with a ``person``, only the lines of those named so."""

    client_id: str
    app: str
    place: PlaceRef
    text: str = field(repr=False)
    person: str | None = field(repr=False)
    before: datetime | None = field(repr=False)
    first_ordinal: int
    first_read_before: datetime
    rows: int
    not_older_than: datetime | None = field(repr=False)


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
    asked: LookupAsked,
    result_bytes: int,
    admitted_at: datetime,
    not_older_than: datetime | None,
) -> EntrySearch:
    """The room is the turn's own: this agent's, in the admission's app and place, whatever the model asked.

    ``result_bytes`` is at least ``SMALLEST_RESULT_BYTES``, which the configuration enforces.

    Only what the history does not tell is given: the record's entries below the first ordinal the admitted history
    still holds, and its lines no turn was told that were first read before that entry, or before ``admitted_at`` when
    the age cut left the history empty. No row older than ``not_older_than`` is given: the sweep deletes it, so a
    ``since`` before it reaches no further.
    """
    return EntrySearch(
        client_id,
        app,
        place,
        asked.text,
        asked.person,
        asked.before,
        history.left_out,
        entry_time(history.entries[0]) if history.entries else admitted_at,
        _search_rows(result_bytes),
        max((each for each in (asked.since, not_older_than) if each is not None), default=None),
    )


def lookup_asked(arguments: JsonObject, longest_bytes: int) -> LookupAsked | LookupRefused:
    """A lookup's arguments as what it asks for, or why they cannot be used: a ``text`` that is missing, no string or
    longer than ``longest_bytes``, or else another argument the lookup does not take or cannot read. A filter left out,
    null or blank is none."""
    unknown = next((name for name in arguments if name not in _PARAMETERS), None)
    if unknown is not None:
        named = ascii(unknown[:_NAMED_CHARACTERS])
        return _unusable(f"{named}: give only {', '.join(_PARAMETERS)}")
    text = arguments.get(TEXT_PARAMETER)
    if not isinstance(text, str) or not _fits(text, longest_bytes):
        return LookupRefused(LookupRefusal.TEXT, text_refused_text(longest_bytes))
    person = arguments.get(PERSON_PARAMETER)
    if _left_out(person):
        person = None
    elif not isinstance(person, str) or not _fits(person, longest_bytes):
        return _unusable(f"{PERSON_PARAMETER}: give a name as a string of at most {longest_bytes} bytes")
    asked_range = _asked_range(arguments)
    if isinstance(asked_range, LookupRefused):
        return asked_range
    return LookupAsked(text, person, *asked_range)


def _asked_range(arguments: JsonObject) -> tuple[datetime | None, datetime | None] | LookupRefused:
    """The first instant ``since`` names and the first one after what ``until`` names, each nothing where the filter is
    none, or why they cannot be used."""
    since = before = None
    given = arguments.get(SINCE_PARAMETER)
    if not _left_out(given):
        whole = _day_or_second(given)
        if whole is None:
            return _unusable(_time_refused_text(SINCE_PARAMETER))
        since = whole[0]
    given = arguments.get(UNTIL_PARAMETER)
    if not _left_out(given):
        whole = _day_or_second(given)
        if whole is None or whole[0] > datetime.max.replace(tzinfo=UTC) - whole[1]:
            return _unusable(_time_refused_text(UNTIL_PARAMETER))
        before = whole[0] + whole[1]
    if since is not None and before is not None and since >= before:
        return _unusable(f"{SINCE_PARAMETER}: give a day or time that is not after {UNTIL_PARAMETER}")
    return since, before


def _unusable(why: str) -> LookupRefused:
    return LookupRefused(LookupRefusal.ARGUMENTS, why)


def _left_out(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _fits(value: str, longest_bytes: int) -> bool:
    try:
        return len(value.encode()) <= longest_bytes
    except UnicodeEncodeError:
        return False


def _day_or_second(value: object) -> tuple[datetime, timedelta] | None:
    """The first instant and the length of the day or the second ``value`` names, in UTC, where it names no offset; or
    nothing when it names neither or leaves the calendar."""
    if not isinstance(value, str):
        return None
    try:
        return datetime.combine(date.fromisoformat(value.strip()), time.min, UTC), timedelta(days=1)
    except ValueError:
        pass
    try:
        named = datetime.fromisoformat(value.strip())
        in_utc = named.replace(tzinfo=UTC) if named.tzinfo is None else named.astimezone(UTC)
    except ValueError, OverflowError:
        return None
    return in_utc.replace(microsecond=0), timedelta(seconds=1)


def _time_refused_text(name: str) -> str:
    return f"{name}: give a day as YYYY-MM-DD or a time as `at` gives it"


def text_refused_text(longest_bytes: int) -> str:
    return f"{TEXT_PARAMETER}: give a string of at most {longest_bytes} bytes"


@dataclass(frozen=True)
class Hit:
    """An entry a search found and the id of the record's row that holds it."""

    id: int
    entry: ToldEntry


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
