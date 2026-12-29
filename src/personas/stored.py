"""The forms the store keeps what an agent took in, did and said in: an entry or a decision as JSON under its kind, his
answered turns and where reading his places stands, and the rows of the record: pure values with no process, network or
clock."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import datetime  # noqa: TC003 - pydantic resolves the fields' types at run time
from typing import TYPE_CHECKING, Final, cast

from pydantic import TypeAdapter

from personas.entries import (
    ROUND_ENTRIES,
    UNSTAMPED,
    ActDone,
    Entry,
    HoldDecisionSent,
    KeptLine,
    KeptTurns,
    LookupMade,
    SaidAloud,
    SkillRead,
    Stamp,
    ToolsLoaded,
    TurnStateStated,
    TurnTold,
    UntoldEntry,
    ViewSeen,
    Visit,
    entry_room,
    entry_time,
    is_his_own,
    taken_lines,
)

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from agents.member import Parties, PlaceEntry, PlaceRef
    from agents.turn import JsonObject, Principal

    from personas.entries import DerivedFrom, WindowRead


STORED_KIND_KEY: Final = "entry"
"""The key of a stored entry that names its kind."""
_ENTRY_KINDS: Final = (
    ("line", KeptLine),
    ("view", ViewSeen),
    ("act", ActDone),
    ("speech", SaidAloud),
    ("skill", SkillRead),
    ("load", ToolsLoaded),
)
_STORED_ENTRIES: Final = {kind: TypeAdapter(of_kind) for kind, of_kind in _ENTRY_KINDS}
KIND_OF_ENTRY: Final = {of_kind: kind for kind, of_kind in _ENTRY_KINDS}
"""The stored kind of each type of entry."""
HISTORY_ONLY_KINDS: Final = tuple(KIND_OF_ENTRY[of_kind] for of_kind in ROUND_ENTRIES)
"""The stored kinds of the entries the record holds a row of only while his history holds the entry."""


def kept_beyond_history(kind: str, *, keeping_record: bool) -> bool:
    """Whether the record keeps a row of this stored kind once his history lets its entry go: with a record, every
    kind but those it holds only while his history does."""
    return keeping_record and kind not in HISTORY_ONLY_KINDS


_WITHOUT_DERIVED_FROM: Final = (KeptLine, ViewSeen)
_ANY_ENTRY: Final = TypeAdapter[Entry](Entry)
_ANY_UNTOLD: Final = TypeAdapter[UntoldEntry](UntoldEntry)
_UNTOLD_KINDS: Final = (
    ("turn_state", TurnStateStated),
    ("hold_decision", HoldDecisionSent),
    ("lookup", LookupMade),
)
KIND_OF_UNTOLD: Final = {of_kind: kind for kind, of_kind in _UNTOLD_KINDS}


TEXT_PATH: Final = ("text",)
"""The keys of the text of a stored line and of a stored sentence."""
VIEW_STATE_PATH: Final = ("view", "state")
TOOL_PATH: Final = ("tool",)
ARGUMENTS_PATH: Final = ("arguments",)
OUTCOME_TEXT_PATH: Final = ("outcome", "text")
SEQ_PATH: Final = ("seq",)
NAME_PATH: Final = ("name",)
"""The key of the name a stored line tells, his own included."""
_STORED_TURN: Final = TypeAdapter(TurnTold)
_STORED_TURNS: Final = TypeAdapter(KeptTurns)


def stored_entry(entry: Entry) -> JsonObject:
    """The entry as a JSON object, its kind under ``STORED_KIND_KEY``, which ``entry_from_stored`` turns back into an
    equal entry."""
    return {STORED_KIND_KEY: KIND_OF_ENTRY[type(entry)]} | _ANY_ENTRY.dump_python(entry, mode="json", by_alias=True)


def stored_untold(entry: UntoldEntry) -> JsonObject:
    """The decision as a JSON object, its kind under ``STORED_KIND_KEY``. No kind of it is one of ``entry_from_stored``,
    so a history never holds one."""
    return {STORED_KIND_KEY: KIND_OF_UNTOLD[type(entry)]} | _ANY_UNTOLD.dump_python(entry, mode="json")


def entry_from_stored(stored: object) -> Entry:
    """The entry ``stored_entry`` made ``stored`` of; a value it did not make raises a ``ValueError``."""
    kind = cast("dict[str, object]", stored).get(STORED_KIND_KEY) if isinstance(stored, dict) else None
    if not isinstance(kind, str) or kind not in _STORED_ENTRIES:
        raise ValueError("the stored value names no kind of entry")
    return _STORED_ENTRIES[kind].validate_python(stored)


def entry_restored(stored: object, stamp: Stamp, derived_from: DerivedFrom) -> Entry:
    """The entry of a record row's ``history_json``, which holds neither, with the stamp and the ``derived_from`` the
    row's columns name; a line and a view have no ``derived_from``. A value ``stored_entry`` did not make raises a
    ``ValueError``."""
    entry = entry_from_stored(stored)
    if isinstance(entry, _WITHOUT_DERIVED_FROM):
        return replace(entry, stamp=stamp)
    return replace(entry, stamp=stamp, derived_from=derived_from)


def history_begins(first_held: int | None, record_last: int | None) -> int:
    """The ordinal his history begins at: ``first_held``, that of the first row of the record that holds its
    ``history_json``; with none held, the one after ``record_last``, the highest the record holds, or 0 with no row."""
    if first_held is not None:
        return first_held
    return 0 if record_last is None else record_last + 1


def history_first(held: Sequence[int], record_last: int | None) -> int:
    """The ordinal his history begins at, from the ordinals ``held`` in ascending order, those of the record's rows
    that hold their ``history_json``, and the highest ordinal the record holds, or none. A hole among the held
    ordinals, or a row above them, is no state a write leaves: it raises a ``ValueError``."""
    if held and held[-1] - held[0] + 1 != len(held):
        raise ValueError("the rows that hold his history have a hole")
    if held and record_last != held[-1]:
        raise ValueError("the record holds a row above his history without its entry")
    return history_begins(held[0] if held else None, record_last)


def stored_turn(turn: TurnTold) -> JsonObject:
    """The answered turn as a JSON object without its listeners, which ``turn_from_stored`` turns back into an equal
    turn once they are put back."""
    return _STORED_TURN.dump_python(replace(turn, listeners=None), mode="json")


def turn_from_stored(stored: object, listeners: Parties | None) -> TurnTold:
    """The answered turn ``stored_turn`` made ``stored`` of, with the ``listeners`` its row's column names, which its
    JSON holds none of; a value it did not make raises a ``ValueError``."""
    if not isinstance(stored, dict):
        raise ValueError("the stored turn is no object")
    return _STORED_TURN.validate_python(cast("dict[str, object]", stored) | {"listeners": listeners})


def stored_turns(turns: KeptTurns) -> JsonObject:
    """His kept turns as a JSON object, which ``turns_from_stored`` turns back into equal turns."""
    return _STORED_TURNS.dump_python(turns, mode="json")


def turns_from_stored(stored: JsonObject) -> KeptTurns:
    """The kept turns ``stored_turns`` made ``stored`` of; a value it did not make raises a ``ValueError``."""
    return _STORED_TURNS.validate_python(stored)


@dataclass(frozen=True)
class RecordRow:
    """One entry as the record keeps it: its ordinal in his history, none for a line no turn was told, its time and
    kind, the app, place and visit it was taken in, whether he said or did it, the display name of another's line, the
    entry's JSON and the stamp or ``derived_from`` the entry carried, which the JSON holds only as null, so that the
    record names people only through them. A decision no turn is told has no ordinal either, and ``untold_seq`` is its
    position among the ones his mind took."""

    ordinal: int | None
    at: datetime
    kind: str
    app: str
    place: PlaceRef | None
    generation: str | None
    own: bool
    speaker: str | None = field(repr=False)
    entry: JsonObject = field(repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)
    derived_from: DerivedFrom = field(default=None, repr=False)
    untold_seq: int | None = None

    def principals(self) -> tuple[Principal, ...]:
        """The accounts the row names, through its stamp and its ``derived_from``."""
        return (*self.stamp.principals(), *(self.derived_from or ()))


def _record_row(ordinal: int | None, entry: Entry) -> RecordRow:
    stamp = entry.stamp
    if isinstance(entry, _WITHOUT_DERIVED_FROM):
        derived_from, entry = None, replace(entry, stamp=UNSTAMPED)
    else:
        derived_from, entry = entry.derived_from, replace(entry, stamp=UNSTAMPED, derived_from=None)
    stored = stored_entry(entry)
    room = entry_room(entry)
    # A call a release before the room took, a skill and a load have none: each keeps its app, and no place.
    app, place, generation = (
        (cast("ActDone | SkillRead | ToolsLoaded", entry).app, None, None)
        if room is None
        else (room.app, room.place, room.generation)
    )
    speaker = entry.name if isinstance(entry, KeptLine) and not entry.own else None
    kind = str(stored[STORED_KIND_KEY])
    return RecordRow(
        ordinal,
        entry_time(entry),
        kind,
        app,
        place,
        generation,
        is_his_own(entry),
        speaker,
        stored,
        stamp,
        derived_from,
    )


def record_rows(first: int, entries: Iterable[Entry]) -> tuple[RecordRow, ...]:
    """The rows the record takes of entries the history holds from the ordinal ``first``, each at its ordinal."""
    return tuple(_record_row(ordinal, entry) for ordinal, entry in enumerate(entries, start=first))


def _untold_row(seq: int, decision: UntoldEntry) -> RecordRow:
    # No model request yields a turn-state statement, so its column is unknown.
    if isinstance(decision, TurnStateStated):
        derived_from, stripped = None, replace(decision, stamp=UNSTAMPED)
    else:
        derived_from, stripped = decision.derived_from, replace(decision, stamp=UNSTAMPED, derived_from=None)
    stored = stored_untold(stripped)
    return RecordRow(
        None,
        decision.at,
        str(stored[STORED_KIND_KEY]),
        decision.app,
        decision.place,
        None,
        own=True,
        speaker=None,
        entry=stored,
        stamp=decision.stamp,
        derived_from=derived_from,
        untold_seq=seq,
    )


def untold_rows(first: int, decisions: Iterable[UntoldEntry]) -> tuple[RecordRow, ...]:
    """The rows the record takes of the ``decisions`` no turn is told, the first of them at the position ``first``
    among those his mind took: his own, in the place and app they were made at, with the stamp each carries and the
    ``derived_from`` of the request that yielded one; a statement of the runner's own has none."""
    return tuple(_untold_row(seq, decision) for seq, decision in enumerate(decisions, start=first))


def untold_lines(read: WindowRead, kept: Iterable[PlaceEntry], held_seqs: frozenset[int]) -> tuple[PlaceEntry, ...]:
    """The lines ``kept`` that the read did not take into his history and whose seqs the record does not hold: a place
    read before the marks existed, or a retried keep, would otherwise keep a line twice."""
    already = read.taken | held_seqs
    return tuple(line for line in kept if line.seq not in already)


def untold_line_rows(read: WindowRead, generation: str, untold: Iterable[PlaceEntry]) -> tuple[RecordRow, ...]:
    """The rows the record takes of the ``untold`` lines of a read, of the visit of ``generation``: each as a told line
    would be, with no ordinal, since no turn is told it. A line said while his place was paused or before a restart is
    one."""
    visit = Visit(read.app, read.place, generation)
    return tuple(_record_row(None, line) for line in taken_lines(visit, untold, read.read_at))
