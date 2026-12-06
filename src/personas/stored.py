"""The forms the store keeps what an agent took in, did and said in: an entry or a decision as JSON under its kind, his
answered turns and where reading his places stands, and the rows of the record: pure values with no process, network or
clock."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from datetime import datetime  # noqa: TC003 - pydantic resolves the fields' types at run time
from typing import TYPE_CHECKING, Final, cast

from agents.member import PlaceRef, PlaceView
from pydantic import BaseModel, TypeAdapter

from personas.entries import (
    UNSTAMPED,
    ActDone,
    Answered,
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
    is_told,
    taken_lines,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from _typeshed import DataclassInstance
    from agents.member import PlaceEntry
    from agents.turn import JsonObject, Principal

    from personas.entries import DerivedFrom, ToldEntry, WindowRead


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
_ANY_ENTRY: Final = TypeAdapter[Entry](Entry)
_ANY_UNTOLD: Final = TypeAdapter[UntoldEntry](UntoldEntry)
_UNTOLD_KINDS: Final = (
    ("turn_state", TurnStateStated),
    ("hold_decision", HoldDecisionSent),
    ("lookup", LookupMade),
)
KIND_OF_UNTOLD: Final = {of_kind: kind for kind, of_kind in _UNTOLD_KINDS}


def _json_path(*steps: tuple[type[DataclassInstance] | type[BaseModel], str]) -> tuple[str, ...]:
    """The keys of a stored value, each the name of a field of its step's type: a name that is none fails at import."""
    for of_type, name in steps:
        names = of_type.model_fields if issubclass(of_type, BaseModel) else {each.name for each in fields(of_type)}
        if name not in names:
            raise ValueError(f"{of_type.__name__} has no field {name}")
    return tuple(name for _, name in steps)


def _shared_path(*paths: tuple[str, ...]) -> tuple[str, ...]:
    """The path that several kinds of entry store at the same keys; paths that differ fail at import."""
    if len(set(paths)) != 1:
        raise ValueError("the kinds store the value at different keys")
    return paths[0]


TEXT_PATH: Final = _shared_path(_json_path((KeptLine, "text")), _json_path((SaidAloud, "text")))
"""The keys of the text of a stored line and of a stored sentence."""
VIEW_STATE_PATH: Final = _json_path((ViewSeen, "view"), (PlaceView, "state"))
TOOL_PATH: Final = _json_path((ActDone, "tool"))
ARGUMENTS_PATH: Final = _json_path((ActDone, "arguments"))
OUTCOME_TEXT_PATH: Final = _json_path((ActDone, "outcome"), (Answered, "text"))
SEQ_PATH: Final = _json_path((KeptLine, "seq"))
_STORED_TURN: Final = TypeAdapter(TurnTold)
_STORED_TURNS: Final = TypeAdapter(KeptTurns)


def stored_entry(entry: Entry) -> JsonObject:
    """The entry as a JSON object, its kind under ``STORED_KIND_KEY``, which ``entry_from_stored`` turns back into an
    equal entry."""
    return {STORED_KIND_KEY: KIND_OF_ENTRY[type(entry)]} | _ANY_ENTRY.dump_python(entry, mode="json")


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


def stored_turn(turn: TurnTold) -> JsonObject:
    """The answered turn as a JSON object, which ``turn_from_stored`` turns back into an equal turn."""
    return _STORED_TURN.dump_python(turn, mode="json")


def turn_from_stored(stored: JsonObject) -> TurnTold:
    """The answered turn ``stored_turn`` made ``stored`` of; a value it did not make raises a ``ValueError``."""
    return _STORED_TURN.validate_python(stored)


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
    entry's JSON and the stamp or ``derived_from`` the entry carried, which the JSON leaves out so that the record names
    people only through them. A decision no turn is told has no ordinal either, and ``untold_seq`` is its position
    among the ones his mind took."""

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


def _record_row(ordinal: int | None, entry: ToldEntry) -> RecordRow:
    stamp, derived_from = UNSTAMPED, None
    if isinstance(entry, KeptLine | ViewSeen):
        stamp, entry = entry.stamp, replace(entry, stamp=UNSTAMPED)
    else:
        derived_from, entry = entry.derived_from, replace(entry, derived_from=None)
    stored = stored_entry(entry)
    room = entry_room(entry)
    # Only a call a release before the room took has none: it keeps its target app, and no place.
    app, place, generation = (
        (cast("ActDone", entry).app, None, None) if room is None else (room.app, room.place, room.generation)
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
    """The rows the record takes of entries the history holds from the ordinal ``first``: what a turn is told, each at
    its ordinal; a skill and a load are told by their round and take an ordinal but no row."""
    return tuple(_record_row(ordinal, entry) for ordinal, entry in enumerate(entries, start=first) if is_told(entry))


def _untold_row(seq: int, decision: UntoldEntry) -> RecordRow:
    # No model request yields a turn-state statement, so its column is unknown.
    derived_from = None if isinstance(decision, TurnStateStated) else decision.derived_from
    stored = stored_untold(decision if derived_from is None else replace(decision, derived_from=None))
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
        derived_from=derived_from,
        untold_seq=seq,
    )


def untold_rows(first: int, decisions: Iterable[UntoldEntry]) -> tuple[RecordRow, ...]:
    """The rows the record takes of the ``decisions`` no turn is told, the first of them at the position ``first``
    among those his mind took: his own, in the place and app they were made at, with no stamp, since the wire names no
    party for them, and with the ``derived_from`` of the request that yielded one; a statement of the runner's own has
    none."""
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
