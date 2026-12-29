"""What an agent took in, did and said, as the history keeps it, and how a turn is told of it: pure values with no
process, network or clock."""

from __future__ import annotations

import itertools
import json
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import TYPE_CHECKING, Annotated, ClassVar, Final, TypeIs

from agents.floor import HoldEnding
from agents.member import (
    HoldPlace,
    PartialSpeech,
    Parties,
    Party,
    PartyKind,
    PlaceEntry,
    PlaceRef,
    PlaceView,
    PlaceWindow,
    SetTurnStateArguments,
    SetTurnStateRefusal,
    SpeakAnswer,
    SpeakRefusal,
    Spoken,
    VoiceState,
    Written,
    without_parties,
)
from agents.turn import JsonObject, Principal
from agents.voice.conversation import told_hold as agents_told_hold
from agents.voice.conversation import told_went_on as agents_told_went_on
from pydantic import Field

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping

    from agents.tools import ToolImage


@dataclass(frozen=True)
class WindowRead:
    """A window as one agent read it from one app's place, the wall time of that read and the seqs of the lines the read
    took into his history, which the record holds under their ordinals."""

    client_id: str
    app: str
    place: PlaceRef
    window: PlaceWindow = field(repr=False)
    read_at: datetime
    taken: frozenset[int] = frozenset()


@dataclass(frozen=True)
class Visit:
    """One stay of an agent in a place: the app, the place and the window's generation, which a new join renews."""

    app: str
    place: PlaceRef
    generation: str


@dataclass(frozen=True)
class Room:
    """Where a call was made: the app and place of the turn that made it and that place's visit as it stood when the
    call went out, which is none where no window of the place was read then."""

    app: str
    place: PlaceRef
    generation: str | None


@dataclass(frozen=True)
class Stamp:
    """Who an entry spoke to and who was there, as the app gave it: ``speaker`` said it, ``audience`` received it,
    ``present`` was at the place as it entered and ``origin`` is whose account it came from. Each is none where the app
    gave none; none of them is told or printed, for each holds an account id."""

    speaker: Party | None = field(default=None, repr=False)
    audience: Parties | None = field(default=None, repr=False)
    present: Parties | None = field(default=None, repr=False)
    origin: Party | None = field(default=None, repr=False)

    def _named(self) -> tuple[Party, ...]:
        named = (self.speaker, *(self.audience or ()), *(self.present or ()), self.origin)
        return tuple(party for party in named if party is not None)

    def principals(self) -> tuple[Principal, ...]:
        """The accounts the stamp names, each once, in the order it names them."""
        return tuple(dict.fromkeys(party.principal for party in self._named()))

    def persons(self) -> tuple[Principal, ...]:
        """The accounts of the parties the stamp names that act as persons, each once, in the order it names them."""
        return tuple(dict.fromkeys(party.principal for party in self._named() if party.kind is PartyKind.PERSON))

    def made_by_an_agent(self) -> bool:
        """Whether an agent party spoke it or its call made it."""
        return any(party is not None and party.kind is PartyKind.AGENT for party in (self.speaker, self.origin))


UNSTAMPED: Final = Stamp()

type DerivedFrom = tuple[Principal, ...] | None
"""The accounts of the persons whose words or views the request that yielded an entry held: none for a request that held
no word of people, and ``None`` where the request held a part whose stamp is unknown, never a smaller set."""


def stamp_of(line: PlaceEntry) -> Stamp:
    """The stamp the app gave a line."""
    return Stamp(line.by, line.audience, line.present, line.origin)


@dataclass(frozen=True)
class KeptLine:
    """A line the memory kept as a visit's window gave it, with the wall time it was first read."""

    visit: Visit
    seq: int
    first_read_at: datetime
    name: str = field(repr=False)
    kind: str
    text: str = field(repr=False)
    own: bool
    spoken: bool
    cut: bool
    act: bool
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


@dataclass(frozen=True)
class ViewSeen:
    """A revision of a place's view as an agent read it, with the wall time of that read."""

    app: str
    place: PlaceRef
    view: PlaceView = field(repr=False)
    read_at: datetime
    generation: str | None = None
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


@dataclass(frozen=True)
class Answered:
    """The app answered a call; an error result is an answer too."""

    text: str = field(repr=False)
    is_error: bool
    image_shown: bool = False
    """Whether the answer carried a picture, which is shown to the model in its turn and never kept."""


@dataclass(frozen=True)
class Unanswered:
    """The app gave no answer, so whether the call took effect is unknown: ``code`` is the failure's, or the code of a
    call cut in flight."""

    code: str


type ActOutcome = Answered | Unanswered


@dataclass(frozen=True)
class ActDone:
    """A call relayed for an agent to the app at ``app``, with the wall time its relay ended and the room it was made
    in."""

    app: str
    tool: str
    arguments: JsonObject = field(repr=False)
    outcome: ActOutcome
    at: datetime
    room: Room | None = None
    derived_from: DerivedFrom = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


type SpeechOutcome = SpeakAnswer | SpeakRefusal | Unanswered


@dataclass(frozen=True)
class SaidAloud:
    """A sentence an agent's turn sent to the ``speak`` of the app at ``app``, with the wall time its request ended."""

    app: str
    place: PlaceRef
    text: str = field(repr=False)
    outcome: SpeechOutcome
    at: datetime
    generation: str | None = None
    # A sentence's own set is stored under ``derived_persons``: a set stored under ``derived_from`` may name agent
    # accounts, so such a sentence loads as unknown.
    derived_from: Annotated[DerivedFrom, Field(alias="derived_persons")] = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


@dataclass(frozen=True)
class SkillRead:
    """A skill of the app at ``app`` an agent loaded: its name and uri, its body and the wall time. The round that
    read it is told under ``call_id``, which the runner minted when it wrote the entry, so a replay tells the round
    under the same id."""

    app: str
    name: str
    uri: str
    body: str = field(repr=False)
    at: datetime
    call_id: str
    derived_from: DerivedFrom = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


@dataclass(frozen=True)
class ToolsLoaded:
    """The tools of the skill ``skill`` of the app at ``app`` an agent loaded, and the wall time. The round that
    loaded them is told under ``call_id``, which the runner minted when it wrote the entry."""

    app: str
    skill: str
    tools: tuple[str, ...]
    at: datetime
    call_id: str
    derived_from: DerivedFrom = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


type ToldEntry = KeptLine | ViewSeen | ActDone | SaidAloud
type Entry = ToldEntry | SkillRead | ToolsLoaded


@dataclass(frozen=True)
class TurnStateStated:
    """A ``set_turn_state`` stated for an agent to the app at ``app``, with the wall time its request ended: the
    ``outcome`` is the app's refusal, the code of the failure that left it unanswered, or none where the app took it.
    The runner makes it without a model request, so it keeps no ``derived_from``: the record holds it as unknown."""

    app: str
    statement: SetTurnStateArguments
    outcome: SetTurnStateRefusal | Unanswered | None
    at: datetime
    stamp: Stamp = field(default=UNSTAMPED, repr=False)

    @property
    def place(self) -> PlaceRef:
        return self.statement.place


class NotDecided(StrEnum):
    """Why the app took no decision of his, which leaves the hold undecided and logs nothing."""

    GONE = "gone"
    """The hold no longer stands there, or his decision was voided: nothing was dropped or decided for its id."""
    STALE = "stale"
    """His decision was told fewer changes of the talk-over than the app counted."""
    NOT_SERVED = "not_served"
    """The app's ``continue_speaking`` declares no ``finish``: nothing was sent, and the hold stands."""
    NOT_ACTIVE = "not_active"
    """He is no active member there: nothing was decided, and what he had not said drops."""


class HoldAnswer(StrEnum):
    """What the app answered his decision of a hold when it took it or refused its line; why it took none is
    ``NotDecided``."""

    DECIDED = "decided"
    REFUSED = "refused"
    """The app refused a line for another reason, so the line was not said and the hold stood undecided."""


@dataclass(frozen=True)
class HoldDecisionSent:
    """A ``continue_speaking`` or ``stop_speaking`` sent for an agent to the app at ``app``, with the wall time its
    request ended: the hold, how it was to end (``DROPPED`` is the runner's own stop of a hold his turn left undecided,
    every other ending his decision), the short ``line`` and ``style`` of a continue that says one, the changes of the
    talk-over he was told where the decision names them, and the app's answer or the code of the failure that left it
    unanswered."""

    app: str
    place: PlaceRef
    hold_id: str
    ending: HoldEnding
    told_changes: int | None
    outcome: HoldAnswer | NotDecided | Unanswered
    at: datetime
    line: str | None = field(default=None, repr=False)
    style: str | None = field(default=None, repr=False)
    derived_from: DerivedFrom = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)


class LookupRefusal(StrEnum):
    """Why a lookup of his gave no result."""

    DECIDING_FIRST = "deciding_first"
    SPENT = "spent"
    TEXT = "text"
    ARGUMENTS = "arguments"
    STORE_UNAVAILABLE = "store_unavailable"


@dataclass(frozen=True)
class LookupMade:
    """A lookup an agent made at its place of the app at ``app``, with the wall time it ended: its ``text``, its
    ``person`` and the range it asked for, from ``since`` to just before ``before``, where the lookup took them (none
    where it was refused before, or for its arguments), the ids of the record's rows its result showed, newest first,
    and why it gave no result."""

    app: str
    place: PlaceRef
    at: datetime
    text: str | None = field(default=None, repr=False)
    hits: tuple[int, ...] = ()
    refusal: LookupRefusal | None = None
    derived_from: DerivedFrom = field(default=None, repr=False)
    stamp: Stamp = field(default=UNSTAMPED, repr=False)
    person: str | None = field(default=None, repr=False)
    since: datetime | None = field(default=None, repr=False)
    before: datetime | None = field(default=None, repr=False)


type UntoldEntry = TurnStateStated | HoldDecisionSent | LookupMade
"""A decision of his that no turn is told and no history holds: the record keeps it with no ordinal, under the key of
its owner's generation and its position among the ones his mind took."""


ROUND_ENTRIES: Final = (SkillRead, ToolsLoaded)
"""The types of the entries a turn's round tells, never its message."""


def is_told(entry: Entry) -> TypeIs[ToldEntry]:
    """Whether a turn's message tells the entry; a skill and a load are told by their round, never by a message."""
    return not isinstance(entry, ROUND_ENTRIES)


def is_his_own(entry: Entry) -> bool:
    """Whether he said or did the entry: his own line, a call he made, a sentence he spoke, a skill he read or tools he
    loaded; a view and another's line are told to him."""
    return entry.own if isinstance(entry, KeptLine) else not isinstance(entry, ViewSeen)


@dataclass(frozen=True)
class Lines:
    """Why a written turn runs: the lines of one visit's window taken since his last turn there, which the history
    holds, and whether older ones were never seen. ``traceparent`` is the trace the newest line that made the turn due
    entered in, which the turn continues; none opens a trace of its own."""

    generation: str
    seqs: frozenset[int]
    missed: bool
    traceparent: str | None = None
    named: Annotated[bool, Field(exclude=True)] = field(default=False, compare=False)
    """Whether the line ``traceparent`` belongs to holds his name. The log alone reads it, so the store keeps none."""


@dataclass(frozen=True)
class Waiting:
    """Why a view turn runs: the place's view waits for the agent at this revision, which the history holds, and
    whether lines older than the ones he read were dropped since his last turn there. ``traceparent`` is the trace the
    view moved to it in, which the turn continues; none opens a trace of its own."""

    revision: int
    traceparent: str | None = None
    missed: bool = False


@dataclass(frozen=True)
class Quiet:
    """Why a moment's turn runs: nobody but he said anything at the places he holds for ``seconds``, whole seconds at
    the claim. No line made it, so it opens a trace of its own."""

    seconds: int
    traceparent: ClassVar[None] = None


type Owed = Lines | Waiting
"""What a place can be due for, so what a turn can be owed for and what the store keeps."""

type Occasion = Owed | Quiet
"""What a turn runs for: what its place was due for, or a moment of his own, which is never owed."""


@dataclass(frozen=True)
class TurnRecord:
    """What a turn's own message is told from: the turn's app, place, occasion and admission time, and ``through``,
    the ordinal after the last entry of the history it tells. It tells the entries of the history from the ordinal
    where the message before it ended, or from the oldest the history holds.

    ``listeners`` are who the place's circle held at the turn's latest read, without him, none where that is unknown.
    They are accounts, so they are never told or printed."""

    at: datetime
    app: str
    place: PlaceRef
    occasion: Occasion
    aloud: bool
    through: int
    listeners: Parties | None = field(default=None, repr=False)


@dataclass(frozen=True)
class TurnTold(TurnRecord):
    """An answered turn and what its message told, which every later request tells again and the store keeps."""

    occasion: Owed


@dataclass(frozen=True)
class HistoryDelta:
    """What one agent's history gained and lost since its last write: the turns answered in their order, the first of
    them at the ordinal ``first_told``, and ``left_out``, the ordinal of the oldest entry it still holds; every older
    entry has left it, and so has every answered turn that told none of the rest. An answered turn's ordinal, not its
    wall time, is its identity and order.

    ``kept`` are the entries the record takes, the first of them at the ordinal ``kept_first``: every entry taken and
    not yet kept, whether the history still holds it or not, so the entries the history gained are those of them from
    ``left_out`` on. ``untold`` are the decisions it takes beside them, the first of them at the position
    ``untold_first`` among those his mind took.
    """

    first_told: int
    told: tuple[TurnTold, ...]
    left_out: int
    kept_first: int = 0
    kept: tuple[Entry, ...] = field(default=(), repr=False)
    untold_first: int = 0
    untold: tuple[UntoldEntry, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class Reading:
    """What the last read of a window stated: its generation, the last seq taken and, when the app stated one, the
    state of his voice at the place."""

    generation: str
    last_seq: int
    voice_state: VoiceState | None = None


@dataclass(frozen=True)
class KeptCheckpoint:
    """Where reading one of his window places stands, as the store keeps it: its last read, or none for a place he
    joined and has not read since. A place with no kept checkpoint resumes as one whose window was said before."""

    app: str
    place: PlaceRef
    reading: Reading | None


@dataclass(frozen=True)
class KeptDue:
    """A place of his that has a turn due, and what for, as the store keeps it."""

    app: str
    place: PlaceRef
    occasion: Owed


@dataclass(frozen=True)
class KeptTurns:
    """His turns as the store keeps them: where reading each place stands, the places that have a turn due in the
    order they became due, how many of his turns in a row ended without an answer, and the wall time before which no
    turn of his may start, if a pause was set."""

    checkpoints: tuple[KeptCheckpoint, ...] = ()
    due: tuple[KeptDue, ...] = ()
    unanswered: int = 0
    paused_until: datetime | None = None


NO_TURNS_KEPT: Final = KeptTurns()


@dataclass(frozen=True)
class KeptHistory:
    """One agent's history as the store keeps it: its entries in order, the first of them at the ordinal ``first``,
    and his answered turns that tell one of them in the order they were answered, the first of them at the ordinal
    ``first_told``, and his turns as the last write left them."""

    first: int
    entries: tuple[Entry, ...] = field(repr=False)
    first_told: int
    told: tuple[TurnTold, ...]
    turns: KeptTurns = NO_TURNS_KEPT


def entry_time(entry: Entry) -> datetime:
    """The wall time an entry was first read, seen or done."""
    if isinstance(entry, KeptLine):
        return entry.first_read_at
    if isinstance(entry, ViewSeen):
        return entry.read_at
    return entry.at


def entry_room(entry: Entry) -> Room | None:
    """The room an entry was taken in: a line's visit, a view's and a sentence's app, place and visit, a call's room;
    none for a call a release before the room took, a skill and a load."""
    if isinstance(entry, KeptLine):
        return Room(entry.visit.app, entry.visit.place, entry.visit.generation)
    if isinstance(entry, ViewSeen | SaidAloud):
        return Room(entry.app, entry.place, entry.generation)
    return entry.room if isinstance(entry, ActDone) else None


def told_time(at: datetime) -> str:
    """A wall time as a turn is told it: UTC, whole seconds."""
    return at.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


_RAW_SEPARATORS: Final = ("\u0085", "\u2028", "\u2029")
ENTRY_SEPARATOR: Final = ","
"""What stands between two told entries of one document."""


def told_json(told: object) -> str:
    """Every document a model is told, written once: the standard encoder with compact separators, and the three
    characters a line reader splits at (U+0085, U+2028, U+2029) as their escapes, which JSON allows only inside
    strings."""
    text = json.dumps(told, ensure_ascii=False, separators=(ENTRY_SEPARATOR, ":"))
    for raw in _RAW_SEPARATORS:
        text = text.replace(raw, f"\\u{ord(raw):04x}")
    return text


def told_bytes(told: object) -> int:
    """The bytes of the document ``told_json`` writes."""
    return len(told_json(told).encode())


@dataclass(frozen=True)
class InputSizes:
    """The bytes a turn's input is made of: the tool declarations each model request carries, the told message and
    the tool results relayed back to the model, their pictures counted apart from their text. ``told_new_bytes`` is
    what ``told_bytes`` holds of the turn's own span of the history."""

    tools_bytes: int
    told_bytes: int
    results_bytes: int
    images_bytes: int
    told_new_bytes: int


def message_bytes(role: str, text: str) -> int:
    """The bytes of one chat message of the given role, counted as ``told_bytes`` counts."""
    return told_bytes({"role": role, "content": text})


def picture_bytes(image: ToolImage | None) -> int:
    """The decoded bytes of a tool result's picture, as the library's bound counts them; 0 without one."""
    return 0 if image is None else len(image.content)


def _names_bytes(names: Iterable[str]) -> int:
    return sum(len(name.encode()) for name in names)


def entry_size(entry: Entry) -> int:
    """A view counts the bytes of its state's JSON; a line, an act and a spoken sentence the bytes of the array they are
    told as, without app, place and age; a skill the bytes of its body, a load those of its tool names."""
    if isinstance(entry, SkillRead):
        return len(entry.body.encode())
    if isinstance(entry, ToolsLoaded):
        return _names_bytes(entry.tools)
    if isinstance(entry, ViewSeen):
        return told_bytes(entry.view.state)
    return told_bytes(told_entry(entry, _framed_by(entry)))


def newest_that_fit(sizes_newest_first: Iterable[int], size_bytes: int) -> int:
    """How many entries, whose sizes are given newest first, fit ``size_bytes``."""
    return sum(1 for total in itertools.accumulate(sizes_newest_first) if total <= size_bytes)


@dataclass(frozen=True)
class History:
    """Every line one agent took in, every view revision he read, every call relayed for him and every sentence sent to
    a ``speak`` for him since the runner started, in the order they came, within the bound of the history.

    ``left_out`` counts the entries that ever left it by the bound or by age and ``heard`` the lines not his own that
    were ever appended. ``entries`` are the entries ever appended with the ordinals ``left_out`` up to ``taken - 1``,
    without a gap: ``taken_into`` and ``aged_out`` are the only writers, the first appends only at the newest end and
    both remove only a prefix. A change that removes entries from elsewhere gives each entry its ordinal first.
    """

    entries: tuple[Entry, ...] = field(repr=False)
    left_out: int
    heard: int

    @property
    def older_dropped(self) -> bool:
        return self.left_out > 0

    @property
    def taken(self) -> int:
        """How many entries were ever appended."""
        return self.left_out + len(self.entries)


def taken_lines(visit: Visit, new: Iterable[PlaceEntry], read_at: datetime) -> tuple[KeptLine, ...]:
    """The lines a read of the visit's window took, as the history keeps them."""
    return tuple(
        KeptLine(
            visit,
            line.seq,
            read_at,
            line.name,
            line.kind,
            line.text,
            line.own,
            line.spoken,
            line.cut,
            line.act,
            stamp_of(line),
        )
        for line in new
    )


def view_taken(seen: ViewSeen, generation: str | None, window_present: Parties | None) -> ViewSeen:
    """The view as the history keeps it: in the place's visit, with no party in the view, and stamped with its audience
    and with who was present, which is the window's ``present`` and any of the audience it no longer names, since one
    who left between the two reads still received the view. Who was present is unknown where the window gave none."""
    audience = seen.view.audience
    present = window_present
    if window_present is not None and audience is not None:
        present = (*window_present, *(party for party in audience if party not in window_present))
    return ViewSeen(
        app=seen.app,
        place=seen.place,
        view=without_parties(seen.view),
        read_at=seen.read_at,
        generation=generation,
        stamp=Stamp(audience=audience, present=present),
    )


@dataclass(frozen=True)
class ReadMark:
    """How far one visit's window is kept: the visit's generation and the highest seq kept of it."""

    generation: str
    seq: int


def lines_past(window: PlaceWindow, mark: ReadMark | None) -> tuple[PlaceEntry, ...]:
    """The lines of the window a read keeps: all of them when the place has no mark or its mark is of another visit,
    else those above the mark's seq, so a line removed is not kept again while the app still shows it."""
    if mark is None or mark.generation != window.generation:
        return window.entries
    return tuple(line for line in window.entries if line.seq > mark.seq)


class EntryKind(StrEnum):
    LINE = "line"
    VIEW = "view"
    ACT = "act"
    SPEECH = "speech"


ENTRY_FIELDS: Final[Mapping[EntryKind, tuple[str, ...]]] = {
    EntryKind.LINE: ("seq", "name", "kind", "text"),
    EntryKind.VIEW: ("revision", "awaits_you", "state"),
    EntryKind.ACT: ("tool", "arguments", "text"),
    EntryKind.SPEECH: ("text",),
}
"""The positions of each kind of told entry after its kind. One object may follow them, with what only some entries
have, left out when empty: a line's ``own``, ``spoken``, ``cut`` and ``act``, a call's ``is_error``, ``image`` and
``code``, a spoken sentence's ``written``, ``refused`` and ``code``; and where the entry lies, ``ago``, ``app`` and
``place``, or, told whole, ``app``, ``at`` and ``place``."""

YIELD_TEXT: Final = (
    "A line, of a person or of an agent, that addresses another agent by name and not you leaves the word to that"
    " agent: stay silent, and when you are held, stop. This is about speaking only: a table that waits for your move"
    " still gets it. A name only mentioned in passing leaves the word to nobody; judge from the whole line."
)

FORM_TEXT: Final = (
    "What you are told is a JSON message per turn: its time `at`, what woke you (`woke`) and `entries`. Each entry is"
    " an array: its kind, then its fields in this order, then, only where needed, one object. "
    + "; ".join(f"{kind}: {', '.join(fields)}" for kind, fields in ENTRY_FIELDS.items())
    + ". The object holds only what is true or differs: a line's own, spoken, cut (its text then holds the part heard)"
    " and act; a call's is_error, image and code (the app did not answer; its text is then null); a sentence's"
    " written, refused (with its code) and code. A sentence refused as `taken` or `stopped` was heard by nobody;"
    " `taken` means another agent was speaking. An empty `seqs` names no line: you were held, or the place fell free"
    " after a sentence of yours was refused as `taken`; in an older message its lines may have left your history."
    " A line, a view and a sentence are of an app and a place, a call"
    " of an app. In a message with `woke` an entry is of woke's app and place and was taken at the message's `at`,"
    " unless its object names app, place or `ago`, the seconds it was taken before `at`. Where no `woke` stands, the"
    " object names app, at and, unless the entry is a call, place."
)


def told_place(place: PlaceRef) -> dict[str, str]:
    return {"kind": place.kind, "id": place.id}


def _true_marks(**marks: bool) -> dict[str, object]:
    return {mark: True for mark, held in marks.items() if held}


def _act_answer(outcome: ActOutcome) -> tuple[str | None, dict[str, object]]:
    """The text of a call's answer, none where the app gave none, and the marks that tell the rest."""
    if isinstance(outcome, Answered):
        return outcome.text, _true_marks(is_error=outcome.is_error, image=outcome.image_shown)
    return None, {"code": outcome.code}


def _speech_marks(outcome: SpeechOutcome) -> dict[str, object]:
    if isinstance(outcome, Written):
        return {"written": True}
    if isinstance(outcome, SpeakRefusal):
        return {"refused": outcome.value}
    return {} if isinstance(outcome, Spoken) else {"code": outcome.code}


def _told_facts(entry: ToldEntry) -> tuple[EntryKind, dict[str, object], dict[str, object]]:
    """An entry's kind, its fields by name and its marks."""
    if isinstance(entry, SaidAloud):
        return EntryKind.SPEECH, {"text": entry.text}, _speech_marks(entry.outcome)
    if isinstance(entry, ActDone):
        text, marks = _act_answer(entry.outcome)
        return EntryKind.ACT, {"tool": entry.tool, "arguments": entry.arguments, "text": text}, marks
    if isinstance(entry, ViewSeen):
        state: dict[str, object] = {
            "revision": entry.view.revision,
            "awaits_you": entry.view.awaits_you,
            "state": entry.view.state,
        }
        return EntryKind.VIEW, state, {}
    facts: dict[str, object] = {"seq": entry.seq, "name": entry.name, "kind": entry.kind, "text": entry.text}
    return EntryKind.LINE, facts, _true_marks(own=entry.own, spoken=entry.spoken, cut=entry.cut, act=entry.act)


@dataclass(frozen=True)
class Frame:
    """What a message with ``woke`` says of all its entries: when it was admitted and the app and place that woke
    him."""

    at: datetime
    app: str
    place: PlaceRef | None
    """None when the entry framed is a call, which is of no place."""


def _lies(entry: ToldEntry) -> tuple[str, PlaceRef | None]:
    """The app an entry is of and its place, none for a call."""
    if isinstance(entry, ActDone):
        return entry.app, None
    if isinstance(entry, KeptLine):
        return entry.visit.app, entry.visit.place
    return entry.app, entry.place


def _framed_by(entry: ToldEntry) -> Frame:
    """The frame that tells nothing of the entry's app, place and age, which is how the bound counts it."""
    app, place = _lies(entry)
    return Frame(entry_time(entry), app, place)


def _told_where(entry: ToldEntry, frame: Frame | None) -> dict[str, object]:
    """Where and when an entry lies: whole without a frame, else only what the frame does not say."""
    app, place = _lies(entry)
    at = entry_time(entry)
    if frame is None:
        whole: dict[str, object] = {"app": app, "at": told_time(at)}
        return whole if place is None else whole | {"place": told_place(place)}
    lies: dict[str, object] = {}
    ago = int((frame.at.replace(microsecond=0) - at.replace(microsecond=0)).total_seconds())
    if ago > 0:
        lies["ago"] = ago
    if app != frame.app or (place is not None and place != frame.place):
        lies["app"] = app
        if place is not None:
            lies["place"] = told_place(place)
    return lies


def told_entry(entry: ToldEntry, frame: Frame | None = None) -> list[object]:
    """An entry as an array: its kind, its fields in their order and, where it has any, one object of its marks and of
    where and when it lies, which a ``frame`` of the message tells in part and no frame tells whole."""
    kind, facts, marks = _told_facts(entry)
    told: list[object] = [kind, *(facts[name] for name in ENTRY_FIELDS[kind])]
    rest = marks | _told_where(entry, frame)
    return [*told, rest] if rest else told


@dataclass(frozen=True)
class HeldPart:
    """What people said over him, one partial speech, with who said it, who received it and who was there, as the
    app stated them."""

    speech: PartialSpeech = field(repr=False)
    stamp: Stamp = field(repr=False)


def held_part(speech: PartialSpeech) -> HeldPart:
    """The part a partial speech is, stamped with the parties it states."""
    return HeldPart(speech, Stamp(speech.by, speech.audience, speech.present))


@dataclass(frozen=True)
class WentOn:
    """A sound without words held him and he went on by himself."""


@dataclass(frozen=True)
class HoldStanding:
    """The standing of a hold of his: its id, where it stopped him, the sentences he had not yet said, what people said
    over him and the call of his that waits, as its tool and arguments."""

    hold_id: str
    place: HoldPlace
    unsaid: tuple[str, ...]
    speech: tuple[HeldPart, ...]
    waiting: tuple[str, JsonObject] | None


type OwnMessage = SkillRead | ToolsLoaded | WentOn | HoldStanding
"""What the runner itself adds to a request after the history: the skills a turn read and the tools it loaded, that he
went on, and the standing of his hold."""


def told_hold(standing: HoldStanding) -> str:
    """The message that tells him he is held: the hold's id, what people said over him, where it stopped him and the
    sentences he had not yet said as agents tells them, and the call of his that waits, as its tool and arguments."""
    speech = [part.speech for part in standing.speech]
    held: dict[str, object] = {
        "id": standing.hold_id,
        **agents_told_hold(standing.place, list(standing.unsaid), speech),
    }
    if standing.waiting is not None:
        held["call_waiting"] = {"tool": standing.waiting[0], "arguments": standing.waiting[1]}
    return told_json({"held": held})


def told_went_on() -> str:
    """The message that tells him a sound without words held him and he went on by himself."""
    return told_json(agents_told_went_on())


def told_words(words: Iterable[PartialSpeech]) -> str:
    """The result of a call that was not sent, or a decision the app did not take, because people kept talking over him
    after he was told: that it was not, and what each has said that he was not told."""
    return told_json({"sent": False, "talked_over": [{"name": each.name, "text": each.text} for each in words]})


def told_stop(unsaid: Iterable[str], waiting_tool: str | None) -> str:
    """The result of his stop: the sentences that were not said and the tool of the call that was never sent."""
    stopped: dict[str, object] = {"stopped": True, "unsaid": list(unsaid)}
    if waiting_tool is not None:
        stopped["call_dropped"] = waiting_tool
    return told_json(stopped)
