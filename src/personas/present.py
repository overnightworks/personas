"""What his next request holds: the history and the answered turns kept present, what entered since a mark, and the
messages they are told in; with no process, network or clock.

Within the pure chain it imports ``entries`` and ``decision`` and is imported by ``due``: ``entries`` <- ``recall`` <-
``decision`` <- ``present`` <- ``due``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from http import HTTPStatus
from itertools import chain
from typing import TYPE_CHECKING, Final

from agents.member import SpeakRefusal
from agents.member_outcomes import status_code
from agents.skills import Skill, SkillEntry, SkillLoad
from agents.tools import ToolDeclaration, ToolEffect
from agents.turn import MAX_EVENT_BYTES, RoundCall, ToolRound, TurnMessage, TurnRole

from personas.decision import LOAD_TOOLS_TOOL, READ_SKILL_TOOL
from personas.entries import (
    ENTRY_SEPARATOR,
    ActDone,
    DerivedFrom,
    Entry,
    Frame,
    HeldPart,
    History,
    HistoryDelta,
    HoldStanding,
    KeptHistory,
    KeptLine,
    Lines,
    OwnMessage,
    Quiet,
    SaidAloud,
    SkillRead,
    ToolsLoaded,
    TurnRecord,
    TurnTold,
    Unanswered,
    ViewSeen,
    Visit,
    WentOn,
    entry_size,
    entry_time,
    held_part,
    is_told,
    newest_that_fit,
    told_bytes,
    told_entry,
    told_hold,
    told_json,
    told_place,
    told_time,
    told_went_on,
    told_words,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping, Sequence
    from datetime import datetime

    from agents.member import PartialSpeech, PlaceRef
    from agents.tools import ToolImage, ToolOutcome
    from agents.turn import JsonObject, Principal

    from personas.entries import ActOutcome, SpeechOutcome, ToldEntry, UntoldEntry
    from personas.recall import LookedUp


def _revision_key(view: ViewSeen) -> tuple[str, PlaceRef, int]:
    return view.app, view.place, view.view.revision


def _holds_revision(entries: Iterable[Entry], view: ViewSeen) -> bool:
    return any(isinstance(entry, ViewSeen) and _revision_key(entry) == _revision_key(view) for entry in entries)


def _not_his_own(entry: Entry) -> bool:
    """Whether the entry is a line someone else said or did; a view's revision alone is no line."""
    return isinstance(entry, KeptLine) and not entry.own


@dataclass(frozen=True)
class Present:
    """What one agent's next request holds besides its header and its own turn: the history and the answered turns whose
    messages are still in it, oldest first. ``told_left_out`` counts the answered turns that ever left it, so the turn
    ``told[i]`` was the ``told_left_out + i``-th answered."""

    history: History
    told: tuple[TurnTold, ...] = ()
    told_left_out: int = 0

    @property
    def answered(self) -> int:
        """How many answered turns ever entered it."""
        return self.told_left_out + len(self.told)


EMPTY_PRESENT: Final = Present(History((), left_out=0, heard=0))


def _step_cut(history: History, boundaries: Iterable[int], keep_bytes: int) -> int:
    """The ordinal the entries before which leave in a step: the oldest end of a message from which on what stays fits
    ``keep_bytes``, or, when the newest message alone does not fit, the oldest of its entries that fits with the
    newer ones. The newest entry stays."""
    fitting = max(1, newest_that_fit(map(entry_size, reversed(history.entries)), keep_bytes))
    oldest_that_fits = history.taken - fitting
    return min((end for end in boundaries if oldest_that_fits <= end < history.taken), default=oldest_that_fits)


def _stays_told(turn: TurnRecord, left_out: int) -> bool:
    """Whether the message of ``turn`` has an entry left to tell once the history has dropped the first ``left_out``."""
    return turn.through > left_out


def _without_prefix(present: Present, entries: tuple[Entry, ...], heard: int, cut: int) -> Present:
    """The present whose history holds ``entries``, the entries of the present's history and any appended, from the
    ordinal ``cut`` on, and whose turns are those with a message left to tell."""
    history = present.history
    told = tuple(each for each in present.told if _stays_told(each, cut))
    return Present(
        History(entries[cut - history.left_out :], cut, heard),
        told,
        present.told_left_out + len(present.told) - len(told),
    )


def appended_by(held: Collection[Entry], new: Iterable[Entry]) -> tuple[Entry, ...]:
    """The entries of ``new`` that taking them appends to the entries ``held``: a view revision they hold, or an earlier
    entry of ``new`` holds, adds nothing and an act is always added."""
    appended: list[Entry] = []
    for entry in new:
        if not (isinstance(entry, ViewSeen) and _holds_revision(chain(held, appended), entry)):
            appended.append(entry)
    return tuple(appended)


def taken_into(present: Present, new: Iterable[Entry], history_bytes: int, keep_bytes: int) -> Present:
    """The present with ``new`` appended, a view revision it already holds adding nothing and an act always added. Past
    ``history_bytes`` the oldest whole messages leave in one step until what stays fits ``keep_bytes``; only the newest
    message may be cut, and its newest entry always stays. A step's cut points are the ends of the answered messages, so
    the cut can fall inside the span of a turn still in flight: when it is answered, its message renders partly cut,
    and nothing is told twice or lost."""
    appended = appended_by(present.history.entries, new)
    entries = (*present.history.entries, *appended)
    heard = present.history.heard + sum(map(_not_his_own, appended))
    grown = History(entries, present.history.left_out, heard)
    if sum(map(entry_size, entries)) <= history_bytes:
        return Present(grown, present.told, present.told_left_out)
    return _without_prefix(
        present, entries, heard, _step_cut(grown, (each.through for each in present.told), keep_bytes)
    )


def first_in_period(history: History, cutoff: datetime) -> int:
    """The ordinal of the first entry of ``history`` first read, seen or done at or after ``cutoff``, or the ordinal
    after the last when every entry aged."""
    return history.left_out + next(
        (n for n, each in enumerate(history.entries) if entry_time(each) >= cutoff), len(history.entries)
    )


def aged_out(present: Present, cutoff: datetime | None) -> Present:
    """The present without the entries that aged: the prefix of the history before its first entry first read, seen or
    done at or after ``cutoff``, rounded up to the end of the answered message that holds the newest of them, or cut
    inside the message still in flight; an entry behind a newer one stays until the prefix before it has aged. It is
    the same present when nothing ages, or when there is no cutoff."""
    history = present.history
    if cutoff is None:
        return present
    first_kept = first_in_period(history, cutoff)
    if first_kept == history.left_out:
        return present
    ends = (each.through for each in present.told if first_kept <= each.through <= history.taken)
    cut = min(ends, default=first_kept)
    return _without_prefix(present, history.entries, history.heard, cut)


def answered_into(present: Present, turn: TurnRecord) -> Present:
    """The present once ``turn`` was answered: its message is part of every request after it, while it stays. A moment
    leaves no message, so the turn after it tells what he said in it as entries; neither does a turn whose entries all
    left in a step while it ran."""
    occasion = turn.occasion
    if isinstance(occasion, Quiet) or not _stays_told(turn, present.history.left_out):
        return present
    answered = TurnTold(turn.at, turn.app, turn.place, occasion, turn.aloud, turn.through, turn.listeners)
    return Present(present.history, (*present.told, answered), present.told_left_out)


def history_delta(
    written: Present,
    current: Present,
    kept_first: int = 0,
    kept: tuple[Entry, ...] = (),
    untold_first: int = 0,
    untold: tuple[UntoldEntry, ...] = (),
) -> HistoryDelta | None:
    """What ``current`` gained and lost since ``written``, an earlier value of the same present that the store holds,
    the entries to keep in the record from the ordinal ``kept_first`` and the decisions to keep beside them from the
    position ``untold_first``; ``None`` when nothing. What entered and left again between the two is never written to
    the history, and is kept."""
    first = max(written.history.taken, current.history.left_out)
    first_told = max(written.answered, current.told_left_out)
    entries = current.history.entries[first - current.history.left_out :]
    told = current.told[first_told - current.told_left_out :]
    if not (entries or told or kept or untold) and current.history.left_out == written.history.left_out:
        return None
    return HistoryDelta(
        first, entries, first_told, told, current.history.left_out, kept_first, kept, untold_first, untold
    )


def present_of(kept: KeptHistory) -> Present:
    """The present a history the store keeps resumes as: what he heard before the store's oldest entry is not
    counted, since only a change of the count matters to what arrives next."""
    heard = sum(map(_not_his_own, kept.entries))
    return Present(History(kept.entries, kept.first, heard), kept.told, kept.first_told)


@dataclass(frozen=True)
class Arrived:
    """The entries that entered a history since an earlier value of it, and whether any of them left again by the
    bound."""

    entries: tuple[Entry, ...] = field(repr=False)
    older_dropped: bool


def _entered_since(current: History, taken: int) -> tuple[Entry, ...]:
    """The entries of ``current`` that were appended after the first ``taken`` ones that were ever appended."""
    return current.entries[max(0, taken - current.left_out) :]


def arrived_since(current: History, admitted: History) -> Arrived | None:
    """What entered ``current`` since ``admitted``, an earlier value of the same history, when any of it is a line not
    his own; otherwise ``None``. His own lines, his acts, his spoken sentences, his skills and a view's revision alone
    arrive as nothing."""
    if current.heard == admitted.heard:
        return None
    return Arrived(_entered_since(current, admitted.taken), current.left_out > admitted.taken)


def spoke_since(history: History, mark: int) -> bool:
    """Whether a call was relayed or a sentence sent for him since ``history`` had taken ``mark`` entries. A call of a
    tool the app hints is read-only counts too, since the hint is only the app's word. A request the app refused with
    401 did nothing there, and a sentence it refused, or one dropped with it, was heard by nobody; neither counts.
    Entries the bound dropped since then may have been a call or a sentence, so a history that dropped any of them says
    he did."""
    return history.left_out > mark or any(
        isinstance(entry, ActDone | SaidAloud) and not _took_no_effect(entry.outcome)
        for entry in _entered_since(history, mark)
    )


def _took_no_effect(outcome: ActOutcome | SpeechOutcome) -> bool:
    return isinstance(outcome, SpeakRefusal) or outcome == Unanswered(status_code(HTTPStatus.UNAUTHORIZED))


class WakeReason(StrEnum):
    LINES = "lines"
    VIEW = "view"
    QUIET = "quiet"


def held_told(arrived: Arrived) -> ToolAnswer:
    """The result of a call that was not sent: that it was not, and the entries that arrived. When their text would
    pass ``MAX_EVENT_BYTES`` the oldest are left out, and so is an entry that alone does not fit."""
    entries = [entry for entry in arrived.entries if is_told(entry)]
    told = [told_entry(entry) for entry in entries]
    empty = _held_json([], older_dropped=False)
    separator = len(ENTRY_SEPARATOR)
    sizes = reversed([told_bytes(each) + separator for each in told])
    fitting = newest_that_fit(sizes, MAX_EVENT_BYTES - len(empty.encode()) + separator)
    older_dropped = arrived.older_dropped or fitting < len(told)
    return ToolAnswer(
        _held_json(told[len(told) - fitting :], older_dropped=older_dropped),
        is_error=False,
        parts=tuple(entries[len(entries) - fitting :]),
    )


def _held_json(entries: list[list[object]], *, older_dropped: bool) -> str:
    return told_json({"sent": False, "arrived": {"older_dropped": older_dropped, "entries": entries}})


def _told_wake(turn: TurnRecord) -> dict[str, object]:
    occasion = turn.occasion
    if isinstance(occasion, Quiet):
        woke = {"why": WakeReason.QUIET, "app": turn.app, "place": told_place(turn.place), "seconds": occasion.seconds}
        return woke | {"aloud": True} if turn.aloud else woke
    if isinstance(occasion, Lines):
        woke: dict[str, object] = {
            "why": WakeReason.LINES,
            "app": turn.app,
            "place": told_place(turn.place),
            "missed": occasion.missed,
            "seqs": sorted(occasion.seqs),
        }
        return woke | {"aloud": True} if turn.aloud else woke
    woke = {
        "why": WakeReason.VIEW,
        "app": turn.app,
        "place": told_place(turn.place),
        "revision": occasion.revision,
    }
    return woke | {"missed": True} if occasion.missed else woke


def told_header(you: str, history: History) -> str:
    """The header message: his name and whether older entries have left the history. It holds no instruction; those
    live in the persona."""
    return told_json({"you": you, "older_dropped": history.left_out > 0})


def told_turn(turn: TurnRecord, entries: Iterable[Entry]) -> str:
    """The message of a turn: when it was admitted, what woke him and every entry taken since the message before it,
    the facts in the order things happened. A turn for lines is told when its answer is heard aloud."""
    frame = Frame(turn.at, turn.app, turn.place)
    told = {
        "at": told_time(turn.at),
        "woke": _told_wake(turn),
        "entries": [told_entry(entry, frame) for entry in entries if is_told(entry)],
    }
    return told_json(told)


def _naming_told_lines(turn: TurnRecord, history: History) -> TurnRecord:
    """``turn`` with the lines its occasion names cut down to those of its visit the history still holds, since a
    message partly cut in a step no longer tells the rest; a line of another place with the same seq is no such line."""
    occasion = turn.occasion
    if not isinstance(occasion, Lines):
        return turn
    visit = Visit(turn.app, turn.place, occasion.generation)
    held = {entry.seq for entry in history.entries if isinstance(entry, KeptLine) and entry.visit == visit}
    still_told = Lines(occasion.generation, occasion.seqs & held, occasion.missed)
    return TurnRecord(turn.at, turn.app, turn.place, still_told, turn.aloud, turn.through)


def user_message(text: str) -> TurnMessage:
    return TurnMessage(role=TurnRole.USER, text=text)


def _told_entries(entries: Iterable[Entry]) -> TurnMessage:
    """The message of the entries that came before a round in a turn's span: the entries alone."""
    return user_message(told_json({"entries": [told_entry(entry) for entry in entries if is_told(entry)]}))


def _told_in_turn(turn: TurnRecord, entries: Iterable[Entry], deferred: Deferred) -> list[TurnMessage | ToolRound]:
    """What a turn tells of its span of the history: a message of the entries before each skill the agent read or
    tools it loaded, that round, and the turn's own message with what came after the last round."""
    told: list[TurnMessage | ToolRound] = []
    before: list[Entry] = []
    for entry in entries:
        if not is_told(entry):
            if before:
                told.append(_told_entries(before))
                before = []
            told.append(skill_round(entry) if isinstance(entry, SkillRead) else load_round(entry, deferred))
        else:
            before.append(entry)
    told.append(user_message(told_turn(turn, before)))
    return told


@dataclass(frozen=True)
class Told:
    """What a request tells the model after the persona: its ``messages`` in request order, the ``parts`` of people's
    words and views they hold, from the history and from what people said over him, and ``own_span``, the range of the
    messages that tell the turn's own span of the history. Only ``told`` builds one."""

    parts: tuple[AnswerPart, ...]
    messages: tuple[TurnMessage | ToolRound, ...]
    own_span: range

    @property
    def own_span_messages(self) -> tuple[TurnMessage | ToolRound, ...]:
        return self.messages[self.own_span.start : self.own_span.stop]


type AnswerPart = HeldPart | ToldEntry | HoldStanding


def _persons_it_names(part: AnswerPart) -> tuple[Principal, ...] | None:
    """The persons a part names, or none where it does not name what its kind must: a line or a sentence somebody said
    needs its speaker, audience and present, and no agent party made it, since the set of the call that did is not
    known here; a view needs its audience and present; a sentence of his own needs the same of its stamp and a known
    set of its own, which it adds; a call of his counts as unknown whatever its stamp, as do the sentences of his that
    a hold left unsaid and the call of his that waits."""
    if isinstance(part, HeldPart | KeptLine | SaidAloud):
        stamp = part.stamp
        if None in (stamp.speaker, stamp.audience, stamp.present):
            return None
        if isinstance(part, SaidAloud):
            return None if part.derived_from is None else (*stamp.persons(), *part.derived_from)
        return None if stamp.made_by_an_agent() else stamp.persons()
    if isinstance(part, ViewSeen):
        needed = (part.stamp.audience, part.stamp.present)
        return None if None in needed else part.stamp.persons()
    return None


def derived_from(parts: Iterable[AnswerPart]) -> DerivedFrom:
    """The accounts of the persons the ``parts`` name, each once, or ``None`` where any part's stamp is unknown for its
    kind: a request that held what it cannot attribute is attributed to nobody smaller than everybody."""
    named = [_persons_it_names(part) for part in parts]
    if any(persons is None for persons in named):
        return None
    return tuple(dict.fromkeys(principal for persons in named if persons for principal in persons))


@dataclass(frozen=True)
class ToolAnswer:
    """What a tool answers: the ``content`` the model is shown, whether the call failed, the ``parts`` of people's words
    the content holds, each with its stamp, the one picture the model reads next to it, the deferred tools it ``loads``
    and whether it asks the turn to end after its round. Only the builders of this module construct one; ``model_gate``
    renders it as the backend's outcome."""

    content: str
    is_error: bool
    parts: tuple[AnswerPart, ...] = ()
    image: ToolImage | None = None
    loads: tuple[str, ...] = ()
    ends_turn: bool = False


type AnswerHandler = Callable[[Principal, JsonObject, DerivedFrom], Awaitable[ToolAnswer]]
"""Answers the call of ``arguments`` for the principal, given what the request held until it was made."""


@dataclass(frozen=True)
class AnswerTool:
    """A tool the runner serves: its declaration and the handler that answers its calls."""

    declaration: ToolDeclaration
    handler: AnswerHandler


def told_answer(text: str) -> ToolAnswer:
    """The runner's own text, or a place's, as an answer that succeeded."""
    return ToolAnswer(text, is_error=False)


def told_refusal(text: str) -> ToolAnswer:
    """The runner's own text as an answer that failed."""
    return ToolAnswer(text, is_error=True)


def loading(tools: tuple[str, ...]) -> ToolAnswer:
    """The answer that loads the deferred ``tools``: references alone, no text."""
    return ToolAnswer("", is_error=False, loads=tools)


def answer_of(outcome: ToolOutcome, acts: tuple[ActDone, ...]) -> ToolAnswer:
    """What the app answered a call, as it gave it; what it shows can hold people's words and views, so the answer
    holds the ``acts`` that recorded the call, whose stamp says whose they are."""
    return ToolAnswer(outcome.content, outcome.is_error, acts, outcome.image, outcome.loads)


def words_over_him(words: Iterable[PartialSpeech]) -> ToolAnswer:
    """The answer of a call that was not sent because people kept talking over him: the words, each with its stamp."""
    said = tuple(words)
    return ToolAnswer(told_words(said), is_error=False, parts=tuple(map(held_part, said)))


def looked_up(result: LookedUp) -> ToolAnswer:
    """The answer of a lookup: the entries its result shows, as parts with the stamp they carry."""
    return ToolAnswer(result.text, is_error=False, parts=tuple(each.entry for each in result.hits))


def went_on_told(answer: ToolAnswer) -> ToolAnswer:
    """The answer of a call that went out, which says besides that a sound without words held him and he went on."""
    content = f"{answer.content}\n{told_went_on()}"
    return ToolAnswer(content, answer.is_error, answer.parts, answer.image, answer.loads, answer.ends_turn)


def ending_turn(answer: ToolAnswer) -> ToolAnswer:
    """The answer, which asks the turn to end after its round."""
    return ToolAnswer(answer.content, answer.is_error, answer.parts, answer.image, answer.loads, ends_turn=True)


def _own_message(record: OwnMessage, deferred: Deferred) -> TurnMessage | ToolRound:
    if isinstance(record, SkillRead):
        return skill_round(record)
    if isinstance(record, ToolsLoaded):
        return load_round(record, deferred)
    if isinstance(record, WentOn):
        return user_message(told_went_on())
    return user_message(told_hold(record))


def told(you: str, present: Present, current: TurnRecord, deferred: Deferred, own: Iterable[OwnMessage] = ()) -> Told:
    """What a turn's request tells after the persona: the header with the answered turns' spans, then the turn's own
    span and, after it, what the runner itself adds (``own``), each in its order. The present holds each answered
    turn's span of the history as it stands; the turn's own tells what the history holds from where the last of those
    ended up to ``current.through``. A span is told split around each skill the agent read in it, which comes as the
    round of a ``read_skill`` call, and each load of tools, a ``load_tools`` round that names the tools ``deferred``
    still holds. A message's ``woke`` names only the lines the history holds."""
    history = present.history
    messages: list[TurnMessage | ToolRound] = [user_message(told_header(you, history))]
    parts: list[AnswerPart] = []
    start = history.left_out
    for turn in present.told:
        messages += _told_in_span(turn, start, history, deferred, parts)
        start = max(start, turn.through)
    own_start = len(messages)
    messages += _told_in_span(current, start, history, deferred, parts)
    own_end = len(messages)
    records = tuple(own)
    messages += (_own_message(record, deferred) for record in records)
    for record in records:
        if isinstance(record, HoldStanding):
            parts += record.speech
            if record.unsaid or record.waiting is not None:
                parts.append(record)
    return Told(tuple(parts), tuple(messages), range(own_start, own_end))


def _told_in_span(
    turn: TurnRecord, start: int, history: History, deferred: Deferred, parts: list[AnswerPart]
) -> list[TurnMessage | ToolRound]:
    """What the turn tells of its span of the history; the entries it tells join ``parts``."""
    entries = history.entries[start - history.left_out : turn.through - history.left_out]
    parts.extend(filter(is_told, entries))
    return _told_in_turn(_naming_told_lines(turn, history), entries, deferred)


type AppSkill = Skill | SkillEntry
"""A skill an app serves as a listing entry, which proves nothing of its file, or its one implicit skill."""

type Deferred = Mapping[str, tuple[str, ...]]
"""The tools a turn sends deferred, in the listing's order of the app at each URL."""

EMPTY_SKILL_TEXT: Final = "this skill has no text"
NO_SUCH_SKILL_TEXT: Final = "no skill of that name is listed in your instructions"
APART_TEXT: Final = (
    "a hold is decided in a round of its own when one starts: nothing is held now, so there is nothing to decide"
)
WRITTEN_TURN_TEXT: Final = "this turn is not spoken: continue_speaking and stop_speaking act only in a spoken turn"
NOT_OFFERED_TEXT: Final = "these tools are not offered now"
_SKILL_ARGUMENT: Final = "skill"
_SKILL_PARAMETERS: Final = {
    "type": "object",
    "properties": {_SKILL_ARGUMENT: {"type": "string", "description": "The skill's name as listed."}},
    "required": [_SKILL_ARGUMENT],
    "additionalProperties": False,
}
READ_SKILL_DECLARATION: Final = ToolDeclaration(
    name=READ_SKILL_TOOL,
    description=(
        "Reads a skill listed in your instructions and answers with its text. `skill` is the skill's name as listed."
    ),
    parameters=_SKILL_PARAMETERS,
    effect=ToolEffect.READ_ONLY,
)
LOAD_TOOLS_DECLARATION: Final = ToolDeclaration(
    name=LOAD_TOOLS_TOOL,
    description=(
        "Loads the tools of a skill listed in your instructions, so you can call them from your next step on. `skill` "
        "is the skill's name as listed."
    ),
    parameters=_SKILL_PARAMETERS,
    effect=ToolEffect.READ_ONLY,
)
ROUND_CALL_PREFIX: Final = "personas-skill-"


@dataclass(frozen=True)
class ListedSkill:
    """A skill a turn lists, and the app at that URL that serves it."""

    app: str
    skill: AppSkill


def listed_skills(by_app: Iterable[tuple[str, Iterable[AppSkill]]]) -> Mapping[str, ListedSkill]:
    """The skills a turn lists by name, in the order of the apps given; a name two skills share goes to the first."""
    listed: dict[str, ListedSkill] = {}
    for app, skills in by_app:
        for skill in skills:
            listed.setdefault(skill.name, ListedSkill(app, skill))
    return listed


def skill_lines(listed: Iterable[ListedSkill]) -> str:
    """One line for each skill, its name and its description as the app declared them with whitespace made single
    spaces, so that no description makes a line of its own."""
    return "\n".join(f"{each.skill.name}: {' '.join(each.skill.description.split())}" for each in listed)


def round_call_id(ordinal: int) -> str:
    """The call id of the round whose entry has this ordinal, a skill's read or a load of tools. The prefix keeps it
    from a model's call id."""
    return f"{ROUND_CALL_PREFIX}{ordinal}"


def listed_skill_named(skills: Mapping[str, ListedSkill], arguments: JsonObject) -> ListedSkill | None:
    """The skill a ``read_skill`` or ``load_tools`` call names among the skills a turn lists, or ``None`` for arguments
    that name none the turn lists."""
    name = arguments.get(_SKILL_ARGUMENT)
    return skills.get(name) if isinstance(name, str) else None


def skill_text(body: str) -> str:
    """What a read of a skill with this body answers."""
    return body or EMPTY_SKILL_TEXT


def skill_round(entry: SkillRead) -> ToolRound:
    """The round that tells a skill the agent read: one ``read_skill`` call under the entry's call id, answered with
    what the model was shown."""
    arguments = told_json({_SKILL_ARGUMENT: entry.name})
    call = RoundCall(call_id=entry.call_id, tool=READ_SKILL_TOOL, arguments=arguments, result=skill_text(entry.body))
    return ToolRound(calls=(call,))


def load_round(entry: ToolsLoaded, deferred: Deferred) -> ToolRound:
    """The round that tells tools the agent loaded: one ``load_tools`` call under the entry's call id, answered with
    references to the tools its app still sends deferred in this turn, or, when it sends none, a text that loads
    nothing."""
    loads = tuple(name for name in entry.tools if name in deferred.get(entry.app, ()))
    arguments = told_json({_SKILL_ARGUMENT: entry.skill})
    result = "" if loads else NOT_OFFERED_TEXT
    call = RoundCall(call_id=entry.call_id, tool=LOAD_TOOLS_TOOL, arguments=arguments, result=result, loads=loads)
    return ToolRound(calls=(call,))


def loaded_by(messages: Iterable[TurnMessage | ToolRound]) -> frozenset[str]:
    """The tools the rounds among ``messages`` loaded."""
    return frozenset(
        name for each in messages if isinstance(each, ToolRound) for call in each.calls for name in call.loads
    )


def tools_to_load(skill: AppSkill, deferred: Sequence[str], loaded: Collection[str]) -> tuple[str, ...]:
    """The tools of ``skill``, in its order, that its app sends ``deferred`` and that ``loaded`` does not hold."""
    return tuple(name for name in skill.tools if name in deferred and name not in loaded)


@dataclass(frozen=True)
class AppOffer:
    """What an app offers a turn: its URL, the declarations of its listing the turn is offered, in its order, and the
    skills of that listing."""

    app: str
    declarations: tuple[ToolDeclaration, ...]
    skills: tuple[AppSkill, ...]


def deferred_by_app(offers: Iterable[AppOffer]) -> Deferred:
    """The tools a turn sends deferred by the URL of their app, in its listing's order: those a skill of the same app
    names. Every other tool is shown, as no block or load could ever show it."""
    deferred: dict[str, tuple[str, ...]] = {}
    for offer in offers:
        named = {name for skill in offer.skills for name in skill.tools}
        if names := tuple(each.name for each in offer.declarations if each.name in named):
            deferred[offer.app] = names
    return deferred


@dataclass(frozen=True)
class BlockDue:
    """The rounds a turn appends for one skill of one app: its read when ``read``, then the load of ``tools``."""

    app: str
    skill: AppSkill
    read: bool
    tools: tuple[str, ...]


def blocks_due(
    offers: Iterable[AppOffer], present: Collection[str], deferred: Deferred, history: History
) -> tuple[BlockDue, ...]:
    """The block a turn appends at the end of its request: for each skill, in the listing's order, of each app of
    ``offers`` in ``present``, its read when ``history`` holds none of that skill of that app, and the load of the
    tools it names that the app sends ``deferred`` and no load of that app in ``history`` names. A skill with neither
    due is left out, and so is a skill its app marks as loaded on request: the model reads it and loads its tools."""
    due: list[BlockDue] = []
    for offer in offers:
        if offer.app not in present:
            continue
        read = {entry.name for entry in history.entries if isinstance(entry, SkillRead) and entry.app == offer.app}
        loaded = {
            name
            for entry in history.entries
            if isinstance(entry, ToolsLoaded) and entry.app == offer.app
            for name in entry.tools
        }
        for skill in offer.skills:
            if skill.load is SkillLoad.ON_REQUEST:
                continue
            tools = tools_to_load(skill, deferred.get(offer.app, ()), loaded)
            loaded.update(tools)
            if skill.name not in read or tools:
                due.append(BlockDue(offer.app, skill, read=skill.name not in read, tools=tools))
    return tuple(due)
