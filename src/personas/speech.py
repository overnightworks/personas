"""What he holds of his speech at one place and the hold that stands there; with no process, network or clock."""

from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace
from enum import StrEnum
from typing import TYPE_CHECKING, Final, Literal, NamedTuple

from agents.member import (
    ContinueSpeakingRefusal,
    HoldPlace,
    SpeakRefusal,
    Spoken,
    StopSpeakingRefusal,
    Written,
    has_words,
    words_of,
)
from agents.member_outcomes import Delivery

from personas.entries import NotDecided
from personas.failures import known

if TYPE_CHECKING:
    from collections.abc import Iterable

    from agents.floor import HoldEnding
    from agents.member import PartialSpeech, Parties, PlaceEntry, PlaceWindow

    from personas.entries import DerivedFrom


@dataclass(frozen=True)
class TurnTrace:
    """What a line about a sentence takes from the turn that released it: its trace, and whether the line the trace
    belongs to holds the agent's name."""

    traceparent: str | None = None
    named: bool = False


UNTRACED: Final = TurnTrace()


@dataclass(frozen=True)
class Sentence:
    """A sentence released into the record, with the time its sending turn's longest duration ends at, on the clock's
    monotonic scale."""

    text: str
    bound: float
    allowed: float
    """The seconds the bound was given for, which a going on gives the sentence again."""
    derived_from: DerivedFrom = field(default=None, repr=False)
    """Whose words and views the request that yielded the sentence held, which the entry of its saying keeps."""
    turn: int = 0
    """The number of the claimed turn that released it, which tells it from one an earlier turn left on its way."""
    listeners: Parties | None = field(default=None, repr=False)
    """Who listened to the turn or hold round that released it, none where that is unknown."""
    trace: TurnTrace = UNTRACED


@dataclass(frozen=True)
class Request:
    """The request to ``speak`` that is open for a sentence, whether his own stop or answer reached it and, once a short
    line of his cut the hold, the bound the sentence keeps if the app drops it."""

    sentence: Sentence
    cut: DropReason | None = None
    """Why what waited beside it dropped when his stop or answer reached the request, none while neither has."""
    cut_before_dropping: DropReason | None = None
    """The cut the request had before the decision now on its way marked it, which stays if the app takes none."""
    line_bound: float | None = None

    def cut_by_stop(self, refusal: SpeakRefusal) -> bool:
        """Whether the refusal is the app's answer to his own stop or to his short line, which is no news."""
        return (self.cut is not None or self.line_bound is not None) and refusal is SpeakRefusal.STOPPED


class Answered(StrEnum):
    """How the request to ``speak`` for a sentence ended."""

    SPOKEN = "spoken"
    WRITTEN = "written"
    HELD = "held"
    STOPPED = "stopped"
    """The app dropped a queued sentence: for his own stop, for the answer that replaced it, or since another agent's
    ``speak`` ended his hold."""
    TAKEN = "taken"
    """Another agent has the place."""
    REFUSED = "refused"
    """Any refusal but held, stopped and taken."""
    UNANSWERED = "unanswered"
    """The request failed, was cut or was given up."""


class DropReason(StrEnum):
    """Why unsent sentences were dropped, as the one line per drop reports it."""

    REPLACED = "replaced"
    LIMIT_EXCEEDED = "limit_exceeded"
    STOPPED = "stopped"
    FAILED = "failed"


class SpeechEnd(NamedTuple):
    """That the speech of claimed turns ended without him: the newest of those turns and the refusal that ended it."""

    through: int
    refusal: SpeakRefusal


class Unheard(NamedTuple):
    """Sentences of his that are never sent and the refusal each is entered with."""

    sentences: tuple[Sentence, ...]
    refusal: SpeakRefusal


@dataclass(frozen=True)
class SpeechRecord:
    """What he holds of his speech at one place: the request in flight, the sentences released and not yet sent, the
    hold that stands there and the keys of the holds decided there. All of it outlives the turn that released the
    sentences. ``held_unread`` says the app answered a sentence as held and no read of the window
    has stated the hold since. ``went_on`` is the hold the window states as gone on by itself and ``went_on_told`` the
    one a round was told of. ``dropping`` says his decision to drop what waited is on its way to the app, and
    ``told_talk`` the partials of people a decision was told, which a line of theirs may repeat. ``speech_end`` says
    up to which claimed turn the speech ended without him, and with which refusal."""

    in_flight: Request | None = None
    unsent: tuple[Sentence, ...] = ()
    hold: Held | None = None
    decided: frozenset[HoldKey] = frozenset()
    held_unread: bool = False
    went_on: HoldKey | None = None
    went_on_told: HoldKey | None = None
    dropping: bool = False
    told_talk: tuple[PartialSpeech, ...] = ()
    speech_end: SpeechEnd | None = None


NO_SPEECH: Final = SpeechRecord()


def _revised(record: SpeechRecord, **changes: object) -> SpeechRecord:
    """The record with the named fields changed."""
    return copy.replace(record, **changes)


_REFUSALS_ANSWERED: Final = {
    SpeakRefusal.HELD: Answered.HELD,
    SpeakRefusal.STOPPED: Answered.STOPPED,
    SpeakRefusal.TAKEN: Answered.TAKEN,
}


def answered_as(ended: object) -> Answered:
    """How a request ended, from its answer or from the error or cancellation it ended with."""
    if isinstance(ended, Spoken):
        return Answered.SPOKEN
    if isinstance(ended, Written):
        return Answered.WRITTEN
    if isinstance(ended, SpeakRefusal):
        return _REFUSALS_ANSWERED.get(ended, Answered.REFUSED)
    return Answered.UNANSWERED


def bound_reached(now: float, bound: float) -> bool:
    """Whether a bound is reached at ``now``, a tie going to the bound."""
    return now >= bound


def sentences_released(
    record: SpeechRecord,
    texts: Iterable[str],
    bound: float,
    allowed: float,
    derived_from: DerivedFrom,
    listeners: Parties | None,
    *,
    replacing: bool,
    turn: int = 0,
    trace: TurnTrace = UNTRACED,
) -> tuple[SpeechRecord, int]:
    """The record once a turn released sentences with its bound, and how many unsent ones it dropped: the first
    sentence of a spoken turn replaces the rest of the turns before it, the sentence in flight
    staying."""
    kept = () if replacing else record.unsent
    released = tuple(Sentence(text, bound, allowed, derived_from, turn, listeners, trace) for text in texts)
    return replace(record, unsent=(*kept, *released)), len(record.unsent) - len(kept)


def sentence_taken(record: SpeechRecord, now: float) -> tuple[SpeechRecord, Sentence | None, int]:
    """The record once the next sentence goes out, that sentence and how many unsent ones past their bound it dropped.
    Nothing is dropped or sent while a hold stands or his decision to drop what waited is on its way; nothing is sent
    while a request is open or after one answered as held until a read of the window."""
    if record.hold is not None or record.dropping:
        return record, None, 0
    alive = tuple(each for each in record.unsent if not bound_reached(now, each.bound))
    expired = len(record.unsent) - len(alive)
    if record.in_flight is not None or record.held_unread or not alive:
        return replace(record, unsent=alive), None, expired
    first, *rest = alive
    return replace(record, in_flight=Request(first), unsent=tuple(rest)), first, expired


def speech_over(record: SpeechRecord, turn: int) -> SpeakRefusal | None:
    """The refusal that ended the turn's speech at the place, ``None`` while it may say more."""
    end = record.speech_end
    return end.refusal if end is not None and turn <= end.through else None


def speech_answered(record: SpeechRecord, answered: Answered) -> tuple[SpeechRecord, Request, Unheard | None]:
    """The open request ended: the request it was, which names a cut only when that cut stands, and the unsent sentences
    that go unheard with it. One answered as held goes back first among the unsent, unless his stop or answer cut it and
    the app took that: then it drops like what waited beside it. One refused as taken, or as stopped without his stop,
    short line or answer, ends the speech of its turn and of each turn whose sentence drops with it, and those go
    unheard; any other refusal drops the unsent ones untold."""
    request = known(record.in_flight, "an answer ends the request that was sent")
    ended = _revised(record, in_flight=None)
    match answered:
        case Answered.HELD if request.cut is not None and (
            not record.dropping or request.cut_before_dropping is not None
        ):
            return _revised(ended, held_unread=True), request, None
        case Answered.HELD:
            unsent = (request.sentence, *record.unsent)
            return _revised(ended, unsent=unsent, held_unread=True), replace(request, cut=None), None
        case Answered.STOPPED if request.cut is not None:
            return ended, request, None
        case Answered.STOPPED if request.line_bound is not None:
            unsent = (replace(request.sentence, bound=request.line_bound), *record.unsent)
            return _revised(ended, unsent=unsent), request, None
        case Answered.REFUSED:
            return _revised(ended, unsent=()), request, None
        case Answered.STOPPED:
            return _speech_ended_by(SpeakRefusal.STOPPED, ended, request)
        case Answered.TAKEN:
            return _speech_ended_by(SpeakRefusal.TAKEN, ended, request)
        case _:
            return ended, request, None


def _speech_ended_by(
    refusal: SpeakRefusal, ended: SpeechRecord, request: Request
) -> tuple[SpeechRecord, Request, Unheard]:
    """The speech of the request's turn and of each turn with an unsent sentence ended with the refusal."""
    newest = max(each.turn for each in (request.sentence, *ended.unsent))
    record = _revised(ended, unsent=(), speech_end=SpeechEnd(newest, refusal))
    return record, request, Unheard(ended.unsent, refusal)


def speech_unsaid(record: SpeechRecord) -> tuple[Sentence, ...]:
    """The sentences not said yet: the one in flight, then the unsent ones in order."""
    open_ = () if record.in_flight is None else (record.in_flight.sentence,)
    return (*open_, *record.unsent)


def speech_stopped(record: SpeechRecord, reason: DropReason) -> tuple[SpeechRecord, int]:
    """His own stop, or his answer instead of a hold: the unsent sentences drop, which is how many; a request in flight
    is marked cut for that reason and runs to its answer."""
    cut = None if record.in_flight is None else replace(record.in_flight, cut=reason)
    return replace(record, in_flight=cut, unsent=(), dropping=False), len(record.unsent)


def speech_dropping(record: SpeechRecord) -> SpeechRecord:
    """His decision to drop what waited is on its way to the app: nothing is sent meanwhile, and the request in flight,
    which the app may answer stopped before his decision's answer arrives, is marked cut."""
    request = record.in_flight
    if request is not None and not record.dropping:
        request = replace(request, cut=request.cut or DropReason.STOPPED, cut_before_dropping=request.cut)
    return _revised(record, in_flight=request, dropping=True)


def speech_dropping_ended(record: SpeechRecord) -> SpeechRecord:
    """The app did not take his decision to drop what waited: what waited stays, and the request in flight is no more
    cut than before."""
    if not record.dropping:
        return record
    request = record.in_flight
    if request is not None:
        request = replace(request, cut=request.cut_before_dropping)
    return _revised(record, in_flight=request, dropping=False)


def speech_line_said(record: SpeechRecord, bound: float) -> SpeechRecord:
    """His short line before he goes on: the unsent sentences have the deciding turn's bound, and the sentence in flight
    goes back first among them when the app drops it for the line."""
    continued = speech_continued(record, bound)
    if continued.in_flight is None:
        return continued
    return _revised(continued, in_flight=replace(continued.in_flight, line_bound=bound))


def speech_continued(record: SpeechRecord, bound: float) -> SpeechRecord:
    """His continue: the unsent sentences have the deciding turn's bound."""
    return _revised(record, unsent=tuple(replace(each, bound=bound) for each in record.unsent))


def speech_ended(record: SpeechRecord) -> tuple[SpeechRecord, int]:
    """The sender ended: its request in flight is gone and the unsent sentences drop, which is how many; the hold
    stays."""
    return replace(record, in_flight=None, unsent=(), held_unread=False), len(record.unsent)


def unsent_dropped(record: SpeechRecord) -> tuple[SpeechRecord, int]:
    """The unsent sentences drop, which is how many."""
    return replace(record, unsent=()), len(record.unsent)


class Telling(StrEnum):
    """Whether a turn was told a hold: not yet, a turn runs that was, or it ended without deciding."""

    NOT_TOLD = "not_told"
    TELLING = "telling"
    UNDECIDED = "undecided"


class HoldKey(NamedTuple):
    """A hold is told apart by its id and the window generation that stated it: the app numbers holds per window
    generation, so an id comes again in a new one."""

    generation: str
    id: str


@dataclass(frozen=True)
class Held:
    """A hold as the window states it: its id and window generation, the place the app says it stopped him at, and
    what people said over him, which stays what the last read that had a record said once the record is gone, and
    whether a turn was told it."""

    id: str
    generation: str
    speech: tuple[PartialSpeech, ...]
    record_gone: bool
    place: HoldPlace
    telling: Telling = Telling.NOT_TOLD
    wordless: bool = False
    """The app states that no word of the talk-over was heard: it ends the hold by itself."""
    worded_changes: int | None = None
    """How many times the words of the talk-over changed, as the window that stated the hold counts them, when it does;
    a decision names it as the count it was told."""

    @property
    def key(self) -> HoldKey:
        return HoldKey(self.generation, self.id)


def hold_ended_as(
    decided: HoldEnding,
    refusal: ContinueSpeakingRefusal | StopSpeakingRefusal | SpeakRefusal | Literal[Delivery.NOT_SERVED] | None,
) -> HoldEnding | NotDecided:
    """How the hold ended once the app answered the decision: as decided, or not decided when the app refused it because
    no such hold stood, because it was told too few changes or because he is not active there, or served no ``finish``.
    Every refusal is named here, so that the type check fails on one a later release adds."""
    match refusal:
        case (
            ContinueSpeakingRefusal.NOT_INTERRUPTED | StopSpeakingRefusal.NOT_INTERRUPTED | SpeakRefusal.NOT_INTERRUPTED
        ):
            return NotDecided.GONE
        case ContinueSpeakingRefusal.STALE | StopSpeakingRefusal.STALE | SpeakRefusal.STALE:
            return NotDecided.STALE
        case ContinueSpeakingRefusal.NOT_ACTIVE | StopSpeakingRefusal.NOT_ACTIVE | SpeakRefusal.NOT_ACTIVE:
            return NotDecided.NOT_ACTIVE
        case Delivery.NOT_SERVED:
            return NotDecided.NOT_SERVED
        case remaining:
            # pyright narrows `remaining` to the answers that decide, so a new refusal fails the type check here.
            _: (
                Literal[
                    StopSpeakingRefusal.NOTHING_PLAYING,
                    SpeakRefusal.TOO_LONG,
                    SpeakRefusal.LANGUAGE_UNAVAILABLE,
                    SpeakRefusal.STYLE_UNAVAILABLE,
                    SpeakRefusal.STOPPED,
                    SpeakRefusal.HELD,
                    SpeakRefusal.UNAVAILABLE,
                    SpeakRefusal.TAKEN,
                ]
                | None
            ) = remaining
            return decided


def hold_stated(window: PlaceWindow, seen: Held | None) -> Held | None:
    """The hold the window states, or ``None`` when he is not held; a hold whose record has gone keeps the words an
    earlier read of the same hold had, and what a turn was told of it."""
    hold = window.interrupted
    if hold is None:
        return None
    talked_over = window.talked_over
    same = seen is not None and seen.key == HoldKey(window.generation, hold.id)
    kept = seen.speech if seen is not None and same else ()
    return Held(
        hold.id,
        window.generation,
        kept if talked_over is None else talked_over.speech,
        record_gone=talked_over is None,
        telling=seen.telling if seen is not None and same else Telling.NOT_TOLD,
        place=hold.place,
        wordless=hold.wordless,
        worded_changes=hold.worded_changes,
    )


def hold_read(record: SpeechRecord, window: PlaceWindow, now: float) -> SpeechRecord:
    """The record once the window is read at ``now``: the hold it states, none when that one was decided, and
    the hold that went on by itself, whose going on gives what waited a renewed bound."""
    went_on = None if window.went_on is None else HoldKey(window.generation, window.went_on.id)
    if went_on is not None and went_on != record.went_on:
        record = _renewed(record, now)
    record = _revised(record, went_on=went_on)
    if window.interrupted is not None and HoldKey(window.generation, window.interrupted.id) in record.decided:
        return _revised(record, hold=None, held_unread=False)
    return _revised(record, hold=hold_stated(window, record.hold), held_unread=False)


def _renewed(record: SpeechRecord, now: float) -> SpeechRecord:
    """The unsent sentences and the request in flight have each the bound they were given for, from ``now``."""
    request = record.in_flight
    return _revised(
        record,
        unsent=tuple(replace(each, bound=now + each.allowed) for each in record.unsent),
        in_flight=None
        if request is None
        else replace(request, sentence=replace(request.sentence, bound=now + request.sentence.allowed)),
    )


def went_on_untold(record: SpeechRecord) -> bool:
    """Whether a hold went on by itself that no round was told."""
    return record.went_on is not None and record.went_on != record.went_on_told


def went_on_marked_told(record: SpeechRecord) -> SpeechRecord:
    """A round is told the hold that went on by itself."""
    return _revised(record, went_on_told=record.went_on)


def hold_untold(record: SpeechRecord) -> Held | None:
    """The hold that stands, that no turn was told and that may be told."""
    held = record.hold
    return held if held is not None and held.telling is Telling.NOT_TOLD and hold_tellable(held) else None


def hold_told(record: SpeechRecord) -> tuple[SpeechRecord, Held | None]:
    """The hold a turn is told, as ``hold_untold`` finds it, and the record with that hold marked as told; the record
    as it was when no hold may be told."""
    held = hold_untold(record)
    if held is None:
        return record, None
    return _revised(record, hold=replace(held, telling=Telling.TELLING)), held


def hold_turn_ended(record: SpeechRecord) -> SpeechRecord:
    """The turn that was told the hold ended: a hold it did not decide stays undecided for the next read."""
    held = record.hold
    if held is None or held.telling is not Telling.TELLING:
        return record
    return _revised(record, hold=replace(held, telling=Telling.UNDECIDED))


def hold_decided(record: SpeechRecord, key: HoldKey) -> SpeechRecord:
    """The hold ``key`` ended with a decision: it stands no more and is never decided again in its window generation.
    A hold the app stated since under another key stays standing."""
    decided = record.decided | {key}
    if record.hold is not None and record.hold.key != key:
        return _revised(record, decided=decided)
    return _revised(record, hold=None, decided=decided, held_unread=False)


def hold_forgotten(record: SpeechRecord) -> SpeechRecord:
    """The place left the standing: the holds decided there are forgotten, and the rest of the record stays."""
    return _revised(record, decided=frozenset[HoldKey](), told_talk=())


def talk_told(record: SpeechRecord, speech: Iterable[PartialSpeech]) -> SpeechRecord:
    """A decision is told what people say over him: a line of theirs that repeats those words says nothing new."""
    return _revised(record, told_talk=tuple(each for each in speech if has_words(each.text)))


def answerable_lines(record: SpeechRecord, lines: Iterable[PlaceEntry]) -> tuple[SpeechRecord, tuple[PlaceEntry, ...]]:
    """The record once a person's line ended the partial a decision was told of them, and the lines left to answer: one
    that repeats the words of its partial is no news, and a partial is repeated once."""
    told = {each.name: each for each in record.told_talk}
    answerable: list[PlaceEntry] = []
    for line in lines:
        partial = told.pop(line.name, None) if line.spoken and not line.own else None
        if partial is None or words_of(line.text) != words_of(partial.text):
            answerable.append(line)
    kept = tuple(each for each in record.told_talk if each.name in told)
    return _revised(record, told_talk=kept), tuple(answerable)


def hold_tellable(held: Held) -> bool:
    """Whether a hold may be told: the app ends no wordless hold by itself, and a person has said words over him or the
    record is gone and no more will come."""
    return not held.wordless and (held.record_gone or any(has_words(each.text) for each in held.speech))


def untold_words(said: Iterable[PartialSpeech], told: Iterable[PartialSpeech]) -> tuple[PartialSpeech, ...]:
    """What people have said over him that he was not told: each partial with words that differs from the one of the
    same name that was told."""
    known = {(each.name, each.text) for each in told}
    return tuple(each for each in said if has_words(each.text) and (each.name, each.text) not in known)
