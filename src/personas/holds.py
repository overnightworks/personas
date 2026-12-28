"""What a spoken turn hears of a hold of his while it speaks: the round, its two tools, the told decision, the end."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Final, Literal

from agents.backend import TurnStopped
from agents.floor import HoldEnding
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL
from agents.member_outcomes import CallFailure
from agents.tools import ToolDeclaration, ToolEffect

from personas.circles import listeners
from personas.decision import AppPlace, call_within_bound, round_seconds
from personas.entries import (
    HoldDecisionSent,
    HoldStanding,
    NotDecided,
    OwnMessage,
    TurnRecord,
    WentOn,
    held_part,
    told_stop,
)
from personas.failures import task_is_being_cancelled
from personas.model_gate import RoundBounds
from personas.outcomes import hold_answer, unanswered_by
from personas.present import AnswerTool, ToolAnswer, told, told_answer, told_refusal, words_over_him
from personas.reporting import Event, report_failed
from personas.speech import (
    DropReason,
    Held,
    HoldKey,
    hold_ended_as,
    hold_stated,
    hold_tellable,
    untold_words,
)
from personas.task_record import RelayFailed, relaying

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from agents.mcp_client import MemberSession
    from agents.member import (
        ContinueSpeakingRefusal,
        PartialSpeech,
        Parties,
        PlaceRef,
        PlaceWindow,
        StopSpeakingRefusal,
    )
    from agents.member_outcomes import Delivery
    from agents.turn import JsonObject, Principal
    from agents.turn_events import FinalEvent, ToolCallEvent

    from personas.admission import Admitted
    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget
    from personas.entries import DerivedFrom, HoldAnswer, Stamp, Unanswered
    from personas.held_tools import HeldTools
    from personas.mind import Mind
    from personas.model_gate import AgentGate, TurnCall
    from personas.reporting import LoopReport
    from personas.task_record import TaskRecord
    from personas.turn_bound import TurnBound
    from personas.turn_sessions import TurnSessions
    from personas.voice import Answering, DropReporter, Speaking

DECISION_CALLS: Final = 8
"""The decisions one hold is told, in a round or in a turn: his first and seven more after the app took none, one it
refused as stale counting as any other. Past them the hold ends `dropped` and stops him, as any hold without a
decision does; the turn's own bound stays the turn's."""
ROUND_CALLS: Final = DECISION_CALLS + 1
"""The calls a round's run may make whatever the turn it began beside is bound to: the decisions and the call past
them, which the hold answers that it takes no more. Every call of the round counts, one that takes no decision
(another tool, a call after the decision, a malformed line) included, so each such call leaves one less for the
decisions and the call past them, and a model that wastes a second one is cut before its eighth decision and the hold
ends `dropped`."""
_APART_DECISION_CALLS: Final = 1
DECISIONS_BOUND_TEXT: Final = "this hold takes no more decisions"
LINE_ARGUMENT: Final = "line"
STYLE_ARGUMENT: Final = "style"
FINISH_ARGUMENT: Final = "finish"
FINISH_ALONE_TEXT: Final = "finish comes without a line or a style"
NOT_SERVED_TEXT: Final = (
    "this app does not serve finish: call continue_speaking without it, or stop_speaking, or reply with text"
)
_NO_SPEECH_FOR_LINE_TEXT: Final = "this turn does not speak: continue_speaking without a line"
APP_FAILED_TEXT: Final = "the app did not answer"
CONTINUED_TEXT: Final = '{"continued": true}'
GONE_TEXT: Final = '{"gone": true}'
DECIDING_FIRST_TEXT: Final = "a hold is decided first: call continue_speaking or stop_speaking"
DECIDED_TEXT: Final = "this hold is decided"
_ANSWER_INSTEAD: Final = (
    " Or reply with text instead, which answers the hold: the text is what you say now, and everything you had not "
    "yet said is dropped."
)
_HOLD_ID: Final = {"id": {"type": "string", "description": "The id of the hold you were told."}}
_FINISH: Final = {
    FINISH_ARGUMENT: {
        "type": "boolean",
        "description": (
            "True to let only the rest of the sentence you were held in play to its end and drop everything you had "
            "not yet said. Without `line` and `style`."
        ),
    },
}
_SHORT_LINE: Final = {
    LINE_ARGUMENT: {
        "type": "string",
        "minLength": 1,
        "description": (
            "One short line to say at once. The sentence you were held in is cut, not said again, and your next "
            "sentences follow the line."
        ),
    },
    STYLE_ARGUMENT: {
        "type": "string",
        "minLength": 1,
        "description": (
            "How the line sounds, in a few words, such as `louder and angrier`. Only with `line`; your next "
            "sentences follow without it."
        ),
    },
}
DECISION_DECLARATIONS: Final = tuple(
    ToolDeclaration(
        name=name,
        description=description + _ANSWER_INSTEAD,
        parameters={
            "type": "object",
            "properties": {**_HOLD_ID, **properties},
            "required": ["id"],
            "additionalProperties": False,
        },
        effect=ToolEffect.SIDE_EFFECTING,
    )
    for name, description, properties in (
        (
            CONTINUE_SPEAKING_TOOL,
            "Lets the sentence you were held in go on to its end, and your next sentences follow. With `line`, that "
            "one short line is said at once instead, the sentence you were held in is cut, and your next sentences "
            "follow the line. With `finish`, only the rest of that sentence plays and everything you had not yet "
            "said is dropped.",
            {**_SHORT_LINE, **_FINISH},
        ),
        (
            STOP_SPEAKING_TOOL,
            "Drops the rest of the sentence you were held in and everything you had not yet said.",
            {},
        ),
    )
)


def decision_calls(deciding: TurnHold | None) -> int:
    """The calls of the decision tools one turn counts: ``DECISION_CALLS`` for a turn told a hold, one for any other,
    whose decision tools are answered apart with an error."""
    return _APART_DECISION_CALLS if deciding is None else DECISION_CALLS


class TurnHold:
    """The hold a turn or a round was told, as it stands in what it was told last: after the app took no decision of
    his for want of the latest words he is told what was said since and decides again. Until he decides the hold a turn
    was told, its every other call is answered that he decides first, and the sentences wait unsent in the mind's
    record, where the hold stands."""

    def __init__(self, held: Held, listeners: Parties | None) -> None:
        self.held = held
        self.listeners = listeners
        """Who listened to the turn or round that was told it, none where that is unknown."""
        self.outcome: HoldEnding | NotDecided | None = None
        self._sent_as: HoldEnding | None = None
        self._decisions = 0

    def take_decision(self) -> bool:
        """Counts a decision of his that reaches the app; ``False`` once the hold took ``DECISION_CALLS`` of them."""
        if not call_within_bound(self._decisions, DECISION_CALLS):
            return False
        self._decisions += 1
        return True

    async def on_its_way[Reply](self, ending: HoldEnding, sending: Awaitable[Reply]) -> Reply:
        """His decision of this hold, which ends it as ``ending``, is on its way to the app in ``sending`` until the app
        answers. A request cut before that leaves the mark, since nobody knows whether the app took it."""
        self._sent_as = ending
        reply = await sending
        self._sent_as = None
        return reply

    @property
    def pending(self) -> bool:
        """Whether he has not decided it. His answer instead on its way decides nothing yet, so that a call of his is
        answered as before it."""
        return self.outcome is None and self._sent_as in (None, HoldEnding.ANSWERED)

    @property
    def silenced(self) -> bool:
        """His answer instead of this hold failed, or the app refused him as not active: the rest of its reply is
        dropped."""
        return self.outcome is HoldEnding.DROPPED or self.outcome is NotDecided.NOT_ACTIVE

    def dropped(self) -> bool:
        """The turn's speech was cut before he decided this hold: it counts as undecided, once. Whether it is to be
        said dropped, which it is not while his answer instead is on its way, since the app may have taken it."""
        if not self.pending:
            return False
        self.outcome = HoldEnding.DROPPED
        return self._sent_as is None


@contextmanager
def dropping(mind: Mind, at: AppPlace, inbox: HoldInbox | None) -> Generator[None]:
    """His decision to drop what waited is on its way to the app: nothing is sent and no call of his parked run goes out
    meanwhile, and what waited stays unless the app takes the decision and the caller drops it."""
    mind.speech_dropping(at)
    try:
        with nullcontext() if inbox is None else inbox.stopping():
            yield
    finally:
        mind.speech_dropping_ended(at)


def carries_line(arguments: JsonObject) -> bool:
    """Whether a ``continue_speaking`` names a short line or a style, which `Answering.line_decided` then judges."""
    return LINE_ARGUMENT in arguments or STYLE_ARGUMENT in arguments


def finishes(arguments: JsonObject) -> bool:
    """Whether a ``continue_speaking`` names ``finish``."""
    return arguments.get(FINISH_ARGUMENT) is True


def finish_refusal(arguments: JsonObject) -> ToolAnswer | None:
    """The refusal of a ``finish`` that comes with a line or a style, which has no sentence to finish."""
    if finishes(arguments) and carries_line(arguments):
        return told_refusal(FINISH_ALONE_TEXT)
    return None


def continue_ending(arguments: JsonObject) -> HoldEnding:
    """How a ``continue_speaking`` of his ends the hold, a short line apart, which `Answering.line_decided` ends."""
    return HoldEnding.FINISHED if finishes(arguments) else HoldEnding.CONTINUED


def decided_ending(name: str, arguments: JsonObject) -> HoldEnding:
    """How his call of ``continue_speaking`` or ``stop_speaking`` ends the hold."""
    return HoldEnding.STOPPED if name == STOP_SPEAKING_TOOL else continue_ending(arguments)


def decision_ending(name: str, arguments: JsonObject) -> ToolAnswer | HoldEnding:
    """The refusal of his call, or else how it ends the hold."""
    return finish_refusal(arguments) or decided_ending(name, arguments)


def deciding_first(told: TurnHold | None) -> bool:
    """Whether the turn was told a hold that he has not decided."""
    return told is not None and told.pending


async def close_when_over(inbox: HoldInbox, *speech: asyncio.Task[object]) -> None:
    await asyncio.wait(speech)
    inbox.close()


@contextmanager
def unanswered_kept(keep: Callable[[Unanswered], None]) -> Generator[None]:
    """A request of his that ends with no answer, by a cancel or by a failure that leaves the block, is handed to
    ``keep`` as unanswered with its code, and ends as it did."""
    try:
        yield
    except (asyncio.CancelledError, CallFailure) as ended:
        keep(unanswered_by(ended, cancelling=task_is_being_cancelled()))
        raise


def keep_decision(
    mind: Mind,
    clock: Clock,
    app: str,
    place: PlaceRef,
    hold_id: str,
    ending: HoldEnding,
    told_changes: int | None,
    outcome: HoldAnswer | NotDecided | Unanswered,
    *,
    stamp: Stamp,
    line: str | None = None,
    style: str | None = None,
    derived_from: DerivedFrom = None,
) -> None:
    """Hands the record the decision of his that the app answered with ``outcome``, and whose words and views the
    request that yielded it held; the runner's own stop of a hold yields none. ``stamp`` is the circle of the place
    when the decision went out."""
    mind.decided(
        HoldDecisionSent(
            app, place, hold_id, ending, told_changes, outcome, clock.wall(), line, style, derived_from, stamp
        )
    )


async def _decision_sent(
    session: MemberSession, place: PlaceRef, hold: Held, outcome: HoldEnding, told_changes: int | None
) -> ContinueSpeakingRefusal | StopSpeakingRefusal | Literal[Delivery.NOT_SERVED] | None:
    """His decision as the app's call: a stop, a continue, or a continue that finishes."""
    if outcome in (HoldEnding.STOPPED, HoldEnding.DROPPED):
        return await session.stop_speaking(place, hold.id, told_changes=told_changes)
    return await session.continue_speaking(
        place, hold.id, finish=outcome is HoldEnding.FINISHED, told_changes=told_changes
    )


class HoldInbox:
    """What the window says of him while a spoken turn runs: the hold that stands, the call that waits for it or is on
    its way to its app, and what people say over him, with what a round told him of it."""

    def __init__(self, standing: Held | None = None, *, told: bool = False) -> None:
        self.hold = standing
        self.waiting: ToolCallEvent | None = None
        self.told: tuple[PartialSpeech, ...] | None = standing.speech if told and standing is not None else None
        self._said: tuple[PartialSpeech, ...] = () if standing is None else standing.speech
        self._taken: HoldKey | None = standing.key if told and standing is not None else None
        self._answering = False
        self._stopping = False
        self._calls_sent = 0
        self._calls_answered = asyncio.Event()
        self._calls_answered.set()
        self._closed = False
        self._changed = asyncio.Event()
        self._freed = asyncio.Event()
        """Beside ``_changed`` because each of the two waits clears the event it waits on, which would swallow the
        other's wake-up."""

    def _wake(self) -> None:
        self._changed.set()
        self._freed.set()

    def hear(self, window: PlaceWindow, held: Held | None) -> None:
        """A read of the window, with ``held`` the hold the record has standing after it: none for a decided one."""
        self.hold = held
        self._said = () if window.talked_over is None else window.talked_over.speech
        self._wake()

    def answering(self) -> None:
        """His answer instead of a hold is on its way: no round decides a hold from now on; one that stands is
        left for his next turn."""
        self._answering = True
        self._wake()

    def answer_refused(self) -> None:
        """The app took no answer of his, since the hold no longer stood: a new hold gets its round."""
        self._answering = False
        self._wake()

    @contextmanager
    def stopping(self) -> Generator[None]:
        """His decision to drop what waited is on its way: the hold stands for the calls of the turn until the app
        answers, so none goes out before the stop is known."""
        self._stopping = True
        try:
            yield
        finally:
            self._stopping = False
            self._wake()

    def decided(self, standing: Held | None) -> None:
        """A hold was decided, with ``standing`` the hold the record has standing after it."""
        self.hold = standing
        self._wake()

    async def until_none_stands(self, bound: TurnBound) -> None:
        """Returns once no hold stands and none of his stops is on its way; the turn's deadline ends the turn first when
        it passes before."""
        while (self.hold is not None or self._stopping) and not self._closed:
            self._freed.clear()
            await bound.first_of(self._freed, bound.deadline())
            bound.stop_if_deadline_done()

    @contextmanager
    def sending(self) -> Generator[None]:
        """A call of the turn is on its way to its app, until its answer has entered his history."""
        self._calls_sent += 1
        self._calls_answered.clear()
        try:
            yield
        finally:
            self._calls_sent -= 1
            if not self._calls_sent:
                self._calls_answered.set()

    async def calls_answered(self) -> None:
        """Returns once no call of the turn is on its way to its app."""
        await self._calls_answered.wait()

    def untold(self) -> tuple[PartialSpeech, ...]:
        """What people said over him since a round told him of it, once; nothing before a round has."""
        if self.told is None:
            return ()
        words = untold_words(self._said, self.told)
        if words:
            self.told = self._said
        return words

    def close(self) -> None:
        self._closed = True
        self._wake()

    @property
    def undecided(self) -> Held | None:
        return self.hold if self.hold is not None and self.hold.key != self._taken else None

    async def next_hold(self) -> Held | None:
        while not self._closed and not self._answering:
            hold = self.undecided
            if hold is not None and hold_tellable(hold):
                self._taken = hold.key
                return hold
            self._changed.clear()
            await self._changed.wait()
        return None


type _Hearing = asyncio.Task[FinalEvent | None]


@dataclass
class Voiced:
    """One spoken turn's speech, with what a round at a hold of his starts from."""

    setup: AgentGate
    admitted: Admitted
    turn: TurnRecord
    call: TurnCall
    held: HeldTools
    speaking: Speaking
    answering: Answering
    record: TaskRecord
    inbox: HoldInbox
    bound: TurnBound


class HoldDeciding:
    """What decides a hold of his for one agent in one app: the round beside the run parked at it, the decision of the
    turn that was told it, and the end of a hold in the app. It holds the spoken turn that listens at a place, which
    hears what a read of the place's window says of him."""

    def __init__(
        self,
        agent: AgentCredentials,
        app: AppTarget,
        sessions: TurnSessions,
        mind: Mind,
        clock: Clock,
        report: LoopReport,
        report_dropped: DropReporter,
    ) -> None:
        self._agent = agent
        self._app = app
        self._sessions = sessions
        self._mind = mind
        self._clock = clock
        self._report = report
        self._report_dropped = report_dropped
        self._listening: tuple[PlaceRef, HoldInbox] | None = None

    @contextmanager
    def listening(self, place: PlaceRef, inbox: HoldInbox) -> Generator[None]:
        """The spoken turn at ``place`` hears what its window says of him, until the block ends."""
        self._listening = (place, inbox)
        try:
            yield
        finally:
            self._listening = None

    def heard_at(self, place: PlaceRef, window: PlaceWindow, held: Held | None) -> bool:
        """Whether a spoken turn listens at ``place``, which then hears the window and the hold ``held`` that stands
        after it."""
        if self._listening is None or self._listening[0] != place:
            return False
        self._listening[1].hear(window, held)
        return True

    def _inbox_at(self, place: PlaceRef) -> HoldInbox | None:
        return self._listening[1] if self._listening is not None and self._listening[0] == place else None

    def hold_decided(self, place: PlaceRef, held: Held, outcome: HoldEnding) -> None:
        at = self._app.at(place)
        self._mind.hold_decided(at, held.key)
        if (inbox := self._inbox_at(place)) is not None:
            inbox.decided(self._mind.hold_standing(at))
        self._report(Event.HOLD_DECIDED, outcome.value, None, None, hold_id=held.id)

    async def decide_holds(self, voiced: Voiced, hearing: _Hearing) -> None:
        """Starts a round for each hold that may be told, until the speech is over; a hold no round took by then stands
        in the mind's record for the turn that decides it."""
        while (hold := await voiced.inbox.next_hold()) is not None:
            await self._decide_hold(voiced, hearing, hold)

    async def _decide_hold(self, voiced: Voiced, hearing: _Hearing, hold: Held) -> None:
        """One round on a backend of its own beside the run parked at the hold: his history as it stands and the
        telling of the hold, on his persona and tools, bound to its own calls. Without a decision he stops and says
        nothing."""
        admitted, speaking, inbox = voiced.admitted, voiced.speaking, voiced.inbox
        inbox.told = hold.speech
        turn = voiced.turn
        stamp = self._mind.own_act(self._app.at(admitted.place))[1]
        heard = listeners(stamp.speaker, stamp.present)
        turn_hold = TurnHold(hold, heard)
        current = TurnRecord(turn.at, turn.app, turn.place, turn.occasion, turn.aloud, self._mind.history.taken, heard)
        own: list[OwnMessage] = []
        if self._mind.went_on_to_tell(self._app.at(admitted.place)):
            own.append(WentOn())
        own.append(
            self.standing_of(
                admitted.place, hold, None if inbox.waiting is None else (inbox.waiting.name, inbox.waiting.input)
            )
        )
        round_told = told(admitted.facts.name, self._mind.present, current, voiced.held.deferred, own)
        bounds = RoundBounds(self._agent.hold_model, round_seconds(speaking.seconds_left()), ROUND_CALLS)
        tools = tuple(
            AnswerTool(each.declaration, partial(self._answer_round, voiced, hearing, turn_hold, each.declaration.name))
            for each in voiced.held.tools
        )
        answered_instead = False
        try:
            async with voiced.setup.events(voiced.call, round_told, tools, bounds) as run:
                cut_parked_run = partial(self._cut_parked_run, voiced, hearing)
                answered_instead = await voiced.answering.hear_round(run, turn_hold, cut_parked_run)
        except RelayFailed:
            raise
        except TurnStopped:
            pass
        if not answered_instead and not self._mind.was_hold_decided(self._app.at(admitted.place), hold.key):
            ended = await self.end_hold(admitted.place, voiced.record, turn_hold.held, HoldEnding.DROPPED, voiced.bound)
            if not isinstance(ended, NotDecided) or ended is NotDecided.NOT_ACTIVE:
                await self._cut_parked_run(voiced, hearing)
            if isinstance(ended, HoldEnding):
                self._report_told_hold_dropped(voiced)

    async def _answer_round(
        self,
        voiced: Voiced,
        hearing: _Hearing,
        told: TurnHold,
        name: str,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        """A call of the round: only his two decisions reach the app, for the hold he was told."""
        if name not in (CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL):
            return told_refusal(DECIDING_FIRST_TEXT)
        at = self._app.at(voiced.admitted.place)
        if self._mind.was_hold_decided(at, told.held.key):
            return told_refusal(DECIDED_TEXT)
        outcome = decision_ending(name, arguments)
        if isinstance(outcome, ToolAnswer):
            return outcome
        if outcome is HoldEnding.CONTINUED and carries_line(arguments):
            return await voiced.answering.line_decided(told, arguments, derived_from)
        if not told.take_decision():
            return told_refusal(DECISIONS_BOUND_TEXT)
        unsaid = self._unsaid_texts(at)
        ended = await self.end_hold(
            voiced.admitted.place, voiced.record, told.held, outcome, voiced.bound, derived_from
        )
        if ended is None:
            return told_refusal(APP_FAILED_TEXT)
        if isinstance(ended, NotDecided):
            return await self._not_decided(voiced.admitted.place, voiced.record, told, ended)
        if outcome is HoldEnding.CONTINUED:
            return told_answer(CONTINUED_TEXT)
        waiting = await self._cut_parked_run(voiced, hearing)
        self._report_told_hold_dropped(voiced)
        return told_answer(told_stop(unsaid, waiting))

    async def _cut_parked_run(self, voiced: Voiced, hearing: _Hearing) -> str | None:
        """The app took his stop: the turn releases no sentence from now on and the parked reply is dropped with its
        waiting call unsent; a call already sent runs to its answer, which enters his history, before the reply is
        dropped. The tool of the call that was never sent."""
        waiting = voiced.inbox.waiting
        voiced.speaking.cut()
        await voiced.inbox.calls_answered()
        hearing.cancel()
        return None if waiting is None else waiting.name

    def stop_speech(self, place: PlaceRef) -> None:
        """The unsent sentences at the place drop."""
        self._report_dropped(DropReason.STOPPED, self._mind.speech_stopped(self._app.at(place), DropReason.STOPPED))

    def _unsaid_texts(self, at: AppPlace) -> tuple[str, ...]:
        """The text of each sentence not said yet at the place, the one in flight first."""
        return tuple(each.text for each in self._mind.speech_unsaid(at))

    def _report_told_hold_dropped(self, voiced: Voiced) -> None:
        """A round for a newer hold cut the speech while no decision of the hold the turn was told was on its way or
        taken, though the app may have ended it already: the older id gets its line."""
        told = voiced.held.told
        if told is not None and told.dropped():
            self._report(Event.HOLD_DECIDED, HoldEnding.DROPPED.value, None, None, hold_id=told.held.id)

    async def _asked[Answer](
        self, record: TaskRecord, ask: Callable[[MemberSession], Awaitable[Answer]]
    ) -> Answer | CallFailure:
        """The app's answer in a session of its own, or the failure of the call, which is reported."""
        with relaying():
            answer = await self._sessions.ask_elsewhere(self._app, ask, record)
        if isinstance(answer, CallFailure):
            report_failed(self._report, self._app, answer)
        return answer

    async def end_hold(
        self,
        place: PlaceRef,
        record: TaskRecord,
        hold: Held,
        outcome: HoldEnding,
        bound: TurnBound,
        derived_from: DerivedFrom = None,
    ) -> HoldEnding | NotDecided | None:
        """Sends his decision in a session of its own, kept with whose words and views the request that yielded it held
        (none for one of the runner's own); how the hold ended, ``NotDecided`` when the app took no decision of his, or
        ``None`` when the app did not answer.

        A continue gives the unsent sentences the deciding turn's ``bound``, since a read of the window can end the hold
        in the record before the app's answer arrives, and names the changes of the talk-over he was told. A stop or a
        finish of his names them too; one of the runner's own (``DROPPED``) names none, so it acts at once. Either
        drops the unsent sentences once the app took it; until then the sender sends nothing and what waited stays. An
        app that serves no ``finish`` takes nothing, and the hold stands.
        """
        at = self._app.at(place)
        drops = outcome is not HoldEnding.CONTINUED
        told_changes = None if outcome is HoldEnding.DROPPED else hold.worded_changes
        if not drops:
            self._mind.speech_continued(at, bound.ends_at())
        keep = partial(
            keep_decision,
            self._mind,
            self._clock,
            self._app.mcp_url,
            place,
            hold.id,
            outcome,
            told_changes,
            derived_from=derived_from,
            stamp=self._mind.own_act(at)[1],
        )
        with dropping(self._mind, at, self._inbox_at(place)) if drops else nullcontext():
            with unanswered_kept(keep):
                answer = await self._asked(
                    record, lambda session: _decision_sent(session, place, hold, outcome, told_changes)
                )
            if isinstance(answer, CallFailure):
                keep(hold_answer(answer, cancelling=task_is_being_cancelled()))
                return None
            ended = hold_ended_as(outcome, answer)
            keep(hold_answer(ended, cancelling=False))
            self._apply_ending(place, hold, ended, drops=drops)
            return ended

    def _apply_ending(self, place: PlaceRef, hold: Held, ended: HoldEnding | NotDecided, *, drops: bool) -> None:
        """What the app's answer to a decision does at the place: the hold is decided if the app took it, and what
        waited drops if the decision drops it, or if he is not active there, whatever he decided."""
        if ended is NotDecided.NOT_ACTIVE or (drops and isinstance(ended, HoldEnding)):
            self.stop_speech(place)
        if isinstance(ended, HoldEnding):
            self.hold_decided(place, hold, ended)

    def standing_of(self, place: PlaceRef, held: Held, waiting: tuple[str, JsonObject] | None = None) -> HoldStanding:
        """The telling of the hold: what was said over him, the place the app states for it, his unsaid sentences and
        the call of his that waits. The words told are noted, so that a line of theirs that repeats them says nothing
        new."""
        at = self._app.at(place)
        self._mind.talk_told(at, held.speech)
        unsaid = self._unsaid_texts(at)
        return HoldStanding(held.id, held.place, unsaid, tuple(map(held_part, held.speech)), waiting)

    async def retold(self, place: PlaceRef, record: TaskRecord, told: TurnHold) -> ToolAnswer:
        """The app took no decision of his because people said more over him than he was told: the result tells what
        was said since, in the shape of a call held back, and the hold stands told that. He decides again."""
        window = await self._asked(record, lambda session: session.read_place(place))
        if isinstance(window, CallFailure) or window is None:
            return told_refusal(APP_FAILED_TEXT)
        stated = hold_stated(window, told.held)
        if stated is None or stated.key != told.held.key:
            told.outcome = NotDecided.GONE
            return told_answer(GONE_TEXT)
        said = untold_words(stated.speech, told.held.speech)
        told.held = stated
        self._mind.talk_told(self._app.at(place), stated.speech)
        if (inbox := self._inbox_at(place)) is not None:
            inbox.told = stated.speech
        return words_over_him(said)

    async def _not_decided(self, place: PlaceRef, record: TaskRecord, told: TurnHold, why: NotDecided) -> ToolAnswer:
        """The result of a decision the app took none of: what was said since when it was told too few changes, that the
        hold is gone otherwise, which leaves what waited and the parked run as they were unless he is not active."""
        if why is NotDecided.STALE:
            return await self.retold(place, record, told)
        if why is NotDecided.NOT_SERVED:
            return told_refusal(NOT_SERVED_TEXT)
        told.outcome = why
        return told_answer(GONE_TEXT)

    async def stop_undecided(self, session: MemberSession, place: PlaceRef, held: Held) -> None:
        """The runner's own stop of a hold whose turn ended without deciding it, in the loop's session: it names no
        changes, so it acts at once, and drops the unsent sentences once the app took it."""
        keep = partial(
            keep_decision,
            self._mind,
            self._clock,
            self._app.mcp_url,
            place,
            held.id,
            HoldEnding.DROPPED,
            None,
            stamp=self._mind.own_act(self._app.at(place))[1],
        )
        with dropping(self._mind, self._app.at(place), None):
            with unanswered_kept(keep):
                answer = await session.stop_speaking(place, held.id)
            ended = hold_ended_as(HoldEnding.DROPPED, answer)
            keep(hold_answer(ended, cancelling=False))
            self._apply_ending(place, held, ended, drops=True)

    async def decide_told(
        self,
        place: PlaceRef,
        record: TaskRecord,
        deciding: TurnHold,
        answering: Answering | None,
        bound: TurnBound,
        name: str,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        """His decision of the hold the turn was told, sent to the app with the standing id; a second one is refused."""
        if not deciding.pending:
            return told_refusal(DECIDED_TEXT)
        outcome = decision_ending(name, arguments)
        if isinstance(outcome, ToolAnswer):
            return outcome
        if outcome is HoldEnding.CONTINUED and carries_line(arguments):
            if answering is None:
                return told_refusal(_NO_SPEECH_FOR_LINE_TEXT)
            return await answering.line_decided(deciding, arguments, derived_from)
        if not deciding.take_decision():
            return told_refusal(DECISIONS_BOUND_TEXT)
        unsaid = self._unsaid_texts(self._app.at(place))
        sending = self.end_hold(place, record, deciding.held, outcome, bound, derived_from)
        ended = await deciding.on_its_way(outcome, sending)
        if ended is None:
            return told_refusal(APP_FAILED_TEXT)
        if isinstance(ended, NotDecided):
            return await self._not_decided(place, record, deciding, ended)
        deciding.outcome = ended
        told = CONTINUED_TEXT if outcome is HoldEnding.CONTINUED else told_stop(unsaid, None)
        return told_answer(told)
