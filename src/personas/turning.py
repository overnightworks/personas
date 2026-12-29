"""What one turn of an agent in an app does: the tools held, the sessions its requests run on and how the turn ends."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from functools import partial
from typing import TYPE_CHECKING, Final

from agents.backend import TurnStopped
from agents.floor import HoldEnding
from agents.member_outcomes import CallFailure, leaves_of
from agents.skills import Skill
from agents.tools import ToolDeclaration, ToolOutcome
from agents.turn import RejectionCode
from agents.turn_events import FinalEvent, ToolCallEvent, ToolResultEvent
from logline import StepTimer

from personas.circles import listeners, narrowed
from personas.decision import (
    LOAD_TOOLS_CALLS,
    LOAD_TOOLS_TOOL,
    READ_SKILL_CALLS,
    AppPlace,
    app_reached,
    turn_call_bound,
    view_rests,
)
from personas.entries import ActDone, OwnMessage, Room, TurnRecord, Waiting, WentOn
from personas.failures import known, raise_if_cancelled, task_is_being_cancelled, until_ended, within_call_time
from personas.held_tools import (
    NO_ACTIVE_PLACE_TEXT,
    Calls,
    HeldTools,
    HoldBack,
    ToolLoads,
    TurnOffer,
    ViewEnding,
    any_answer,
    loaded_something,
)
from personas.holds import (
    APP_FAILED_TEXT,
    DECIDING_FIRST_TEXT,
    DECISION_DECLARATIONS,
    HoldDeciding,
    HoldInbox,
    TurnHold,
    Voiced,
    close_when_over,
    decision_calls,
)
from personas.lookups import Lookups
from personas.model_gate import TurnCall
from personas.outcomes import act_outcome
from personas.present import (
    APART_TEXT,
    LOAD_TOOLS_DECLARATION,
    NO_SUCH_SKILL_TEXT,
    READ_SKILL_DECLARATION,
    WRITTEN_TURN_TEXT,
    AnswerTool,
    ListedSkill,
    ToolAnswer,
    answer_of,
    listed_skill_named,
    loaded_by,
    skill_text,
    told,
    told_answer,
    told_refusal,
)
from personas.recall import RECALL_DECLARATION
from personas.reporting import LOG, LoopReport, TurnTally, agent_app_fields, report_failed, stepping
from personas.sizing import Sizing
from personas.skill_reads import SkillReads
from personas.speech import Telling
from personas.task_record import (
    RelayFailed,
    TaskRecord,
    ending_loud_when_cancelled,
    ending_with_recorded_defect,
    failure_held_by,
    failures_leaving_with,
    relaying,
)
from personas.tool_lists import Listed, ToolLists
from personas.turn_bound import TurnBound
from personas.turn_sessions import TurnSessions
from personas.voice import DropReporter, Voicing

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Iterable, Mapping

    from agents.backend import TurnEvent
    from agents.mcp_client import MemberSession
    from agents.member import Parties, PlaceRef, PlaceWindow
    from agents.turn import FailureCode, JsonObject, Principal

    from personas.admission import Admitted
    from personas.app_session import SessionOpener
    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget
    from personas.entries import ActOutcome, DerivedFrom
    from personas.mind import Mind
    from personas.model_gate import AgentGate, ModelRun
    from personas.present import AppSkill, Told
    from personas.remembering import Remembering
    from personas.tokens import AgentTokens
    from personas.tool_lists import AskedList, KeptLists
    from personas.voice import Answering

_CALL_BOUND_TEXT: Final = "this app takes no more calls in this turn"
_SKILLS_SPENT_TEXT: Final = "no more skills can be read in this turn"
_SKILL_REFUSED_TEXT: Final = "this skill cannot be read"
_SKILL_TOO_LARGE_TEXT: Final = "this skill is too large to read"


def _ending_at_view(ending: ViewEnding | None, tools: Iterable[AnswerTool]) -> list[AnswerTool]:
    """The tools of a turn a view woke, each asking the turn to end after its round once the answer enters his history
    and the view rests; those of any other turn as they are. A load that found nothing waiting enters nothing."""
    if ending is None:
        return list(tools)
    return [
        ending.wrapping(each, loaded_something if each.declaration.name == LOAD_TOOLS_TOOL else any_answer)
        for each in tools
    ]


async def _final_event_of(events: AsyncIterator[TurnEvent], tally: TurnTally) -> FinalEvent | None:
    """Reads the turn's events to their end, counting its tool calls, and returns its final event, if it had one. A
    final event straight after a call's answer ends a turn that asked for it; every other turn's final round has text
    (TURNS-26)."""
    final = None
    previous = None
    async for event in events:
        if isinstance(event, ToolCallEvent):
            tally.tool_call_count += 1
        elif isinstance(event, FinalEvent):
            final = event
            tally.ended_at_view = isinstance(previous, ToolResultEvent)
        previous = event
    return final


class Turning:
    """Runs the turns of one agent in one app, each over the loop's session, holding the tools of every app in the
    configuration's order, joined or not, except an app its loop parks or mind holds back, after the lookup when
    ``[memory]`` is set.

    It holds no state across turns beyond what it records into the agent's mind, each relayed call that passed its
    app's bound, once its request ended, and each tools-only app the realm refuses the agent, which no turn holds
    until its retry is due, and beyond the agent's kept lists: of each other app a turn holds the list kept from before
    and asks the app again for the next turn, in a task of its own in the loop's serving group. A call is held back,
    once per turn, when a line not his own arrived in his history since the turn's admission: it is not sent and the
    model is told all that arrived. The tokens are the agent's, which his loops and turns share, and the reports are
    the loop's, handed over as callables. A lookup reads the memory through the loop's ``Remembering``, takes nothing
    into the agent's history and is never held back.
    """

    def __init__(
        self,
        agent: AgentCredentials,
        app: AppTarget,
        apps: tuple[AppTarget, ...],
        tokens: AgentTokens,
        open_session: SessionOpener,
        mind: Mind,
        clock: Clock,
        report: LoopReport,
        report_pause: Callable[[float, str], None],
        report_tools_left_out: Callable[[AppTarget, int], None],
        report_dropped: DropReporter,
        remembering: Remembering,
        kept_lists: KeptLists,
    ) -> None:
        self._agent = agent
        self._app = app
        self._apps = tuple(each for each in apps if each.binds_tools)
        self._app_at = {each.mcp_url: each for each in self._apps}
        self._sessions = TurnSessions(clock, agent, tokens, open_session)
        self._skills = SkillReads(agent, app, self._app_at, self._sessions, mind, clock, report)
        self._lists = ToolLists(agent, app, self._apps, self._sessions, mind, clock, report, kept_lists)
        self._kept_lists = kept_lists
        self._serving: asyncio.TaskGroup | None = None
        self._mind = mind
        self._clock = clock
        self._report = report
        self._report_pause = report_pause
        self._report_tools_left_out = report_tools_left_out
        self._report_dropped = report_dropped
        self._voicing = Voicing(self._sessions, app, report, clock, mind, report_dropped)
        self._left_out_reported: set[str] = set()
        self._remembering = remembering
        self._lookups = Lookups(agent, app, mind, clock, remembering)
        self._holds = HoldDeciding(agent, app, self._sessions, mind, clock, report, report_dropped)
        self._aloud_at: PlaceRef | None = None
        self._calls_in_flight = 0
        self._at_safe_point: Callable[[], None] | None = None

    def at_safe_point(self, act: Callable[[], None]) -> None:
        """Runs ``act``, which ends the turn, now when no call it relayed is in flight, else once the last one has
        answered or ended and entered the agent's history, before the call's result goes back to the model."""
        if self._calls_in_flight:
            self._at_safe_point = act
        else:
            act()

    async def take(
        self,
        session: MemberSession,
        setup: AgentGate,
        admitted: Admitted,
        record: TaskRecord,
        tally: TurnTally,
        gate: Callable[[], Awaitable[None]],
    ) -> None:
        """Runs one turn once its ``gate`` is passed; whatever way it ends, a defect a request of it met ends the
        runner loud. The turn lists the tools of its apps beside the gate, since a listing is a read.

        A session whose close cuts a request short can lose the defect from what leaves, so the turn's record
        joins it. A cancelled turn ends as the cancellation unless a defect was met or nobody cancelled it.
        """
        self._aloud_at = admitted.place if admitted.aloud else None
        try:
            await ending_loud_when_cancelled(
                ending_with_recorded_defect(self._judge_turn(session, setup, admitted, record, tally, gate), record),
                record.loud_end,
            )
        finally:
            self._aloud_at = None
            self._at_safe_point = None
            if admitted.aloud and not tally.answered:
                at = self._app.at(admitted.place)
                self._report_dropped(self._mind.drop_reason_at_end(), self._mind.unsent_dropped(at))

    @asynccontextmanager
    async def _listing_beside(
        self, session: MemberSession, record: TaskRecord
    ) -> AsyncGenerator[asyncio.Task[tuple[Listed, ...]]]:
        """Lists the tools and skills of the apps in a task beside the block, which awaits it where it needs them, and
        asks each app whose kept list the turn holds again, for the next turn.

        The listing is a task of its own, not in a group with the gate, so a listing that fails never cuts the gate
        and its failure ends the turn after the thinking. A turn that ends before it awaited the listing cancels it,
        and a defect the listing met joins the turn's record. The askings belong to the serving group, which outlives
        the turn: the turn's end cancels them and waits for none. Nothing is awaited before they are started, so no
        drop falls between reading a kept list and replacing its entry, and a turn cancelled before it began starts
        none.
        """
        kept = self._lists.kept_elsewhere()
        serving = known(self._serving, "a turn runs on a session, which begins with new_session")
        askings = [serving.create_task(self._ask_again(self._app_at[url], self._kept_lists.asked(url))) for url in kept]
        listing = asyncio.create_task(self._lists.listed(session, record, kept))
        try:
            yield listing
        finally:
            for asking in askings:
                asking.cancel()
            listing.cancel()
            try:
                await until_ended(listing)
            finally:
                if not listing.cancelled() and isinstance(error := listing.exception(), Exception):
                    record.note(error)

    async def _ask_again(self, app: AppTarget, asked: AskedList) -> None:
        """One asking beside a turn; a defect it met ends the runner loud, also when the turn's end cuts it."""
        record = TaskRecord()
        await ending_loud_when_cancelled(
            ending_with_recorded_defect(self._lists.ask_again(app, asked, record), record), record.loud_end
        )

    async def _judge_turn(
        self,
        session: MemberSession,
        setup: AgentGate,
        admitted: Admitted,
        record: TaskRecord,
        tally: TurnTally,
        gate: Callable[[], Awaitable[None]],
    ) -> None:
        """Runs one turn over the loop's session.

        A turn the gateway ends short is told to the tally unless a defect was met; a failed relayed call and any other
        error go to the group. Every error of a cancelled turn ends as the cancellation.
        """
        sizing = Sizing()
        try:
            await self._run_turn(session, setup, admitted, record, sizing, tally, gate)
        except Exception as error:
            raise_if_cancelled()
            leaves = list(leaves_of(error))
            relay_stop = next((leaf for leaf in leaves if isinstance(leaf, RelayFailed)), None)
            stopped = relay_stop or next((leaf for leaf in leaves if isinstance(leaf, TurnStopped)), None)
            if stopped is None:
                raise
            # The stop only carries the failure out of the backend; the failure goes to the group, never the stop.
            held = failure_held_by(stopped)
            if held is None and record.defect is None:
                tally.stop_code = stopped.code.value
                self._leave_unanswered(stopped.code, admitted)
            # What left the session beside the stop (a late answer, the failure another stop holds) still goes to the
            # group, to be judged there.
            rest = failures_leaving_with(held, (leaf for leaf in leaves if leaf is not stopped))
            if len(rest) == 1:
                raise rest[0] from None
            if rest:
                raise BaseExceptionGroup("the turn's session failed", rest) from None
        finally:
            tally.sizes = sizing.sizes()

    def _leave_unanswered(self, code: RejectionCode | FailureCode, admitted: Admitted) -> None:
        """A turn that ended without an answer leaves his mind a pause that holds every turn of his, so the lines that
        arrive meanwhile are taken into his history and make one turn after it, with the turn's own place, due again
        from the pause's end. The pause is the mind's, so it outlives this task."""
        now = self._clock.now()
        seconds = self._mind.unanswered(budget_spent=code is RejectionCode.BUDGET_SPENT, now=now)
        self._report_pause(seconds, code.value)
        self._mind.due_again(self._app.at(admitted.place), admitted.occasion, now + seconds)

    async def _run_turn(
        self,
        session: MemberSession,
        setup: AgentGate,
        admitted: Admitted,
        record: TaskRecord,
        sizing: Sizing,
        tally: TurnTally,
        gate: Callable[[], Awaitable[None]],
    ) -> None:
        async with self._listing_beside(session, record) as listing:
            await gate()
            with stepping(
                StepTimer("turn_setup.ended", LOG, **agent_app_fields(self._agent.client_id, self._app.mcp_url))
            ) as hand_off:
                lists = await listing
                _, stamp = self._mind.own_act(self._app.at(admitted.place))
                turn = TurnRecord(
                    admitted.at,
                    self._app.mcp_url,
                    admitted.place,
                    admitted.occasion,
                    aloud=admitted.aloud,
                    through=admitted.history.taken,
                    listeners=listeners(stamp.speaker, stamp.present),
                )
                offered = TurnOffer.of(self._apps, lists, self._tools_left_out)
                audience = narrowed(stamp, turn.listeners).audience
                own: list[OwnMessage] = [*await self._skills.block(session, admitted, offered, audience, record)]
                if admitted.went_on:
                    own.append(WentOn())
                if admitted.held is not None:
                    own.append(self._holds.standing_of(admitted.place, admitted.held))
                request_told = told(admitted.facts.name, admitted.present, turn, offered.deferred, own)
                sizing.own_span_told(request_told)
                bound = TurnBound(self._clock, setup.max_duration_seconds)
                try:
                    await self._run_session_body(
                        setup, admitted, turn, request_told, session, record, sizing, tally, hand_off, bound, offered
                    )
                except Exception as error:
                    record.note(error)
                    raise
                finally:
                    bound.close()

    async def _run_session_body(
        self,
        setup: AgentGate,
        admitted: Admitted,
        turn: TurnRecord,
        told: Told,
        session: MemberSession,
        record: TaskRecord,
        sizing: Sizing,
        tally: TurnTally,
        hand_off: StepTimer,
        bound: TurnBound,
        offered: TurnOffer,
    ) -> None:
        raise_if_cancelled()
        deciding = None if admitted.held is None else TurnHold(admitted.held, turn.listeners)
        inbox = self._inbox_of(admitted) if admitted.aloud else None
        place = admitted.place
        speaking, answering = (None, None)
        if inbox is not None:
            speaking, answering = self._voicing.speaking(
                place,
                record,
                tally,
                bound,
                inbox,
                deciding,
                turn.listeners,
                partial(self._holds.hold_decided, place),
                lambda hold: self._holds.end_hold(place, record, hold, HoldEnding.DROPPED, bound),
                partial(self._holds.retold, place, record),
                partial(self._holds.stop_speech, place),
            )
        hold = HoldBack(
            admitted.history,
            inbox,
            turn.listeners,
            deciding,
            went_on_to_tell=partial(self._mind.went_on_to_tell, self._app.at(admitted.place)),
        )
        held = self._hold_tools(session, record, admitted, bound, offered, told, hold, answering)
        call = self._call_of(admitted, held, offered.skills)
        sizing.request_built(held.declarations, held.deferred_names, told)
        async with setup.events(call, told, tuple(sizing.measuring(each) for each in held.tools)) as run:
            hand_off.end()
            cut = False
            if inbox is not None and speaking is not None and answering is not None:
                voiced = Voiced(setup, admitted, turn, call, held, speaking, answering, record, inbox, bound)
                final = await self._speak_along(voiced, run, tally)
                cut = speaking.was_cut
            else:
                final = await _final_event_of(run.events, tally)
        if final is not None or cut:
            tally.answered = True
            tally.usage = None if final is None else final.usage
            self._mind.answered(turn)

    def _call_of(self, admitted: Admitted, held: HeldTools, skills: Mapping[str, ListedSkill]) -> TurnCall:
        return TurnCall(
            principal=admitted.facts.principal,
            groups=admitted.groups,
            skills=skills,
            declarations=held.declarations,
            deferred=held.deferred_names,
            max_tool_calls=held.max_tool_calls,
            one_call_per_reply=admitted.aloud,
            model=self._agent.hold_model if admitted.held else None,
        )

    async def _speak_along(self, voiced: Voiced, run: ModelRun, tally: TurnTally) -> FinalEvent | None:
        """Reads the turn's events while each hold of his is decided beside them; the sentences they release go to the
        mind's record, whose place's sender sends them after the turn too.

        A call is relayed when the events are asked for again, at once unless a hold stands, whatever of his plays. The
        turn ends once its events have. The final event, if the turn had one, is returned; his stop ends the turn
        without one.
        """
        with self._holds.listening(voiced.admitted.place, voiced.inbox):
            async with asyncio.TaskGroup() as group:
                hearing = group.create_task(self._hear_events(run, voiced, tally))
                group.create_task(self._holds.decide_holds(voiced, hearing))
                group.create_task(close_when_over(voiced.inbox, hearing))
        return None if hearing.cancelled() else hearing.result()

    async def _hear_events(self, run: ModelRun, voiced: Voiced, tally: TurnTally) -> FinalEvent | None:
        speaking = voiced.speaking
        held = voiced.held
        final = None
        async for event in run.events:
            if answer := speaking.hear(event, lambda: run.derived_from):
                await voiced.answering.instead_told(answer, run.derived_from)
            if isinstance(event, ToolCallEvent):
                tally.tool_call_count += 1
                voiced.inbox.waiting = event
                if not held.deciding_first:
                    await voiced.inbox.until_none_stands(voiced.bound)
                voiced.inbox.waiting = None
            elif isinstance(event, FinalEvent):
                final = event
        if held.deciding_first:
            speaking.cut()
        return final

    async def hold(self, session: MemberSession, place: PlaceRef, window: PlaceWindow) -> bool:
        """What a read of the place's window says of him. The hold it states stands in the mind's record of the place.
        The spoken turn at the place hears it; with none there, a hold that may be told makes the place due, and a hold
        whose turn ended without deciding it is stopped with its id, the loop's session taking the call, and the unsent
        sentences at the place drop. Whether the hold made the place due."""
        at = self._app.at(place)
        held = self._mind.hold_read(at, window, self._clock.now())
        if self._holds.heard_at(place, window, held) or held is None or self._aloud_at == place:
            return False
        if held.telling is Telling.UNDECIDED:
            await self._sessions.renew(self._app)
            await self._holds.stop_undecided(session, place, held)
        elif self._mind.hold_makes_due(at):
            return self._mind.due_without_a_line(at, window.generation, self._clock.now())
        return False

    def _view_ending(self, session: MemberSession, admitted: Admitted, hold: HoldBack) -> ViewEnding | None:
        """What asks a turn a view woke to end after its round; none for any other turn."""
        if not isinstance(admitted.occasion, Waiting):
            return None
        return ViewEnding(hold, partial(self._view_rests, session, admitted.place))

    async def _view_rests(self, session: MemberSession, place: PlaceRef) -> bool:
        """Whether the table no longer waits for him, read now on the loop's session as the step ``view_read.ended``
        within the app's call time. A read that fails or times out is no end: the turn goes on and the step says why."""
        timer = StepTimer("view_read.ended", LOG, **agent_app_fields(self._agent.client_id, self._app.mcp_url))
        try:
            with stepping(timer, turn_goes_on=True):
                async with within_call_time(self._clock.timeout, self._app.call_seconds):
                    await self._sessions.renew(self._app)
                    view = await session.read_view(place)
        except CallFailure:
            return False
        return view_rests(view)

    def _hold_tools(
        self,
        session: MemberSession,
        record: TaskRecord,
        admitted: Admitted,
        bound: TurnBound,
        offered: TurnOffer,
        told: Told,
        hold: HoldBack,
        answering: Answering | None,
    ) -> HeldTools:
        """The lookup when the configuration has a memory, the skills' ``read_skill`` and ``load_tools``, then the tools
        the apps offer, in the configuration's order, each app counting its own calls; those ``offered`` defers are
        sent without their definition until a load of the turn or a round ``told`` loads them.

        Another app whose listing fails, and the place's own app when it does not answer within its call time, is left
        out and reported, and the turn holds the rest.
        """
        deciding = hold.told
        skills, deferred = offered.skills, offered.deferred
        lookups: list[AnswerTool] = []
        tools: list[AnswerTool] = []
        bounds: list[int] = []
        memory = self._remembering.memory
        if memory is not None:
            lookup = memory.lookup
            lookups.append(
                AnswerTool(RECALL_DECLARATION, partial(self._lookups.look, memory, Calls(lookup.calls), admitted, hold))
            )
            bounds.append(lookup.calls)
        app_calls = {app.mcp_url: Calls(limit) for app in self._apps if (limit := app.max_tool_calls) is not None}
        at = self._app.at(admitted.place)
        reading = partial(self._read_skill, skills, app_calls, session, Calls(READ_SKILL_CALLS), hold, record, at)
        loads = ToolLoads(
            skills,
            deferred,
            set(loaded_by(told.messages)),
            Calls(LOAD_TOOLS_CALLS),
            hold,
            self._reached,
            partial(self._enter_load, at, hold.listeners),
        )
        tools.extend((AnswerTool(READ_SKILL_DECLARATION, reading), AnswerTool(LOAD_TOOLS_DECLARATION, loads.load)))
        bounds.extend((READ_SKILL_CALLS, LOAD_TOOLS_CALLS))
        for offer in offered.offers:
            if offer.declarations:
                calls = app_calls[offer.app]
                app = self._app_at[offer.app]
                tools.extend(self._hand_tools(app, session, offer.declarations, calls, hold, record, at))
                bounds.append(calls.bound)
        tools.extend(self._decision_tools(admitted, record, bound, deciding, answering))
        bounds.append(decision_calls(deciding))
        ending = self._view_ending(session, admitted, hold)
        return HeldTools(
            (*lookups, *_ending_at_view(ending, tools)), turn_call_bound(bounds), deferred, hold.inbox, deciding
        )

    def _decision_tools(
        self,
        admitted: Admitted,
        record: TaskRecord,
        bound: TurnBound,
        deciding: TurnHold | None,
        answering: Answering | None,
    ) -> list[AnswerTool]:
        """The decision tools: decided at the hold when one stands, else answered apart."""
        if deciding is not None:
            return [
                AnswerTool(
                    each,
                    partial(self._holds.decide_told, admitted.place, record, deciding, answering, bound, each.name),
                )
                for each in DECISION_DECLARATIONS
            ]
        apart = partial(self._answered_apart, APART_TEXT if admitted.aloud else WRITTEN_TURN_TEXT)
        return [AnswerTool(each, apart) for each in DECISION_DECLARATIONS]

    def _reached(self, app: str) -> bool:
        """Whether a call of the turn may reach ``app`` now, from his standing as its loop last read it."""
        own, listens = app == self._app.mcp_url, self._app_at[app].listens
        return app_reached(own=own, listens=listens, holds_place=self._mind.holds_place(app))

    def _enter_load(
        self,
        at: AppPlace,
        listeners: Parties | None,
        app: str,
        skill: str,
        tools: tuple[str, ...],
        derived_from: DerivedFrom,
    ) -> None:
        stamp = narrowed(self._mind.own_act(at)[1], listeners)
        self._mind.tools_loaded(stamp, app, skill, tools, self._clock.wall(), derived_from)

    def _inbox_of(self, admitted: Admitted) -> HoldInbox:
        """What the spoken turn hears of a hold: the one that stands in the record, told at the turn's start or not."""
        if admitted.held is not None:
            return HoldInbox(admitted.held, told=True)
        return HoldInbox(self._mind.hold_standing(self._app.at(admitted.place)))

    def _hand_tools(
        self,
        app: AppTarget,
        session: MemberSession,
        offered: tuple[ToolDeclaration, ...],
        calls: Calls,
        hold: HoldBack,
        record: TaskRecord,
        at: AppPlace,
    ) -> list[AnswerTool]:
        """The tools of ``app`` the turn at ``at`` holds; each call is kept with the room of that place."""
        if app.mcp_url == self._app.mcp_url:
            return [AnswerTool(each, partial(self._relay, session, each.name, calls, hold, at)) for each in offered]
        return [
            AnswerTool(each, partial(self._relay_elsewhere, app, each.name, calls, hold, record, at))
            for each in offered
        ]

    def _tools_left_out(self, app: AppTarget, count: int) -> None:
        """Reports an app's names left out for an earlier app's, once until the loop's session ends."""
        if count and app.mcp_url not in self._left_out_reported:
            self._left_out_reported.add(app.mcp_url)
            self._report_tools_left_out(app, count)

    def new_session(self, serving: asyncio.TaskGroup) -> None:
        """The loop's app session starts, with the task group that serves it: a name left out is reported again."""
        self._serving = serving
        self._left_out_reported.clear()

    async def _read_skill(
        self,
        skills: Mapping[str, ListedSkill],
        app_calls: Mapping[str, Calls],
        session: MemberSession,
        calls: Calls,
        hold: HoldBack,
        record: TaskRecord,
        at: AppPlace,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        """Reads a skill this turn listed and enters it into his history, so the next turn tells it as a round. It is
        never held back by what arrived, only by a hold he has not decided; its result tells that he went on as a call's
        does. A skill an app refuses, a name no line holds and a body past a result's bound answer an error and enter
        nothing; a read that fails is a failed call to its app."""
        if hold.deciding_first:
            return told_refusal(DECIDING_FIRST_TEXT)
        if not calls.take():
            return told_refusal(_SKILLS_SPENT_TEXT)
        listed = listed_skill_named(skills, arguments)
        if listed is None:
            return told_refusal(NO_SUCH_SKILL_TEXT)
        app = self._app_at[listed.app]
        stamp = narrowed(self._mind.own_act(at)[1], hold.listeners)
        read = await self._skill_read(app, listed.skill, app_calls[listed.app], session, hold, record)
        if isinstance(read, ToolAnswer):
            return hold.telling_went_on(read)
        if self._skills.entered(stamp, app.mcp_url, read, derived_from) is None:
            return hold.telling_went_on(told_refusal(_SKILL_TOO_LARGE_TEXT))
        return hold.telling_went_on(told_answer(skill_text(read.body)))

    async def _skill_read(
        self,
        app: AppTarget,
        skill: AppSkill,
        app_calls: Calls,
        session: MemberSession,
        hold: HoldBack,
        record: TaskRecord,
    ) -> Skill | ToolAnswer:
        """The skill, read from its app unless it is the app's implicit skill, whose body its listing kept; or the
        result of a read that failed or was refused."""
        if isinstance(skill, Skill):
            return skill
        if app.mcp_url == self._app.mcp_url:
            answer = await _sent(hold, self._skills.own(session, skill.uri))
        else:
            answer = await self._asked_elsewhere(
                app,
                app_calls,
                hold,
                partial(self._skills.elsewhere, app, skill.uri, record),
            )
            if isinstance(answer, ToolAnswer):
                return answer
        return self._skills.skill_of(app, answer) or told_refusal(_SKILL_REFUSED_TEXT)

    async def _answered_apart(
        self, text: str, _principal: Principal, _arguments: JsonObject, _derived_from: DerivedFrom
    ) -> ToolAnswer:
        return told_refusal(text)

    async def _relay(
        self,
        session: MemberSession,
        name: str,
        calls: Calls,
        hold: HoldBack,
        at: AppPlace,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        if (held := hold.not_sent(self._mind.history)) is not None:
            return held
        if not calls.take():
            return told_refusal(_CALL_BOUND_TEXT)
        sent, acts = await _sent(
            hold,
            self._recorded_as_act(
                self._app, at, name, arguments, derived_from, hold.listeners, self._invoke(session, name, arguments)
            ),
        )
        return hold.telling_went_on(answer_of(sent, acts))

    async def _invoke(self, session: MemberSession, name: str, arguments: JsonObject) -> ToolOutcome:
        await self._sessions.renew(self._app)
        return await session.invoke(name, arguments)

    async def _relay_elsewhere(
        self,
        app: AppTarget,
        name: str,
        calls: Calls,
        hold: HoldBack,
        record: TaskRecord,
        at: AppPlace,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        if (held := hold.not_sent(self._mind.history)) is not None:
            return held
        if not calls.take():
            return told_refusal(_CALL_BOUND_TEXT)
        if not self._reached(app.mcp_url):
            return told_refusal(NO_ACTIVE_PLACE_TEXT)
        answer = await self._asked_elsewhere(
            app,
            calls,
            hold,
            partial(self._relayed_elsewhere, app, at, name, arguments, derived_from, hold.listeners, record),
        )
        return hold.telling_went_on(answer)

    async def _relayed_elsewhere(
        self,
        app: AppTarget,
        at: AppPlace,
        name: str,
        arguments: JsonObject,
        derived_from: DerivedFrom,
        listeners: Parties | None,
        record: TaskRecord,
    ) -> ToolAnswer | CallFailure:
        """What the app answers a call to it from another app's turn, as the model is shown it, or its failure."""
        answer, acts = await self._recorded_as_act(
            app,
            at,
            name,
            arguments,
            derived_from,
            listeners,
            self._sessions.ask_elsewhere(app, lambda session: session.invoke(name, arguments), record),
        )
        return answer if isinstance(answer, CallFailure) else answer_of(answer, acts)

    async def _asked_elsewhere[Answer](
        self, app: AppTarget, calls: Calls, hold: HoldBack, asking: Callable[[], Awaitable[Answer | CallFailure]]
    ) -> Answer | ToolAnswer:
        """What a call to another app answers, or the error result of a call it refuses or that failed. An app whose
        calls are closed is sent nothing; a failed call closes them for the rest of the turn."""
        if calls.closed:
            return told_refusal(_CALL_BOUND_TEXT)
        answer = await _sent(hold, asking())
        if isinstance(answer, CallFailure):
            calls.close()
            report_failed(self._report, app, answer)
            return told_refusal(APP_FAILED_TEXT)
        return answer

    async def _recorded_as_act[Answer: ToolOutcome | CallFailure](
        self,
        app: AppTarget,
        at: AppPlace,
        name: str,
        arguments: JsonObject,
        derived_from: DerivedFrom,
        listeners: Parties | None,
        request: Awaitable[Answer],
    ) -> tuple[Answer, tuple[ActDone, ...]]:
        """Awaits the request of a relayed call and records it as an act of the agent however it ends, made in the room
        of the turn's place ``at`` as it stood when the call went out, its audience none but those of the turn's
        ``listeners``; with the answer, the act it recorded, which the answer shows the model."""
        self._calls_in_flight += 1
        generation, sent = self._mind.own_act(at)
        stamp = narrowed(sent, listeners)

        def act_for(outcome: ActOutcome) -> ActDone:
            room = Room(at.app, at.place, generation)
            return ActDone(app.mcp_url, name, arguments, outcome, self._clock.wall(), room, derived_from, stamp)

        try:
            answer = await request
        except BaseException as error:
            self._ended(act_for, error)
            raise
        return answer, (() if (done := self._ended(act_for, answer)) is None else (done,))

    def _ended(self, act: Callable[[ActOutcome], ActDone], ended: ToolOutcome | BaseException) -> ActDone | None:
        """Records the act a call made however its request ended, and asks whether the turn is being cancelled once the
        request and every scope inside it have exited."""
        try:
            outcome = act_outcome(ended, cancelling=task_is_being_cancelled())
            if outcome is None:
                return None
            done = act(outcome)
            self._mind.take((done,))
            return done
        finally:
            self._calls_in_flight -= 1
            if not self._calls_in_flight and (at_safe_point := self._at_safe_point) is not None:
                self._at_safe_point = None
                at_safe_point()
                if not isinstance(ended, BaseException):
                    # The cancellation reaches the turn at its next suspension, which can come after the model's next
                    # request went out; the answer of the call does not go back to the model.
                    raise_if_cancelled()


async def _sent[Answer](hold: HoldBack, sending: Awaitable[Answer]) -> Answer:
    """What a call on its way to its app answers while the hold knows it is sent; a failure of it ends the turn as the
    loop's own."""
    with relaying(), hold.sending():
        return await sending
