"""What an agent's turns at the places of one app do, stated to the app in order."""

from __future__ import annotations

import asyncio
import contextvars
from dataclasses import dataclass
from typing import TYPE_CHECKING, NoReturn

from agents.member import SetTurnStateArguments
from agents.member_outcomes import CallFailure
from agents.turn import StopOutcome

from personas.decision import (
    answers_unknown_tool,
    sync_seat_ends,
    turn_end_state,
)
from personas.entries import UNSTAMPED, TurnStateStated, Unanswered
from personas.failures import (
    NETWORK_FAILURE_CODE,
    failure_reason,
    task_is_being_cancelled,
    until_ended,
    within_call_time,
)
from personas.outcomes import unanswered_by
from personas.reporting import Event

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Coroutine

    from agents.mcp_client import MemberSession
    from agents.member import PlaceRef, SetTurnStateRefusal, Standing

    from personas.clock import Clock
    from personas.config import AppTarget
    from personas.decision import TurnEnding
    from personas.entries import Stamp
    from personas.mind import Mind


@dataclass(frozen=True)
class _Queued:
    """A statement with the context it was made in, so it carries the trace of its turn, and the future that is done
    once it went out."""

    statement: SetTurnStateArguments
    context: contextvars.Context
    sent: asyncio.Future[None]


class TurnStates:
    """States thinking when a turn starts and, when it ends, what its end calls for while he still holds the seat;
    each seat's last turn end is kept for the run until he no longer holds the seat.

    A turn waits until its thinking went out, so it reaches the app before the turn's first round. A turn's end is
    only queued, so no statement's wait or failure reaches how the turn ends. One worker sends them in the order
    queued, so a turn's thinking never overtakes the end of the turn before it. A refusal or a failure of a statement
    is logged and the next one goes out; one the app does not answer within ``call_seconds`` fails as a refusal does.
    A seat whose app answered that it serves no such tool gets no statement after that one line.

    Once the loop has stopped taking turns in the app, each held seat is stated ``unavailable``. Then, and after a
    session that ended with a statement failed or in flight, the next full pass states each held seat's last turn end
    again; his stop does so only for such a session, and only while ``unavailable`` does not stand.

    Each statement sent is handed to his mind, whatever came of it: the app took it, refused it, or gave no answer.
    """

    def __init__(
        self,
        renew_token: Callable[[], Awaitable[None]],
        report: Callable[[Event, str | None, AppTarget | None, CallFailure | None], None],
        app: AppTarget,
        mind: Mind,
        clock: Clock,
    ) -> None:
        self._app = app
        self._mind = mind
        self._clock = clock
        self._renew_token = renew_token
        self._report = report
        self._seat_ends: dict[PlaceRef, StopOutcome | None] = {}
        self._queue: asyncio.Queue[_Queued] = asyncio.Queue()
        self._unserved: set[PlaceRef] = set()
        self._unavailable = False
        self._lost = False
        self._ended_session: MemberSession | None = None

    def sync_seats(self, standings: tuple[Standing, ...]) -> None:
        """Forgets the last turn end of each seat he no longer holds, and that its app served it no statement, so a
        new seat at the same place starts with nothing stated."""
        self._seat_ends = sync_seat_ends(self._seat_ends, standings)
        self._unserved &= self._seat_ends.keys()

    async def turn_started(self, place: PlaceRef) -> None:
        await self._queue_statement(SetTurnStateArguments(place=place, thinking=True))

    def turn_ended(self, place: PlaceRef, ending: TurnEnding) -> None:
        if place not in self._seat_ends:
            return
        stopped = turn_end_state(ending, self._seat_ends[place])
        self._seat_ends[place] = stopped
        self._queue_statement(SetTurnStateArguments(place=place, stopped=stopped))

    def stopped_taking_turns(self) -> bool:
        """The loop has stopped taking turns in the app. While he holds a seat or a statement waits, it says that
        ``unavailable`` is to be stated, once until the next full pass, which then states each seat's last end
        again."""
        something_to_state = bool(self._seat_ends) or not self._queue.empty()
        if self._unavailable or not something_to_state:
            return False
        self._unavailable = True
        return True

    def restate_after_full_pass(self) -> None:
        """Once the loop had stopped taking turns, or a session ended with a statement failed or in flight, queues
        each held seat's last turn end again, ``None`` where there was none."""
        if self._unavailable or self._lost:
            self._restate()

    def restate_at_stop(self) -> None:
        """At his stop, queues each held seat's last turn end again after a session that ended with a statement
        failed or in flight; where ``unavailable`` stands, no full pass went through, so it stays."""
        if self._lost and not self._unavailable:
            self._restate()

    def session_ended(self, session: MemberSession) -> None:
        """The loop's ``session`` is ending on another call's failure or his stop: a statement on it that fails from
        now on was lost with it, not failed by the app."""
        self._ended_session = session

    def _restate(self) -> None:
        self._unavailable = self._lost = False
        for place, stopped in self._seat_ends.items():
            self._queue_statement(SetTurnStateArguments(place=place, stopped=stopped))

    def nothing_queued(self) -> bool:
        return self._queue.empty()

    def _queue_statement(self, statement: SetTurnStateArguments) -> asyncio.Future[None]:
        queued = _Queued(statement, contextvars.copy_context(), asyncio.get_running_loop().create_future())
        self._queue.put_nowait(queued)
        return queued.sent

    async def state_each(self, session: MemberSession) -> NoReturn:
        """Sends each statement in the order queued on the loop's ``session``, until the session ends; what is queued
        then goes out on the next session. A statement that failed or was cut in flight may not have reached the app:
        once such a session ended, the next full pass states each seat again."""
        unsure = False
        try:
            while True:
                queued = await self._queue.get()
                unsure_before, unsure = unsure, True
                unsure = not await self._send(session, queued) or unsure_before
        finally:
            if unsure:
                self._lost = True

    async def state_queued(self, session: MemberSession) -> None:
        """Sends what is queued now, in order, on ``session``."""
        while not self._queue.empty():
            await self._send(session, self._queue.get_nowait())

    async def state_within(self, seconds: float, stating: Coroutine[object, object, None]) -> None:
        """Runs ``stating`` for at most ``seconds``; a statement not answered by then is cut and logged once. What
        ``stating`` raised is raised even when cancels reach the wait after it, which they would lose."""
        stating_task = asyncio.create_task(stating)
        giving_up = asyncio.create_task(self._clock.sleep(seconds))
        try:
            await asyncio.wait({stating_task, giving_up}, return_when=asyncio.FIRST_COMPLETED)
            if not stating_task.done():
                self._report(Event.TURN_STATE_FAILED, NETWORK_FAILURE_CODE, None, None)
        finally:
            stating_task.cancel()
            giving_up.cancel()
            try:
                await until_ended(stating_task, giving_up)
            finally:
                if not stating_task.cancelled() and (error := stating_task.exception()) is not None:
                    raise error

    async def state_unavailable(self, session: MemberSession) -> None:
        """Sends what is queued, then ``unavailable`` at each held seat until the app does not answer one, on a session
        the loop opened while it does not take turns in the app."""
        await self.state_queued(session)
        for place in tuple(self._seat_ends):
            if not await self._state(session, SetTurnStateArguments(place=place, stopped=StopOutcome.UNAVAILABLE)):
                return

    async def _send(self, session: MemberSession, queued: _Queued) -> bool:
        """States what was queued in the context it was queued in; says whether the app answered."""
        answered = await asyncio.create_task(self._state(session, queued.statement), context=queued.context)
        # A turn cancelled while it waited has cancelled the future.
        if not queued.sent.done():
            queued.sent.set_result(None)
        return answered

    async def _state(self, session: MemberSession, statement: SetTurnStateArguments) -> bool:
        """States one statement; says whether the app answered it, taken or refused, or none was due at its seat."""
        if statement.place in self._unserved:
            return True
        stamp = UNSTAMPED
        try:
            async with within_call_time(self._clock.timeout, self._app.call_seconds):
                await self._renew_token()
                stamp = self._mind.own_act(self._app.at(statement.place))[1]
                refusal = await session.set_turn_state(statement)
        except asyncio.CancelledError as cancelled:
            self._kept(statement, unanswered_by(cancelled, cancelling=task_is_being_cancelled()), stamp)
            raise
        except CallFailure as failure:
            lost = session is self._ended_session
            self._kept(statement, unanswered_by(failure, cancelling=lost or task_is_being_cancelled()), stamp)
            if lost:
                self._report(Event.TURN_STATE_LOST, None, None, None)
                return False
            if answers_unknown_tool(failure):
                self._unserved.add(statement.place)
            self._report(Event.TURN_STATE_FAILED, failure_reason(failure), None, failure)
            return False
        self._kept(statement, refusal, stamp)
        if refusal is not None:
            self._report(Event.TURN_STATE_FAILED, refusal.value, None, None)
        return True

    def _kept(
        self, statement: SetTurnStateArguments, outcome: SetTurnStateRefusal | Unanswered | None, stamp: Stamp
    ) -> None:
        self._mind.decided(TurnStateStated(self._app.mcp_url, statement, outcome, self._clock.wall(), stamp))
