"""How a turn reaches another app: in a session of its own for each request, under the token the agent keeps for that
app's scope and within its call time."""

from __future__ import annotations

from contextlib import AsyncExitStack, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agents.member_outcomes import leaves_of
from logline import StepTimer

from personas.decision import decisive_failure, is_not_granted
from personas.failures import raise_if_cancelled, within_call_time
from personas.reporting import LOG, agent_app_fields, stepping
from personas.task_record import ending_loud_when_cancelled, unreachable_unless_cancelling

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Generator

    from agents.mcp_client import MemberSession
    from agents.member_outcomes import CallFailure
    from pydantic import SecretStr

    from personas.app_session import SessionOpener
    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget
    from personas.task_record import TaskRecord
    from personas.tokens import AgentTokens


@dataclass(frozen=True)
class TurnSessions:
    """Asks another app for one agent's turns in a session of its own."""

    clock: Clock
    agent: AgentCredentials
    tokens: AgentTokens
    open_session: SessionOpener

    async def renew(self, app: AppTarget) -> None:
        """Makes his token for ``app``'s scope one that is not due; a session is opened and a request sent under it
        only after this."""
        await self.tokens.of(app.scope).renewed()

    async def ask_elsewhere[Answer](
        self,
        app: AppTarget,
        ask: Callable[[MemberSession], Awaitable[Answer]],
        record: TaskRecord,
        *,
        listing: bool = False,
    ) -> Answer | CallFailure:
        """Asks another app in a session of its own, under the token for its own scope; a ``listing`` waits for the
        session's opening, which is then a step of its own, and its ``ask`` bounds each of its requests by the app's
        call time, so the token, the opening and the close have the call time to themselves.

        The session lives only for this request. A failure of the call, a session that died of its own child and
        an expiry of the app's call time come back as the failure; any other error is raised, and a turn whose
        place left stops. A defect recorded in the turn ends the request, raised from the failure. A refusal of the
        agent drops the token for the app's scope, so the next request is under a new one.
        """
        try:
            return await ending_loud_when_cancelled(
                self._within_call_time(app, ask, record, listing=listing),
                unreachable_unless_cancelling,
            )
        except Exception as error:
            raise_if_cancelled()
            failure = decisive_failure(tuple(leaves_of(error)), already_renewed=False)
            if failure is None:
                raise
            defect = record.defect
            if defect is not None:
                raise defect from failure
            return failure

    async def opened(
        self, opened: AsyncExitStack, app: AppTarget, bearer: Callable[[], SecretStr], *, measured: bool
    ) -> MemberSession:
        """The session at another ``app``, closed with ``opened``; its opening is a step when ``measured``."""
        if not measured:
            return await opened.enter_async_context(self.open_session(app, bearer, self.agent.client_id))
        with stepping(
            StepTimer("session_open.ended", LOG, **agent_app_fields(self.agent.client_id, app.mcp_url)),
            turn_goes_on=True,
        ):
            return await opened.enter_async_context(self.open_session(app, bearer, self.agent.client_id))

    async def _within_call_time[Answer](
        self,
        app: AppTarget,
        ask: Callable[[MemberSession], Awaitable[Answer]],
        record: TaskRecord,
        *,
        listing: bool,
    ) -> Answer:
        """The token, the session and the request under the call time of the app; the ``ask`` of a ``listing``
        bounds its own requests, so it runs outside that call time, which bounds the token, the session's opening and
        its close."""
        async with within_call_time(self.clock.timeout, app.call_seconds) as call_time, AsyncExitStack() as opened:
            with self._dropping_a_refused_token(app):
                session = await self._session_at(opened, app, opening=listing)
                if listing:
                    with call_time.paused():
                        return await self._noted(ask, session, record)
                await self.renew(app)
                return await self._noted(ask, session, record)

    @contextmanager
    def _dropping_a_refused_token(self, app: AppTarget) -> Generator[None]:
        """Drops the token for ``app``'s scope where a refusal of the agent surfaces, before the session closes: a
        close that is cancelled, or outlasts the call time, replaces the refusal."""
        try:
            yield
        except Exception as error:
            failure = decisive_failure(tuple(leaves_of(error)), already_renewed=False)
            if failure is not None and is_not_granted(failure):
                self.tokens.of(app.scope).drop()
            raise

    async def _session_at(self, opened: AsyncExitStack, app: AppTarget, *, opening: bool) -> MemberSession:
        await self.renew(app)
        return await self.opened(opened, app, self.tokens.of(app.scope).bearer, measured=opening)

    @staticmethod
    async def _noted[Answer](
        ask: Callable[[MemberSession], Awaitable[Answer]], session: MemberSession, record: TaskRecord
    ) -> Answer:
        try:
            return await ask(session)
        except Exception as error:
            record.note(error)
            raise
