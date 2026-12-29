"""What a turn holds of the apps it may hold tools and skills from: the list of the place's own app, asked within its
call time, and of each other configured app, joined or not, the list kept for this agent from before, or one asked
now where it is not parked or held back, with the reports of a listing that failed, or that suspended or resumed a
tools-only app."""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Final

from agents.member_outcomes import CallFailure, UnusableAnswer
from logline import StepTimer

from personas.app_session import read_skills
from personas.decision import is_not_granted
from personas.failures import CallTimedOut, within_call_time
from personas.reporting import LOG, Event, agent_app_fields, report_failed, stepping

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Mapping

    from agents.mcp_client import MemberSession
    from agents.tools import ToolDeclaration

    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget
    from personas.mind import Mind
    from personas.present import AppSkill
    from personas.reporting import LoopReport
    from personas.task_record import TaskRecord
    from personas.turn_sessions import TurnSessions

type Declared = tuple[ToolDeclaration, ...] | None


@dataclass(frozen=True)
class Listed:
    """What an app lists for a turn: its tools, or ``None`` when the turn holds none of its, and its skills, which an
    app the turn holds no tools of has none of."""

    tools: Declared
    skills: tuple[AppSkill, ...] = ()


NOT_LISTED: Final = Listed(None)


@dataclass
class AskedList:
    """What one asking of an app leaves for the next turn: the list from before until the asking ends uncut."""

    listed: Listed | None = None


@dataclass
class KeptLists:
    """The lists of one agent's other apps, by app URL, kept in memory for his next turn.

    An asking writes only into the object it was given, so one that began before a drop, or before a later asking,
    reaches nobody.
    """

    _entries: dict[str, AskedList] = field(default_factory=dict[str, AskedList])

    def kept(self, app: str) -> Listed | None:
        entry = self._entries.get(app)
        return None if entry is None else entry.listed

    def asked(self, app: str) -> AskedList:
        """The object a new asking of ``app`` writes into, which holds the list from before until then."""
        entry = self._entries[app] = AskedList(self.kept(app))
        return entry

    def drop(self, app: str) -> None:
        self._entries.pop(app, None)


class ToolLists:
    """The tools and skills of one agent's apps for a turn: the place's own app is listed in the loop's session, each
    other app's list is the kept one, or is asked in a session of its own and kept."""

    def __init__(
        self,
        agent: AgentCredentials,
        app: AppTarget,
        apps: tuple[AppTarget, ...],
        sessions: TurnSessions,
        mind: Mind,
        clock: Clock,
        report: LoopReport,
        kept_lists: KeptLists,
    ) -> None:
        self._agent = agent
        self._app = app
        self._apps = apps
        self._sessions = sessions
        self._mind = mind
        self._clock = clock
        self._report = report
        self._kept_lists = kept_lists

    def kept_elsewhere(self) -> dict[str, Listed]:
        """The kept list of each other app that has one, by app URL."""
        return {
            app.mcp_url: listed
            for app in self._apps
            if app.mcp_url != self._app.mcp_url and (listed := self._kept_lists.kept(app.mcp_url)) is not None
        }

    async def listed(
        self, session: MemberSession, record: TaskRecord, kept: Mapping[str, Listed]
    ) -> tuple[Listed, ...]:
        """What the turn holds of each configured app, in the configuration's order: its declarations, or ``None``
        when the turn holds none of its, and its skills. ``kept`` gives the other apps that are not listed now; the
        rest are listed side by side, so their reports come in any order. The place's own app is listed whether the
        configuration names it or not."""
        async with asyncio.TaskGroup() as group:
            own = group.create_task(self._list_own(session, record))
            elsewhere = {
                app.mcp_url: group.create_task(self._listed_elsewhere(app, record))
                for app in self._apps
                if app.mcp_url != self._app.mcp_url and app.mcp_url not in kept
            }
        others = {**kept, **{url: listing.result() for url, listing in elsewhere.items()}}
        return tuple(own.result() if app.mcp_url == self._app.mcp_url else others[app.mcp_url] for app in self._apps)

    async def ask_again(self, app: AppTarget, asked: AskedList, record: TaskRecord) -> None:
        """Lists another app whose kept list the turn holds, for the next turn."""
        await self._list_and_keep(app, asked, record)

    async def _listed_elsewhere(self, app: AppTarget, record: TaskRecord) -> Listed:
        """What another app without a kept list lists for the turn, whether he holds a place there or not: nothing for
        a listening app whose loop is parked, a tools-only app the realm holds back, or an app whose listing failed."""
        if self._held_back(app):
            return NOT_LISTED
        return await self._list_and_keep(app, self._kept_lists.asked(app.mcp_url), record)

    async def _list_and_keep(self, app: AppTarget, asked: AskedList, record: TaskRecord) -> Listed:
        """Lists another app and writes what it lists into ``asked``, which a failed or refused listing empties and a
        cancelled one leaves as it was."""
        listed = await self._list_elsewhere(app, record)
        asked.listed = None if listed is NOT_LISTED else listed
        return listed

    def _held_back(self, app: AppTarget) -> bool:
        """A listening app's loop owns its refusal, so its listing waits while the loop is parked; a tools-only app has
        no loop, so the mind holds it back until its retry is due."""
        if app.listens:
            return self._mind.is_parked(app.mcp_url)
        return self._mind.holds_back(app.mcp_url, self._clock.now())

    async def _list_elsewhere(self, app: AppTarget, record: TaskRecord) -> Listed:
        """What another app lists, or nothing after the report of its failed listing."""
        declared = await self._sessions.ask_elsewhere(app, partial(self._list, app), record, listing=True)
        if isinstance(declared, CallFailure):
            if not app.listens and is_not_granted(declared):
                if self._mind.refused(app.mcp_url, self._clock.now()):
                    self._report(Event.SUSPENDED, declared.code, app, declared)
            else:
                report_failed(self._report, app, declared)
            return NOT_LISTED
        if not app.listens and self._mind.granted(app.mcp_url):
            self._report(Event.RESUMED, None, app, None)
        return declared

    async def _list_own(self, session: MemberSession, record: TaskRecord) -> Listed:
        """What the place's own app lists, on the loop's session."""
        tools = await self._list_own_tools(session, record)
        if tools is None:
            return NOT_LISTED
        return Listed(tools, await self._skills_of(self._app, session, tools))

    async def _list_own_tools(self, session: MemberSession, record: TaskRecord) -> Declared:
        """The tools the place's app lists, or ``None`` when it did not answer within its call time or its listing
        breaks a rule; the step then ends failed with its reason and the turn goes on. The list the session kept is
        used as it is: no request is sent and no step is written. The record keeps how many tools notices the session
        had received when the turn read its list."""
        record.tools_notices_read = session.tools_notices()
        if (kept := session.kept_tools()) is not None:
            return kept
        timer = StepTimer("tool_list.ended", LOG, **agent_app_fields(self._agent.client_id, self._app.mcp_url))
        with stepping(timer):
            try:
                async with within_call_time(self._clock.timeout, self._app.call_seconds):
                    await self._sessions.renew(self._app)
                    try:
                        return await session.declared_tools()
                    except UnusableAnswer as failure:
                        return self._ended_failed(timer, failure)
            except CallTimedOut as failure:
                return self._ended_failed(timer, failure)

    @staticmethod
    def _ended_failed(timer: StepTimer, failure: CallTimedOut | UnusableAnswer) -> None:
        timer.handled()
        timer.fail(failure.code)
        timer.end()

    async def _list_tools(self, app: AppTarget, session: MemberSession) -> tuple[ToolDeclaration, ...]:
        with stepping(
            StepTimer("tool_list.ended", LOG, **agent_app_fields(self._agent.client_id, app.mcp_url)),
            turn_goes_on=True,
        ):
            async with within_call_time(self._clock.timeout, app.call_seconds):
                await self._sessions.renew(app)
                return await session.declared_tools()

    async def _list(self, app: AppTarget, session: MemberSession) -> Listed:
        tools = await self._list_tools(app, session)
        return Listed(tools, await self._skills_of(app, session, tools))

    async def _skills_of(
        self, app: AppTarget, session: MemberSession, tools: tuple[ToolDeclaration, ...]
    ) -> tuple[AppSkill, ...]:
        """The skills of an app that listed these tools, in the session that listed them. An app whose skills listing
        fails has none, and the turn goes on; a refusal is raised as its tools listing's is."""
        try:
            return await read_skills(
                session, app.mcp_url, [each.name for each in tools], listing=partial(self._listing_skills, app)
            )
        except CallFailure as failure:
            if is_not_granted(failure):
                raise
            return ()

    @asynccontextmanager
    async def _listing_skills(self, app: AppTarget) -> AsyncGenerator[None]:
        """A ``skills/list`` that is sent: a step of its own, within the app's call time."""
        with stepping(
            StepTimer("skill_list.ended", LOG, **agent_app_fields(self._agent.client_id, app.mcp_url)),
            turn_goes_on=True,
        ):
            async with within_call_time(self._clock.timeout, app.call_seconds):
                await self._sessions.renew(app)
                yield
