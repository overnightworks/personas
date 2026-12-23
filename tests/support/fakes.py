"""Scripted stand-ins for the runner's boundaries, for tests that judge the loop alone."""

from __future__ import annotations

import asyncio
import logging
import secrets
import sys
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

from agents.mcp_client import READ_SECONDS, AppDiscovery, ResourceWake
from agents.member import (
    STANDING_URI,
    AcceptInvitationArguments,
    DeclineInvitationArguments,
    DeclineInvitationRefusal,
    MemberStanding,
    Standing,
)
from agents.member_outcomes import CallFailure, Delivery
from pydantic import SecretStr

from personas.config import (
    DEFAULT_BUDGET_PAUSE_CAP_SECONDS,
    DEFAULT_HISTORY_BYTES,
    DEFAULT_HISTORY_KEEP_BYTES,
    AgentCredentials,
    AppTarget,
    MemoryTarget,
)
from personas.decision import Refusal
from personas.mind import Mind
from personas.reporting import Event
from personas.tokens import GrantedToken
from tests.support.hopin_places import ISSUER
from tests.support.realm import AGENT_NAME, API_GROUP, jwt_of
from tests.support.standings import APP
from tests.support.waiting import until_changed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable

    from agents.mcp_client import MemberWake
    from agents.turn import FailureCode, RejectionCode

    from personas.reporting import StateChange
    from tests.support.wire import Handler, Reply


WALL_START = datetime(2026, 11, 10, 8, 0, tzinfo=UTC)


class FakeClock:
    """Time that moves only when told, and sleeps that return at once."""

    def __init__(self) -> None:
        self.time = 1000.0
        self.slept: list[float] = []

    def now(self) -> float:
        return self.time

    def wall(self) -> datetime:
        return WALL_START + timedelta(seconds=self.time)

    async def sleep(self, seconds: float) -> None:
        self.slept.append(seconds)
        self.time += seconds
        await asyncio.sleep(0)

    def timeout(self, seconds: float) -> asyncio.Timeout:
        return asyncio.timeout(seconds)


class _HeldBound(asyncio.Timeout):
    """A bound that ends its block only when told to, whatever time has passed."""

    def __init__(self, seconds: float) -> None:
        super().__init__(None)
        self.seconds = seconds
        self._running = False
        self._paused = False
        self._passed = False
        self.claimed = False
        """Whether a request that reached the app has taken this bound as its own."""

    @property
    def counting(self) -> bool:
        """Whether its block runs under its call time, which a body that bounds its own steps pauses."""
        return self._running and not self._paused and not self._passed

    def reschedule(self, when: float | None) -> None:
        """Stays where it is: the loop's time does not move it, and the call time of a paused body does not count."""
        self._paused = when is None

    async def __aenter__(self) -> _HeldBound:
        await super().__aenter__()
        self._running = True
        self._paused = False
        return self

    async def __aexit__(self, *exc_info) -> bool | None:
        self._running = False
        return await super().__aexit__(*exc_info)

    def pass_its_time(self) -> None:
        self._passed = True
        super().reschedule(asyncio.get_running_loop().time())


@dataclass(frozen=True)
class HangsPast:
    """A case of a request that never answers and whose call time of this many seconds is up."""

    seconds: float


class HeldCallTimes:
    """The bounds the clock gives to an app's requests, which pass only when a test says a call time is up, so what
    the loop does with a request that did not answer in time does not depend on how long the machine takes."""

    def __init__(self, clock: FakeClock) -> None:
        self._bounds: list[_HeldBound] = []
        clock.timeout = self._timeout

    def _timeout(self, seconds: float) -> _HeldBound:
        bound = _HeldBound(seconds)
        self._bounds.append(bound)
        return bound

    def _counting_under(self, seconds: float) -> list[_HeldBound]:
        return [each for each in self._bounds if each.counting and each.seconds == seconds]

    def pass_the_call_time(self, seconds: float) -> None:
        """Ends every request now running under a call time of this many seconds."""
        for each in self._counting_under(seconds):
            each.pass_its_time()

    def pass_the_call_time_of_up_to(self, seconds: float) -> None:
        """Ends every request now running under a call time of at most this many seconds, one that is what is left of
        a margin included."""
        for each in self._bounds:
            if each.counting and each.seconds <= seconds:
                each.pass_its_time()

    def pass_the_stream_deadline(self) -> None:
        """Ends every stream now open at its deadline. The socket's own read time is real and as long as the deadline,
        minutes, which no test lasts, so the deadline is the only bound that passes."""
        self.pass_the_call_time(READ_SECONDS)

    def _claim_the_bound_of_a_request(self, seconds: float) -> _HeldBound | None:
        """The bound of the request that reached the app now, which runs under a call time of this many seconds.

        Requests reach the app in the order their calls were sent, so the oldest bound of its length that no earlier
        request took is its own, and a request that answers takes its bound as a hang does.
        """
        for each in self._counting_under(seconds):
            if not each.claimed:
                each.claimed = True
                return each
        return None

    def hangs_past(self, seconds: float) -> Handler:
        """A request that never answers and whose call time of this many seconds is up once it is entered."""

        async def hang(reply: Reply) -> None:
            own = self._claim_the_bound_of_a_request(seconds)
            if own is not None:
                own.pass_its_time()
            await asyncio.Event().wait()

        return hang

    def answers_under(self, seconds: float, answers: Handler) -> Handler:
        """A request that answers as ``answers`` does, under a call time of this many seconds, whose bound a
        hang of another request of that length must not end."""

        async def answer(reply: Reply) -> None:
            self._claim_the_bound_of_a_request(seconds)
            await answers(reply)

        return answer

    def served(self, case: Handler | HangsPast) -> Handler:
        """The handler of a case that is either a ready handler or a hang past a call time."""
        return self.hangs_past(case.seconds) if isinstance(case, HangsPast) else case


class SweepClock(FakeClock):
    """A fake clock whose sleep of one length waits for ``open_gate``; every other sleep returns at once."""

    def __init__(self, gated_seconds: float) -> None:
        super().__init__()
        self._gated_seconds = gated_seconds
        self._waiting = 0
        self._arrived = asyncio.Event()
        self._opened = asyncio.Event()

    async def sleep(self, seconds: float) -> None:
        if seconds != self._gated_seconds:
            await super().sleep(seconds)
            return
        self._waiting += 1
        self._arrived.set()
        await self._opened.wait()
        self._opened.clear()
        self.time += seconds

    async def until_waiting(self, count: int, *, limit_seconds: float = 10.0) -> None:
        """Returns once the gated sleep has been entered this many times."""
        await until_changed(
            self._arrived, lambda: self._waiting >= count, f"the sleep gated {count} time(s)", limit_seconds
        )

    def open_gate(self) -> None:
        self._opened.set()


def credentials(client_id: str = "agent-mozart") -> AgentCredentials:
    return AgentCredentials(client_id, SecretStr(secrets.token_hex(16)))


def memory_target() -> MemoryTarget:
    """A memory table of the defaults, for a loop whose store is scripted."""
    return MemoryTarget()


def app_target() -> AppTarget:
    return AppTarget(APP, "mcp-app")


def read_of(*standings: Standing) -> MemberStanding:
    return MemberStanding(standings=standings)


def grant(lifetime: float = 300.0) -> GrantedToken:
    return GrantedToken(SecretStr(secrets.token_hex(16)), lifetime)


def jwt_grant(lifetime: float = 300.0) -> GrantedToken:
    """A grant of a token that carries the facts of an agent named Mozart."""
    claims = {"iss": ISSUER, "sub": secrets.token_hex(8), "groups": [API_GROUP], "agent_name": AGENT_NAME}
    return GrantedToken(SecretStr(jwt_of(claims)), lifetime)


@dataclass
class FakeTokens:
    """Hands out scripted grants or failures, then blocks, which ends a test's scenario."""

    clock: FakeClock
    script: list[GrantedToken | CallFailure]
    fetched: int = 0
    expires_at: dict[SecretStr, float] = field(default_factory=dict[SecretStr, float])
    idle: asyncio.Event = field(default_factory=asyncio.Event)

    async def fetch(self, agent: AgentCredentials, scope: str) -> GrantedToken:
        if not self.script:
            self.idle.set()
            await asyncio.Event().wait()
        self.fetched += 1
        step = self.script.pop(0)
        if isinstance(step, CallFailure):
            raise step
        self.expires_at[step.value] = self.clock.now() + step.lifetime_seconds
        return step


class _Wakes:
    """One wake for each read still scripted, then silence: the scenario has reached its end."""

    def __init__(self, session: FakeSession) -> None:
        self._session = session

    def __aiter__(self) -> _Wakes:
        return self

    async def __anext__(self) -> ResourceWake:
        if self._session.graceful_ends:
            self._session.graceful_ends -= 1
            raise StopAsyncIteration
        if not self._session.reads:
            self._session.idle.set()
            await asyncio.Event().wait()
        return ResourceWake(STANDING_URI)


class BareSession:
    """A session stand-in that holds no list of its app's tools, received no tools notice and whose app says nothing of
    itself."""

    def kept_tools(self) -> None:
        return None

    async def read_discovery(self) -> AppDiscovery:
        return AppDiscovery(instructions=None, declares_skills=False)

    def tools_notices(self) -> int:
        return 0


@dataclass
class FakeSession(BareSession):
    """Answers each read and accept from a script and notes their bearer and time; blocking ends a scenario.

    The first ``graceful_ends`` streams end at once, as an app ends a stream at its bound.
    """

    clock: FakeClock
    reads: list[MemberStanding | Exception]
    accepts: list[Refusal | CallFailure | None] = field(default_factory=list[Refusal | CallFailure | None])
    seconds_per_read: float = 0.0
    seconds_per_accept: float = 0.0
    graceful_ends: int = 0
    bearer: Callable[[], SecretStr] | None = None
    entered_with_time: list[tuple[SecretStr, float]] = field(default_factory=list[tuple[SecretStr, float]])
    opened_with: list[SecretStr] = field(default_factory=list[SecretStr])
    accepted: list[AcceptInvitationArguments] = field(default_factory=list[AcceptInvitationArguments])
    declined: list[DeclineInvitationArguments] = field(default_factory=list[DeclineInvitationArguments])
    bearers_with_time: list[tuple[SecretStr, float]] = field(default_factory=list[tuple[SecretStr, float]])
    idle: asyncio.Event = field(default_factory=asyncio.Event)

    @property
    def opened(self) -> int:
        return len(self.opened_with)

    @asynccontextmanager
    async def listen(self) -> AsyncIterator[AsyncIterator[MemberWake]]:
        assert self.bearer is not None
        self.entered_with_time.append((self.bearer(), self.clock.now()))
        yield _Wakes(self)

    async def read_standing(self) -> MemberStanding:
        assert self.bearer is not None
        self.bearers_with_time.append((self.bearer(), self.clock.now()))
        if not self.reads:
            self.idle.set()
            await asyncio.Event().wait()
        self.clock.time += self.seconds_per_read
        step = self.reads.pop(0)
        if isinstance(step, Exception):
            raise step
        return step

    async def accept(self, accept: AcceptInvitationArguments) -> Refusal | None:
        assert self.bearer is not None
        self.bearers_with_time.append((self.bearer(), self.clock.now()))
        self.clock.time += self.seconds_per_accept
        self.accepted.append(accept)
        step = self.accepts.pop(0) if self.accepts else None
        if isinstance(step, CallFailure):
            raise step
        return step

    async def decline(self, decline: DeclineInvitationArguments) -> Delivery | DeclineInvitationRefusal:
        self.declined.append(decline)
        return Delivery.SENT

    @asynccontextmanager
    async def open(self, app: AppTarget, bearer: Callable[[], SecretStr], agent_id: str) -> AsyncIterator[FakeSession]:
        self.opened_with.append(bearer())
        self.bearer = bearer
        yield self


class ScriptedChance:
    """The units a test scripts, drawn in order, the last one again once they are spent, and how many were drawn. A
    unit of a half makes a wait last exactly the number it turns around."""

    def __init__(self, *units: float) -> None:
        self._units = list(units) or [0.5]
        self.drawn = 0

    def unit(self) -> float:
        self.drawn += 1
        return self._units.pop(0) if len(self._units) > 1 else self._units[0]


class FakeReadyMarker:
    """Stands for the ready marker; the marker itself is a file the real adapter owns."""

    def clear(self) -> None:
        """Nothing to remove."""

    def announce(self) -> None:
        """Nothing to write."""


class Report(NamedTuple):
    """One reported state change as a scenario reads it: its event, its code and the address of the app it names."""

    event: Event
    code: str | None
    app: str | None


class TurnEnded(NamedTuple):
    """One ``turn.ended`` line as a scenario reads it: its outcome and its reason, if any."""

    outcome: str
    reason: str | None = None


def refused_turn(code: RejectionCode) -> TurnEnded:
    return TurnEnded("refused", code.value)


def failed_turn(code: FailureCode) -> TurnEnded:
    return TurnEnded("failed", code.value)


CANCELLED_TURN = TurnEnded("cancelled")
COMPLETED_TURN = TurnEnded("ok")


class _TurnEndings(logging.Handler):
    """Collects the runner's ``turn.ended`` lines, which the turn writes itself and no state change carries."""

    def __init__(self, ended: list[TurnEnded], added: asyncio.Event) -> None:
        super().__init__()
        self._ended = ended
        self._added = added

    def emit(self, record: logging.LogRecord) -> None:
        if record.name == "personas" and record.getMessage() == "turn.ended":
            fields = vars(record)
            self._ended.append(TurnEnded(str(fields["outcome"]), fields.get("reason")))
            self._added.set()


class Reports:
    """The state changes a loop reported, in order, and a way to wait for one.

    A turn writes its own ``turn.ended`` line: ``turn_endings`` holds each, and ``until_a_turn_ended`` waits for one.
    ``attach_to`` puts the collector on a logger, which restores its handlers itself.
    """

    def __init__(self) -> None:
        self.changes: list[StateChange] = []
        self.turn_endings: list[TurnEnded] = []
        self._added = asyncio.Event()
        self._turn_log = _TurnEndings(self.turn_endings, self._added)

    def attach_to(self, logger: logging.Logger) -> None:
        logger.addHandler(self._turn_log)

    def __call__(self, change: StateChange) -> None:
        self.changes.append(change)
        self._added.set()

    @overload
    def reported(self, *, apps: Literal[False] = False, started: bool = True) -> list[tuple[Event, str | None]]: ...

    @overload
    def reported(self, *, apps: Literal[True], started: bool = True) -> list[Report]: ...

    def reported(self, *, apps: bool = False, started: bool = True) -> list[tuple[Event, str | None]] | list[Report]:
        """Each reported change as its event and code, with the address of the app it names when ``apps``."""
        reports = [
            Report(change.event, change.code, change.app)
            for change in self.changes
            if started or change.event is not Event.STARTED
        ]
        return reports if apps else [(each.event, each.code) for each in reports]

    def of_the_sweep(self) -> list[tuple[Event, str | None]]:
        """The changes that name no agent, the sweep's own, as their event and code."""
        return [(change.event, change.code) for change in self.changes if change.client_id is None]

    def entries_removed(self) -> list[int | None]:
        """The kept-entry count of each sweep that finished."""
        return [change.entries for change in self.changes if change.event is Event.SWEPT]

    def history_removed(self) -> list[int | None]:
        """The history-entry count of each sweep that finished."""
        return [change.history for change in self.changes if change.event is Event.SWEPT]

    def turns_removed(self) -> list[int | None]:
        """The answered-turn count of each sweep that finished."""
        return [change.turns for change in self.changes if change.event is Event.SWEPT]

    @property
    def is_empty(self) -> bool:
        return not self.changes

    def changes_of(self, event: Event) -> list[StateChange]:
        """Each change of this event."""
        return [change for change in self.changes if change.event is event]

    def codes_of(self, event: Event) -> list[str | None]:
        """The code of each change of this event."""
        return [change.code for change in self.changes if change.event is event]

    async def until(self, event: Event, *, count: int = 1, limit_seconds: float = 10.0) -> None:
        """Returns once this many changes of this event have been reported; fails after the limit."""
        await until_changed(
            self._added,
            lambda: sum(change.event is event for change in self.changes) >= count,
            f"{count} change(s) of {event}",
            limit_seconds,
        )

    async def until_a_turn_ended(self, *, count: int = 1, limit_seconds: float = 10.0) -> None:
        await until_changed(
            self._added, lambda: len(self.turn_endings) >= count, f"{count} turn(s) ended", limit_seconds
        )

    async def until_a_turn_completed(self, *, count: int = 1, limit_seconds: float = 10.0) -> None:
        await until_changed(
            self._added,
            lambda: self.turn_endings.count(COMPLETED_TURN) >= count,
            f"{count} turn(s) completed",
            limit_seconds,
        )


def unstored_mind() -> Mind:
    """A mind with the default bounds that no store keeps: every change of it counts as kept at once, so a turn starts
    as soon as it is claimed."""
    mind = Mind(DEFAULT_HISTORY_BYTES, DEFAULT_HISTORY_KEEP_BYTES, DEFAULT_BUDGET_PAUSE_CAP_SECONDS)
    mind.written(sys.maxsize)
    return mind
