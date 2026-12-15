"""Which pod serves an agent: only while it holds the agent's lock, only after the grace, never after the hold is lost
or a write of his history was refused; the pod's lock connection is scripted, its histories kept in memory and its
clock is the fake one."""

from __future__ import annotations

import asyncio
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import TYPE_CHECKING

import anyio
import pytest

from personas.config import OwnershipTimings
from personas.entries import NO_TURNS_KEPT, HistoryDelta, KeptHistory, KeptTurns
from personas.failures import (
    STORE_DEFECT_CODE,
    AgentRowsDefectError,
    OrdinalReusedError,
    StaleGenerationError,
    StoreDefectError,
    StoreUnavailableError,
)
from personas.ownership import LockConnectionLostError, LockedOwnership
from personas.reporting import Event
from tests.support.fakes import FakeClock, Reports
from tests.support.history import said
from tests.support.hopin import LIMIT_SECONDS
from tests.support.memory_search import AGENT, SECOND_AGENT
from tests.support.ownership import KeptHistories

if TYPE_CHECKING:
    from collections.abc import Sequence
    from typing import NoReturn

    from personas.ownership import Owned

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

TIMINGS = OwnershipTimings(
    contend_seconds=2.0, heartbeat_timeout_seconds=1.0, cancel_margin_seconds=0.5, grace_seconds=7.0
)
LOST = LockConnectionLostError()


@dataclass(frozen=True)
class After:
    """A round that answers once these agents are being served: what the pod does between two rounds."""

    served: tuple[str, ...]
    answer: set[str] | LockConnectionLostError


class ScriptedLocks:
    """The lock connection as a script: each round answers with the agents held, or loses the connection.

    The round after the script blocks, which is its end. A round takes the seconds the test names on the clock, and
    each round is noted in ``trail`` when the test gives one.
    """

    def __init__(
        self,
        clock: FakeClock,
        *rounds: set[str] | LockConnectionLostError | After,
        seconds_per_round: float = 0.0,
        trail: list[tuple[str, str]] | None = None,
    ) -> None:
        self._clock = clock
        self._trail = trail
        self._rounds = list(rounds)
        self._seconds_per_round = seconds_per_round
        self.spent = asyncio.Event()
        self.asked: list[Sequence[str]] = []
        self.served: defaultdict[str, asyncio.Event] = defaultdict(asyncio.Event)
        """An event for each agent, set when it is served."""

    async def hold(self, client_ids: Sequence[str]) -> frozenset[str]:
        self.asked.append(client_ids)
        if self._trail is not None:
            self._trail.append(("hold", ",".join(client_ids)))
        self._clock.time += self._seconds_per_round
        if not self._rounds:
            self.spent.set()
            await asyncio.Event().wait()
        answer = self._rounds.pop(0)
        if isinstance(answer, After):
            for each in answer.served:
                await self.served[each].wait()
            answer = answer.answer
        if isinstance(answer, LockConnectionLostError):
            raise answer
        return frozenset(answer)


class GatedClock(FakeClock):
    """A fake clock whose sleep of the cancel margin, and of the grace when the test names it, each wait until the test
    opens their gate; every other sleep returns at once."""

    def __init__(self, *, gating_the_grace: bool = False) -> None:
        super().__init__()
        gated = (
            (TIMINGS.cancel_margin_seconds, TIMINGS.grace_seconds)
            if gating_the_grace
            else (TIMINGS.cancel_margin_seconds,)
        )
        self.gates = {seconds: asyncio.Event() for seconds in gated}

    async def sleep(self, seconds: float) -> None:
        if seconds in self.gates:
            self.slept.append(seconds)
            await self.gates[seconds].wait()
            return
        await super().sleep(seconds)


def _open_gate() -> asyncio.Event:
    gate = asyncio.Event()
    gate.set()
    return gate


@dataclass
class Pod:
    """A pod's ownership over a scripted lock connection, serving agents that record when they start and end.

    An agent that is cancelled, or whose write another pod's takeover refused, sets its ``winding_down`` event and
    ends once ``unwinding`` is set, which a test closes to hold the agents in the middle of stopping; a cancel does not
    cut that short, as it does not cut short a turn stuck in a call, and sets its ``cancelled`` event. An agent in
    ``refused_writes`` is taken over by another pod and then writes, once he is served. An agent that
    ``writes_on_his_stop`` writes once his stop begins, before he unwinds; one that ``writes_through_a_child`` also
    writes, while served, in a task of his group, which his stop cancels and waits for before that write.
    """

    clock: FakeClock
    locks: ScriptedLocks
    agents: Sequence[str] = (AGENT,)
    defect_of: dict[str, Exception] = field(default_factory=dict[str, Exception])
    refused_writes: set[str] = field(default_factory=set[str])
    writes_on_his_stop: bool = False
    writes_through_a_child: bool = False
    histories: KeptHistories = field(default_factory=KeptHistories)
    served_with: list[Owned] = field(default_factory=list["Owned"])
    served_again: asyncio.Event = field(default_factory=asyncio.Event)
    events: list[tuple[str, str]] = field(default_factory=list[tuple[str, str]])
    reports: Reports = field(default_factory=Reports)
    unwinding: asyncio.Event = field(default_factory=_open_gate)
    winding_down: defaultdict[str, asyncio.Event] = field(default_factory=lambda: defaultdict(asyncio.Event))
    cancelled: defaultdict[str, asyncio.Event] = field(default_factory=lambda: defaultdict(asyncio.Event))
    contending: int = 0

    def __post_init__(self) -> None:
        self.ownership = LockedOwnership(self.locks, self.histories, self.clock, TIMINGS, self.reports)

    async def _serve_agent(self, owned: Owned) -> NoReturn:
        client_id = owned.client_id
        self.events.append(("started", client_id))
        self.served_with.append(owned)
        if len(self.served_with) > 1:
            self.served_again.set()
        self.locks.served[client_id].set()
        try:
            if client_id in self.defect_of:
                raise self.defect_of.pop(client_id)
            if client_id in self.refused_writes:
                await self.histories.take_over(client_id)
                await owned.write(HistoryDelta(0, (), 0, (), 0), NO_TURNS_KEPT)
            if self.writes_through_a_child:
                async with asyncio.TaskGroup() as group:
                    group.create_task(self._written_through(owned))
                    await asyncio.Event().wait()
            while True:
                await asyncio.Event().wait()
        except asyncio.CancelledError:
            self.cancelled[client_id].set()
            raise
        finally:
            self.winding_down[client_id].set()
            try:
                if self.writes_on_his_stop:
                    await owned.write(HistoryDelta(0, (), 0, (), 0), NO_TURNS_KEPT)
                await self._unwound(client_id)
            finally:
                self.events.append(("ended", client_id))

    @staticmethod
    async def _written_through(owned: Owned) -> None:
        await owned.write(HistoryDelta(0, (), 0, (), 0), NO_TURNS_KEPT)

    async def _unwound(self, client_id: str) -> None:
        """Returns once ``unwinding`` is set; a cancel meanwhile is noted and passed on after it."""
        try:
            await self.unwinding.wait()
        except asyncio.CancelledError:
            self.cancelled[client_id].set()
            await self.unwinding.wait()
            raise

    def _contending(self) -> None:
        self.contending += 1

    def start(self) -> asyncio.Task[NoReturn]:
        return asyncio.create_task(self.ownership.serve(self.agents, self._serve_agent, self._contending))

    async def until_spent(self, *served: str) -> None:
        """Returns once the script is spent and these agents are served."""
        async with asyncio.timeout(LIMIT_SECONDS):
            await self.locks.spent.wait()
            for each in served:
                await self.locks.served[each].wait()

    async def stopped(self, task: asyncio.Task[NoReturn]) -> BaseException:
        task.cancel()
        async with asyncio.timeout(LIMIT_SECONDS):
            (ended,) = await asyncio.gather(task, return_exceptions=True)
        return ended


@pytest.fixture
def clock() -> GatedClock:
    return GatedClock()


async def test_an_agent_whose_lock_is_held_is_served_and_one_whose_lock_another_pod_holds_is_not(clock):
    pod = Pod(clock, ScriptedLocks(clock, {AGENT}), agents=(AGENT, SECOND_AGENT))
    task = pod.start()
    await pod.until_spent(AGENT)

    await pod.stopped(task)

    assert pod.events == [("started", AGENT), ("ended", AGENT)]
    assert list(pod.locks.asked[0]) == [AGENT, SECOND_AGENT]


async def test_an_agent_is_not_served_before_the_grace_has_passed_after_its_lock_was_taken():
    """CONFIG-29, CONFIG-31."""
    clock = GatedClock(gating_the_grace=True)
    pod = Pod(clock, ScriptedLocks(clock, {AGENT}, {AGENT}, {AGENT}))
    task = pod.start()
    await pod.until_spent()

    before_the_grace = list(pod.events)
    clock.gates[TIMINGS.grace_seconds].set()
    async with asyncio.timeout(LIMIT_SECONDS):
        await pod.locks.served[AGENT].wait()
    await pod.stopped(task)

    assert before_the_grace == []


def rounds_in(events: list[tuple[str, str]]) -> list[int]:
    """The positions in the events at which a round of the lock connection began."""
    return [position for position, (what, _) in enumerate(events) if what == "hold"]


async def test_an_agent_whose_lock_is_no_longer_held_is_stopped_and_has_ended_before_the_next_round(clock):
    """LOG-22, LOG-23."""
    events: list[tuple[str, str]] = []
    unwinding = asyncio.Event()
    locks = ScriptedLocks(clock, {AGENT}, After((AGENT,), set()), trail=events)
    pod = Pod(clock, locks, events=events, unwinding=unwinding)
    task = pod.start()
    async with asyncio.timeout(LIMIT_SECONDS):
        await pod.winding_down[AGENT].wait()
    reported_while_stopping = pod.reports.reported()
    unwinding.set()
    await pod.until_spent()

    await pod.stopped(task)

    assert reported_while_stopping == [(Event.TAKEN, None)]
    assert ("ended", AGENT) in events[: rounds_in(events)[2]]
    assert pod.reports.reported() == [(Event.TAKEN, None), (Event.LOST, "hold_lost")]


class StopCause(Enum):
    HOLD_LOST = auto()
    WRITE_REFUSED = auto()
    POD_CANCELLED = auto()


@pytest.mark.parametrize(
    ("causes", "lost"),
    [
        ((StopCause.HOLD_LOST,), "hold_lost"),
        ((StopCause.WRITE_REFUSED,), "generation_stale"),
        ((StopCause.POD_CANCELLED,), None),
        ((StopCause.WRITE_REFUSED, StopCause.HOLD_LOST), "hold_lost"),
        ((StopCause.WRITE_REFUSED, StopCause.POD_CANCELLED), None),
    ],
)
async def test_a_stop_that_outlasts_the_cancel_margin_writes_one_line_for_the_agent_and_the_loss_once_it_ended(
    clock, causes, lost
):
    """LOG-23, LOG-24."""
    unwinding = asyncio.Event()
    rounds = ({AGENT}, After((AGENT,), set())) if StopCause.HOLD_LOST in causes else ({AGENT},)
    refused_writes = {AGENT} if StopCause.WRITE_REFUSED in causes else set[str]()
    pod = Pod(clock, ScriptedLocks(clock, *rounds), unwinding=unwinding, refused_writes=refused_writes)
    task = pod.start()
    if StopCause.POD_CANCELLED in causes:
        await pod.until_spent(AGENT)
        task.cancel()
    async with asyncio.timeout(LIMIT_SECONDS):
        await pod.winding_down[AGENT].wait()
        if causes != (StopCause.WRITE_REFUSED,):
            await pod.cancelled[AGENT].wait()
    clock.gates[TIMINGS.cancel_margin_seconds].set()
    await pod.reports.until(Event.STOP_OVERRAN, limit_seconds=LIMIT_SECONDS)
    await anyio.wait_all_tasks_blocked()
    reported_while_stopping = pod.reports.reported()
    unwinding.set()
    if lost is not None:
        await pod.reports.until(Event.LOST, limit_seconds=LIMIT_SECONDS)

    await pod.stopped(task)

    assert reported_while_stopping == [(Event.TAKEN, None), (Event.STOP_OVERRAN, None)]
    loss = [] if lost is None else [(Event.LOST, lost)]
    assert pod.reports.reported() == [(Event.TAKEN, None), (Event.STOP_OVERRAN, None), *loss]


@dataclass
class HistoriesSlowAtTheStop(KeptHistories):
    """Histories whose writes hold until ``release`` is set, through a cancel too: a store slow to take a write."""

    writing: asyncio.Event = field(default_factory=asyncio.Event)
    release: asyncio.Event = field(default_factory=asyncio.Event)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        self.writing.set()
        try:
            await self.release.wait()
        except asyncio.CancelledError:
            await self.release.wait()
            raise
        await super().write(client_id, generation, delta, turns)


@pytest.mark.parametrize(
    ("writes_through_a_child", "ends_with_the_write", "reported"),
    [
        (False, True, [(Event.TAKEN, None)]),
        (True, True, [(Event.TAKEN, None)]),
        (False, False, [(Event.TAKEN, None), (Event.STOP_OVERRAN, None)]),
    ],
)
async def test_a_write_in_flight_when_the_cancel_margin_ends_writes_no_overrun_line_unless_the_stop_outlasts_it(
    clock, writes_through_a_child, ends_with_the_write, reported
):
    histories = HistoriesSlowAtTheStop()
    unwinding = asyncio.Event()
    if ends_with_the_write:
        unwinding.set()
    pod = Pod(
        clock,
        ScriptedLocks(clock, {AGENT}),
        histories=histories,
        unwinding=unwinding,
        writes_on_his_stop=True,
        writes_through_a_child=writes_through_a_child,
    )
    task = pod.start()
    await pod.until_spent(AGENT)
    task.cancel()
    async with asyncio.timeout(LIMIT_SECONDS):
        await histories.writing.wait()
    margin = clock.gates[TIMINGS.cancel_margin_seconds]
    margin.set()
    await anyio.wait_all_tasks_blocked()
    margin.clear()
    histories.release.set()
    if not ends_with_the_write:
        margin.set()
        await pod.reports.until(Event.STOP_OVERRAN, limit_seconds=LIMIT_SECONDS)
        unwinding.set()
    async with asyncio.timeout(LIMIT_SECONDS):
        (ended,) = await asyncio.gather(task, return_exceptions=True)

    assert isinstance(ended, asyncio.CancelledError)
    assert pod.reports.reported() == reported


@pytest.mark.parametrize(
    ("refusal", "code"),
    [
        (StaleGenerationError(), "generation_stale"),
        (OrdinalReusedError(STORE_DEFECT_CODE), STORE_DEFECT_CODE),
        (AgentRowsDefectError(STORE_DEFECT_CODE), STORE_DEFECT_CODE),
    ],
    ids=["another pod took him", "the record holds another entry at an ordinal", "a row of his no write made"],
)
async def test_a_refusal_of_his_store_stops_him_and_a_later_round_that_holds_him_serves_him_under_a_new_generation(
    clock, refusal, code
):
    pod = Pod(clock, ScriptedLocks(clock, {AGENT}, After((AGENT,), {AGENT}), {AGENT}), defect_of={AGENT: refusal})
    task = pod.start()
    await pod.until_spent(AGENT)
    async with asyncio.timeout(LIMIT_SECONDS):
        await pod.served_again.wait()

    await pod.stopped(task)

    assert [each for each in pod.events if each[0] != "hold"][:3] == [
        ("started", AGENT),
        ("ended", AGENT),
        ("started", AGENT),
    ]
    assert pod.reports.reported()[:3] == [(Event.TAKEN, None), (Event.LOST, code), (Event.TAKEN, None)]
    assert pod.histories.generations[AGENT] == 2


@dataclass
class HistoriesWrittenUntilTheTakeover(KeptHistories):
    """Histories whose former owner's last write commits as the takeover renews the generation: what loads before the
    renewal lacks it."""

    last_written: dict[str, KeptHistory] = field(default_factory=dict[str, KeptHistory])

    async def take_over(self, client_id: str) -> int:
        self.kept[client_id] = self.last_written[client_id]
        return await super().take_over(client_id)


async def test_an_agent_taken_over_is_served_with_the_history_kept_after_the_takeover(clock):
    before = KeptHistory(3, (said(4, "four"),), 1, ())
    after = KeptHistory(3, (said(4, "four"), said(5, "five")), 1, ())
    histories = HistoriesWrittenUntilTheTakeover(kept={AGENT: before}, last_written={AGENT: after})
    pod = Pod(clock, ScriptedLocks(clock, {AGENT}), histories=histories)
    task = pod.start()
    await pod.until_spent(AGENT)

    await pod.stopped(task)

    assert [owned.history for owned in pod.served_with] == [after]


@dataclass
class HistoriesRefusingATakeover(KeptHistories):
    """Histories whose store refuses the takeover of one agent, or the load that follows it."""

    refused: str = AGENT
    refusal: Exception = field(default_factory=lambda: StoreUnavailableError("store_unreachable"))
    in_load: bool = False

    async def take_over(self, client_id: str) -> int:
        if client_id == self.refused and not self.in_load:
            raise self.refusal
        return await super().take_over(client_id)

    async def load(self, client_id: str) -> KeptHistory:
        if client_id == self.refused and self.in_load:
            raise self.refusal
        return await super().load(client_id)


@pytest.mark.parametrize(
    ("refusal", "in_load", "code"),
    [
        (StoreUnavailableError("store_unreachable"), False, "store_unreachable"),
        (StoreUnavailableError("store_unreachable"), True, "store_unreachable"),
        (AgentRowsDefectError(STORE_DEFECT_CODE), True, STORE_DEFECT_CODE),
    ],
    ids=["the store cannot be reached", "the store is lost at the load", "his rows are no state a write leaves"],
)
async def test_a_takeover_the_store_refuses_is_reported_and_that_agent_alone_is_not_served(
    clock, refusal, in_load, code
):
    """LOG-23."""
    histories = HistoriesRefusingATakeover(refusal=refusal, in_load=in_load)
    pod = Pod(clock, ScriptedLocks(clock, {AGENT, SECOND_AGENT}), agents=(AGENT, SECOND_AGENT), histories=histories)
    task = pod.start()
    await pod.until_spent(SECOND_AGENT)
    await pod.reports.until(Event.LOST, limit_seconds=LIMIT_SECONDS)

    await pod.stopped(task)

    assert {agent for kind, agent in pod.events if kind == "started"} == {SECOND_AGENT}
    assert (Event.LOST, code) in pod.reports.reported()


async def test_a_lost_lock_connection_stops_every_agent_and_the_pod_takes_them_again_when_it_holds_them(clock):
    events: list[tuple[str, str]] = []
    unwinding = asyncio.Event()
    locks = ScriptedLocks(clock, {AGENT, SECOND_AGENT}, After((AGENT, SECOND_AGENT), LOST), {AGENT}, trail=events)
    pod = Pod(clock, locks, agents=(AGENT, SECOND_AGENT), events=events, unwinding=unwinding)
    task = pod.start()
    async with asyncio.timeout(LIMIT_SECONDS):
        await pod.winding_down[AGENT].wait()
        await pod.winding_down[SECOND_AGENT].wait()
    unwinding.set()
    await pod.until_spent()

    await pod.stopped(task)

    before_the_third_round = events[: rounds_in(events)[2]]
    assert ("ended", AGENT) in before_the_third_round
    assert ("ended", SECOND_AGENT) in before_the_third_round
    assert [each for each in events if each[0] != "hold"] == [
        ("started", AGENT),
        ("started", SECOND_AGENT),
        ("ended", AGENT),
        ("ended", SECOND_AGENT),
        ("started", AGENT),
        ("ended", AGENT),
    ]


async def test_a_round_starts_one_contend_interval_after_the_start_of_the_one_before(clock):
    """CONFIG-26."""
    pod = Pod(clock, ScriptedLocks(clock, set(), set(), seconds_per_round=0.75))
    task = pod.start()
    await pod.until_spent()

    await pod.stopped(task)

    assert clock.slept == [TIMINGS.contend_seconds - 0.75, TIMINGS.contend_seconds - 0.75]


async def test_a_pod_whose_lock_connection_never_answers_is_not_contending(clock):
    pod = Pod(clock, ScriptedLocks(clock, LOST, LOST))
    task = pod.start()
    await pod.until_spent()

    await pod.stopped(task)

    assert pod.contending == 0


async def test_an_outage_of_the_lock_connection_is_reported_once_and_so_is_its_end(clock):
    pod = Pod(clock, ScriptedLocks(clock, LOST, LOST, set(), set()))
    task = pod.start()
    await pod.until_spent()

    await pod.stopped(task)

    assert pod.reports.reported() == [(Event.STORE_FAILED, "store_unreachable"), (Event.STORE_RESUMED, None)]


@pytest.mark.parametrize(
    ("defect", "in_load"),
    [
        (ValueError("a defect"), False),
        (StoreDefectError(STORE_DEFECT_CODE), False),
        (StoreDefectError(STORE_DEFECT_CODE), True),
    ],
    ids=["a bug while he is served", "a store defect while he is served", "a store defect at his load"],
)
async def test_a_defect_of_one_agent_ends_the_pod_and_stops_the_other_agents(clock, defect, in_load):
    histories = HistoriesRefusingATakeover(refusal=defect, in_load=True) if in_load else KeptHistories()
    pod = Pod(
        clock,
        ScriptedLocks(clock, {AGENT, SECOND_AGENT}),
        agents=(AGENT, SECOND_AGENT),
        defect_of={} if in_load else {AGENT: defect},
        histories=histories,
    )
    task = pod.start()

    async with asyncio.timeout(LIMIT_SECONDS):
        (ended,) = await asyncio.gather(task, return_exceptions=True)

    assert isinstance(ended, ExceptionGroup)
    assert ended.exceptions == (defect,)
    assert ("ended", SECOND_AGENT) in pod.events


async def test_a_cancelled_pod_ends_cancelled_after_every_agent_has_ended(clock):
    pod = Pod(clock, ScriptedLocks(clock, {AGENT, SECOND_AGENT}), agents=(AGENT, SECOND_AGENT))
    task = pod.start()
    await pod.until_spent(AGENT, SECOND_AGENT)

    ended = await pod.stopped(task)

    assert isinstance(ended, asyncio.CancelledError)
    assert set(pod.events[2:]) == {("ended", AGENT), ("ended", SECOND_AGENT)}
