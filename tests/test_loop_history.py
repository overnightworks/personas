"""The whole runner, the history: what an agent took in at his call places is told to every turn of his."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import completion
from agents.turn import Principal, person_fingerprint

from personas.decision import BACKOFF_BASE_SECONDS
from personas.entries import HistoryDelta, KeptLine, KeptTurns, entry_size
from personas.failures import (
    STORE_DEFECT_CODE,
    STORE_TIMEOUT_CODE,
    STORE_UNREACHABLE_CODE,
    StaleGenerationError,
    StoreDefectError,
    StoreUnavailableError,
)
from personas.reporting import Event
from tests.support.app_driving import said_and_taken, settled, waits
from tests.support.call import ADDRESSED, ANSWER, PERSON, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import FakeClock, HeldCallTimes, SweepClock
from tests.support.gateway import BUDGET_SPENT, Gateway, says, says_after_a_hold
from tests.support.history import (
    OTHER_CALL_ID,
    REMARK,
    SPEAKER,
    STATE_BYTES,
    TABLE,
    a_tools_load,
    act_entry,
    after_start,
    answered,
    bounded_history,
    entry,
    histories,
    history_gained,
    history_of,
    serving,
    told_line_bytes,
    url_of,
    view_entry,
    view_turns,
    woke_at_lines,
    woke_at_table,
    written_turns,
)
from tests.support.history_holding import HistoriesHoldingTheAddressedLine
from tests.support.hopin import LIMIT_SECONDS, PLAY_TOOL, SAY_TOOL
from tests.support.hopin_places import ACCEPTED_NAME, ISSUER
from tests.support.ownership import KeptHistories
from tests.support.realm import AGENT_NAME
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active, paused
from tests.support.told import read_result
from tests.support.voice import a_voice_call

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

BLOCK_BYTES = entry_size(a_tools_load(tools=(SAY_TOOL,)))
"""What the block of the call's app adds to a history that is bounded: its load's tool names."""

SECOND_AGENT, SECOND_SUBJECT, SECOND_NAME = "agent-bach", "agent-subject-2", "Bach"


async def test_a_line_said_in_a_call_of_one_app_is_told_to_his_view_turn_of_another_app_after_a_silent_written_turn(
    runner, other
):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    other.stand(SUBJECT, serving())
    state = waits(other, 1)
    await runner.gateway.until_turns(1, why="view")

    (written,) = written_turns(runner)
    assert written.woke_seqs == [1]
    (opening,) = view_turns(runner)
    assert opening.room == {
        "you": AGENT_NAME,
        "history": history_of(
            [entry(url_of(runner, 0), PLACE_ID, REMARK), view_entry(url_of(runner, 1), state, revision=1)]
        ),
        "woke": woke_at_table(url_of(runner, 1), 1),
    }
    assert runner.app.said == []


async def test_a_line_read_in_the_same_wake_as_the_view_of_its_own_app_is_told_with_that_app(runner):
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    runner.app.show_view(TABLE.id, 1, {"hand": "empty"}, awaits_you=False)
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await runner.app.until_view_read(TABLE)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, REMARK)
    state = waits(runner.app, 2)
    await runner.gateway.until_turns(1, why="view")

    (opening,) = view_turns(runner)
    assert opening.room["woke"]["app"] == url_of(runner, 0)
    assert opening.room["history"] == history_of(
        [
            view_entry(url_of(runner, 0), {"hand": "empty"}, revision=1, awaits_you=False),
            entry(url_of(runner, 0), PLACE_ID, REMARK),
            view_entry(url_of(runner, 0), state, revision=2),
        ]
    )


async def test_lines_of_two_calls_of_two_apps_are_told_in_the_order_they_were_taken_each_with_its_app_and_place(
    runner, other
):
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    other.stand(SUBJECT, active(OTHER_CALL_ID))
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await other.until_window_read(OTHER_CALL_ID)
    await said_and_taken(runner.app, PLACE_ID, "opening line")
    await said_and_taken(other, OTHER_CALL_ID, "second")
    await said_and_taken(runner.app, PLACE_ID, "third")
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of(
            [
                entry(url_of(runner, 0), PLACE_ID, "opening line"),
                entry(url_of(runner, 1), OTHER_CALL_ID, "second"),
                entry(url_of(runner, 0), PLACE_ID, "third", seq=2),
                view_entry(url_of(runner, 0), state, revision=1),
            ]
        )
    ]


async def test_his_own_line_is_told_as_his_own_and_starts_no_turn(runner):
    """TURNS-5, TURNS-11."""
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, author=SUBJECT, name=AGENT_NAME)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of(
            [
                entry(url_of(runner, 0), PLACE_ID, REMARK, name=AGENT_NAME, own=True),
                view_entry(url_of(runner, 0), state, revision=1),
            ]
        )
    ]
    assert len(runner.gateway.openings()) == 1


async def test_a_line_stays_told_after_the_call_it_was_said_in_left_the_standing(runner):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    runner.app.stand(SUBJECT, serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of([entry(url_of(runner, 0), PLACE_ID, REMARK), view_entry(url_of(runner, 0), state, revision=1)])
    ]


async def test_what_was_said_before_the_runner_started_is_not_told_and_what_is_said_after_is_told_at_the_next_revision(
    runner,
):
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, "before the start")
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    first = waits(runner.app, 1)
    runner.start()
    await runner.gateway.until_turns(1, why="view")
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    second = waits(runner.app, 2)
    await runner.gateway.until_turns(2, why="view")

    app_url = url_of(runner, 0)
    assert histories(runner) == [
        history_of([view_entry(app_url, first, revision=1)]),
        history_of(
            [
                view_entry(app_url, first, revision=1),
                entry(app_url, PLACE_ID, REMARK, seq=2),
                view_entry(app_url, second, revision=2),
            ]
        ),
    ]


async def test_lines_past_the_bound_leave_the_oldest_out_and_the_history_says_so(runner):
    runner.config = bounded_history(runner.config, 2 * told_line_bytes("line-1") + STATE_BYTES + BLOCK_BYTES)
    await restarted_in_the_call(runner)
    for number in (1, 2, 3):
        await said_and_taken(runner.app, PLACE_ID, f"line-{number}")
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of(
            [
                entry(url_of(runner, 0), PLACE_ID, "line-2", seq=2),
                entry(url_of(runner, 0), PLACE_ID, "line-3", seq=3),
                view_entry(url_of(runner, 0), state, revision=1),
            ],
            older_dropped=True,
        )
    ]


async def test_a_turn_is_told_as_many_of_the_newest_lines_as_the_bytes_they_are_told_as_fit_the_bound(runner):
    app = url_of(runner, 0)
    runner.config = bounded_history(
        runner.config,
        told_line_bytes("second", seq=2) + told_line_bytes(ADDRESSED, seq=3) + BLOCK_BYTES,
    )
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, "opening line")
    await said_and_taken(runner.app, PLACE_ID, "second")
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    written = await runner.gateway.until_written_turn(PLACE_ID, 3)

    assert written.room["history"] == history_of(
        [entry(app, PLACE_ID, "second", seq=2), entry(app, PLACE_ID, ADDRESSED, seq=3)], older_dropped=True
    )


class DownStore:
    """A store that keeps nothing and cannot be read."""

    async def keep(self, read) -> None:
        raise StoreUnavailableError(STORE_UNREACHABLE_CODE)


@pytest.mark.parametrize(
    ("store", "failures"),
    [(None, 0), (DownStore(), 1)],
    ids=["no memory is configured", "the memory's store is down"],
)
async def test_the_history_is_told_with_no_memory_and_with_a_store_that_is_down_and_no_day_is_told(
    runner, store, failures
):
    if store is not None:
        runner.remember_in(store)
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    (opening,) = view_turns(runner)
    assert opening.room["history"] == history_of(
        [entry(url_of(runner, 0), PLACE_ID, REMARK), view_entry(url_of(runner, 0), state, revision=1)]
    )
    assert [code for event, code in runner.reports.reported() if event is Event.STORE_FAILED] == [
        STORE_UNREACHABLE_CODE
    ] * (failures)


class HistoriesDownForTheRemark(KeptHistories):
    """Histories whose store cannot take the first two writes that hold the remark, an act that wakes no turn and is
    the last thing taken: one outage of two failed writes."""

    refusals_left: int = 2

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        entries = () if delta is None else history_gained(delta)
        holds_the_remark = any(isinstance(each, KeptLine) and each.text == REMARK for each in entries)
        if holds_the_remark and self.refusals_left:
            self.refusals_left -= 1
            raise StoreUnavailableError(STORE_UNREACHABLE_CODE)
        await super().write(client_id, generation, delta, turns)


@dataclass
class HistoriesHungOnTheRemark(KeptHistories):
    """Histories whose first write that holds the remark hangs until it is cancelled: a write in flight when the pod
    stops."""

    hung: asyncio.Event = field(default_factory=asyncio.Event)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        entries = () if delta is None else history_gained(delta)
        if not self.hung.is_set() and any(isinstance(each, KeptLine) and each.text == REMARK for each in entries):
            self.hung.set()
            await asyncio.Event().wait()
        await super().write(client_id, generation, delta, turns)


async def test_a_write_in_flight_when_the_pod_stops_is_written_again_before_the_agent_ends(runner):
    runner.histories = HistoriesHungOnTheRemark()
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, act=True)
    await runner.histories.hung.wait()

    runner.task.cancel()
    await asyncio.gather(runner.task, return_exceptions=True)

    entries = runner.histories.entries()
    assert REMARK in [each.text for each in entries if isinstance(each, KeptLine)]


async def test_a_turn_reaches_the_gateway_only_once_the_write_that_holds_its_claim_was_taken(runner):
    runner.histories = HistoriesHoldingTheAddressedLine()
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.histories.reached.wait()
    await settled(runner.app)
    requested_while_the_write_waited = runner.gateway.arrivals
    runner.histories.release.set()
    await runner.gateway.until_turns(1, why="lines")

    assert requested_while_the_write_waited == 0


@dataclass
class HistoriesFailingOnTheStop(HistoriesHungOnTheRemark):
    """Histories whose first write that holds the remark hangs until it is cancelled, and whose every write after it
    fails with ``failure``, or hangs too without one, past its bound at once as ``hangs_past_its_bound`` says: a store
    that does not answer while the pod stops."""

    failure: Exception | None = field(default_factory=lambda: StoreUnavailableError(STORE_TIMEOUT_CODE))
    hangs_past_its_bound: Callable[[], None] = field(kw_only=True)

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        if self.hung.is_set():
            if self.failure is None:
                self.hangs_past_its_bound()
                await asyncio.Event().wait()
            raise self.failure
        await super().write(client_id, generation, delta, turns)


@pytest.mark.parametrize(
    ("failure", "codes"),
    [
        (StoreUnavailableError(STORE_TIMEOUT_CODE), [STORE_TIMEOUT_CODE]),
        (StoreDefectError(STORE_DEFECT_CODE), [STORE_DEFECT_CODE]),
        (None, [STORE_TIMEOUT_CODE]),
        (StaleGenerationError(), []),
    ],
    ids=["unavailable", "defect", "past-the-margin", "fenced"],
)
async def test_a_write_the_store_fails_while_the_pod_stops_is_reported_unless_fenced_and_the_agent_ends_cancelled(
    runner, failure, codes
):
    margin = 3600.0
    held = HeldCallTimes(runner.clock)
    runner.histories = HistoriesFailingOnTheStop(
        failure=failure, hangs_past_its_bound=lambda: held.pass_the_call_time_of_up_to(margin)
    )
    runner.config = replace(runner.config, ownership=replace(runner.config.ownership, cancel_margin_seconds=margin))
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, act=True)
    await runner.histories.hung.wait()

    runner.task.cancel()
    async with asyncio.timeout(LIMIT_SECONDS):
        (ended,) = await asyncio.gather(runner.task, return_exceptions=True)

    assert isinstance(ended, asyncio.CancelledError)
    assert [each for event, each in runner.reports.reported() if event is Event.STORE_FAILED] == codes


@dataclass
class HistoriesSlowToStop(HistoriesHungOnTheRemark):
    """Histories whose write in flight when the pod stops takes ``seconds`` on ``clock`` to end, and whose every write
    after it hangs: a store that holds the stop up for its whole margin."""

    clock: FakeClock = field(default_factory=FakeClock)
    seconds: float = 0.0

    async def write(self, client_id: str, generation: int, delta: HistoryDelta | None, turns: KeptTurns) -> None:
        if self.hung.is_set():
            await asyncio.Event().wait()
        try:
            await super().write(client_id, generation, delta, turns)
        finally:
            if self.hung.is_set():
                self.clock.time += self.seconds


async def test_a_stop_whose_margin_the_write_in_flight_took_gives_the_last_write_no_time_and_reports_it(runner):
    margin = 3600.0
    runner.histories = HistoriesSlowToStop(clock=runner.clock, seconds=margin)
    runner.config = replace(runner.config, ownership=replace(runner.config.ownership, cancel_margin_seconds=margin))
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, act=True)
    await runner.histories.hung.wait()

    runner.task.cancel()
    async with asyncio.timeout(LIMIT_SECONDS):
        (ended,) = await asyncio.gather(runner.task, return_exceptions=True)

    assert isinstance(ended, asyncio.CancelledError)
    assert [each for event, each in runner.reports.reported() if event is Event.STORE_FAILED] == [STORE_TIMEOUT_CODE]


async def test_a_write_of_the_history_the_store_cannot_take_is_reported_once_and_tried_again_until_it_is_taken(
    runner,
):
    runner.histories = HistoriesDownForTheRemark()
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, act=True)
    await runner.reports.until(Event.STORE_RESUMED)

    entries = runner.histories.entries()
    assert [each.text for each in entries if isinstance(each, KeptLine)] == [REMARK]
    assert [code for event, code in runner.reports.reported() if event is Event.STORE_FAILED] == [
        STORE_UNREACHABLE_CODE
    ]


async def test_a_view_turn_starts_at_once_told_what_the_history_holds_while_a_window_read_of_another_app_is_held(
    runner, other
):
    other.stand(SUBJECT, active(OTHER_CALL_ID))
    await restarted_in_the_call(runner)
    await other.until_window_read(OTHER_CALL_ID)
    release = other.hold_next_window_read()
    other.speak(OTHER_CALL_ID, PERSON, SPEAKER, REMARK)
    await other.until_window_read_held()
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    first = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")
    release.set()
    await settled(other)
    second = waits(runner.app, 2)
    await runner.gateway.until_turns(2, why="view")

    table = url_of(runner, 0)
    assert histories(runner) == [
        history_of([view_entry(table, first, revision=1)]),
        history_of(
            [
                view_entry(table, first, revision=1),
                entry(url_of(runner, 1), OTHER_CALL_ID, REMARK),
                view_entry(table, second, revision=2),
            ]
        ),
    ]


async def test_a_line_said_while_the_call_is_paused_is_never_in_the_history(runner):
    await restarted_in_the_call(runner)
    runner.app.stand(SUBJECT, paused(PLACE_ID))
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, REMARK)
    await settled(runner.app)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [history_of([view_entry(url_of(runner, 0), state, revision=1)])]


async def test_a_new_generation_of_the_call_adds_its_lines_from_the_start_and_keeps_the_earlier_ones(runner):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, "earlier")
    runner.app.join(PLACE_ID)
    await said_and_taken(runner.app, PLACE_ID, "later")
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of(
            [
                entry(url_of(runner, 0), PLACE_ID, "earlier"),
                entry(url_of(runner, 0), PLACE_ID, "later"),
                view_entry(url_of(runner, 0), state, revision=1),
            ]
        )
    ]


async def test_a_line_heard_at_a_voice_place_is_told_to_a_view_turn_of_another_app_and_to_the_spoken_turn(
    runner, other
):
    await a_voice_call(runner, completion("Aloud."), completion("done"))
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)
    other.stand(SUBJECT, serving())
    waits(other, 1)
    await runner.gateway.until_requested(2)

    (told,) = histories(runner)
    assert (url_of(runner, 0), PLACE_ID, ADDRESSED) in [
        (each["app"], each["place"]["id"], each["text"]) for each in told["entries"] if each["entry"] == "line"
    ]


async def test_a_window_read_again_with_the_same_lines_tells_each_line_once(runner):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    reads = runner.app.window_reads(PLACE_ID)
    await settled(runner.app)
    await runner.app.until_window_read(PLACE_ID, reads + 1)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of([entry(url_of(runner, 0), PLACE_ID, REMARK), view_entry(url_of(runner, 0), state, revision=1)])
    ]


async def test_a_line_said_while_a_view_turn_runs_holds_its_call_once_and_is_told_to_the_next_turn_with_the_recall(
    runner, other
):
    """TURNS-20."""
    runner.gateway = Gateway(*says_after_a_hold(TABLE.id, ANSWER, tool=PLAY_TOOL))
    running = runner.gateway.hold_request(1)
    other.stand(SUBJECT, serving())
    await restarted_in_the_call(runner)
    first = waits(other, 1)
    await runner.gateway.until_requested(1)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    running.set()
    await other.said_count(1)
    await runner.gateway.until_requested(3)
    second = waits(other, 2)
    await runner.gateway.until_turns(2, why="view")

    table = url_of(runner, 1)
    (held,) = read_result(runner.gateway.tool_results(2)[0])["arrived"]["entries"]
    assert held == entry(url_of(runner, 0), PLACE_ID, REMARK)
    assert histories(runner) == [
        history_of([view_entry(table, first, revision=1)]),
        history_of(
            [
                view_entry(table, first, revision=1),
                entry(url_of(runner, 0), PLACE_ID, REMARK),
                act_entry(table, PLAY_TOOL, {"place": TABLE.id, "text": ANSWER}, answered("said")),
                entry(table, TABLE.id, ANSWER, seq=1, name=ACCEPTED_NAME, own=True, place_kind=TABLE.kind),
                view_entry(table, second, revision=2),
            ]
        ),
    ]
    assert other.said == [(SUBJECT, TABLE.id, ANSWER)]


async def test_each_agent_is_told_the_history_of_his_own_places_only(runner):
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT, SECOND_NAME)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    runner.app.stand(SECOND_SUBJECT, serving())
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(2, why="view")

    told = {opening.user: opening.room["history"] for opening in view_turns(runner)}
    table = view_entry(url_of(runner, 0), state, revision=1)
    assert told == {
        person_fingerprint(Principal(iss=ISSUER, sub=SUBJECT)): history_of(
            [entry(url_of(runner, 0), PLACE_ID, REMARK), table]
        ),
        person_fingerprint(Principal(iss=ISSUER, sub=SECOND_SUBJECT)): history_of([table]),
    }


async def test_a_line_that_names_him_starts_his_written_turn_for_it_and_the_next_view_turn_told_it_too(runner, other):
    runner.gateway = Gateway(*says(PLACE_ID, ANSWER))
    await restarted_in_the_call(runner)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    await runner.app.said_count(1)
    other.stand(SUBJECT, serving())
    waits(other, 1)
    await runner.gateway.until_turns(2)

    (written,) = written_turns(runner)
    assert written.room == {
        "you": AGENT_NAME,
        "history": history_of([entry(url_of(runner, 0), PLACE_ID, ADDRESSED)]),
        "woke": woke_at_lines(url_of(runner, 0), PLACE_ID, [1]),
    }
    assert written.system.startswith(runner.files.persona_prompt)
    (told,) = histories(runner)
    assert told["entries"][0] == entry(url_of(runner, 0), PLACE_ID, ADDRESSED)


async def test_lines_said_earlier_in_the_call_are_told_in_the_order_taken_and_only_the_naming_read_woke_the_turn(
    runner,
):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, "opening line")
    await said_and_taken(runner.app, PLACE_ID, "second")
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    written = await runner.gateway.until_written_turn(PLACE_ID, 3)

    assert written.room["history"] == history_of(
        [
            entry(url_of(runner, 0), PLACE_ID, "opening line"),
            entry(url_of(runner, 0), PLACE_ID, "second", seq=2),
            entry(url_of(runner, 0), PLACE_ID, ADDRESSED, seq=3),
        ]
    )


async def test_a_line_that_names_him_in_one_app_is_told_after_the_lines_taken_in_a_call_of_another_app(runner, other):
    other.stand(SUBJECT, active(OTHER_CALL_ID))
    await restarted_in_the_call(runner)
    await other.until_window_read(OTHER_CALL_ID)
    await said_and_taken(other, OTHER_CALL_ID, REMARK)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    written = await runner.gateway.until_written_turn(PLACE_ID, 1)

    assert written.room["history"] == history_of(
        [
            entry(url_of(runner, 1), OTHER_CALL_ID, REMARK),
            entry(url_of(runner, 0), PLACE_ID, ADDRESSED),
        ]
    )
    assert written.room["woke"] == woke_at_lines(url_of(runner, 0), PLACE_ID, [1])


async def test_his_own_line_said_before_a_line_that_names_him_is_told_as_his_own_and_started_no_turn(runner):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, author=SUBJECT, name=AGENT_NAME)
    assert runner.gateway.openings() == []
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    await runner.gateway.until_turns(1, why="lines")

    (written,) = written_turns(runner)
    assert written.room["history"] == history_of(
        [
            entry(url_of(runner, 0), PLACE_ID, REMARK, name=AGENT_NAME, own=True),
            entry(url_of(runner, 0), PLACE_ID, ADDRESSED, seq=2),
        ]
    )


async def test_two_lines_taken_in_one_read_of_which_one_names_him_are_both_what_the_turn_is_for_and_start_one_turn(
    runner,
):
    await restarted_in_the_call(runner)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, REMARK)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    await runner.gateway.until_turns(1)
    await settled(runner.app)

    (written,) = runner.gateway.openings()
    assert written.woke_seqs == [1, 2]
    assert len(runner.gateway.requests) == 1


async def test_what_was_said_in_the_call_before_the_runner_started_is_told_to_no_turn_without_a_memory(runner):
    """TURNS-17."""
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, "before the start")
    await restarted_in_the_call(runner)
    runner.app.speak(PLACE_ID, PERSON, SPEAKER, ADDRESSED)
    await runner.gateway.until_turns(1, why="lines")

    (written,) = written_turns(runner)
    assert written.room["history"] == history_of([entry(url_of(runner, 0), PLACE_ID, ADDRESSED, seq=2)])


async def test_a_line_is_told_with_the_time_it_was_taken_at_and_the_turn_with_the_time_it_was_admitted_at(runner):
    """TURNS-10."""
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    runner.clock.time += 90
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of(
            [
                entry(url_of(runner, 0), PLACE_ID, REMARK),
                view_entry(url_of(runner, 0), state, revision=1, at=after_start(90)),
            ]
        )
    ]
    assert view_turns(runner)[0].own["at"] == after_start(90)


async def test_a_window_the_app_lost_enters_no_line_again_and_the_earlier_one_stays_once(runner):
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    runner.app.vanished.add(PLACE_ID)
    reads = runner.app.window_reads(PLACE_ID)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.app.until_window_read(PLACE_ID, reads + 1)
    runner.app.vanished.discard(PLACE_ID)
    await settled(runner.app)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    state = waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")

    assert histories(runner) == [
        history_of([entry(url_of(runner, 0), PLACE_ID, REMARK), view_entry(url_of(runner, 0), state, revision=1)])
    ]


async def test_no_line_state_or_name_of_the_history_reaches_a_log_line(runner, other, entry_log):
    """LOG-3."""
    name = secrets.token_hex(8)
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, REMARK, name=name)
    other.stand(SUBJECT, serving())
    state = waits(other, 1)
    await runner.gateway.until_turns(1)

    assert not [value for value in state.values() if value in entry_log.text()]
    assert name not in entry_log.text()
    assert REMARK not in entry_log.text()


async def test_a_later_turn_sends_all_the_messages_of_the_earlier_one_byte_for_byte_and_one_more(runner):
    """TURNS-9, TURNS-15."""
    runner.gateway = Gateway(*says(PLACE_ID, ANSWER, ANSWER))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed()
    say_in_the_call(runner, f"{ADDRESSED} Again.")
    await runner.reports.until_a_turn_completed(count=2)

    earlier, later = runner.gateway.openings()
    assert len(earlier.texts) == 2
    assert later.texts[: len(earlier.texts)] == earlier.texts
    assert len(later.texts) == len(earlier.texts) + 1


async def test_his_act_and_a_line_that_arrived_during_a_held_call_are_each_told_once_in_the_next_message(runner):
    runner.gateway = Gateway(*says_after_a_hold(PLACE_ID, ANSWER))
    running = runner.gateway.hold_request(1)
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    running.set()
    await runner.gateway.until_turns(2)

    earlier, later = runner.gateway.openings()
    kinds_texts = [(each["entry"], each.get("text") or each["tool"]) for each in later.own["entries"]]
    assert kinds_texts == [("line", REMARK), ("act", "say"), ("line", ANSWER)]
    assert [message.count(REMARK) for message in later.texts[1:]] == [0, 1]
    assert [message.count('["act",') for message in later.texts[1:]] == [0, 1]
    assert [each["text"] for each in earlier.own["entries"]] == [ADDRESSED]


async def test_a_turn_refused_for_a_spent_budget_adds_no_message_and_the_next_turn_tells_its_entries(runner):
    """TURNS-15."""
    runner.clock = SweepClock(BACKOFF_BASE_SECONDS)
    runner.gateway = Gateway(BUDGET_SPENT, *says(PLACE_ID, ANSWER))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, f"{ADDRESSED} First.")
    await runner.clock.until_waiting(1)
    say_in_the_call(runner, f"{ADDRESSED} Second.")
    await runner.app.until_window_read(PLACE_ID, count=2)
    runner.clock.open_gate()
    await runner.app.said_count(1)

    refused, retried = runner.gateway.openings()
    assert len(refused.texts) == 2
    assert len(retried.texts) == 3
    assert [each["seq"] for each in retried.told("line")] == [1, 2]


async def test_a_turn_cancelled_with_its_place_adds_no_message_and_the_next_turn_tells_its_entries(runner):
    """TURNS-15."""
    runner.gateway = Gateway(*says(PLACE_ID, ANSWER))
    runner.gateway.hold_request(1)
    await restarted_in_the_call(runner)
    say_in_the_call(runner, f"{ADDRESSED} First.")
    await runner.gateway.until_requested(1)
    runner.app.stand(SUBJECT, paused(PLACE_ID))
    await runner.reports.until_a_turn_ended()
    resumed_read = runner.app.hold_next_window_read()
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.app.until_window_read_held()
    say_in_the_call(runner, f"{ADDRESSED} Second.")
    resumed_read.set()
    await runner.gateway.until_turns(1)

    (next_turn,) = runner.gateway.openings()
    assert len(next_turn.texts) == 3
    assert [each["text"] for each in next_turn.told("line")] == [f"{ADDRESSED} First.", f"{ADDRESSED} Second."]


async def test_a_line_of_every_character_that_needs_an_escape_reaches_the_model_as_the_same_text_with_no_raw_separator(
    runner,
):
    """TURNS-142."""
    separators = "\N{NEXT LINE}\N{LINE SEPARATOR}\N{PARAGRAPH SEPARATOR}"
    text = f'say "hi" \\ back\nline{separators}end'
    runner.gateway = Gateway(*says(PLACE_ID, ANSWER))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, text)
    await runner.gateway.until_turns(1)

    (opening,) = runner.gateway.openings()
    assert [each["text"] for each in opening.told("line")] == [text]
    assert not set(separators) & set("".join(opening.texts))
