"""The whole runner: a pass that makes a place due writes `turn.fell_due` once, in the trace of what made it due."""

from __future__ import annotations

import secrets

import pytest
from agents.backend.fake_gateway import completion
from agents.member import PlaceFloor, SpeakRefusal

from personas.decision import BACKOFF_BASE_SECONDS
from personas.entries import KeptDue, KeptHistory, KeptTurns, Lines
from personas.reporting import Event
from tests.support.app_driving import said_and_taken, settled, shows
from tests.support.call import ADDRESSED, ANSWER, CALL_PLACE, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import SweepClock
from tests.support.gateway import BUDGET_SPENT, Gateway, says
from tests.support.history import OTHER_CALL_ID, REMARK, SPEAKER, TABLE, serving, url_of
from tests.support.hopin import a_traceparent, trace_id_of
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import GENERATION, active
from tests.support.voice import a_voice_call, holding_sentence_ends, refusing

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

HOLD_ID = "hold-1"
STANDING_READ_SECONDS, WINDOW_READ_SECONDS = 5, 7
FIELDS = {"agent_id", "app_id", "occasion", "spoken", "read_ms"}
LOGLINE_KEYS = {"event", "level", "logger", "service", "ts", "version", "trace_id"}


def event_keys(line: dict[str, object]) -> set[str]:
    """The keys of the line beside those every runner line carries."""
    return set(line) - LOGLINE_KEYS


async def test_a_line_that_makes_a_place_due_writes_one_event_in_the_trace_its_turn_wait_ends_in(runner, entry_log):
    """LOG-37, LOG-59, LOG-60, LOG-61."""
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    standing_answers = runner.app.hold_next_read()
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.app.until_read_held()
    window_answers = runner.app.hold_next_window_read()
    traceparent = a_traceparent()
    say_in_the_call(runner, ADDRESSED, traceparent=traceparent)
    runner.clock.time += STANDING_READ_SECONDS
    standing_answers.set()
    await runner.app.until_window_read_held()
    runner.clock.time += WINDOW_READ_SECONDS
    window_answers.set()
    await runner.reports.until_a_turn_ended()

    (line,) = entry_log.events("turn.fell_due")
    (wait,) = entry_log.events("turn_wait.ended")
    assert line["trace_id"] == wait["trace_id"] == trace_id_of(traceparent)
    assert event_keys(line) == FIELDS
    assert (line["occasion"], line["spoken"]) == ("line", False)
    assert line["read_ms"] == (STANDING_READ_SECONDS + WINDOW_READ_SECONDS) * 1000


async def test_a_view_revision_that_waits_for_him_writes_one_event_in_the_trace_the_view_moved_in(runner, entry_log):
    """LOG-37, LOG-61."""
    runner.gateway = Gateway(*says(TABLE.id, ANSWER))
    runner.app.stand(SUBJECT, active(TABLE.id, TABLE.kind, serves_view=True))
    traceparent = a_traceparent()
    runner.app.show_view(TABLE.id, 1, {"hand": secrets.token_hex(8)}, traceparent=traceparent)
    runner.start()
    await runner.reports.until_a_turn_ended()

    (line,) = entry_log.events("turn.fell_due")
    assert (line["occasion"], line["trace_id"]) == ("view", trace_id_of(traceparent))
    assert event_keys(line) == FIELDS
    assert line["spoken"] is False


async def test_a_hold_that_makes_a_place_due_writes_one_event_with_no_trace(runner, entry_log):
    """LOG-37, LOG-61."""
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion(ANSWER), completion("[silent]"))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)
    await runner.reports.until_a_turn_completed()
    before = len(entry_log.events("turn.fell_due"))

    runner.app.hold(PLACE_ID, HOLD_ID, ("Ada", "wait a moment"))
    await runner.reports.until(Event.HOLD_DECIDED)
    await runner.reports.until_a_turn_completed(count=2)

    (hold,) = [line for line in entry_log.events("turn.fell_due") if line["occasion"] == "hold"]
    assert len(entry_log.events("turn.fell_due")) == before + 1
    assert event_keys(hold) == FIELDS
    assert hold["spoken"] is True
    assert not hold.get("trace_id")


async def test_a_place_read_free_that_falls_due_writes_one_event_with_no_trace(runner, entry_log):
    """LOG-37, LOG-59, LOG-61."""
    await a_voice_call(runner, completion(ANSWER), completion("[silent]"))
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until(Event.SPEAK_REFUSED)
    await runner.reports.until_a_turn_completed()
    before = len(entry_log.events("turn.fell_due"))

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until_a_turn_completed(count=2)

    (free,) = [line for line in entry_log.events("turn.fell_due") if line["occasion"] == "free"]
    assert len(entry_log.events("turn.fell_due")) == before + 1
    assert event_keys(free) == FIELDS
    assert free["spoken"] is True
    assert not free.get("trace_id")


async def test_a_wake_that_makes_nothing_due_writes_no_event(runner, entry_log):
    """LOG-62."""
    await restarted_in_the_call(runner)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await settled(runner.app)

    assert entry_log.events("turn.fell_due") == []


async def a_pod_resumes_a_due_place(runner, other):
    """The store holds the call due since before the pod took him over; its turn runs."""
    due = KeptDue(url_of(runner, 0), CALL_PLACE, Lines(GENERATION, frozenset({1}), missed=False))
    runner.histories.kept[runner.agent.client_id] = KeptHistory(0, (), 0, (), KeptTurns((), (due,), 0, None))
    runner.gateway = Gateway(*says(PLACE_ID, ANSWER))
    await restarted_in_the_call(runner)
    await runner.reports.until_a_turn_completed()
    return 0


async def a_second_line_joins_the_place_that_is_due(runner, other):
    """His turn at the first app waits for the model while a line makes the call of the second app due; a second line
    joins it. The places that fell due: the first app's call and the second app's."""
    runner.gateway = Gateway(completion("done"))
    running = runner.gateway.hold_request(1)
    other.stand(SUBJECT, active(OTHER_CALL_ID), serving())
    await restarted_in_the_call(runner)
    await other.until_window_read(OTHER_CALL_ID)
    say_in_the_call(runner, REMARK)
    await runner.gateway.until_requested(1)
    await said_and_taken(other, OTHER_CALL_ID, "One line.")
    await said_and_taken(other, OTHER_CALL_ID, "A second line.")
    running.set()
    await runner.gateway.until_turns(2, why="lines")
    await runner.reports.until_a_turn_ended(count=2)
    return 2


async def a_marked_line_of_another_agent_is_taken(runner, other):
    await restarted_in_the_call(runner)
    await said_and_taken(
        runner.app, PLACE_ID, "First sentence.", author="agent-2", name=SPEAKER, spoken=True, continues=True
    )
    await settled(runner.app)
    return 0


async def a_turn_without_an_answer_makes_its_place_due_again(runner, other):
    runner.clock = SweepClock(BACKOFF_BASE_SECONDS)
    runner.gateway = Gateway(BUDGET_SPENT, *says(PLACE_ID, ANSWER))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, REMARK)
    await runner.clock.until_waiting(1)
    runner.clock.open_gate()
    await runner.reports.until_a_turn_completed()
    return 1


async def a_view_that_awaits_him_is_read_again_while_its_place_is_due(runner, other):
    """His turn at the call waits for the model while a view revision that awaits him makes the table due; the view is
    read again, moved but not to another revision. The places that fell due: the call and the table."""
    runner.gateway = Gateway(completion("done"), completion("done"))
    running = runner.gateway.hold_request(1)
    runner.app.stand(SUBJECT, active(PLACE_ID), active(TABLE.id, TABLE.kind, serves_view=True))
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    say_in_the_call(runner, REMARK)
    await runner.gateway.until_requested(1)
    await shows(runner.app, 1, awaits_you=True)
    await shows(runner.app, 1, awaits_you=True)
    running.set()
    await runner.gateway.until_turns(2)
    await runner.reports.until_a_turn_ended(count=2)
    return 2


@pytest.mark.parametrize(
    "arranged",
    [
        a_pod_resumes_a_due_place,
        a_second_line_joins_the_place_that_is_due,
        a_marked_line_of_another_agent_is_taken,
        a_turn_without_an_answer_makes_its_place_due_again,
        a_view_that_awaits_him_is_read_again_while_its_place_is_due,
    ],
    ids=[
        "a place a pod resumes",
        "a second line joins a due place",
        "a marked line",
        "a turn due again after one without an answer",
        "a view that awaits him read again while its place is due",
    ],
)
async def test_a_pass_that_makes_no_place_newly_due_writes_no_event(runner, other, entry_log, arranged):
    """LOG-62."""
    fell = await arranged(runner, other)

    assert len(entry_log.events("turn.fell_due")) == fell
