"""The whole runner over a quiet: when an agent whose entry sets ``quiet_seconds`` gets a moment of his own, what its
turn is told and what the next turn is told of it."""

from __future__ import annotations

import json
from dataclasses import replace
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_round
from agents.member import STOP_SPEAKING_TOOL, SpeakRefusal, VoiceState

from personas.decision import backoff_delay
from personas.reporting import Event
from tests.support.app_driving import settled, shows
from tests.support.call import ADDRESSED, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import ScriptedChance
from tests.support.gateway import BUDGET_SPENT, Gateway, say
from tests.support.history import a_state, serving
from tests.support.hopin import a_traceparent, trace_id_of
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import SECOND_AGENT, active
from tests.support.voice import (
    HOLD_ID,
    SAID,
    TWO_SENTENCES,
    deciding,
    ended_by,
    holding_sentence_ends,
    refusing,
)

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

NUMBER = 60.0
"""The number the agents' waits turn around in these scenarios; a drawn half makes a wait last exactly it."""
SECOND_SUBJECT = "ada-subject"
OTHER_PLACE_ID = "room-9"
AN_OPENER = "Shall we play a round?"
LONG_DURATION_SECONDS = 3600
"""A longest duration no time these scenarios pass reaches, so no sentence drops for its turn's bound."""


async def a_quiet_call(runner, *replies, number: float = NUMBER):
    """The runner restarted in a call, for an agent who takes a moment around ``number``."""
    moments = runner.give_quiet(number)
    runner.gateway = Gateway(*(replies or (completion("done"),)))
    await restarted_in_the_call(runner)
    return moments


async def after(runner, moments, seconds: float) -> None:
    """Everything said so far is taken, this much time passes and what it woke has run its pass."""
    await settled(runner.app)
    moments.pass_time(seconds)
    await settled(runner.app)


def started(entry_log) -> int:
    """How many turns have started: each writes its wait's line in the step that claims it."""
    return len(entry_log.events("turn_wait.ended"))


def quiet_wakes(runner) -> list[dict[str, object]]:
    return [turn.own["woke"] for turn in runner.gateway.turns("quiet")]


async def a_moment(runner, count: int = 1) -> None:
    """Returns once the ``count``-th moment's turn was asked of the model and every turn so far completed."""
    await runner.gateway.until_turns(count, "quiet")
    await runner.reports.until_a_turn_completed(count=len(runner.gateway.turns()))


@pytest.mark.parametrize(
    ("unit", "wait"),
    [(0.0, 30), (0.5, 60), (0.75, 75)],
    ids=["half his number at the lowest draw", "his number at the middle one", "longer at a higher one"],
)
async def test_after_a_quiet_he_gets_one_turn_told_why_and_for_how_many_whole_seconds(runner, entry_log, unit, wait):
    """TURNS-168, TURNS-173, TURNS-179."""
    runner.chance = ScriptedChance(unit, 0.5)
    moments = await a_quiet_call(runner)

    await after(runner, moments, wait - 1)
    assert started(entry_log) == 0
    await after(runner, moments, 1.7)
    await a_moment(runner)

    assert quiet_wakes(runner) == [
        {"why": "quiet", "app": runner.app_url, "place": {"kind": "call", "id": PLACE_ID}, "seconds": wait}
    ]
    assert started(entry_log) == 1


@pytest.mark.parametrize(
    ("reply", "voice_state", "spoken", "aloud"),
    [
        (AN_OPENER, None, [AN_OPENER], True),
        ("[silent]", None, [], True),
        ("done", VoiceState.UNAVAILABLE, [], False),
    ],
    ids=["a spoken sentence is sent", "a silent answer sends nothing", "written where his voice is unavailable"],
)
async def test_a_moment_at_a_voice_app_is_spoken(runner, reply, voice_state, spoken, aloud):
    """TURNS-180."""
    moments = runner.give_quiet(NUMBER)
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion(reply))
    await restarted_in_the_call(runner)
    if voice_state is not None:
        runner.app.state_voice(PLACE_ID, voice_state)

    await after(runner, moments, NUMBER)
    await a_moment(runner)
    await settled(runner.app)

    assert quiet_wakes(runner)[0].get("aloud", False) is aloud
    assert [text for _, _, text in runner.app.spoken] == spoken
    assert runner.app.said == []


@pytest.mark.parametrize(
    ("first", "second", "wait"),
    [(0.0, 0.5, 60), (0.99, 0.0, 30)],
    ids=["a new wait that ends later", "a new wait that ends earlier"],
)
async def test_a_new_line_starts_the_wait_anew(runner, entry_log, first, second, wait):
    """TURNS-169."""
    runner.chance = ScriptedChance(first, second)
    moments = await a_quiet_call(runner)
    await after(runner, moments, 10)
    say_in_the_call(runner, "Nods.", act=True)

    await after(runner, moments, wait - 1)
    assert started(entry_log) == 0
    await after(runner, moments, 1)
    await a_moment(runner)

    assert [woke["seconds"] for woke in quiet_wakes(runner)] == [wait]


async def test_the_end_of_a_turn_of_his_starts_the_wait_anew(runner, entry_log):
    """TURNS-169."""
    moments = await a_quiet_call(runner)
    running = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    await after(runner, moments, 45)
    running.set()
    await runner.reports.until_a_turn_completed()

    await after(runner, moments, 59)
    assert started(entry_log) == 1
    await after(runner, moments, 1)
    await a_moment(runner)

    assert [woke["seconds"] for woke in quiet_wakes(runner)] == [105]


async def test_his_own_line_starts_the_wait_anew_and_the_quiet_still_counts_from_the_others(runner, entry_log):
    """TURNS-169, TURNS-171."""
    runner.chance = ScriptedChance(0.5, 0.0)
    moments = await a_quiet_call(runner)
    await after(runner, moments, 50)
    say_in_the_call(runner, "Hm.", author=SUBJECT, name="Mozart")

    await after(runner, moments, 29)
    assert started(entry_log) == 0
    await after(runner, moments, 1)
    await a_moment(runner)

    assert [woke["seconds"] for woke in quiet_wakes(runner)] == [80]


async def test_a_views_revision_and_a_read_without_lines_do_not_start_the_wait_anew(runner):
    """TURNS-169."""
    runner.give_quiet(NUMBER)
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await shows(runner.app, 1)
    drawn = runner.chance.drawn

    await shows(runner.app, 2)
    await settled(runner.app)

    assert runner.chance.drawn == drawn


async def test_after_a_moment_with_no_line_since_the_next_wait_turns_around_the_quiet_so_far(runner, entry_log):
    """TURNS-172."""
    moments = await a_quiet_call(runner)
    await after(runner, moments, NUMBER)
    await a_moment(runner)

    for turns, wait in ((2, 60), (3, 120)):
        await after(runner, moments, wait - 1)
        assert started(entry_log) == turns - 1
        await after(runner, moments, 1)
        await a_moment(runner, turns)

    assert [woke["seconds"] for woke in quiet_wakes(runner)] == [60, 120, 240]


async def test_no_moment_starts_while_a_turn_of_his_runs_and_the_next_wait_is_drawn_all_the_same(runner, entry_log):
    """TURNS-174."""
    moments = await a_quiet_call(runner)
    running = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    await settled(runner.app)
    drawn = runner.chance.drawn

    await after(runner, moments, NUMBER)

    assert runner.chance.drawn == drawn + 1
    running.set()
    await runner.reports.until_a_turn_completed()
    await settled(runner.app)
    assert started(entry_log) == 1
    await after(runner, moments, NUMBER)
    await a_moment(runner)


async def test_a_moment_without_an_answer_pauses_his_turns_and_is_not_due_again(runner, entry_log):
    """TURNS-174, TURNS-181."""
    moments = await a_quiet_call(runner, BUDGET_SPENT, completion("done"), number=0.5)
    await after(runner, moments, 0.5)
    await runner.reports.until(Event.PAUSED)
    await runner.reports.until_a_turn_ended()

    # The pause of one second holds the end of the next wait, and nothing is due once it is over.
    await after(runner, moments, 0.5)
    await after(runner, moments, 0.75)
    assert started(entry_log) == 1
    await after(runner, moments, 0.25)
    await runner.gateway.until_turns(2, "quiet")

    assert [turn.own["woke"]["why"] for turn in runner.gateway.turns()] == ["quiet", "quiet"]
    assert quiet_wakes(runner)[-1]["seconds"] == 2


async def test_no_moment_starts_while_a_view_waits_for_him(runner, entry_log):
    """TURNS-175."""
    moments = runner.give_quiet(NUMBER)
    runner.gateway = Gateway(completion("done"))
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await shows(runner.app, 1, awaits_you=True)
    await runner.reports.until_a_turn_completed()

    await after(runner, moments, NUMBER)
    assert started(entry_log) == 1
    await shows(runner.app, 2)
    await after(runner, moments, NUMBER)
    await runner.gateway.until_turns(1, "quiet")

    assert [woke["place"]["id"] for woke in quiet_wakes(runner)] == [PLACE_ID]


async def test_a_place_that_stops_serving_a_view_takes_its_waiting_view_with_it(runner):
    """TURNS-175."""
    moments = runner.give_quiet(NUMBER)
    runner.gateway = Gateway(completion("done"))
    runner.app.stand(SUBJECT, active(PLACE_ID, serves_view=True))
    runner.app.show_view(PLACE_ID, 1, a_state(), awaits_you=True)
    runner.start()
    await runner.reports.until_a_turn_completed()

    runner.app.stand(SUBJECT, active(PLACE_ID))
    await after(runner, moments, NUMBER)
    await a_moment(runner)


async def test_no_moment_starts_while_a_sentence_of_his_is_not_said_yet(runner, entry_log):
    """TURNS-175."""
    moments = runner.give_quiet(NUMBER)
    holding_sentence_ends(runner)
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion(TWO_SENTENCES), completion("[silent]"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    await runner.reports.until_a_turn_completed()

    await after(runner, moments, NUMBER)
    assert started(entry_log) == 1
    runner.app.end_sentence()
    await runner.app.spoken_count(2)
    runner.app.end_sentence()
    await after(runner, moments, NUMBER)
    await runner.gateway.until_turns(1, "quiet")


async def test_no_moment_starts_while_a_hold_stands_a_wordless_one_included(runner, entry_log):
    """TURNS-169, TURNS-175, LOG-56."""
    moments = runner.give_quiet(NUMBER)
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    runner.app.hold_wordless(PLACE_ID, HOLD_ID, ("Ada", "…"))

    await after(runner, moments, NUMBER)
    assert started(entry_log) == 0
    runner.app.go_on(PLACE_ID)
    await after(runner, moments, NUMBER)
    await runner.reports.until_a_turn_completed()

    assert [line["quiet_ms"] for line in entry_log.events("turn.ended")] == [120_000]


@pytest.mark.parametrize("standings", [(), (serving(),)], ids=["no place", "only a place with a view"])
async def test_no_wait_runs_while_he_holds_no_talking_place_and_the_first_read_of_one_starts_it(
    runner, entry_log, standings
):
    """TURNS-170."""
    moments = runner.give_quiet(1e-9)
    runner.gateway = Gateway(completion("done"))
    runner.app.stand(SUBJECT, *standings)
    runner.start()
    await runner.app.until_standing_read()
    await after(runner, moments, NUMBER)
    assert runner.chance.drawn == 0

    runner.app.stand(SUBJECT, *standings, active(PLACE_ID))
    await runner.app.until_window_read(PLACE_ID)
    await settled(runner.app)
    assert runner.chance.drawn == 1
    runner.app.stand(SUBJECT, *standings)
    await after(runner, moments, NUMBER)

    assert runner.chance.drawn == 1
    assert started(entry_log) == 0


async def test_an_agent_whose_entry_has_no_number_waits_for_no_moment_and_draws_nothing(runner):
    """CONFIG-40."""
    await restarted_in_the_call(runner)
    await settled(runner.app)

    assert runner.chance.drawn == 0
    assert runner.clock.slept == []


async def test_a_person_who_talks_over_a_spoken_moment_is_told_to_him_as_in_any_spoken_turn(runner):
    """TURNS-180."""
    moments = runner.give_quiet(NUMBER)
    holding_sentence_ends(runner)
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion(TWO_SENTENCES), deciding(STOP_SPEAKING_TOOL))
    await restarted_in_the_call(runner)
    await after(runner, moments, NUMBER)
    await runner.app.until_called(2)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until(Event.HOLD_DECIDED)

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == ["stopped"]
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert runner.gateway.hold_told(2)["id"] == HOLD_ID


@pytest.mark.parametrize("last_heard_at", ["app", "other"], ids=["the first app's call", "the other app's call"])
async def test_a_moment_starts_at_the_talking_place_where_he_last_heard_someone(runner, other, last_heard_at):
    """TURNS-178."""
    moments = runner.give_quiet(NUMBER)
    runner.gateway = Gateway(completion("done"))
    other.stand(SUBJECT, active(OTHER_PLACE_ID))
    await restarted_in_the_call(runner)
    await other.until_window_read(OTHER_PLACE_ID)
    await after(runner, moments, 10)
    app, place_id = (runner.app, PLACE_ID) if last_heard_at == "app" else (other, OTHER_PLACE_ID)
    app.speak(place_id, "visitor-subject", "Ada", "Nods.", act=True)
    await settled(other)

    await after(runner, moments, NUMBER)
    await a_moment(runner)

    assert [woke["place"]["id"] for woke in quiet_wakes(runner)] == [place_id]


async def test_a_moment_passes_over_a_parked_apps_place_and_a_later_one_starts_there_once_it_is_back(runner, other):
    """TURNS-178."""
    moments = runner.give_quiet(NUMBER)
    runner.gateway = Gateway(completion("done"))
    other.stand(SUBJECT, active(OTHER_PLACE_ID))
    await restarted_in_the_call(runner)
    await other.until_window_read(OTHER_PLACE_ID)
    await after(runner, moments, 10)
    other.speak(OTHER_PLACE_ID, "visitor-subject", "Ada", "Nods.", act=True)
    await settled(other)
    other.refuse_with, other.refused_method = HTTPStatus.SERVICE_UNAVAILABLE, "resources/read"
    other.stand(SUBJECT, active(OTHER_PLACE_ID))
    await runner.reports.until(Event.BACKOFF)

    await after(runner, moments, NUMBER)
    await a_moment(runner)
    assert [woke["place"]["id"] for woke in quiet_wakes(runner)] == [PLACE_ID]

    other.refuse_with = None
    await moments.until_sleeping(backoff_delay(2))
    moments.pass_time(backoff_delay(2))
    await runner.reports.until(Event.RESUMED)
    await after(runner, moments, NUMBER - backoff_delay(2))
    await a_moment(runner, 2)

    assert [(woke["place"]["id"], woke["seconds"]) for woke in quiet_wakes(runner)] == [
        (PLACE_ID, 60),
        (OTHER_PLACE_ID, 120),
    ]


async def test_a_wait_goes_on_while_his_only_talking_place_is_at_a_parked_app(runner, entry_log):
    """TURNS-170, TURNS-177."""
    moments = await a_quiet_call(runner)
    await settled(runner.app)
    drawn = runner.chance.drawn
    runner.app.refuse_with, runner.app.refused_method = HTTPStatus.SERVICE_UNAVAILABLE, "resources/read"
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.reports.until(Event.BACKOFF)

    moments.pass_time(NUMBER)
    await moments.until_began(len(moments.began) + 1)

    assert runner.chance.drawn == drawn + 1
    assert started(entry_log) == 0


async def test_a_line_read_in_the_pass_after_the_waits_end_gets_a_turn_for_the_line_and_no_moment(runner):
    """TURNS-174."""
    moments = await a_quiet_call(runner)
    await settled(runner.app)

    say_in_the_call(runner, ADDRESSED)
    moments.pass_time(NUMBER)
    await runner.reports.until_a_turn_completed()
    await settled(runner.app)

    assert [turn.own["woke"]["why"] for turn in runner.gateway.turns()] == ["lines"]


async def test_a_moment_cut_by_his_stop_keeps_no_due_place(runner):
    """TURNS-182."""
    moments = await a_quiet_call(runner)
    runner.gateway.hold_request(1)
    await after(runner, moments, NUMBER)
    await runner.gateway.until_requested(1)

    runner.task.cancel()
    await ended_by(runner.task)

    assert runner.histories.turns[runner.agent.client_id].due == ()


async def test_a_moments_sentence_refused_as_taken_is_told_as_refused_and_leaves_no_place_due(runner, entry_log):
    """TURNS-189, TURNS-181, TURNS-187."""
    moments = runner.give_quiet(NUMBER)
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion(AN_OPENER), completion("[silent]"))
    await restarted_in_the_call(runner)
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    await after(runner, moments, NUMBER)
    await a_moment(runner)
    await runner.reports.until(Event.SPEAK_REFUSED)
    await settled(runner.app)

    assert started(entry_log) == 1
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed(count=2)

    assert runner.app.spoken == []
    assert Event.PAUSED not in [event for event, _ in runner.reports.reported()]
    following = runner.gateway.turns()[-1]
    assert following.woke_seqs == [1]
    assert [(each["text"], each["outcome"]) for each in following.told("speech")] == [
        (AN_OPENER, {"answered": True, "refused": SpeakRefusal.TAKEN.value})
    ]


async def test_the_turn_after_a_moment_is_told_his_sentence_as_an_entry_and_no_message_of_the_moment(runner):
    """TURNS-182."""
    moments = await a_quiet_call(runner, tool_round(say(AN_OPENER)), completion("done"))
    await after(runner, moments, NUMBER)
    await a_moment(runner)
    await settled(runner.app)

    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed(count=2)

    moment, _, following = [json.loads(request.content)["messages"] for request in runner.gateway.requests]
    own = next(index for index, message in enumerate(moment) if '"why":"quiet"' in str(message["content"]))
    assert following[:own] == moment[:own]
    assert [message for message in following if '"why":"quiet"' in str(message["content"])] == []
    turn = runner.gateway.turns()[-1]
    assert [each["text"] for each in turn.told_own("line") if each.get("own")] == [AN_OPENER]


async def test_with_two_agents_in_one_call_the_first_ones_sentence_starts_the_others_wait_anew(runner, entry_log):
    """TURNS-169."""
    moments = runner.give_quiet(NUMBER)
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT)
    first, second = runner.config.agents
    runner.config = replace(runner.config, agents=(first, replace(second, quiet_seconds=90.0)))
    runner.give_voice(LONG_DURATION_SECONDS)
    runner.gateway = Gateway(completion(AN_OPENER), completion("[silent]"))
    runner.app.stand(SECOND_SUBJECT, active(PLACE_ID))
    await restarted_in_the_call(runner)
    await runner.app.until_window_read(PLACE_ID, 2)
    await after(runner, moments, NUMBER)
    await runner.reports.until_a_turn_completed(count=2)
    await settled(runner.app, SECOND_SUBJECT)

    await after(runner, moments, 30)

    assert [turn.own["woke"]["why"] for turn in runner.gateway.turns()] == ["quiet", "lines"]


async def test_a_moments_turn_wait_runs_from_its_waits_end_to_the_claim(runner, entry_log):
    """LOG-56."""
    moments = await a_quiet_call(runner)
    await settled(runner.app)
    release = runner.app.hold_next_window_read()

    moments.pass_time(NUMBER)
    await runner.app.until_window_read_held()
    moments.pass_time(12)
    release.set()
    await a_moment(runner)

    (line,) = entry_log.events("turn_wait.ended")
    assert line["wait_reason"] == "none"
    assert line["duration_ms"] == pytest.approx(12_000, abs=500)


async def test_only_a_moments_turn_says_how_long_the_quiet_was_and_it_opens_a_trace_of_its_own(runner, entry_log):
    """LOG-54, LOG-55, LOG-56."""
    moments = await a_quiet_call(runner)
    traceparent = a_traceparent()
    say_in_the_call(runner, ADDRESSED, traceparent=traceparent)
    await runner.reports.until_a_turn_completed()

    await after(runner, moments, NUMBER)
    await a_moment(runner)

    for_the_line, moment = entry_log.events("turn.ended")
    assert "quiet_ms" not in for_the_line
    assert moment["quiet_ms"] == 60_000
    assert for_the_line["trace_id"] == trace_id_of(traceparent)
    assert moment["trace_id"] not in (None, for_the_line["trace_id"])
    assert [line["wait_reason"] for line in entry_log.events("turn_wait.ended")] == ["none", "none"]
    assert [line["occasion"] for line in entry_log.events("turn.fell_due")] == ["line"]
