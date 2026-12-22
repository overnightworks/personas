"""The whole runner, a turn that holds the tools of the other apps where he holds a place: the call and the table
answer and act in one turn."""

from __future__ import annotations

import asyncio
import hashlib
import secrets
from dataclasses import replace
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import CONTINUE_SPEAKING_TOOL
from agents.member_outcomes import status_code
from agents.tools import ToolOutcome
from agents.turn import FailureCode, Principal, person_fingerprint

from personas.decision import LOAD_TOOLS_CALLS, READ_SKILL_CALLS
from personas.entries import ActDone
from personas.failures import NETWORK_FAILURE_CODE
from personas.held_tools import NO_ACTIVE_PLACE_TEXT
from personas.outcomes import TURN_CANCELLED_CODE
from personas.reporting import Event
from tests.support.app_driving import said_and_taken, seated_in_the_call, settled, shows, waits
from tests.support.call import ADDRESSED, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import CANCELLED_TURN, HangsPast, HeldCallTimes, failed_turn
from tests.support.gateway import ERROR_MARK, Gateway, play, reads_and_loads_the_bounds_allow, say, words
from tests.support.history import REMARK, TABLE, act_entry, answered, entries_at, serving, unanswered, url_of
from tests.support.hopin import CALL, LIST_TOOLS, PLAY_TOOL, READ, SAY_TOOL
from tests.support.hopin_places import ISSUER
from tests.support.songmaker import CALLS, CREATE_SONG, GENERATE_SONG, lists_only, songmaker_url
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active
from tests.support.voice import HeldSleeps, a_voice_call, deciding, holding_sentence_ends
from tests.support.wire import (
    answers_once_met,
    answers_with,
    cuts,
    hangs_once_entered,
    lists_nothing,
    refuses_with_a_server_error,
)

CALL_SECONDS = 0.3

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


def fingerprints(tokens) -> set[str]:
    """A token never enters an assertion: bearers are compared by the digest of each, the empty one left out."""
    return {hashlib.sha256(each.encode()).hexdigest()[:12] for each in set(tokens) - {""}}


def said_act(runner, text: str, outcome=None):
    return act_entry(url_of(runner, 0), SAY_TOOL, {"place": PLACE_ID, "text": text}, outcome or answered("said"))


def played_act(runner, text: str, outcome=None):
    return act_entry(url_of(runner, 1), PLAY_TOOL, {"place": TABLE.id, "text": text}, outcome or answered("said"))


def bound_requests_to(runner, app_url: str, seconds: float) -> None:
    runner.config = replace(
        runner.config,
        apps=tuple(
            replace(each, call_seconds=seconds) if each.mcp_url == app_url else each for each in runner.config.apps
        ),
    )


async def a_call_turn_claimed_before_the_table_that_waits(runner, other, *replies):
    """A table turn runs; a line is said in the call and then the table's next revision waits; once it ends the claim
    takes the call line, with the table's view in the history. The first round of the table turn is released last."""
    runner.gateway = Gateway(completion("done"), *replies, completion("done"), completion("done"))
    running = runner.gateway.hold_request(1)
    other.stand(SUBJECT, serving())
    await restarted_in_the_call(runner)
    waits(other, 1)
    await runner.gateway.until_requested(1)
    await shows_after_the_line(runner, other)
    running.set()


async def shows_after_the_line(runner, other):
    await said_and_taken(runner.app, PLACE_ID, ADDRESSED)
    await shows(other, 2, awaits_you=True)


async def test_a_call_turn_answers_in_the_call_and_plays_at_the_table_in_one_turn_each_call_under_its_apps_token(
    runner, other
):
    """TURNS-23."""
    written, played = words(2)
    await a_call_turn_claimed_before_the_table_that_waits(runner, other, tool_round(say(written), play(played)))
    await runner.gateway.until_turns(3)

    assert runner.app.said == [(SUBJECT, PLACE_ID, written)]
    assert other.said == [(SUBJECT, TABLE.id, played)]
    assert len(runner.gateway.turns("lines")) == 1
    (_, following) = runner.gateway.turns("view")
    assert following.told("act") == [said_act(runner, written), played_act(runner, played)]
    scope_of_other = runner.config.apps[1].scope
    table_bearers = fingerprints(other.presented)
    issued_for_table = fingerprints(runner.realm.issued_for[scope_of_other])
    call_bearers = fingerprints(runner.app.presented)
    assert table_bearers == issued_for_table
    assert len(issued_for_table) == 1
    assert table_bearers.isdisjoint(call_bearers)
    assert runner.reports.reported(apps=True, started=False) == []


@pytest.mark.parametrize("status", [HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN])
async def test_a_call_from_another_apps_turn_that_is_refused_leaves_that_apps_own_loop_going_on_with_a_new_token(
    runner, other, status
):
    other.refuse_with, other.refused_method, other.refused_tool = status, CALL, PLAY_TOOL
    await seated_in_the_call(runner, other, tool_round(play(words(1)[0])), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(2)

    await settled(other)

    assert len(runner.realm.issued_for[runner.config.apps[1].scope]) == 2
    assert "" not in other.presented
    assert not runner.task.done()


async def test_the_table_turn_that_follows_a_call_turn_that_only_wrote_is_told_his_line(runner, other):
    written = words(1)[0]
    await a_call_turn_claimed_before_the_table_that_waits(runner, other, tool_round(say(written)))
    await runner.gateway.until_turns(3)

    (_, following) = runner.gateway.turns("view")
    assert following.told("act") == [said_act(runner, written)]
    assert other.said == []


async def test_the_move_his_call_turn_made_leaves_no_second_act_at_the_revision_he_played_at(runner, other):
    other.says_move_the_view = True
    played = words(1)[0]
    await a_call_turn_claimed_before_the_table_that_waits(runner, other, tool_round(play(played)), completion("done"))
    await other.said_count(1)
    await other.until_view_read(TABLE, 3)
    await settled(other)
    await settled(runner.app)

    assert len(runner.gateway.turns("view")) == 1
    assert len(runner.gateway.turns("lines")) == 1
    assert other.said == [(SUBJECT, TABLE.id, played)]


async def test_a_call_turn_declares_the_tools_of_the_apps_he_holds_a_place_at_in_configuration_order_and_no_other(
    runner, other, songmaker
):
    """TURNS-117, CONFIG-12."""
    await seated_in_the_call(runner, other, completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL, PLAY_TOOL, CREATE_SONG, GENERATE_SONG]


async def test_a_call_turn_declares_the_tools_of_an_app_where_he_holds_no_place_deferred(runner, other):
    """TURNS-117."""
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL, PLAY_TOOL]
    assert runner.gateway.deferred_tools(1) == [SAY_TOOL, PLAY_TOOL]


async def test_a_call_turn_and_a_table_turn_that_hold_the_same_apps_declare_the_same_tools_in_the_same_order(
    runner, other, songmaker
):
    await seated_in_the_call(runner, other, completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    waits(other, 1)
    await runner.gateway.until_requested(2)

    assert runner.gateway.offered_tools(2) == runner.gateway.offered_tools(1)
    assert runner.gateway.offered_tools(2) == [SAY_TOOL, PLAY_TOOL, CREATE_SONG, GENERATE_SONG]
    assert runner.gateway.turns("view")


async def test_a_table_turn_holds_the_tools_of_his_call_and_writes_in_it(runner, other):
    written = words(1)[0]
    await seated_in_the_call(runner, other, tool_round(say(written)), completion("done"))
    waits(other, 1)
    await runner.app.said_count(1)

    assert runner.app.said == [(SUBJECT, PLACE_ID, written)]
    call_bearers = fingerprints(runner.app.presented)
    issued_for_call = fingerprints(runner.realm.issued_for[runner.config.apps[0].scope])
    table_bearers = fingerprints(other.presented)
    assert call_bearers <= issued_for_call
    assert call_bearers
    assert table_bearers.isdisjoint(call_bearers)
    assert runner.gateway.offered_tools() == [SAY_TOOL, PLAY_TOOL]


@pytest.mark.parametrize(
    ("handler", "code"),
    [
        (refuses_with_a_server_error, status_code(500)),
        (cuts, NETWORK_FAILURE_CODE),
        (HangsPast(CALL_SECONDS), NETWORK_FAILURE_CODE),
    ],
    ids=["a server error", "a cut connection", "a hang past the call time"],
)
async def test_a_failed_call_to_a_held_app_is_an_error_that_spends_its_bound_and_the_turn_goes_on(
    runner, other, handler, code
):
    written, played = words(2)
    bound_requests_to(runner, url_of(runner, 1), CALL_SECONDS)
    other.script(CALL, HeldCallTimes(runner.clock).served(handler))
    await seated_in_the_call(
        runner, other, tool_round(say(written), play(played)), tool_round(play(played)), completion("done")
    )
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(3)

    first, second = (each for each in runner.gateway.tool_results(3) if each.startswith("Error"))
    assert first != second
    assert other.log.count(CALL) == 1
    assert runner.app.said == [(SUBJECT, PLACE_ID, written)]
    assert runner.reports.reported(apps=True, started=False) == [(Event.HELD_APP_FAILED, code, url_of(runner, 1))]


async def test_a_failed_call_to_a_held_app_is_reported_with_the_method_and_the_answer_that_failed(runner, other):
    async def fails(reply):
        await reply.body(HTTPStatus.INTERNAL_SERVER_ERROR, "text/html", b"<html>the front</html>")

    other.script(CALL, fails)
    await seated_in_the_call(runner, other, tool_round(play(words(1)[0])), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(2)

    (change,) = runner.reports.changes_of(Event.HELD_APP_FAILED)
    assert (change.code, change.failure.method, change.failure.answer) == (
        status_code(HTTPStatus.INTERNAL_SERVER_ERROR),
        CALL,
        "text/html",
    )


async def test_a_held_app_that_lists_none_of_its_bound_tools_holds_none_and_is_no_failure(runner, other, songmaker):
    other.script(LIST_TOOLS, lists_nothing)
    await seated_in_the_call(runner, other, completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL, CREATE_SONG, GENERATE_SONG]
    assert runner.reports.reported(apps=True, started=False) == []


async def test_a_held_app_whose_tools_cannot_be_listed_is_left_out_and_reported_once(runner, other):
    other.script(LIST_TOOLS, cuts)
    code = NETWORK_FAILURE_CODE
    written = words(1)[0]
    await seated_in_the_call(runner, other, tool_round(say(written)), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL]
    assert runner.reports.reported(apps=True, started=False) == [(Event.HELD_APP_FAILED, code, url_of(runner, 1))]


async def test_a_failed_call_to_his_own_apps_tool_ends_the_turn_into_that_loops_reaction_and_reports_nothing_held(
    runner, other
):
    """TURNS-19."""
    runner.app.script(CALL, cuts)
    await seated_in_the_call(runner, other, tool_round(say(words(1)[0]), play(words(1)[0])), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported(apps=True, started=False) == [
        (Event.BACKOFF, NETWORK_FAILURE_CODE, url_of(runner, 0)),
        (Event.RESUMED, None, url_of(runner, 0)),
    ]
    assert runner.gateway.arrivals == 1


def rounds_spending_every_bound(runner) -> list[object]:
    """One call a round until every bound is spent: the skills' reads and loads, the held app's bound plus one, the last
    of which its own bound refuses, then the place's and the tools-only app's. Their calls number the turn's bound, the
    sum of the bounds plus one for the speaking tools and one for the held call, so the call after them is past it."""
    held_bound = runner.config.apps[1].max_tool_calls
    own_bound = runner.config.apps[0].max_tool_calls
    return [
        *reads_and_loads_the_bounds_allow(),
        *(tool_round(play(words(1)[0])) for _ in range(held_bound + 1)),
        *(tool_round(say(words(1)[0])) for _ in range(own_bound)),
        *(tool_round(tool_call(secrets.token_hex(4), CREATE_SONG, {"title": "t"})) for _ in range(CALLS)),
        deciding(CONTINUE_SPEAKING_TOOL),
    ]


async def test_every_apps_bound_of_a_turn_is_spent_in_full_and_the_call_past_a_held_apps_bound_is_an_error(
    runner, other, songmaker
):
    """TURNS-22, TURNS-80."""
    held_bound = runner.config.apps[1].max_tool_calls
    own_bound = runner.config.apps[0].max_tool_calls
    rounds = rounds_spending_every_bound(runner)
    await seated_in_the_call(runner, other, *rounds, completion("done"))
    final_request = len(rounds) + 1
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(final_request)

    assert other.calls == [PLAY_TOOL] * held_bound
    assert len(runner.app.said) == own_bound
    assert len(songmaker.called) == CALLS
    assert runner.gateway.tool_results(final_request)[READ_SKILL_CALLS + LOAD_TOOLS_CALLS + held_bound].startswith(
        "Error"
    )
    assert runner.reports.reported(apps=True, started=False) == []


async def test_the_call_past_the_turn_bound_of_the_three_apps_ends_the_turn_as_limit_exceeded_and_is_not_sent(
    runner, other, songmaker
):
    """TURNS-80."""
    rounds = rounds_spending_every_bound(runner)
    await seated_in_the_call(runner, other, *rounds, tool_round(play(words(1)[0])), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until(Event.PAUSED)

    assert runner.gateway.arrivals == len(rounds) + 1
    assert other.calls == [PLAY_TOOL] * runner.config.apps[1].max_tool_calls
    assert len(runner.app.said) == runner.config.apps[0].max_tool_calls
    assert len(songmaker.called) == CALLS
    await runner.reports.until_a_turn_ended()
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.PAUSED, FailureCode.LIMIT_EXCEEDED.value, url_of(runner, 0)),
    ]
    assert runner.reports.turn_endings == [failed_turn(FailureCode.LIMIT_EXCEEDED)]


async def test_a_turn_whose_place_leaves_while_a_held_apps_call_is_in_flight_ends_cancelled_and_the_act_is_told(
    runner, other
):
    entered = asyncio.Event()
    played = words(1)[0]

    other.script(CALL, hangs_once_entered(entered))
    await seated_in_the_call(runner, other, tool_round(play(played)), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await entered.wait()
    runner.app.stand(SUBJECT)
    await runner.reports.until_a_turn_ended()
    waits(other, 1)
    await runner.gateway.until_turns(2)

    assert runner.reports.reported(apps=True, started=False) == []
    assert runner.reports.turn_endings == [CANCELLED_TURN]
    assert runner.gateway.arrivals == 2
    assert runner.gateway.turns("view")[0].told("act") == [played_act(runner, played, unanswered(TURN_CANCELLED_CODE))]


async def test_an_app_that_parks_is_listed_by_no_turn_until_it_is_read_again_and_a_place_that_left_changes_no_tool(
    runner, other
):
    """TURNS-42, TURNS-117, TURNS-148."""
    sleeps = HeldSleeps(runner)
    await seated_in_the_call(runner, other, completion("done"))
    other.stand(SUBJECT)
    await settled(other)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    other.script(READ, answers_with(HTTPStatus.SERVICE_UNAVAILABLE))
    other.stand(SUBJECT, serving())
    await sleeps.until_began(1)
    say_in_the_call(runner, f"{ADDRESSED} Again.")
    await runner.gateway.until_requested(2)
    sleeps.release.set()
    await other.until_standing_read(4)
    await settled(other)
    say_in_the_call(runner, f"{ADDRESSED} Once more.")
    await runner.gateway.until_requested(3)

    assert [runner.gateway.offered_tools(number) for number in (1, 2, 3)] == [
        [SAY_TOOL, PLAY_TOOL],
        [SAY_TOOL],
        [SAY_TOOL, PLAY_TOOL],
    ]


async def test_a_place_that_becomes_active_after_a_turn_was_admitted_serves_the_calls_of_that_turn_from_then_on(
    runner, other
):
    """TURNS-145."""
    played = words(1)[0]
    runner.gateway = Gateway(tool_round(play(played)), completion("done"))
    running = runner.gateway.hold_request(1)
    await restarted_in_the_call(runner)
    other.stand(SUBJECT)
    await other.until_standing_read()
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    other.stand(SUBJECT, serving())
    await settled(other)
    running.set()
    await runner.gateway.until_requested(2)

    assert other.calls == [PLAY_TOOL]
    assert not runner.gateway.tool_results(2)[0].startswith("Error")


async def test_a_call_to_an_app_where_he_holds_no_place_is_refused_unsent_and_enters_no_history(runner, other):
    """TURNS-145, TURNS-146."""
    runner.gateway = Gateway(tool_round(play(words(1)[0])), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(2)
    await runner.reports.until_a_turn_completed()

    assert runner.gateway.tool_results(2) == [f"{ERROR_MARK}{NO_ACTIVE_PLACE_TEXT}"]
    assert other.calls == []
    assert entries_at(runner, ActDone, 1) == []


async def test_a_place_that_is_left_after_a_turn_was_admitted_refuses_the_calls_of_that_turn_from_then_on(
    runner, other
):
    """TURNS-145, TURNS-146."""
    runner.gateway = Gateway(tool_round(play(words(1)[0])), completion("done"))
    running = runner.gateway.hold_request(1)
    other.stand(SUBJECT, serving())
    await restarted_in_the_call(runner)
    await other.until_standing_read()
    await settled(other)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    other.stand(SUBJECT)
    await settled(other)
    running.set()
    await runner.gateway.until_requested(2)
    await runner.reports.until_a_turn_completed()

    assert runner.gateway.tool_results(2) == [f"{ERROR_MARK}{NO_ACTIVE_PLACE_TEXT}"]
    assert other.calls == []
    assert entries_at(runner, ActDone, 1) == []


async def test_a_refused_call_to_an_app_where_he_holds_no_place_counts_against_its_bound_so_the_call_past_it_errs(
    runner, other
):
    """TURNS-22, TURNS-146."""
    bound = runner.config.apps[1].max_tool_calls
    runner.gateway = Gateway(tool_round(*(play(words(1)[0]) for _ in range(bound + 1))), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(2)

    refusal = f"{ERROR_MARK}{NO_ACTIVE_PLACE_TEXT}"
    *refused, past_the_bound = runner.gateway.tool_results(2)
    assert refused == [refusal] * bound
    assert past_the_bound.startswith(ERROR_MARK)
    assert past_the_bound != refusal
    assert other.calls == []


@pytest.mark.parametrize("seated", [False, True], ids=["no place at the app", "a place at the app"])
async def test_a_refused_listing_of_a_listening_app_is_reported_failed_alone_and_asked_again_next_turn(
    runner, other, seated
):
    """TURNS-148, LOG-19."""
    other.script(LIST_TOOLS, answers_with(HTTPStatus.FORBIDDEN))
    if seated:
        await seated_in_the_call(runner, other, completion("done"), completion("done"))
    else:
        runner.gateway = Gateway(completion("done"), completion("done"))
        await restarted_in_the_call(runner)
    for number in (1, 2):
        say_in_the_call(runner, f"{ADDRESSED} {number}")
        await runner.gateway.until_requested(number)
        await runner.reports.until_a_turn_completed(count=number)

    assert [runner.gateway.offered_tools(number) for number in (1, 2)] == [[SAY_TOOL], [SAY_TOOL, PLAY_TOOL]]
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.HELD_APP_FAILED, status_code(HTTPStatus.FORBIDDEN), url_of(runner, 1))
    ]


async def test_a_turn_waits_on_the_listings_of_an_app_with_no_place_and_a_tools_only_app_side_by_side(
    runner, other, songmaker
):
    """TURNS-149."""
    in_other, in_songmaker = asyncio.Event(), asyncio.Event()
    bound_requests_to(runner, url_of(runner, 1), 1)
    bound_requests_to(runner, songmaker_url(runner), 1)
    other.script(LIST_TOOLS, answers_once_met(in_other, in_songmaker, lists_nothing))
    songmaker.script(LIST_TOOLS, answers_once_met(in_songmaker, in_other, lists_only(CREATE_SONG)))
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL, CREATE_SONG]
    assert runner.reports.reported(apps=True, started=False) == []


async def test_an_app_with_no_place_that_hangs_in_its_listing_is_reported_failed_and_left_out_of_the_turn(
    runner, other
):
    """TURNS-149."""
    bound_requests_to(runner, url_of(runner, 1), CALL_SECONDS)
    other.script(LIST_TOOLS, HeldCallTimes(runner.clock).hangs_past(CALL_SECONDS))
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL]
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.HELD_APP_FAILED, NETWORK_FAILURE_CODE, url_of(runner, 1))
    ]


async def test_every_agents_turn_holds_the_tools_of_every_configured_app_wherever_that_agent_holds_a_place(
    runner, other
):
    """TURNS-117."""
    second_subject = "agent-subject-2"
    runner.add_agent("agent-bach", second_subject, "Bach")
    runner.gateway = Gateway(completion("done"))
    runner.app.stand(SUBJECT, active(PLACE_ID))
    runner.app.stand(second_subject, active(PLACE_ID))
    other.stand(SUBJECT, serving())
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await other.until_standing_read()
    await settled(other)
    await settled(runner.app, second_subject)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_turns(2, why="lines")

    offered = {}
    for number in range(1, runner.gateway.arrivals + 1):
        offered.setdefault(runner.gateway.user_of(number), runner.gateway.offered_tools(number))
    assert offered == {
        person_fingerprint(Principal(iss=ISSUER, sub=SUBJECT)): [SAY_TOOL, PLAY_TOOL],
        person_fingerprint(Principal(iss=ISSUER, sub=second_subject)): [SAY_TOOL, PLAY_TOOL],
    }


async def test_a_call_of_a_table_turn_held_by_a_line_in_the_call_is_followed_by_the_jack_and_the_answer_in_the_call(
    runner, other
):
    card, jack, written = words(3)
    runner.gateway = Gateway(
        tool_round(play(card)), tool_round(play(jack), say(written)), completion("done"), completion("done")
    )
    running = runner.gateway.hold_request(1)
    other.stand(SUBJECT, serving())
    await restarted_in_the_call(runner)
    waits(other, 1)
    await runner.gateway.until_requested(1)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    running.set()
    await other.said_count(1)
    await runner.app.said_count(1)
    await runner.gateway.until_turns(1, why="lines")

    (held,) = runner.gateway.held_results(2)
    assert held["sent"] is False
    assert other.said == [(SUBJECT, TABLE.id, jack)]
    assert runner.app.said == [(SUBJECT, PLACE_ID, written)]
    table_bearers = fingerprints(other.presented)
    call_bearers = fingerprints(runner.app.presented)
    assert table_bearers.isdisjoint(call_bearers)


async def test_a_line_in_the_call_while_the_table_already_had_its_turn_lets_the_call_turn_play(runner, other):
    played = words(1)[0]
    await seated_in_the_call(runner, other, completion("done"), tool_round(play(played)), completion("done"))
    waits(other, 1)
    await runner.gateway.until_turns(1, why="view")
    say_in_the_call(runner, ADDRESSED)
    await other.said_count(1)

    assert other.said == [(SUBJECT, TABLE.id, played)]


async def test_a_held_app_whose_loop_parks_after_the_turn_began_refuses_its_calls_unsent_and_is_lacking_next_turn(
    runner, other
):
    """TURNS-42, TURNS-146, TURNS-148."""
    sleeps = HeldSleeps(runner)
    played = words(1)[0]
    await seated_in_the_call(
        runner, other, tool_round(play(played)), tool_round(play(played)), completion("done"), completion("done")
    )
    running = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    other.refuse_with = HTTPStatus.FORBIDDEN
    other.stand(SUBJECT, serving())
    await sleeps.until_began(1)
    running.set()
    await runner.gateway.until_requested(2)
    listings_after_the_refusal = other.log.count(LIST_TOOLS)
    await runner.gateway.until_requested(3)
    say_in_the_call(runner, f"{ADDRESSED} Again.")
    await runner.gateway.until_requested(4)

    assert other.log.count(LIST_TOOLS) == listings_after_the_refusal
    assert all(each.startswith("Error") for each in runner.gateway.tool_results(3))
    # The suspended loop's statement of his seat there, refused alike, is logged beside these in no fixed order.
    assert [
        each for each in runner.reports.reported(apps=True, started=False) if each.event is not Event.TURN_STATE_FAILED
    ] == [(Event.SUSPENDED, status_code(HTTPStatus.FORBIDDEN), url_of(runner, 1))]
    assert other.calls == []
    assert runner.gateway.offered_tools(4) == [SAY_TOOL]


@pytest.mark.parametrize("answer_is_error", [False, True], ids=["an act the table allows", "a move the table refuses"])
async def test_a_call_to_the_table_while_it_is_not_his_move_is_the_tables_to_answer(runner, other, answer_is_error):
    """TURNS-23."""
    answer = secrets.token_hex(4)
    other.say_outcomes.append(ToolOutcome(answer, is_error=answer_is_error))
    await seated_in_the_call(
        runner, other, tool_round(play(words(1)[0])), tool_round(play(words(1)[0])), completion("done")
    )
    say_in_the_call(runner, f"{ADDRESSED} steh auf")
    await runner.gateway.until_requested(3)

    first, second = runner.gateway.tool_results(3)
    assert (answer in first, first.startswith("Error")) == (True, answer_is_error)
    assert second == "said"
    assert other.calls == [PLAY_TOOL, PLAY_TOOL]
    assert runner.reports.reported(apps=True, started=False) == []


async def test_a_sentence_before_a_call_to_a_held_app_is_spoken_and_his_line_for_it_awaited_before_the_call_goes_out(
    runner, other
):
    holding_sentence_ends(runner)
    spoken, played = "Okay, der Bube.", words(1)[0]
    other.stand(SUBJECT, serving())
    await a_voice_call(runner, tool_round(play(played), content=spoken), completion("done"))
    say_in_the_call(runner, ADDRESSED)
    await runner.app.spoken_count(1)

    assert runner.app.spoken == [(SUBJECT, PLACE_ID, spoken)]
    assert other.calls == []
    runner.app.end_sentence()
    await other.said_count(1)
    await runner.app.spoken_count(2)
    runner.app.end_sentence()
    say_in_the_call(runner, f"{ADDRESSED} Again.")
    await runner.gateway.until_turns(2)

    told = runner.gateway.turns()[1].told("speech", "act")
    assert [each["entry"] for each in told[:2]] == ["speech", "act"]
    assert told[1] == played_act(runner, played)


async def test_a_table_turn_of_a_speaking_agent_is_not_spoken_and_writes_in_his_call(runner, other):
    written, unspoken = words(2)
    runner.give_voice()
    other.stand(SUBJECT, serving())
    runner.gateway = Gateway(tool_round(say(written), content=unspoken), completion("done"))
    await restarted_in_the_call(runner)
    waits(other, 1)
    await runner.app.said_count(1)

    (turn,) = runner.gateway.turns()
    assert not turn.aloud
    assert runner.app.said == [(SUBJECT, PLACE_ID, written)]
    assert runner.app.spoken == []
    assert "speak" not in runner.gateway.offered_tools()


async def a_call_held_after_his_own_act_with_the_view_moved(runner, other, *, also_taken: bool):
    other.says_move_the_view = True
    card, written = words(2)
    await seated_in_the_call(
        runner, other, tool_round(play(card)), tool_round(say(written)), tool_round(say(written)), completion("done")
    )
    await shows(other, 1)
    running = runner.gateway.hold_request(2)
    say_in_the_call(runner, ADDRESSED)
    await other.said_count(1)
    await other.until_view_read(TABLE, 3)
    await settled(other)
    if also_taken:
        await said_and_taken(runner.app, PLACE_ID, REMARK)
    running.set()
    await runner.app.said_count(1 if also_taken else 2)
    await runner.gateway.until_requested(4)
    return written


async def test_a_call_after_his_own_act_whose_only_arrival_is_the_views_new_revision_goes_out_unheld(runner, other):
    """TURNS-108."""
    written = await a_call_held_after_his_own_act_with_the_view_moved(runner, other, also_taken=False)

    assert runner.gateway.held_results(3) == []
    assert [text for _, _, text in runner.app.said] == [written, written]


async def test_a_call_after_a_line_not_his_own_is_held_once_and_told_the_view_too(runner, other):
    """TURNS-20."""
    written = await a_call_held_after_his_own_act_with_the_view_moved(runner, other, also_taken=True)

    (held,) = runner.gateway.held_results(3)
    assert {each["entry"] for each in held["arrived"]["entries"]} >= {"view", "line"}
    assert [text for _, _, text in runner.app.said] == [written]
    assert len(runner.gateway.held_results(4)) == 1
