"""The whole runner, the lists of the other apps kept for the next turn: held without waiting, asked again beside the
turn, and dropped on a notice, a park, a session's end, a failure or a refusal."""

from __future__ import annotations

import asyncio
import secrets
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_round
from agents.member_outcomes import NETWORK_CODE, status_code

from personas.decision import SUSPENDED_RETRY_SECONDS
from personas.entries import ActDone
from personas.reporting import Event
from tests.support.app_driving import seated_in_the_call, settled
from tests.support.call import PERSON, PLACE_ID, a_turn, restarted, restarted_in_the_call, say_in_the_call
from tests.support.configfiles import PERSONA_MAX_DURATION_SECONDS
from tests.support.fakes import CANCELLED_TURN, COMPLETED_TURN, HeldCallTimes
from tests.support.gateway import ERROR_MARK, Gateway, play, words
from tests.support.history import REMARK, SPEAKER
from tests.support.hopin import ACKNOWLEDGED, LIST_TOOLS, PLAY_TOOL, READ, SAY_TOOL
from tests.support.openers import (
    ClosingHold,
    SessionCloses,
    opener_whose_request_raises,
    opener_whose_session_loses_a_child,
)
from tests.support.skills import SONG_DESCRIPTION, Shelf, a_skill_file, skilled
from tests.support.songmaker import CREATE_SONG, GENERATE_SONG, lists_only, songmaker_url
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import BACH_AGENT, BACH_NAME, BACH_SUBJECT, active
from tests.support.voice import ended_by, leaf_names_of
from tests.support.waiting import until_set
from tests.support.wire import cuts, hangs, hangs_once_entered, refuses_the_token, refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

SHORT_CALL_SECONDS = 0.3
LIMIT_SECONDS = 10
SONGS = {CREATE_SONG, GENERATE_SONG}


@pytest.fixture
def announces_tools() -> bool:
    """The listening apps tell their listeners when what they offer changes."""
    return True


@pytest.fixture
def closes(runner) -> SessionCloses:
    """The sessions the runner closes, counted per app."""
    closes = SessionCloses()
    runner.open_session = closes.opener(inner=runner.real_session)
    return closes


def offered(runner, number: int) -> list[str]:
    return sorted(runner.gateway.offered_tools(number))


def songs(runner, number: int) -> set[str]:
    return SONGS & set(runner.gateway.offered_tools(number))


def other_url(runner) -> str:
    (url,) = (each.mcp_url for each in runner.config.apps[1:] if each.listens)
    return url


async def a_whole_turn(runner, number: int) -> None:
    """The ``number``th turn, whose one model round is the request of the same number."""
    await a_turn(runner, number)
    await runner.reports.until_a_turn_ended(count=number)


async def a_turn_whose_model_waits_for(runner, number: int, awaited) -> None:
    """A whole turn whose model request is answered only once ``awaited`` has returned, so that what it waits for
    happens before the turn's end can cut its askings."""
    held = runner.gateway.hold_request(number)
    await a_turn(runner, number)
    await awaited()
    held.set()
    await runner.reports.until_a_turn_ended(count=number)


async def test_the_next_turn_asks_the_model_while_the_other_apps_listings_are_still_held_open(
    runner, other, songmaker
):
    """TURNS-220."""
    skilled(runner, songmaker)
    other.shelf = Shelf({"table": a_skill_file("table", tools=PLAY_TOOL)})
    await seated_in_the_call(runner, other, completion("done"))
    await a_whole_turn(runner, 1)
    for app in (other, songmaker):
        app.script(LIST_TOOLS, hangs)

    await a_whole_turn(runner, 2)

    assert offered(runner, 2) == offered(runner, 1) == sorted([SAY_TOOL, PLAY_TOOL, *SONGS])
    assert SONG_DESCRIPTION in runner.gateway.system_of(2)
    assert runner.gateway.system_of(2) == runner.gateway.system_of(1)


async def test_a_tools_only_apps_changed_list_is_offered_one_turn_later(runner, songmaker, closes):
    """TURNS-220, TURNS-224."""
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    songmaker.script(LIST_TOOLS, lists_only(CREATE_SONG))

    await a_turn_whose_model_waits_for(runner, 2, lambda: closes.until(songmaker_url(runner), 2))
    await a_whole_turn(runner, 3)

    assert [songs(runner, number) for number in (2, 3)] == [SONGS, {CREATE_SONG}]


async def test_a_turn_after_a_listening_apps_notice_was_taken_offers_the_new_list(runner, other):
    """TURNS-222."""
    await seated_in_the_call(runner, other, completion("done"))
    await a_whole_turn(runner, 1)
    await other.change_offer(SUBJECT, withheld={PLAY_TOOL})
    await settled(other)

    await a_whole_turn(runner, 2)

    assert [PLAY_TOOL in offered(runner, number) for number in (1, 2)] == [True, False]


async def test_an_asking_a_notice_overtook_while_the_turn_waited_for_it_is_not_kept(runner, other):
    """TURNS-222."""
    await seated_in_the_call(runner, other, completion("done"))
    released = other.hold_next_offer()
    say_in_the_call(runner, REMARK)
    await other.until_offer_held()
    await other.change_offer(SUBJECT, withheld={PLAY_TOOL})
    await settled(other)
    released.set()
    await runner.reports.until_a_turn_ended()

    await a_whole_turn(runner, 2)

    assert [PLAY_TOOL in offered(runner, number) for number in (1, 2)] == [True, False]


async def test_an_asking_a_notice_overtook_beside_its_turn_leaves_neither_its_list_nor_the_one_before(
    runner, other, closes
):
    """TURNS-222."""
    await seated_in_the_call(runner, other, completion("done"))
    await a_whole_turn(runner, 1)
    released = other.hold_next_offer()

    async def overtaken() -> None:
        await other.until_offer_held()
        await other.change_offer(SUBJECT, withheld={PLAY_TOOL})
        await settled(other)
        released.set()
        await closes.until(other_url(runner), 2)

    await a_turn_whose_model_waits_for(runner, 2, overtaken)
    await a_whole_turn(runner, 3)

    assert [PLAY_TOOL in offered(runner, number) for number in (2, 3)] == [True, False]


async def the_other_loops_session_hangs_closing(runner, other, failing_read) -> ClosingHold:
    """After one turn, the other app's loop ends its session on a read that answers as ``failing_read``, and the
    session's close waits to be released."""
    closing = ClosingHold()
    runner.open_session = closing.opener(of_url=other_url(runner), inner=runner.real_session)
    await seated_in_the_call(runner, other, completion("done"))
    await a_whole_turn(runner, 1)
    other.script(READ, failing_read)
    other.stand(SUBJECT, *other.standings[SUBJECT])
    await until_set(closing.closing, "the session to close", LIMIT_SECONDS)
    return closing


async def test_a_listening_apps_session_end_after_a_401_makes_the_next_turn_list_again(runner, other):
    """TURNS-222."""
    closing = await the_other_loops_session_hangs_closing(runner, other, refuses_the_token)
    other.withheld_tools = {PLAY_TOOL}

    await a_whole_turn(runner, 2)
    closing.release.set()

    assert PLAY_TOOL not in offered(runner, 2)


async def test_a_listening_apps_park_drops_what_a_turn_listed_after_its_session_ended(runner, other):
    """TURNS-222."""
    closing = await the_other_loops_session_hangs_closing(runner, other, refuses_with_a_server_error)
    await a_whole_turn(runner, 2)
    other.withheld_tools = {PLAY_TOOL}
    closing.release.set()
    await runner.reports.until(Event.RESUMED)

    await a_whole_turn(runner, 3)

    assert [PLAY_TOOL in offered(runner, number) for number in (2, 3)] == [True, False]


async def test_a_renewed_stream_in_the_same_session_drops_no_list(runner, other):
    """TURNS-222."""
    call_times = HeldCallTimes(runner.clock)
    await seated_in_the_call(runner, other, completion("done"))
    await a_whole_turn(runner, 1)
    call_times.pass_the_stream_deadline()
    for app in (runner.app, other):
        await app.log.until(ACKNOWLEDGED, 2)
    other.script(LIST_TOOLS, hangs)

    await a_whole_turn(runner, 2)

    assert PLAY_TOOL in offered(runner, 2)


async def a_cut_asking_whose_close_hangs(runner, songmaker) -> ClosingHold:
    """Two turns; the end of the second cuts its asking in its request, and only then does the session's close hang,
    which no call time ends."""
    HeldCallTimes(runner.clock)
    closing = ClosingHold()
    runner.open_session = closing.opener(nth=2, of_url=songmaker_url(runner), inner=runner.real_session)
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    entered = asyncio.Event()
    songmaker.script(LIST_TOOLS, hangs_once_entered(entered))
    await a_turn_whose_model_waits_for(runner, 2, lambda: until_set(entered, "the listing", LIMIT_SECONDS))
    await until_set(closing.closing, "the asking's session to close", LIMIT_SECONDS)
    return closing


async def test_neither_the_turns_end_nor_the_next_turn_waits_for_a_cut_asking_whose_close_hangs(runner, songmaker):
    """TURNS-221."""
    closing = await a_cut_asking_whose_close_hangs(runner, songmaker)
    try:
        await a_turn(runner, 3)

        assert not closing.cancelled.is_set()
        assert offered(runner, 3) == offered(runner, 1)
    finally:
        closing.release.set()


async def test_the_runners_stop_ends_a_cut_asking_whose_close_hangs(runner, songmaker):
    """TURNS-221."""
    closing = await a_cut_asking_whose_close_hangs(runner, songmaker)

    runner.task.cancel()
    await ended_by(runner.task)

    assert closing.cancelled.is_set()
    assert not closing.release.is_set()


async def test_a_turn_whose_place_left_while_it_asks_leaves_the_list_from_before(
    runner, songmaker, closes, entry_log
):
    """TURNS-221, LOG-64."""
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    entered = asyncio.Event()
    songmaker.script(LIST_TOOLS, hangs_once_entered(entered), hangs)
    runner.gateway.hold_request(2)
    await a_turn(runner, 2)
    await until_set(entered, "the listing", LIMIT_SECONDS)
    reads = runner.app.window_reads(PLACE_ID)
    runner.app.stand(SUBJECT)
    await runner.reports.until_a_turn_ended(count=2)
    await closes.until(songmaker_url(runner), 2)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.app.until_window_read(PLACE_ID, reads + 1)

    await a_turn(runner, 3)

    assert runner.reports.turn_endings[1] == CANCELLED_TURN
    (cut,) = (line for line in entry_log.events("tool_list.ended") if line["outcome"] == "cancelled")
    assert cut["trace_id"] == entry_log.events("turn.ended")[1]["trace_id"]
    assert offered(runner, 3) == offered(runner, 1)


def answering_as(handler):
    return lambda _runner, _call_times: handler


def hanging_past_the_call_time(_runner, call_times):
    return call_times.hangs_past(SHORT_CALL_SECONDS)


def losing_the_sessions_child(runner, _call_times):
    failing = asyncio.Event()
    runner.open_session = opener_whose_session_loses_a_child(
        failing, of_url=songmaker_url(runner), inner=runner.real_session
    )
    return hangs_once_entered(failing)


@pytest.mark.parametrize(
    ("arrange", "code"),
    [
        (answering_as(refuses_with_a_server_error), status_code(HTTPStatus.INTERNAL_SERVER_ERROR)),
        (answering_as(cuts), NETWORK_CODE),
        (hanging_past_the_call_time, NETWORK_CODE),
        (answering_as(lists_only(CREATE_SONG, CREATE_SONG)), "duplicate_tool_name"),
        (losing_the_sessions_child, NETWORK_CODE),
    ],
    ids=["a 5xx", "a lost connection", "past the call time", "a tool listed twice", "a lost session child"],
)
async def test_a_failed_asking_is_reported_once_and_the_next_turn_waits_and_lists_again(
    runner, songmaker, arrange, code
):
    """TURNS-221."""
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    failing = arrange(runner, HeldCallTimes(runner.clock))
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    songmaker.script(LIST_TOOLS, failing, lists_only(CREATE_SONG))

    await a_turn_whose_model_waits_for(runner, 2, lambda: runner.reports.until(Event.TOOLS_ONLY_APP_FAILED))
    await a_whole_turn(runner, 3)

    assert [songs(runner, number) for number in (2, 3)] == [SONGS, {CREATE_SONG}]
    assert runner.reports.codes_of(Event.TOOLS_ONLY_APP_FAILED) == [code]


async def test_a_refused_asking_leaves_no_list_and_counts_from_the_next_turn_on(runner, songmaker):
    """TURNS-221, TURNS-42."""
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    songmaker.script(LIST_TOOLS, refuses_the_token, lists_only(CREATE_SONG))

    await a_turn_whose_model_waits_for(runner, 2, lambda: runner.reports.until(Event.SUSPENDED))
    await a_whole_turn(runner, 3)
    runner.clock.time += SUSPENDED_RETRY_SECONDS
    await a_whole_turn(runner, 4)

    assert [songs(runner, number) for number in (2, 3, 4)] == [SONGS, set(), {CREATE_SONG}]


@pytest.mark.parametrize("cut", [False, True], ids=["during the turn", "as the turn's end cuts it"])
async def test_a_defect_in_an_asking_ends_the_runner_loud(runner, songmaker, cut):
    defect = RuntimeError(secrets.token_hex(8))
    arrived = asyncio.Event()
    runner.open_session = opener_whose_request_raises(
        "declared_tools",
        defect,
        of_url=songmaker_url(runner),
        after=1,
        when_cancelled=cut,
        arrived=arrived,
        inner=runner.real_session,
    )
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    held = runner.gateway.hold_request(2)

    await a_turn(runner, 2)
    if cut:
        await until_set(arrived, "the asking's listing", LIMIT_SECONDS)
        held.set()

    assert leaf_names_of(await ended_by(runner.task)) == ["RuntimeError"]


async def test_a_call_to_a_tool_the_app_withdrew_from_a_kept_list_is_an_error_in_his_history_once(runner, other):
    """TURNS-223."""
    await seated_in_the_call(runner, other, completion("done"), tool_round(play(words(1)[0])), completion("done"))
    await a_whole_turn(runner, 1)
    other.withheld_tools = {PLAY_TOOL}

    await a_turn(runner, 2)
    await runner.reports.until_a_turn_ended(count=2)

    assert PLAY_TOOL in offered(runner, 2)
    assert runner.gateway.tool_results(3)[0].startswith(ERROR_MARK)
    assert other.calls == [PLAY_TOOL]
    assert len([entry for entry in runner.histories.entries() if isinstance(entry, ActDone)]) == 1


async def test_two_agents_each_hold_their_own_list_of_one_app(runner, songmaker):
    """TURNS-225."""
    other_call = "room-8"
    runner.add_agent(BACH_AGENT, BACH_SUBJECT, BACH_NAME)
    runner.gateway = Gateway(completion("done"))
    runner.app.stand(BACH_SUBJECT, active(other_call))
    await restarted_in_the_call(runner)
    await runner.app.until_window_read(other_call)
    await a_whole_turn(runner, 1)
    songmaker.script(LIST_TOOLS, lists_only(CREATE_SONG))
    runner.app.speak(other_call, PERSON, SPEAKER, REMARK)
    await runner.reports.until_a_turn_ended(count=2)
    songmaker.script(LIST_TOOLS, hangs)

    await a_turn(runner, 3)

    assert [songs(runner, number) for number in (1, 2, 3)] == [SONGS, {CREATE_SONG}, SONGS]


async def test_after_a_restart_the_first_turn_offers_what_the_app_lists_now(runner, songmaker):
    """TURNS-225."""
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_whole_turn(runner, 1)
    songmaker.script(LIST_TOOLS, lists_only(CREATE_SONG))
    await restarted(runner)

    await a_whole_turn(runner, 2)

    assert songs(runner, 2) == {CREATE_SONG}


async def test_a_setup_longer_than_the_longest_duration_of_a_turn_still_gets_its_answer(runner, songmaker):
    """TURNS-28."""

    async def lists_late(reply) -> None:
        runner.clock.time += PERSONA_MAX_DURATION_SECONDS + 1
        await lists_only(CREATE_SONG)(reply)

    songmaker.script(LIST_TOOLS, lists_late)
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)

    await a_whole_turn(runner, 1)

    assert runner.reports.turn_endings == [COMPLETED_TURN]
