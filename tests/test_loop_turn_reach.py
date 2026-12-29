"""The whole runner, a turn that reaches a tools-only app: its tools, its token, its failures and its bounds."""

from __future__ import annotations

import asyncio
from functools import partial
from http import HTTPStatus

import httpx2
import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.mcp_client import RENEWAL_MARGIN_SECONDS
from agents.member import ACCEPT_INVITATION_TOOL, SPEAK_TOOL
from agents.member_outcomes import NETWORK_CODE, Unreachable, jsonrpc_code, leaves_of, status_code
from agents.tools import ToolOutcome
from mcp_types import INVALID_PARAMS, UNSUPPORTED_PROTOCOL_VERSION, ListToolsResult, Tool

from personas.config import load_config
from personas.recall import RECALL_TOOL
from personas.reporting import Event
from personas.tokens import HttpTokenSource
from tests.support.app_driving import said_and_taken, settled
from tests.support.call import (
    ADDRESSED,
    ANSWER,
    PLACE_ID,
    a_turn,
    a_turn_whose_model_waits_for,
    addressed_in_the_call,
    restarted_in_the_call,
    say_in_the_call,
)
from tests.support.fakes import CANCELLED_TURN, HangsPast, HeldCallTimes
from tests.support.gateway import Gateway
from tests.support.hopin import CALL, DISCOVER, LIMIT_SECONDS, LIST_TOOLS, LISTEN, SAY_TOOL
from tests.support.openers import (
    ClosingHold,
    opener_running_after,
    opener_whose_cancelled_close_fails,
    opener_whose_close_adds_a_defect,
    opener_whose_close_adds_a_late_answer,
    opener_whose_close_loses_a_child,
    opener_whose_request_raises,
    opener_whose_session_loses_a_child,
)
from tests.support.realm import LIFETIME_SECONDS
from tests.support.skills import Shelf, a_skill_file
from tests.support.songmaker import CALLS, CREATE_SONG, GENERATE_SONG, SCOPE, ToolsOnlyApp, songmaker_url
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active
from tests.support.voice import ended_by, leaf_names_of
from tests.support.wire import cuts, hangs_once_entered, refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

SHORT_CALL_SECONDS = 0.3


def calling(*names: str, prefix: str = "call") -> object:
    return tool_round(*(tool_call(f"{prefix}-{index}", name, {"title": "t"}) for index, name in enumerate(names)))


def saying(text: str, *, prefix: str = "say") -> object:
    return tool_round(tool_call(f"{prefix}-0", SAY_TOOL, {"place": PLACE_ID, "text": text}))


async def a_song_is_made_and_announced(runner, songmaker):
    last = songmaker.results[GENERATE_SONG]
    runner.gateway = Gateway(calling(CREATE_SONG, GENERATE_SONG), saying(last), completion("done"))
    await addressed_in_the_call(runner)
    await runner.app.said_count(1)


async def test_an_addressed_line_runs_the_bound_tools_of_a_tools_only_app_in_order_and_the_last_result_reaches_say(
    runner, songmaker
):
    await a_song_is_made_and_announced(runner, songmaker)

    assert songmaker.called == [(CREATE_SONG, SUBJECT), (GENERATE_SONG, SUBJECT)]
    assert runner.gateway.tool_results(2) == [songmaker.results[CREATE_SONG], songmaker.results[GENERATE_SONG]]
    assert runner.app.said == [(SUBJECT, PLACE_ID, songmaker.results[GENERATE_SONG])]
    assert sorted(runner.gateway.offered_tools()) == sorted([SAY_TOOL, CREATE_SONG, GENERATE_SONG])
    assert runner.reports.reported() == [(Event.STARTED, None)]


async def test_each_app_sees_only_the_bearers_issued_for_its_own_scope(runner, songmaker):
    """TURNS-19."""
    await a_song_is_made_and_announced(runner, songmaker)

    songmaker_bearers = songmaker.presented - {""}
    hopin_bearers = runner.app.presented - {""}
    assert songmaker_bearers
    assert songmaker_bearers <= set(runner.realm.issued_for[SCOPE])
    assert hopin_bearers <= set(runner.realm.issued_for[runner.config.apps[0].scope])
    assert songmaker_bearers.isdisjoint(hopin_bearers)


@pytest.mark.parametrize(
    ("passed", "requests"),
    [(0, 1), (LIFETIME_SECONDS - RENEWAL_MARGIN_SECONDS, 2)],
    ids=["the kept token is not due", "the kept token is due"],
)
async def test_a_second_turn_asks_for_the_token_of_another_app_only_once_the_kept_one_is_due(
    runner, songmaker, entry_log, closes, passed, requests
):
    """TURNS-190, TURNS-192, LOG-14."""
    first_url = songmaker_url(runner)
    second = ToolsOnlyApp()
    async with second.serving() as second_url:
        runner.add_tools_only_app(second, second_url, "mcp-second")
        runner.gateway = Gateway(completion("done"))
        await restarted_in_the_call(runner)
        await a_turn(runner, 1)
        await runner.reports.until_a_turn_ended()
        runner.clock.time += passed

        async def both_asked_again() -> None:
            for url in (first_url, second_url):
                await closes.until(url, 2)

        await a_turn_whose_model_waits_for(runner, 2, both_asked_again)
        await settled(runner.app)

        assert runner.app.log.count(LISTEN) == 1
        assert {scope: len(issued) for scope, issued in runner.realm.issued_for.items()} == {
            runner.config.apps[0].scope: requests,
            SCOPE: requests,
            "mcp-second": requests,
        }
        assert len(entry_log.events("token_request.ended")) == sum(map(len, runner.realm.issued_for.values()))


@pytest.mark.parametrize(
    ("request_before", "nth", "shelf", "replies"),
    [
        (None, 1, None, [completion("done")]),
        ("declared_tools", 1, Shelf({"songmaker": a_skill_file("songmaker")}), [completion("done")]),
        (None, 2, None, [calling(CREATE_SONG), completion("done")]),
    ],
    ids=["as the listing session opens", "between the tool list and the skill list", "as the call's session opens"],
)
async def test_a_token_that_becomes_due_before_a_request_of_a_turn_goes_out_is_asked_for_again_first(
    runner, songmaker, request_before, nth, shelf, replies
):
    """TURNS-191."""

    def the_lifetime_passes() -> None:
        runner.clock.time += LIFETIME_SECONDS
        songmaker.bearers.clear()

    songmaker.shelf = shelf
    runner.open_session = opener_running_after(
        the_lifetime_passes, request_before, nth=nth, of_url=songmaker_url(runner), inner=runner.real_session
    )
    runner.gateway = Gateway(*replies)

    await addressed_in_the_call(runner)
    await runner.reports.until_a_turn_ended()

    assert songmaker.refusals.empty()
    assert len(runner.realm.issued_for[SCOPE]) == 2
    assert len(songmaker.called) == len(replies) - 1


async def test_a_token_that_becomes_due_while_the_loops_session_opens_is_asked_for_again_before_its_first_listing(
    runner,
):
    def the_lifetime_passes() -> None:
        runner.clock.time += LIFETIME_SECONDS
        runner.app.bearers.clear()

    runner.give_voice()
    runner.open_session = opener_running_after(the_lifetime_passes, of_url=runner.app_url, inner=runner.real_session)
    runner.gateway = Gateway(completion("done"))

    runner.start()
    await runner.app.until_standing_read()

    assert runner.app.refusals.empty()


@pytest.mark.parametrize("status", [HTTPStatus.UNAUTHORIZED, HTTPStatus.FORBIDDEN])
async def test_an_app_that_refused_a_turns_call_is_not_sent_it_again_and_gets_a_new_token_at_the_next_request(
    runner, songmaker, status
):
    """TURNS-193."""
    songmaker.refuse_with, songmaker.refused_method = status, CALL
    runner.gateway = Gateway(
        calling(CREATE_SONG), completion("done"), calling(CREATE_SONG, prefix="again"), completion("done")
    )
    await addressed_in_the_call(runner)
    await runner.gateway.until_requested(2)
    assert runner.gateway.tool_results(2)[0].startswith("Error")
    assert songmaker.log.count(CALL) == 1
    songmaker.refuse_with = None
    await runner.reports.until_a_turn_ended()

    await a_turn_whose_model_waits_for(runner, 3, partial(songmaker.log.until, LIST_TOOLS, 2))
    await runner.gateway.until_requested(4)

    issued = runner.realm.issued_for[SCOPE]
    refused, *later = [issued.index(bearer) for bearer in songmaker.list_bearers]
    assert (refused, set(later)) == (0, {1})
    assert songmaker.called == [(CREATE_SONG, SUBJECT)]


async def the_turns_place_leaves(runner, closing, _call_times):
    """The turn is cancelled while the session closes, and he is back in the call once it ended."""
    reads = runner.app.window_reads(PLACE_ID)
    runner.app.stand(SUBJECT)
    async with asyncio.timeout(LIMIT_SECONDS):
        await closing.cancelled.wait()
    closing.release.set()
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await runner.app.until_window_read(PLACE_ID, reads + 1)


async def the_apps_call_time_runs_out(runner, closing, call_times):
    """The call time passes while the session closes, and the turn goes on to its next round."""
    call_times.pass_the_call_time(SHORT_CALL_SECONDS)
    async with asyncio.timeout(LIMIT_SECONDS):
        await closing.cancelled.wait()
    closing.release.set()
    await runner.gateway.until_requested(2)


@pytest.mark.parametrize(
    "cut_the_close",
    [the_turns_place_leaves, the_apps_call_time_runs_out],
    ids=["the turn is cancelled", "the app's call time runs out"],
)
async def test_a_token_an_app_refused_is_not_used_again_although_the_refused_sessions_close_is_cut(
    runner, songmaker, cut_the_close
):
    """TURNS-193."""
    songmaker.refuse_with, songmaker.refused_method = HTTPStatus.UNAUTHORIZED, CALL
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    call_times = HeldCallTimes(runner.clock)
    closing = ClosingHold()
    runner.open_session = closing.opener(nth=2, of_url=songmaker_url(runner), inner=runner.real_session)
    runner.gateway = Gateway(calling(CREATE_SONG), completion("done"), completion("done"))
    await addressed_in_the_call(runner)
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.closing.wait()
        await cut_the_close(runner, closing, call_times)
    finally:
        closing.release.set()
    await runner.reports.until_a_turn_ended()

    number = len(runner.gateway.requests) + 1
    await a_turn_whose_model_waits_for(runner, number, partial(songmaker.log.until, LIST_TOOLS, 2))

    issued = runner.realm.issued_for[SCOPE]
    refused, *later = [issued.index(bearer) for bearer in songmaker.list_bearers]
    assert (refused, set(later)) == (0, {1})


@pytest.mark.parametrize(
    ("arrange", "code"),
    [
        (
            lambda app, _: setattr(app, "refuse_with", HTTPStatus.INTERNAL_SERVER_ERROR),
            status_code(HTTPStatus.INTERNAL_SERVER_ERROR),
        ),
        (lambda app, _: app.script(LIST_TOOLS, cuts), NETWORK_CODE),
        (
            lambda app, call_times: app.script(LIST_TOOLS, call_times.hangs_past(SHORT_CALL_SECONDS)),
            NETWORK_CODE,
        ),
    ],
    ids=["failing", "cut", "hanging"],
)
async def test_a_tools_only_app_whose_listing_fails_at_turn_start_is_absent_and_the_turn_answers_in_its_place(
    runner, songmaker, arrange, code
):
    arrange(songmaker, HeldCallTimes(runner.clock))
    songmaker.refused_method = LIST_TOOLS
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    runner.gateway = Gateway(saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL]
    assert runner.app.said == [(SUBJECT, PLACE_ID, ANSWER)]
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, code, songmaker_url(runner))
    ]
    assert runner.clock.slept == []
    assert runner.app.log.count(LISTEN) == 1
    assert not runner.task.done()


@pytest.mark.parametrize(
    ("answers", "code", "answer", "status", "reason"),
    [
        pytest.param(
            lambda reply: reply.error(INVALID_PARAMS),
            status_code(HTTPStatus.BAD_REQUEST),
            jsonrpc_code(INVALID_PARAMS),
            HTTPStatus.BAD_REQUEST,
            "invalid_params",
            id="jsonrpc error",
        ),
        pytest.param(
            lambda reply: reply.error(UNSUPPORTED_PROTOCOL_VERSION),
            jsonrpc_code(UNSUPPORTED_PROTOCOL_VERSION),
            jsonrpc_code(UNSUPPORTED_PROTOCOL_VERSION),
            None,
            "other_jsonrpc_error",
            id="unsupported protocol version",
        ),
        pytest.param(
            lambda reply: reply.body(HTTPStatus.BAD_REQUEST, "text/html", b"<html>the front</html>"),
            status_code(HTTPStatus.BAD_REQUEST),
            "text/html",
            HTTPStatus.BAD_REQUEST,
            "html",
            id="no jsonrpc",
        ),
    ],
)
async def test_a_tools_only_app_that_answers_its_listing_with_a_400_is_reported_with_its_code_method_and_answer(
    runner, songmaker, entry_log, answers, code, answer, status, reason
):
    songmaker.script(LIST_TOOLS, answers)
    runner.gateway = Gateway(saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    (change,) = runner.reports.changes_of(Event.TOOLS_ONLY_APP_FAILED)
    assert (change.code, change.failure.method, change.failure.answer) == (code, LIST_TOOLS, answer)
    [logged] = entry_log.events("tools_only_app.failed")
    assert (logged.get("status"), logged["mcp_method"], logged["reason"]) == (status, LIST_TOOLS, reason)
    assert "the front" not in entry_log.text()


async def test_a_tools_only_app_that_lists_one_of_its_two_bound_tools_offers_that_one_and_is_no_failure(
    runner, songmaker
):
    async def lists_one_of_the_two(reply):
        await reply.result(
            ListToolsResult(
                tools=[Tool(name=CREATE_SONG, description="Creates a song.", input_schema={"type": "object"})]
            )
        )

    songmaker.script(LIST_TOOLS, lists_one_of_the_two)
    runner.gateway = Gateway(saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL, CREATE_SONG]
    assert runner.reports.reported(apps=True, started=False) == []


async def test_a_tool_the_app_lists_beyond_the_configuration_is_declared_and_the_reserved_names_never_are(
    runner, songmaker
):
    """TURNS-18, TURNS-125."""
    added = "remix_song"

    async def lists_an_added_tool_and_the_reserved_names(reply):
        await reply.result(
            ListToolsResult(
                tools=[
                    Tool(name=name, description=f"{name} in songmaker.", input_schema={"type": "object"})
                    for name in (CREATE_SONG, added, SPEAK_TOOL, RECALL_TOOL, ACCEPT_INVITATION_TOOL)
                ]
            )
        )

    songmaker.script(LIST_TOOLS, lists_an_added_tool_and_the_reserved_names)
    runner.gateway = Gateway(saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    offered = runner.gateway.offered_tools()
    assert {SAY_TOOL, CREATE_SONG, added} <= set(offered)
    assert not {SPEAK_TOOL, RECALL_TOOL, ACCEPT_INVITATION_TOOL} & set(offered)
    assert runner.reports.changes_of(Event.TOOLS_LEFT_OUT) == []


async def test_a_name_two_apps_offer_goes_to_the_first_app_and_the_later_app_is_reported_once_per_session(
    runner, songmaker
):
    """TURNS-125, LOG-18."""
    second = ToolsOnlyApp()
    async with second.serving() as second_url:
        runner.add_tools_only_app(second, second_url, "mcp-second")
        runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"), completion("again"))
        await addressed_in_the_call(runner)
        await runner.app.said_count(1)

        offered = runner.gateway.offered_tools()
        assert sorted(offered) == sorted([SAY_TOOL, CREATE_SONG, GENERATE_SONG])
        assert [name for name, _ in songmaker.called] == [CREATE_SONG]
        assert second.called == []
        (change,) = runner.reports.changes_of(Event.TOOLS_LEFT_OUT)
        assert (change.app, change.tool_count) == (second_url, 2)

        await runner.gateway.until_requested(3)
        await settled(runner.app)
        await said_and_taken(runner.app, PLACE_ID, f"{ADDRESSED} Again.")
        await runner.gateway.until_turns(2)
        assert len(runner.reports.changes_of(Event.TOOLS_LEFT_OUT)) == 1


async def a_call_that_fails_and_a_turn_that_goes_on(runner, songmaker, code):
    """The model calls one tool of the tools-only app, whose call is scripted to fail, and then says."""
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    second_round = runner.gateway.hold_request(2)
    await addressed_in_the_call(runner)
    await runner.gateway.until_requested(2)

    assert runner.gateway.cancelling_at_arrival[1] == 0
    second_round.set()
    await runner.app.said_count(1)

    (shown,) = runner.gateway.tool_results(2)
    assert shown.startswith("Error")
    assert runner.app.said == [(SUBJECT, PLACE_ID, ANSWER)]
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, code, songmaker_url(runner))
    ]
    assert runner.clock.slept == []
    assert runner.app.log.count(LISTEN) == 1
    assert not runner.task.done()


@pytest.mark.parametrize(
    ("handler", "code"),
    [
        (refuses_with_a_server_error, status_code(500)),
        (cuts, NETWORK_CODE),
        (HangsPast(SHORT_CALL_SECONDS), NETWORK_CODE),
    ],
    ids=["a server error", "a cut connection", "a hang past the call time"],
)
async def test_a_tools_only_call_that_fails_shows_the_model_an_error_and_the_turn_goes_on_and_answers(
    runner, songmaker, handler, code
):
    songmaker.script(CALL, HeldCallTimes(runner.clock).served(handler))
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)

    await a_call_that_fails_and_a_turn_that_goes_on(runner, songmaker, code)


async def test_a_session_of_a_tools_only_call_whose_sdk_child_is_lost_shows_the_model_an_error_and_the_runner_goes_on(
    runner, songmaker
):
    failing = asyncio.Event()
    runner.open_session = opener_whose_session_loses_a_child(
        failing, nth=2, of_url=songmaker_url(runner), inner=runner.real_session
    )

    async def loses_its_child(reply):
        failing.set()
        await asyncio.Event().wait()

    songmaker.script(CALL, loses_its_child)

    await a_call_that_fails_and_a_turn_that_goes_on(runner, songmaker, NETWORK_CODE)


async def test_a_tools_only_app_whose_call_failed_takes_no_more_calls_in_the_turn_and_is_reported_once(
    runner, songmaker
):
    """TURNS-19, LOG-19."""
    songmaker.script(CALL, refuses_with_a_server_error)
    runner.gateway = Gateway(calling(CREATE_SONG, GENERATE_SONG), saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    failed, closed = runner.gateway.tool_results(2)
    assert failed.startswith("Error")
    assert closed.startswith("Error")
    assert closed != failed
    assert songmaker.log.count(CALL) == 1
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, status_code(500), songmaker_url(runner))
    ]


async def a_loss_while_the_app_session_opens_and_a_turn_that_answers(runner, songmaker, opener):
    runner.open_session = opener
    runner.gateway = Gateway(saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    assert runner.gateway.offered_tools() == [SAY_TOOL]
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, NETWORK_CODE, songmaker_url(runner))
    ]
    assert not runner.task.done()


async def test_a_child_lost_while_the_listing_session_discovers_leaves_the_app_absent_and_the_runner_goes_on(
    runner, songmaker
):
    failing = asyncio.Event()

    async def loses_its_child(reply):
        failing.set()
        await asyncio.Event().wait()

    songmaker.script(DISCOVER, loses_its_child)
    opener = opener_whose_session_loses_a_child(failing, nth=1, of_url=songmaker_url(runner), inner=runner.real_session)

    await a_loss_while_the_app_session_opens_and_a_turn_that_answers(runner, songmaker, opener)


async def test_a_child_lost_while_a_calls_session_discovers_shows_the_model_an_error_and_the_runner_goes_on(
    runner, songmaker
):
    failing = asyncio.Event()
    runner.open_session = opener_whose_session_loses_a_child(
        failing, nth=2, of_url=songmaker_url(runner), inner=runner.real_session
    )
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    first_round = runner.gateway.hold_request(1)
    await addressed_in_the_call(runner)
    await runner.gateway.until_requested(1)

    async def loses_its_child(reply):
        failing.set()
        await asyncio.Event().wait()

    songmaker.script(DISCOVER, loses_its_child)
    first_round.set()
    await runner.app.said_count(1)

    assert runner.gateway.tool_results(2)[0].startswith("Error")
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, NETWORK_CODE, songmaker_url(runner))
    ]
    assert not runner.task.done()


@pytest.mark.parametrize("hung", [DISCOVER, LIST_TOOLS], ids=["discovery", "listing"])
async def test_a_hang_past_the_call_time_whose_close_gives_late_answers_leaves_the_app_absent_and_the_turn_answers(
    runner, songmaker, hung
):
    songmaker.script(hung, HeldCallTimes(runner.clock).hangs_past(SHORT_CALL_SECONDS))
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    opener = opener_whose_close_adds_a_late_answer(only_close=1, inner=runner.real_session)

    await a_loss_while_the_app_session_opens_and_a_turn_that_answers(runner, songmaker, opener)


async def test_a_hang_in_the_listing_apps_discovery_is_entered_once_and_the_turn_answers(runner, songmaker):
    songmaker.script(DISCOVER, HeldCallTimes(runner.clock).hangs_past(SHORT_CALL_SECONDS))
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    runner.gateway = Gateway(saying(ANSWER), completion("done"))
    await restarted_in_the_call(runner)

    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(1)

    assert songmaker.log.count(DISCOVER) == 1


async def test_a_token_the_realm_refuses_in_mid_turn_for_the_tools_only_scope_is_an_error_and_no_reaction(
    runner, songmaker
):
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    first_round = runner.gateway.hold_request(1)
    await addressed_in_the_call(runner)
    await runner.gateway.until_requested(1)
    runner.realm.refused_scopes.add(SCOPE)
    runner.clock.time += LIFETIME_SECONDS
    first_round.set()
    await runner.app.said_count(1)

    assert songmaker.called == []
    assert runner.gateway.tool_results(2)[0].startswith("Error")
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, status_code(401), songmaker_url(runner))
    ]
    assert runner.clock.slept == []
    assert runner.app.log.count(LISTEN) == 1


async def a_turn_inside_a_tools_only_call(runner, songmaker):
    entered = asyncio.Event()
    songmaker.script(CALL, hangs_once_entered(entered))
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)
    async with asyncio.timeout(LIMIT_SECONDS):
        await entered.wait()


@pytest.mark.parametrize(
    "cancelled_close_fails",
    [False, True],
    ids=["the cancelled session closes cleanly", "the cancelled session leaves as a failure"],
)
async def test_a_turn_whose_place_left_during_a_tools_only_call_stops_with_no_further_round_or_say(
    runner, songmaker, cancelled_close_fails
):
    if cancelled_close_fails:
        runner.open_session = opener_whose_cancelled_close_fails(only_close=1, inner=runner.real_session)
    await a_turn_inside_a_tools_only_call(runner, songmaker)

    runner.app.stand(SUBJECT)

    await runner.reports.until_a_turn_ended()

    assert runner.reports.reported() == [(Event.STARTED, None)]

    assert runner.reports.turn_endings == [CANCELLED_TURN]
    assert len(runner.gateway.requests) == 1
    assert runner.app.said == []
    assert not runner.task.done()


async def test_a_defect_in_a_tools_only_request_whose_place_then_leaves_while_it_closes_ends_the_runner_loud(
    runner, songmaker
):
    defect = ValueError("a defect")
    runner.open_session = opener_whose_request_raises("invoke", defect, inner=runner.real_session)
    closing = ClosingHold()
    runner.open_session = closing.opener(nth=2, of_url=songmaker_url(runner), inner=runner.open_session)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.closing.wait()
        runner.app.stand(SUBJECT)
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.cancelled.wait()
    finally:
        closing.release.set()

    ended = await ended_by(runner.task)

    assert list(leaves_of(ended)) == [defect]
    assert runner.reports.reported() == [(Event.STARTED, None)]


def raising_in_the_tools_only_request(runner, where, defect):
    """The listing session or the first call of the tools-only app raises ``defect`` once."""
    request = "declared_tools" if where == "listing" else "invoke"
    runner.open_session = opener_whose_request_raises(
        request, defect, of_url=songmaker_url(runner), times=1, inner=runner.real_session
    )


@pytest.mark.parametrize("where", ["listing", "call"])
async def test_a_defect_in_a_tools_only_request_whose_close_outlasts_the_apps_call_time_ends_the_runner_loud(
    runner, songmaker, where
):
    defect = ValueError("a defect")
    raising_in_the_tools_only_request(runner, where, defect)
    runner.bound_tools_only_calls_to(SHORT_CALL_SECONDS)
    call_times = HeldCallTimes(runner.clock)
    closing = ClosingHold()
    nth = 1 if where == "listing" else 2
    runner.open_session = closing.opener(nth=nth, of_url=songmaker_url(runner), inner=runner.open_session)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.closing.wait()
        call_times.pass_the_call_time(SHORT_CALL_SECONDS)
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.cancelled.wait()
    finally:
        closing.release.set()

    ended = await ended_by(runner.task)

    assert list(leaves_of(ended)) == [defect]
    assert runner.reports.reported() == [(Event.STARTED, None)]
    assert len(runner.gateway.requests) == (0 if where == "listing" else 1)
    assert runner.app.said == []


@pytest.mark.parametrize("armed_at", ["listing", "call"])
@pytest.mark.parametrize(
    "defect",
    [TimeoutError("not the call time of the app"), ValueError("a defect")],
    ids=["a timeout before the call time is up", "a value error"],
)
async def test_a_leaf_the_token_source_raises_that_is_no_call_failure_is_a_defect_ending_the_runner(
    runner, songmaker, monkeypatch, armed_at, defect
):
    armed = asyncio.Event()
    if armed_at == "listing":
        armed.set()
    real_fetch = HttpTokenSource.fetch

    async def fetching(self, agent, scope):
        if scope == SCOPE and armed.is_set():
            raise defect
        return await real_fetch(self, agent, scope)

    monkeypatch.setattr(HttpTokenSource, "fetch", fetching)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    first_round = runner.gateway.hold_request(1)
    await addressed_in_the_call(runner)
    if armed_at == "call":
        await runner.gateway.until_requested(1)
        armed.set()
        runner.clock.time += LIFETIME_SECONDS
        first_round.set()

    ended = await ended_by(runner.task)

    assert defect in list(leaves_of(ended))
    assert not any(isinstance(leaf, Unreachable) for leaf in leaves_of(ended))
    assert runner.reports.codes_of(Event.TOOLS_ONLY_APP_FAILED) == []


async def test_a_defect_in_a_tools_only_call_whose_close_outlasts_the_turns_duration_ends_the_runner_loud(
    runner, songmaker
):
    runner.files.persona_path.write_text(runner.files.persona_text(max_duration_seconds=1), encoding="utf-8")
    runner.config = load_config(runner.files.write())
    defect = ValueError("a defect")
    raising_in_the_tools_only_request(runner, "call", defect)
    closing = ClosingHold()
    runner.open_session = closing.opener(nth=2, of_url=songmaker_url(runner), inner=runner.open_session)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.cancelled.wait()
    finally:
        closing.release.set()

    ended = await ended_by(runner.task)

    assert list(leaves_of(ended)) == [defect]
    assert runner.reports.reported() == [(Event.STARTED, None)]
    assert len(runner.gateway.requests) == 1
    assert runner.app.said == []


async def test_a_runner_cancelled_during_a_tools_only_call_ends_cancelled_with_no_further_round_or_say(
    runner, songmaker
):
    await a_turn_inside_a_tools_only_call(runner, songmaker)

    runner.task.cancel()

    assert isinstance(await ended_by(runner.task), asyncio.CancelledError)
    assert len(runner.gateway.requests) == 1
    assert runner.app.said == []


async def test_calls_past_an_apps_own_bound_are_errors_and_the_other_apps_calls_still_run(runner, songmaker):
    """TURNS-22."""
    over_the_bound = CALLS + 1
    runner.gateway = Gateway(calling(*[CREATE_SONG] * over_the_bound), saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    shown = runner.gateway.tool_results(2)
    assert [each.startswith("Error") for each in shown] == [False] * CALLS + [True]
    assert [name for name, _ in songmaker.called] == [CREATE_SONG] * CALLS
    assert runner.app.said == [(SUBJECT, PLACE_ID, ANSWER)]


async def test_calls_past_the_places_own_bound_are_errors_while_the_tools_only_app_has_calls_left(runner, songmaker):
    own_bound = runner.config.apps[0].max_tool_calls
    over_the_bound = own_bound + 1
    says = tool_round(
        *(tool_call(f"say-{index}", SAY_TOOL, {"place": PLACE_ID, "text": ANSWER}) for index in range(over_the_bound))
    )
    runner.gateway = Gateway(says, completion("done"))

    await addressed_in_the_call(runner)
    await runner.gateway.until_requested(2)

    assert len(runner.app.said) == own_bound
    assert runner.gateway.tool_results(2)[-1].startswith("Error")


async def test_a_tools_only_outcome_that_is_an_error_shows_the_model_its_text(runner, songmaker):
    """TURNS-19."""
    refused = ToolOutcome("the song limit of the account is reached", is_error=True)
    songmaker.outcomes.append(refused)
    songmaker.content.add(refused.content)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))

    await addressed_in_the_call(runner)
    await runner.app.said_count(1)

    assert refused.content in runner.gateway.tool_results(2)[0]
    assert runner.reports.reported() == [(Event.STARTED, None)]


async def ends_with_the_defect_beside(runner, defect, *others):
    """The runner ended with ``defect`` once among its leaves, beside exactly the ``others``, reporting no turn."""
    ended = await ended_by(runner.task)
    leaves = list(leaves_of(ended))

    assert [leaf for leaf in leaves if leaf is defect] == [defect]
    assert sorted(type(leaf).__name__ for leaf in leaves if leaf is not defect) == sorted(
        each.__name__ for each in others
    )
    assert runner.reports.reported() == [(Event.STARTED, None)]


CHILD_LOST = pytest.mark.parametrize(
    "child", [lambda: OSError("connection reset"), lambda: httpx2.ReadError("cut")], ids=["os error", "read error"]
)
REQUEST_AT = pytest.mark.parametrize("where", ["listing", "call"])


@pytest.mark.parametrize(
    ("where", "beside"),
    [
        ("listing", ()),
        # A call met in the middle of its close is still open when the loop's session loses its child, so only here
        # does that lost child leave beside the defect.
        ("call", (Unreachable,)),
    ],
    ids=["listing", "call"],
)
@CHILD_LOST
async def test_a_defect_in_a_tools_only_request_whose_loop_session_loses_a_child_while_it_closes_ends_the_runner_loud(
    runner, songmaker, where, beside, child
):
    defect = ValueError("a defect")
    raising_in_the_tools_only_request(runner, where, defect)
    failing = asyncio.Event()
    closing = ClosingHold()
    held = closing.opener(nth=1 if where == "listing" else 2, of_url=songmaker_url(runner), inner=runner.open_session)
    runner.open_session = opener_whose_session_loses_a_child(
        failing, nth=1, of_url=runner.app_url, error=child, inner=held
    )
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)
    try:
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.closing.wait()
        failing.set()
        async with asyncio.timeout(LIMIT_SECONDS):
            await closing.cancelled.wait()
    finally:
        closing.release.set()

    await ends_with_the_defect_beside(runner, defect, *beside)


async def test_a_second_defect_of_the_turns_session_body_leaves_beside_the_first_one_a_tools_only_call_recorded(
    runner, songmaker
):
    first, second = ValueError("first"), KeyError("second")
    raising_in_the_tools_only_request(runner, "call", first)
    runner.backend_defect = second
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)

    await ends_with_the_defect_beside(runner, first, KeyError)

    assert [leaf for leaf in leaves_of(runner.task.exception()) if leaf is second] == [second]


async def test_a_tools_only_call_that_fails_whose_close_adds_a_defect_ends_the_runner_with_each_leaf_once(
    runner, songmaker
):
    songmaker.script(CALL, refuses_with_a_server_error)
    runner.open_session = opener_whose_close_adds_a_defect(RuntimeError, only_close=1, inner=runner.real_session)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)

    ended = await ended_by(runner.task)

    assert leaf_names_of(ended) == ["RuntimeError", "StatusFailure"]
    assert runner.reports.reported() == [(Event.STARTED, None)]


@REQUEST_AT
@pytest.mark.parametrize(
    "then", ["say answers", "say fails"], ids=["a lost child, say answers", "a lost child, say fails"]
)
async def test_a_defect_in_a_tools_only_request_whose_own_close_loses_a_child_ends_the_runner_loud_whatever_follows(
    runner, songmaker, where, then
):
    defect = ValueError("a defect")
    raising_in_the_tools_only_request(runner, where, defect)
    runner.open_session = opener_whose_close_loses_a_child(
        nth=1 if where == "listing" else 2, of_url=songmaker_url(runner), inner=runner.open_session
    )
    if then == "say fails":
        runner.app.script(CALL, refuses_with_a_server_error)
    runner.gateway = Gateway(calling(CREATE_SONG), saying(ANSWER), completion("done"))
    await addressed_in_the_call(runner)

    await ends_with_the_defect_beside(runner, defect, Unreachable)

    assert runner.reports.codes_of(Event.TOOLS_ONLY_APP_FAILED) == []
    assert runner.app.said == []
