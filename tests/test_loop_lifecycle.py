"""The whole runner, the lifecycle: streams, reads, failures and suspension, against a realm and an app on loopback."""

from __future__ import annotations

import asyncio
import base64
from functools import partial
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import (
    STANDING_URI,
    AcceptInvitationArguments,
    place_window_uri,
)
from agents.member_outcomes import (
    INVALID_ANSWER_CODE,
    LISTEN_NOT_HONORED_CODE,
    UNSUPPORTED_VERSION_CODE,
    Unreachable,
    jsonrpc_code,
    status_code,
)
from mcp_types import (
    INVALID_PARAMS,
    UNSUPPORTED_PROTOCOL_VERSION,
    BlobResourceContents,
    DiscoverResult,
    ReadResourceResult,
    ServerCapabilities,
    TextResourceContents,
)

from personas.app_session import open_app_session
from personas.decision import SUSPENDED_RETRY_SECONDS, backoff_delay
from personas.failures import NETWORK_FAILURE_CODE, leaves_of
from personas.reporting import Event
from tests.support.app_driving import settled
from tests.support.call import ADDRESSED, CALL_PLACE, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import HeldCallTimes
from tests.support.gateway import Gateway, reading
from tests.support.hopin import (
    ACKNOWLEDGED,
    CALL,
    DISCOVER,
    INITIALIZE,
    LIMIT_SECONDS,
    LIST_TOOLS,
    LISTEN,
    READ,
    SAY_TOOL,
    SKILLS_GET,
)
from tests.support.openers import (
    opener_whose_close_adds_a_late_answer,
    opener_whose_close_loses_a_child,
    opener_whose_request_raises,
)
from tests.support.skills import HOPIN, Shelf, a_skill_file
from tests.support.standings import AGENT_SUBJECT, active, invited
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.waiting import until
from tests.support.wire import answers_invalid_params, cuts, refuses_the_token

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

REFUSALS_BEFORE_THE_FIX = 3


async def drain(queue, count):
    for _ in range(count):
        await asyncio.wait_for(queue.get(), LIMIT_SECONDS)


async def test_every_read_follows_the_acknowledgement_of_its_stream_and_an_invitation_is_accepted_once(runner):
    runner.app.stand(SUBJECT, invited("room-7", "inv-3", epoch=2))
    runner.start()
    await runner.reports.until(Event.JOINED)
    runner.app.stand(SUBJECT, active("room-7"))
    await runner.app.log.until(READ, 2)

    assert runner.app.log.reads_follow_acknowledgements()
    assert runner.app.accepted == [AcceptInvitationArguments(place=CALL_PLACE, invitation="inv-3", epoch=2)]
    assert runner.reports.reported() == [(Event.STARTED, None), (Event.JOINED, None)]
    assert INITIALIZE not in runner.app.log.entries


async def test_a_change_during_the_first_read_leads_to_a_read_that_shows_it(runner):
    release = runner.app.hold_next_read()
    runner.start()
    async with asyncio.timeout(LIMIT_SECONDS):
        await runner.app.read_held.wait()

    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    release.set()
    await runner.reports.until(Event.JOINED)

    assert len(runner.app.accepted) == 1


async def test_a_change_made_right_after_the_acknowledgement_leads_to_a_read_that_shows_it(runner):
    async def changes_what_stands_after_acknowledging(reply):
        await reply.open_stream()
        await reply.acknowledge([STANDING_URI])
        runner.app.standings[SUBJECT] = [invited("room-7", "inv-3")]
        await reply.pulse(STANDING_URI)
        await asyncio.Event().wait()

    runner.app.script(LISTEN, changes_what_stands_after_acknowledging)
    runner.start()
    await runner.reports.until(Event.JOINED)

    assert len(runner.app.accepted) == 1


async def test_a_stream_the_app_ends_is_reopened_at_once_on_the_same_session_and_read_again(runner):
    async def acknowledges_and_completes(reply):
        await reply.open_stream()
        await reply.acknowledge([STANDING_URI])
        await reply.complete()

    runner.app.script(LISTEN, acknowledges_and_completes)
    runner.start()
    await runner.app.log.until(READ, 2)

    assert runner.app.log.count(DISCOVER) == 1
    assert runner.app.log.count(LISTEN) == 2
    assert runner.app.log.reads_follow_acknowledgements()
    assert runner.clock.slept == []
    assert runner.reports.reported() == [(Event.STARTED, None)]


@pytest.mark.parametrize("acknowledged_first", [True, False], ids=["after the acknowledgement", "before it"])
async def test_a_stream_lost_backs_off_and_is_reopened_and_read(runner, acknowledged_first):
    async def is_lost(reply):
        await reply.open_stream()
        if acknowledged_first:
            await reply.acknowledge([STANDING_URI])
        reply.cut()

    runner.app.script(LISTEN, is_lost)
    runner.start()
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.BACKOFF, NETWORK_FAILURE_CODE),
        (Event.RESUMED, None),
    ]
    assert runner.clock.slept == [backoff_delay(1)]
    assert runner.app.log.count(DISCOVER) == 2
    assert runner.app.log.reads_follow_acknowledgements()


async def test_a_stream_that_never_completes_is_cut_at_the_runners_deadline_and_reopened_after_a_backoff(runner):
    call_times = HeldCallTimes(runner.clock)
    runner.app.pulses_on_read = True
    runner.start()
    await runner.app.until_standing_read()
    call_times.pass_the_stream_deadline()
    await runner.reports.until(Event.BACKOFF)
    await runner.app.log.until(LISTEN, 2)

    assert runner.reports.reported()[:2] == [(Event.STARTED, None), (Event.BACKOFF, NETWORK_FAILURE_CODE)]
    assert backoff_delay(1) in runner.clock.slept


async def test_an_answer_that_lands_after_the_session_closed_backs_off_and_does_not_end_the_runner(runner):
    call_times = HeldCallTimes(runner.clock)
    runner.open_session = opener_whose_close_adds_a_late_answer(
        only_close=1, inner=partial(open_app_session, stream_timeout=runner.clock.timeout)
    )
    runner.app.pulses_on_read = True
    runner.start()
    await runner.app.until_standing_read()
    call_times.pass_the_stream_deadline()
    await runner.reports.until(Event.BACKOFF)
    await runner.app.log.until(LISTEN, 2)

    assert runner.reports.reported()[:2] == [(Event.STARTED, None), (Event.BACKOFF, NETWORK_FAILURE_CODE)]


async def test_a_stream_with_no_acknowledgement_until_past_the_deadline_backs_off_and_is_reopened_and_read(runner):
    talked = []

    async def talks_without_acknowledging(reply):
        talked.append(reply)
        await reply.open_stream()
        await reply.keep_alives_until_closed()

    call_times = HeldCallTimes(runner.clock)
    runner.app.script(LISTEN, talks_without_acknowledging)
    runner.start()
    await until(lambda: talked and talked[0].keep_alives > 1, "keep-alives on the open stream", LIMIT_SECONDS)
    call_times.pass_the_stream_deadline()
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.BACKOFF, NETWORK_FAILURE_CODE),
        (Event.RESUMED, None),
    ]
    assert runner.clock.slept == [backoff_delay(1)]
    assert runner.app.log.count(LISTEN) == 2
    assert runner.app.log.reads_follow_acknowledgements()
    assert talked[0].keep_alives > 1


@pytest.mark.parametrize("arrangement", ["not listed", "completed unacknowledged"])
async def test_a_stream_that_does_not_honor_the_standing_suspends_the_loop_and_leaves_no_marker(runner, arrangement):
    async def completes_unacknowledged(reply):
        await reply.open_stream()
        await reply.complete()

    if arrangement == "not listed":
        runner.app.lists_standing = False
    else:
        runner.app.script(LISTEN, completes_unacknowledged)
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, LISTEN_NOT_HONORED_CODE)]
    assert set(runner.clock.slept) == {SUSPENDED_RETRY_SECONDS}


@pytest.mark.parametrize("method", [DISCOVER, LISTEN, READ, CALL])
async def test_a_401_is_renewed_once_and_a_second_one_suspends_the_loop(runner, method):
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.refuse_with = HTTPStatus.UNAUTHORIZED
    runner.app.refused_method = method
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, status_code(HTTPStatus.UNAUTHORIZED))]
    assert len(runner.realm.issued) > 1


async def test_a_401_after_a_served_pass_is_a_first_one_again_with_the_token_still_valid(runner):
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.script(READ, refuses_the_token)
    runner.start()
    await runner.reports.until(Event.JOINED)
    runner.app.script(READ, refuses_the_token)
    runner.app.stand(SUBJECT, active("room-7"))
    await runner.app.log.until(READ, 4)

    assert Event.SUSPENDED not in {event for event, _ in runner.reports.reported()}


REQUEST_IDS = ["the block's skill read", "the model's skill read", "the tool list"]


async def restarted_for_a_request_of_a_turn(runner, method, after_a_block, *rounds):
    """The own app's request the turn makes at ``method``: ``skills/get`` is the skill read of the turn's block, or,
    once a first turn appended the block, the model's own read; ``tools/list`` is the turn's setup. Its model rounds
    are what the gateway answers once that request went through."""
    if method == SKILLS_GET:
        runner.app.shelf = Shelf({HOPIN: a_skill_file(HOPIN)})
        rounds = (tool_round(reading(HOPIN)), *rounds)
    runner.gateway = Gateway(*([completion("first")] if after_a_block else []), *rounds)
    await restarted_in_the_call(runner)
    if after_a_block:
        say_in_the_call(runner, ADDRESSED)
        await runner.reports.until_a_turn_completed()


def stopped_taking_turns(runner):
    return {Event.SUSPENDED, Event.BACKOFF} & {event for event, _ in runner.reports.reported(started=False)}


def saying_in_the_call(text):
    return (tool_round(tool_call("say-0", SAY_TOOL, {"place": PLACE_ID, "text": text})), completion("[silent]"))


@pytest.mark.parametrize(
    ("method", "after_a_block", "model_requests"),
    [(SKILLS_GET, False, 0), (SKILLS_GET, True, 2), (LIST_TOOLS, False, 0)],
    ids=REQUEST_IDS,
)
async def test_a_401_that_persists_on_a_request_of_a_turn_to_its_own_app_suspends_the_loop_after_one_renewal(
    runner, method, after_a_block, model_requests
):
    await restarted_for_a_request_of_a_turn(
        runner, method, after_a_block, tool_round(reading(HOPIN)), completion("done")
    )
    issued = len(runner.realm.issued)
    runner.app.refuse_with = HTTPStatus.UNAUTHORIZED
    runner.app.refused_method = method
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until(Event.SUSPENDED)

    assert (Event.SUSPENDED, status_code(HTTPStatus.UNAUTHORIZED)) in runner.reports.reported(started=False)
    assert len(runner.realm.issued) == issued + 1
    assert runner.gateway.arrivals == model_requests + after_a_block


@pytest.mark.parametrize(
    ("method", "after_a_block"), [(SKILLS_GET, False), (SKILLS_GET, True), (LIST_TOOLS, False)], ids=REQUEST_IDS
)
async def test_a_single_401_on_a_request_of_a_turn_renews_once_and_the_line_is_answered_once_without_a_new_line(
    runner, method, after_a_block
):
    await restarted_for_a_request_of_a_turn(runner, method, after_a_block, *saying_in_the_call("the answer"))
    issued = len(runner.realm.issued)
    runner.app.script(method, refuses_the_token)
    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(1)
    await settled(runner.app, AGENT_SUBJECT)

    assert [text for _, _, text in runner.app.said] == ["the answer"]
    assert not stopped_taking_turns(runner)
    assert runner.clock.slept == []
    assert len(runner.realm.issued) == issued + 1


async def test_two_single_401s_with_served_requests_between_them_do_not_suspend_the_loop(runner):
    runner.gateway = Gateway(*saying_in_the_call("the morning answer"), *saying_in_the_call("the evening answer"))
    await restarted_in_the_call(runner)
    runner.app.script(LIST_TOOLS, refuses_the_token)
    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(1)
    runner.app.script(LIST_TOOLS, refuses_the_token)
    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(2)

    assert not stopped_taking_turns(runner)
    assert runner.clock.slept == []


async def test_a_401_on_a_read_while_a_turn_runs_is_a_first_one_again_after_a_served_pass(runner):
    runner.gateway = Gateway(*saying_in_the_call("the answer"))
    release = runner.gateway.hold_request(1)
    await restarted_in_the_call(runner)
    runner.app.script(READ, refuses_the_token)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    refused = asyncio.Event()

    async def refuses_the_token_while_the_turn_is_held(reply):
        refused.set()
        await refuses_the_token(reply)

    runner.app.script(READ, refuses_the_token_while_the_turn_is_held)
    say_in_the_call(runner, ADDRESSED)
    await refused.wait()
    await runner.app.log.until(READ, runner.app.log.count(READ) + 1)
    release.set()
    await settled(runner.app, AGENT_SUBJECT)

    assert not stopped_taking_turns(runner)
    assert runner.clock.slept == []


@pytest.mark.parametrize("status", [HTTPStatus.FORBIDDEN, HTTPStatus.BAD_REQUEST])
@pytest.mark.parametrize("method", [DISCOVER, LISTEN, READ, CALL])
async def test_a_4xx_suspends_the_loop_with_its_status_and_it_resumes_once_a_full_pass_went_through(
    runner, method, status
):
    """LOG-7, LOG-8."""
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.refuse_with = status
    runner.app.refused_method = method
    runner.start()
    await runner.reports.until(Event.SUSPENDED)
    runner.app.refuse_with = None
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.SUSPENDED, status_code(status)),
        (Event.JOINED, None),
        (Event.RESUMED, None),
    ]


async def test_a_403_after_a_backoff_is_logged_as_suspended_again(runner):
    """LOG-7, LOG-8."""
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.refused_method = READ
    runner.app.refuse_with = HTTPStatus.FORBIDDEN
    runner.start()
    await runner.reports.until(Event.SUSPENDED)
    runner.app.refuse_with = HTTPStatus.SERVICE_UNAVAILABLE
    await runner.reports.until(Event.BACKOFF)
    runner.app.refuse_with = HTTPStatus.FORBIDDEN
    await runner.reports.until(Event.SUSPENDED, count=2)

    assert [event for event, _ in runner.reports.reported()][:4] == [
        Event.STARTED,
        Event.SUSPENDED,
        Event.BACKOFF,
        Event.SUSPENDED,
    ]


@pytest.mark.parametrize(
    ("answers", "answer"),
    [
        pytest.param(lambda reply: reply.error(INVALID_PARAMS), jsonrpc_code(INVALID_PARAMS), id="jsonrpc error"),
        pytest.param(
            lambda reply: reply.body(HTTPStatus.BAD_REQUEST, "text/html", b"<html>the front</html>"),
            "text/html",
            id="no jsonrpc",
        ),
    ],
)
async def test_a_4xx_suspends_the_loop_with_the_method_and_the_answer_that_failed(runner, answers, answer):
    """LOG-26."""
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.script(READ, answers)
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    (change,) = runner.reports.changes_of(Event.SUSPENDED)
    assert (change.code, change.failure.method, change.failure.answer) == (
        status_code(HTTPStatus.BAD_REQUEST),
        READ,
        answer,
    )


async def test_a_5xx_backs_off_and_is_logged_once_until_a_read_answers(runner):
    runner.app.refuse_with = HTTPStatus.SERVICE_UNAVAILABLE
    runner.app.refused_method = READ
    runner.start()
    await runner.reports.until(Event.BACKOFF)
    await drain(runner.app.refusals, REFUSALS_BEFORE_THE_FIX)
    runner.app.refuse_with = None
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.BACKOFF, status_code(HTTPStatus.SERVICE_UNAVAILABLE)),
        (Event.RESUMED, None),
    ]


async def test_a_5xx_backs_off_with_the_method_and_the_answer_that_failed(runner):
    """LOG-26."""

    async def fails_once(reply):
        await reply.body(HTTPStatus.SERVICE_UNAVAILABLE, "text/html", b"<html>the front</html>")

    runner.app.script(READ, fails_once)
    runner.start()
    await runner.reports.until(Event.BACKOFF)

    (change,) = runner.reports.changes_of(Event.BACKOFF)
    assert (change.code, change.failure.method, change.failure.answer) == (
        status_code(HTTPStatus.SERVICE_UNAVAILABLE),
        READ,
        "text/html",
    )


async def test_a_broken_connection_on_a_read_backs_off_and_is_logged_once_until_a_read_answers(runner):
    runner.app.script(READ, cuts, cuts)
    runner.start()
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.BACKOFF, NETWORK_FAILURE_CODE),
        (Event.RESUMED, None),
    ]


@pytest.mark.parametrize(
    "contents",
    [
        TextResourceContents(uri=STANDING_URI, mime_type="application/json", text="no standings here"),
        BlobResourceContents(
            uri=STANDING_URI, mime_type="application/json", blob=base64.b64encode(b"{}").decode("ascii")
        ),
    ],
    ids=["unparseable", "not text"],
)
async def test_a_read_that_is_no_standing_suspends_the_loop_until_one_answers(runner, contents):
    async def answers_a_read_that_is_no_standing(reply):
        await reply.result(ReadResourceResult(contents=[contents], ttl_ms=0, cache_scope="private"))

    runner.app.script(READ, answers_a_read_that_is_no_standing)
    runner.start()
    await runner.reports.until(Event.RESUMED)

    assert runner.reports.reported() == [
        (Event.STARTED, None),
        (Event.SUSPENDED, INVALID_ANSWER_CODE),
        (Event.RESUMED, None),
    ]


async def test_a_read_that_asks_for_input_suspends_the_loop_and_does_not_crash_it(runner):
    async def asks_for_input(reply):
        await reply.raw_result({"resultType": "input_required", "requestState": "x"})

    runner.app.script(READ, asks_for_input)
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, INVALID_ANSWER_CODE)]
    assert not runner.task.done()


@pytest.mark.parametrize("arrangement", ["no shared version", "unsupported version error"])
async def test_an_app_without_a_shared_version_suspends_the_loop_with_its_code_and_does_not_crash_it(
    runner, arrangement
):
    async def supports_only_an_older_revision(reply):
        await reply.result(
            DiscoverResult(supported_versions=["2025-11-25"], capabilities=ServerCapabilities(), ttl_ms=0)
        )

    async def refuses_the_revision(reply):
        await reply.error(UNSUPPORTED_PROTOCOL_VERSION)

    if arrangement == "no shared version":
        runner.app.script(DISCOVER, supports_only_an_older_revision)
        code = UNSUPPORTED_VERSION_CODE
    else:
        runner.app.script(DISCOVER, refuses_the_revision)
        code = jsonrpc_code(UNSUPPORTED_PROTOCOL_VERSION)
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, code)]
    assert not runner.task.done()


async def test_a_pulse_for_a_place_window_is_a_wake_and_a_read_and_no_failure(runner):
    runner.app.stand(SUBJECT, active("room-7"))
    runner.start()
    await runner.app.log.until(READ)

    await runner.app.changes.changed(runner.app_principal, place_window_uri(CALL_PLACE))
    await runner.app.log.until(READ, 2)

    assert runner.reports.reported() == [(Event.STARTED, None)]
    assert not runner.task.done()


async def test_a_disabled_client_suspends_the_loop_before_any_app_call_and_a_granted_token_resumes_it(runner):
    """TURNS-42."""
    runner.realm.refusing = True
    runner.start()
    await drain(runner.realm.refusals, REFUSALS_BEFORE_THE_FIX)

    assert runner.app.log.entries == []
    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, status_code(401))]
    assert set(runner.clock.slept) == {SUSPENDED_RETRY_SECONDS}

    runner.realm.refusing = False
    await runner.reports.until(Event.RESUMED)
    await runner.app.log.until(READ)
    assert runner.app.accepted == []

    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    await runner.reports.until(Event.JOINED)
    assert len(runner.app.accepted) == 1


async def test_a_token_the_app_does_not_accept_is_renewed_once_and_then_suspends_the_loop(runner):
    runner.realm.reaches_app = False
    runner.start()
    await drain(runner.app.refusals, 2 * REFUSALS_BEFORE_THE_FIX)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, status_code(401))]
    assert len(runner.realm.issued) > 2


async def test_an_app_without_the_accept_tool_suspends_the_loop_with_the_protocol_error_code(runner):
    runner.app.script(CALL, answers_invalid_params)
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, jsonrpc_code(INVALID_PARAMS))]


@pytest.mark.parametrize("turns_before_stop", range(0, 40, 3))
async def test_a_runner_stopped_while_it_connects_ends(runner, turns_before_stop):
    runner.realm.reaches_app = False
    runner.start()
    for _ in range(turns_before_stop):
        await asyncio.sleep(0)

    runner.task.cancel()

    async with asyncio.timeout(LIMIT_SECONDS):
        await asyncio.gather(runner.task, return_exceptions=True)
    assert runner.task.done()


async def test_a_runner_stopped_during_a_listen_ends_and_opens_nothing_further(runner):
    runner.start()
    await runner.app.log.until(ACKNOWLEDGED)
    await runner.app.log.until(READ)

    runner.task.cancel()
    async with asyncio.timeout(LIMIT_SECONDS):
        await asyncio.gather(runner.task, return_exceptions=True)

    assert runner.task.done()
    assert runner.app.log.count(LISTEN) == 1
    assert runner.app.log.count(DISCOVER) == 1


class BugError(Exception):
    """A programming error of the runner's own code, as a callback of a test raises it."""


async def test_a_programming_error_in_a_reconciliation_ends_the_runner_loud(runner):
    def fails_when_joined(change):
        if change.event is Event.JOINED:
            raise BugError

    runner.on_report = fails_when_joined
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()

    with pytest.RaisesGroup(BugError, flatten_subgroups=True):
        async with asyncio.timeout(LIMIT_SECONDS):
            await runner.task


async def test_a_defect_in_the_lifecycle_sessions_body_whose_close_loses_a_child_ends_the_runner_loud(runner):
    defect = ValueError("a defect")
    runner.open_session = opener_whose_close_loses_a_child(
        inner=opener_whose_request_raises("read_standing", defect, once=True)
    )
    runner.start()

    with pytest.RaisesGroup(ValueError, Unreachable, flatten_subgroups=True) as ended:
        async with asyncio.timeout(LIMIT_SECONDS):
            await runner.task

    assert [leaf for leaf in leaves_of(ended.value) if leaf is defect] == [defect]
    assert runner.reports.reported() == [(Event.STARTED, None)]
