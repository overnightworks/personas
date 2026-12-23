"""The whole runner: the steps of a turn each write one `.ended` line in the turn's trace, and the requests of the turn
carry that trace to the app."""

from __future__ import annotations

import asyncio
import time
from datetime import datetime, timedelta
from http import HTTPStatus
from urllib.parse import urlsplit

import pytest
from agents.backend.fake_gateway import Reply
from agents.member_outcomes import NETWORK_CODE

from personas.failures import NO_ANSWER_REASON
from tests.support.call import ADDRESSED, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import FakeClock, HeldCallTimes
from tests.support.gateway import Gateway, says
from tests.support.hopin import LIMIT_SECONDS, LIST_TOOLS, LISTEN, a_traceparent, trace_id_of
from tests.support.wire import cuts

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

SHORT_CALL_SECONDS = 0.3
CLOCK_SKEW = timedelta(milliseconds=1)
HELD_SECONDS = 3600.0

STEPS = (
    "turn_wait.ended",
    "claim_write.ended",
    "thinking.ended",
    "tool_list.ended",
    "turn_setup.ended",
)
SEQUENTIAL_STEPS = ("turn_wait.ended", "claim_write.ended", "thinking.ended", "turn_setup.ended")


async def a_written_turn(runner, traceparent: str | None = None) -> None:
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED, traceparent=traceparent)
    await runner.reports.until_a_turn_ended()


async def test_each_step_of_a_turn_writes_one_line_with_its_duration_and_outcome_in_the_turns_trace(runner, entry_log):
    """LOG-13."""
    await a_written_turn(runner)

    (ended,) = entry_log.events("turn.ended")
    for step in STEPS:
        (line,) = entry_log.events(step)
        assert (line["outcome"], line["trace_id"]) == ("ok", ended["trace_id"])
        assert isinstance(line["duration_ms"], float)
    assert ended["trace_id"] is not None


async def test_the_waits_of_a_turn_run_in_sequence_from_its_wait_to_its_setup(runner, entry_log):
    """LOG-33."""
    await a_written_turn(runner)

    in_order = entry_log.events(*SEQUENTIAL_STEPS, logger="personas")
    assert [line["event"] for line in in_order] == list(SEQUENTIAL_STEPS)


async def test_the_claim_write_step_lasts_until_the_store_has_kept_the_claim(runner, entry_log, monkeypatch):
    """LOG-33."""
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    runner.histories.may_write.clear()
    say_in_the_call(runner, ADDRESSED)
    # The turn's listing starts beside its gate, so the claim's step has begun once the listing has ended.
    async with asyncio.timeout(LIMIT_SECONDS):
        await entry_log.await_for("tool_list.ended")

    real_counter = time.perf_counter
    monkeypatch.setattr(time, "perf_counter", lambda: real_counter() + HELD_SECONDS)
    assert not entry_log.events("claim_write.ended")
    runner.histories.may_write.set()
    await runner.reports.until_a_turn_ended()

    (claim,) = entry_log.events("claim_write.ended")
    assert float(claim["duration_ms"]) >= HELD_SECONDS * 1000


async def test_every_step_names_the_agent_and_the_app_it_is_at(runner, entry_log):
    await a_written_turn(runner)

    (ended,) = entry_log.events("turn.ended")
    for step in STEPS:
        (line,) = entry_log.events(step)
        assert (line["agent_id"], line["app_id"]) == (runner.agent.client_id, ended["app_id"])


async def test_the_setup_of_a_turn_runs_from_its_answered_thinking_until_its_slow_tool_list_ended(
    runner, entry_log, songmaker
):
    """LOG-13, LOG-33."""
    thought = asyncio.Event()

    async def listed_once_thought(reply):
        await thought.wait()
        await reply.status(HTTPStatus.SERVICE_UNAVAILABLE)

    songmaker.script(LIST_TOOLS, listed_once_thought)
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    async with asyncio.timeout(LIMIT_SECONDS):
        await entry_log.await_for("thinking.ended")
    thought.set()
    await runner.reports.until_a_turn_ended()

    lines = {line["event"]: line for line in entry_log.of_logger("personas")}
    setup_began = time_of(lines["turn_setup.ended"]) - timedelta(
        milliseconds=float(lines["turn_setup.ended"]["duration_ms"])
    )
    assert time_of(lines["thinking.ended"]) - CLOCK_SKEW <= setup_began < time_of(lines["tool_list.ended"])


def time_of(line) -> datetime:
    return datetime.fromisoformat(str(line["ts"]))


def the_app_refusing_the_tool_list(runner):
    runner.app.refuse_with = HTTPStatus.SERVICE_UNAVAILABLE
    runner.app.refused_method = LIST_TOOLS


async def test_a_failed_step_ends_failed_with_a_closed_reason(runner, entry_log):
    """LOG-13."""
    runner.gateway = Gateway(Reply(status=HTTPStatus.OK))
    await restarted_in_the_call(runner)
    the_app_refusing_the_tool_list(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()
    await runner.app.log.until(LISTEN, 2)

    (failed,) = entry_log.events("tool_list.ended")
    assert failed["level"] == "error"
    assert (failed["outcome"], failed["reason"]) == ("failed", NO_ANSWER_REASON)
    (setup,) = entry_log.events("turn_setup.ended")
    assert (setup["outcome"], setup["reason"]) == ("failed", NO_ANSWER_REASON)
    assert failed["error_type"]
    assert setup["error_type"]


async def test_a_tool_list_the_turns_own_app_does_not_answer_in_time_ends_failed_and_the_model_round_starts(
    runner, entry_log
):
    """LOG-13."""
    runner.bound_listening_calls_to(SHORT_CALL_SECONDS)
    hangs = HeldCallTimes(runner.clock).hangs_past(SHORT_CALL_SECONDS)
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    # The turn lists its own tools beside its thinking statement, whose answer the client checks with a listing of its
    # own. Both listings take the same hang, so which reaches the app first does not matter.
    runner.app.script(LIST_TOOLS, hangs, hangs)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()

    (failed,) = entry_log.events("tool_list.ended")
    (setup,) = entry_log.events("turn_setup.ended")
    assert (failed["outcome"], failed["reason"]) == ("failed", NETWORK_CODE)
    assert setup["outcome"] == "ok"
    assert runner.gateway.arrivals == 1


async def test_a_tool_list_the_turns_own_app_loses_its_stream_in_ends_the_turn_and_its_setup_failed(runner, entry_log):
    """LOG-13."""
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    # The turn lists its own tools beside its thinking statement, whose answer the client checks with a listing of its
    # own. Which of the two listings reaches the app first is not up to the test, so both lose their stream.
    runner.app.script(LIST_TOOLS, cuts, cuts)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()
    await runner.app.log.until(LISTEN, 2)

    (failed,) = entry_log.events("tool_list.ended")
    (setup,) = entry_log.events("turn_setup.ended")
    assert (failed["outcome"], failed["reason"]) == ("failed", NETWORK_CODE)
    assert (setup["outcome"], setup["reason"]) == ("failed", NETWORK_CODE)


async def test_every_request_of_a_turn_carries_its_trace_and_the_requests_of_the_loop_carry_none(runner, entry_log):
    """LOG-4."""
    await a_written_turn(runner)

    (ended,) = entry_log.events("turn.ended")
    in_the_turn = [header for method, header in runner.app.traceparents if method == LIST_TOOLS]
    outside_the_turn = [header for method, header in runner.app.traceparents if method == LISTEN]
    assert in_the_turn
    assert {header.split("-")[1] for header in in_the_turn if header is not None} == {ended["trace_id"]}
    assert None not in in_the_turn
    assert outside_the_turn
    assert set(outside_the_turn) == {None}


async def test_a_turn_woken_by_a_line_writes_its_wait_its_steps_and_its_end_in_the_trace_the_line_entered_in(
    runner, entry_log
):
    """LOG-4, LOG-27."""
    traceparent = a_traceparent()
    await a_written_turn(runner, traceparent)

    for event in ("turn.ended", *STEPS):
        (line,) = entry_log.events(event)
        assert line["trace_id"] == trace_id_of(traceparent)


async def test_the_requests_of_a_turn_woken_by_a_line_pass_the_trace_the_line_entered_in_to_the_app_and_the_gateway(
    runner,
):
    traceparent = a_traceparent()
    await a_written_turn(runner, traceparent)

    to_the_app = [header for method, header in runner.app.traceparents if method == LIST_TOOLS]
    to_the_gateway = [request.headers.get("traceparent") for request in runner.gateway.requests]
    assert to_the_app
    assert to_the_gateway
    assert {None if header is None else trace_id_of(header) for header in to_the_app + to_the_gateway} == {
        trace_id_of(traceparent)
    }


@pytest.mark.parametrize(
    "traceparent",
    [pytest.param(None, id="none"), pytest.param("not-a-traceparent", id="a malformed one")],
)
async def test_a_turn_woken_by_a_line_without_a_trace_it_can_continue_opens_a_trace_of_its_own(
    runner, entry_log, traceparent
):
    """LOG-4."""
    await a_written_turn(runner, traceparent)

    traces = {line["trace_id"] for line in entry_log.events("turn.ended", *STEPS, logger="personas")}
    (trace_id,) = traces
    assert trace_id is not None


async def test_the_gateway_request_of_a_turn_and_its_tool_call_carry_the_trace_of_the_turn(runner, entry_log):
    await a_written_turn(runner)

    (ended,) = entry_log.events("turn.ended")
    tool_calls = entry_log.events("tool_call.ended")
    headers = [request.headers.get("traceparent") for request in runner.gateway.requests]
    assert headers
    assert None not in headers
    assert {header.split("-")[1] for header in headers if header is not None} == {ended["trace_id"]}
    assert tool_calls
    assert {line["trace_id"] for line in tool_calls} == {ended["trace_id"]}


async def test_the_gateway_request_line_agents_writes_for_a_turn_carries_the_trace_of_the_turn(runner, entry_log):
    """LOG-4."""
    await a_written_turn(runner)

    (ended,) = entry_log.events("turn.ended")
    requests = entry_log.events("model_request.ended")
    assert requests
    assert {line["trace_id"] for line in requests} == {ended["trace_id"]}


async def a_turn_with_another_apps_tools(runner):
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()


@pytest.mark.parametrize(("step", "count"), [("session_open.ended", 1), ("tool_list.ended", 2)])
async def test_a_turn_that_lists_another_apps_tools_writes_each_step_of_it_in_its_trace(
    runner, songmaker, entry_log, step, count
):
    await a_turn_with_another_apps_tools(runner)

    (ended,) = entry_log.events("turn.ended")
    at = entry_log.events(step)
    assert len(at) == count
    assert {line["trace_id"] for line in at} == {ended["trace_id"]}


async def test_a_turn_lists_the_tools_of_each_app_once(runner, songmaker, entry_log):
    await a_turn_with_another_apps_tools(runner)

    listed = entry_log.events("tool_list.ended")
    assert {line["app_id"] for line in listed} == {urlsplit(app.mcp_url).hostname for app in runner.config.apps}


async def test_a_turn_requests_its_token_in_its_trace(runner, songmaker, entry_log):
    await a_turn_with_another_apps_tools(runner)

    (ended,) = entry_log.events("turn.ended")
    in_the_turn = [line for line in entry_log.events("token_request.ended") if line["trace_id"] is not None]
    assert [line["trace_id"] for line in in_the_turn] == [ended["trace_id"]]
    assert [header.split("-")[1] for header in runner.realm.traceparents if header is not None] == [ended["trace_id"]]


async def test_a_failed_listing_of_another_app_ends_its_tool_list_line_failed_and_the_turn_goes_on(
    runner, songmaker, entry_log
):
    songmaker.refuse_with = HTTPStatus.SERVICE_UNAVAILABLE
    songmaker.refused_method = LIST_TOOLS
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()

    listed = entry_log.events("tool_list.ended")
    assert sorted(str(line["outcome"]) for line in listed) == ["failed", "ok"]
    assert len(entry_log.events("session_open.ended")) == 1


async def test_a_failed_step_of_another_app_is_written_as_a_handled_failure(runner, songmaker, entry_log):
    songmaker.refuse_with = HTTPStatus.SERVICE_UNAVAILABLE
    songmaker.refused_method = LIST_TOOLS
    runner.gateway = Gateway(*says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()

    levels = [line["level"] for line in entry_log.events("tool_list.ended") if line["outcome"] == "failed"]
    assert levels == ["warning"]


async def test_a_turn_due_again_after_a_pause_waits_from_the_pause_end(runner, entry_log):
    """LOG-27."""
    passed_after_pause = 5.0

    class PausingClock(FakeClock):
        async def sleep(self, seconds: float) -> None:
            await super().sleep(seconds)
            self.time += passed_after_pause

    runner.clock = PausingClock()
    runner.gateway = Gateway(Reply(status=HTTPStatus.TOO_MANY_REQUESTS), *says(PLACE_ID, "Here."))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed()

    waits = [line["duration_ms"] for line in entry_log.events("turn_wait.ended")]
    assert len(waits) == 2
    assert waits[1] == pytest.approx(passed_after_pause * 1000, abs=500)
