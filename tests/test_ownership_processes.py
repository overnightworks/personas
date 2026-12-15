"""Two runner processes against one Postgres, one app, one realm and one gateway: each agent is served by one of them,
the other takes it over when its holder is killed, stopped or loses its lock connection, and resumes his history."""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import tool_round

from personas.config import OwnershipTimings
from tests.support.call import ADDRESSED, PERSON, PLACE_ID
from tests.support.gateway import BUDGET_SPENT, say, says
from tests.support.pods import SECOND_AGENT, Pods, Runner, serving_pods, until_process
from tests.support.postgres import answered_turns_kept, lock_holders, terminate_backend, turns_kept
from tests.support.standings import AGENT_SUBJECT, active

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Awaitable

    from personas.entries import KeptTurns

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

AGENT = "agent-mozart"
TIMINGS = OwnershipTimings(
    contend_seconds=0.5, heartbeat_timeout_seconds=1.0, cancel_margin_seconds=0.5, grace_seconds=3.0
)
TAKEOVER_SECONDS = TIMINGS.contend_seconds + TIMINGS.heartbeat_timeout_seconds + TIMINGS.grace_seconds
SLACK_SECONDS = 3.0
"""What a loaded machine may add between a signal and the line the other process logs."""
FIRST_ANSWER = "the first answer"
SECOND_ANSWER = "the second answer"
LATER_LINE = "And are you still there?"
AN_ACT = "Ada plays the queen."
STALE_GENERATION = "generation_stale"
REFUSALS_BEFORE_A_LONG_PAUSE = 4
"""Turns refused for a spent budget in a row until the pause outlasts a takeover: it doubles from one second."""


@pytest.fixture
def keeping_record() -> bool:
    """Whether the pods' configuration has a ``[memory]``."""
    return False


@pytest.fixture
async def pods(files, database, keeping_record) -> AsyncIterator[Pods]:
    files.use_database(database)
    table = (
        f"[ownership]\ncontend_seconds = {TIMINGS.contend_seconds}\n"
        f"heartbeat_timeout_seconds = {TIMINGS.heartbeat_timeout_seconds}\n"
        f"cancel_margin_seconds = {TIMINGS.cancel_margin_seconds}\ngrace_seconds = {TIMINGS.grace_seconds}\n"
    )
    if keeping_record:
        table += files.memory_table()
    async with serving_pods(files, database, table) as world:
        yield world


def is_listening(runner: Runner, agent: str) -> bool:
    return bool(runner.lines("loop.started", agent))


async def holder_and_other(pods: Pods) -> tuple[Runner, Runner]:
    """The first runner, once it serves both agents, and a second that is ready beside it and serves none."""
    holder = pods.start("first")
    await until_process(
        lambda: is_listening(holder, AGENT) and is_listening(holder, SECOND_AGENT), "the first serves both"
    )
    other = pods.start("second")
    await until_process(other.is_ready, "the second is ready")
    return holder, other


async def stopped_until_taken_over[Stopped](pods: Pods, other: Runner, stopping: Awaitable[Stopped]) -> Stopped:
    """The result of `stopping` the holder, once the other pod listens for the agent and has read the place after it."""
    reads_by_the_other = pods.window_reads_of(other.label, PLACE_ID)
    stopped = await stopping
    await until_process(lambda: is_listening(other, AGENT), "the other pod listens for the agent")
    await until_process(
        lambda: pods.window_reads_of(other.label, PLACE_ID) > reads_by_the_other, "the other pod read the place"
    )
    return stopped


async def test_two_pods_turn_ready_and_each_agent_listens_from_exactly_one_of_them(pods):
    """LOG-22."""
    first, second = pods.start("first"), pods.start("second")

    await until_process(lambda: first.is_ready() and second.is_ready(), "both pods ready")
    await until_process(
        lambda: all(is_listening(first, each) != is_listening(second, each) for each in (AGENT, SECOND_AGENT)),
        "each agent listens from one pod",
    )

    for agent in (AGENT, SECOND_AGENT):
        assert len(first.lines("loop.started", agent)) + len(second.lines("loop.started", agent)) == 1
        assert len(first.lines("agent.taken", agent)) + len(second.lines("agent.taken", agent)) == 1


async def test_a_pod_that_holds_no_agent_is_ready_and_listens_for_none(pods):
    holder, other = await holder_and_other(pods)

    assert other.is_ready()
    assert not other.lines("loop.started")
    assert not other.lines("agent.taken")
    assert holder.is_ready()


async def test_after_a_sigkill_of_the_holder_the_other_pod_takes_the_agent_within_the_bound(pods):
    holder, other = await holder_and_other(pods)

    killed_at = await holder.kill()
    await until_process(lambda: is_listening(other, AGENT), "the other pod listens for the agent")

    ((listening_at, _),) = other.lines("loop.started", AGENT)
    assert listening_at - killed_at <= TAKEOVER_SECONDS + SLACK_SECONDS


async def test_after_a_sigterm_of_the_holder_it_exits_cleanly_and_the_other_pod_takes_the_agent(pods):
    holder, other = await holder_and_other(pods)

    stopped_at = time.monotonic()
    assert await holder.terminate() == 0
    await until_process(lambda: is_listening(other, AGENT), "the other pod listens for the agent")

    ((listening_at, _),) = other.lines("loop.started", AGENT)
    assert listening_at - stopped_at <= TAKEOVER_SECONDS + SLACK_SECONDS


async def test_a_holder_whose_lock_connection_is_ended_during_a_turn_makes_no_tool_call_after_the_takers_first(
    pods, database
):
    pods.script_gateway(tool_round(say("what the old holder would say")), *says(PLACE_ID, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, other = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    release = pods.gateway.hold_request(1)
    pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.gateway.until_requested(1)

    (lock_connection,) = set(lock_holders(database))
    terminate_backend(database, lock_connection)
    await until_process(lambda: holder.lines("agent.lost", AGENT), "the holder stopped the agent")
    release.set()
    await until_process(lambda: is_listening(other, AGENT), "the other pod listens for the agent")
    await pods.app.said_count(1)

    ((lost_at, _),) = holder.lines("agent.lost", AGENT)
    ((listening_at, _),) = other.lines("loop.started", AGENT)
    assert lost_at < listening_at
    assert pods.calls_of("first", "say") == 0
    assert pods.calls_of("second", "say") == 1


async def test_a_line_that_a_killed_holder_answered_gets_no_second_turn_from_the_pod_that_takes_over(pods):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, other = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    first_line = pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.app.said_count(1)
    await until_process(lambda: holder.lines("turn.ended"), "the holder's turn ended")

    await stopped_until_taken_over(pods, other, holder.kill())
    later_line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    assert [turn.woke_seqs for turn in pods.gateway.turns("lines")] == [[first_line], [later_line]]
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (1, 1)


@pytest.mark.parametrize("keeping_record", [False, True], ids=["without a memory", "with a memory"])
@pytest.mark.parametrize("signal", ["kill", "terminate"], ids=["a sigkill", "a sigterm"])
async def test_after_the_holder_is_stopped_the_takers_next_turn_carries_the_earlier_answered_messages_byte_for_byte(
    pods, database, signal
):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, other = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.app.said_count(1)
    await until_process(lambda: answered_turns_kept(database, AGENT) == 1, "the holder kept the answered turn")

    await stopped_until_taken_over(pods, other, getattr(holder, signal)())
    pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    first, second = pods.gateway.turns("lines")
    assert second.texts[: len(first.texts)] == first.texts
    assert len(second.texts) == len(first.texts) + 1


async def test_an_erase_refuses_the_holders_next_write_so_he_stops_and_serves_the_agent_again_from_the_erased_history(
    pods, database
):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder = pods.start("first")
    await until_process(lambda: is_listening(holder, AGENT), "the holder serves the agent")
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.app.said_count(1)
    await until_process(lambda: answered_turns_kept(database, AGENT) == 1, "the holder kept the answered turn")

    assert await pods.command("first", "memory", "erase", "--agent", AGENT) == 0
    pods.app.speak(PLACE_ID, PERSON, "Ada", AN_ACT, act=True)
    await until_process(lambda: holder.lines("agent.lost", AGENT), "the holder stopped the agent")
    reads_before = pods.app.window_reads(PLACE_ID)
    await until_process(lambda: len(holder.lines("loop.started", AGENT)) == 2, "the holder serves the agent again")
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > reads_before, "the holder read the place again")
    pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    ((_, lost),) = holder.lines("agent.lost", AGENT)
    assert lost["reason"] == STALE_GENERATION
    first, second = pods.gateway.turns("lines")
    assert first.texts[-1] not in second.texts
    assert len(second.texts) == len(first.texts)


async def test_a_line_taken_just_before_an_erase_refused_the_write_that_held_it_gets_one_turn_once_he_is_served_again(
    pods, database
):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder = pods.start("first")
    await until_process(lambda: is_listening(holder, AGENT), "the holder serves the agent")
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    first_line = pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.app.said_count(1)
    await until_process(lambda: answered_turns_kept(database, AGENT) == 1, "the holder kept the answered turn")

    assert await pods.command("first", "memory", "erase", "--agent", AGENT) == 0
    line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await until_process(lambda: holder.lines("agent.lost", AGENT), "the holder stopped the agent")
    await pods.app.said_count(2)

    assert [turn.woke_seqs for turn in pods.gateway.turns("lines")] == [[first_line], [line]]
    assert pods.calls_of("first", "say") == 2


async def test_a_line_said_while_the_holder_is_dead_gets_exactly_one_turn_on_the_pod_that_takes_over(pods):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, _ = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")

    await holder.kill()
    line = pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.app.said_count(1)
    later_line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    woken = [turn.woke_seqs for turn in pods.gateway.turns("lines")]
    assert (woken[0], len(woken), line in woken[1], max(woken[1])) == ([line], 2, False, later_line)
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (0, 2)


async def test_a_line_the_killed_holders_turn_was_answering_gets_no_turn_on_the_pod_that_takes_over(pods):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, other = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.gateway.hold_request(1)
    pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.gateway.until_requested(1)

    await stopped_until_taken_over(pods, other, holder.kill())
    later_line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(1)

    assert [turn.woke_seqs for turn in pods.gateway.turns("lines")] == [[later_line]]
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (0, 1)


async def test_a_line_whose_turn_a_sigterm_cut_before_it_spoke_gets_exactly_one_turn_on_the_pod_that_takes_over(pods):
    pods.script_gateway(*says(PLACE_ID, FIRST_ANSWER, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, _ = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.gateway.hold_request(1)
    line = pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.gateway.until_requested(1)

    assert await holder.terminate() == 0
    await pods.app.said_count(1)
    later_line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    woken = [turn.woke_seqs for turn in pods.gateway.turns("lines")]
    assert (woken[0], len(woken), line in woken[1], max(woken[1])) == ([line], 2, False, later_line)
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (0, 2)


async def test_a_line_whose_turn_had_spoken_when_a_sigterm_cut_it_gets_no_turn_on_the_pod_that_takes_over(pods):
    """TURNS-38."""
    pods.script_gateway(tool_round(say(FIRST_ANSWER)), *says(PLACE_ID, SECOND_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, other = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.gateway.hold_request(2)
    line = pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await pods.gateway.until_requested(2)

    assert await stopped_until_taken_over(pods, other, holder.terminate()) == 0
    later_line = pods.app.speak(PLACE_ID, PERSON, "Ada", LATER_LINE)
    await pods.app.said_count(2)

    assert [turn.woke_seqs for turn in pods.gateway.turns("lines")] == [[line], [later_line]]
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (1, 1)


async def test_a_pause_the_killed_holder_left_holds_the_turn_on_the_pod_that_takes_over_until_it_ends(pods):
    pods.script_gateway(*[BUDGET_SPENT] * REFUSALS_BEFORE_A_LONG_PAUSE, *says(PLACE_ID, FIRST_ANSWER))
    pods.app.stand(AGENT_SUBJECT, active(PLACE_ID))
    holder, _ = await holder_and_other(pods)
    await until_process(lambda: pods.app.window_reads(PLACE_ID) > 0, "the holder read the place")
    pods.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await until_process(
        lambda: holds_a_long_pause_with_the_turn_due(turns_kept(pods.database, AGENT)),
        "the holder kept its long pause with the turn due",
    )
    paused_until = turns_kept(pods.database, AGENT).paused_until

    await holder.kill()
    await until_process(
        lambda: pods.gateway.arrivals > REFUSALS_BEFORE_A_LONG_PAUSE, "the pod that took over asked for the turn"
    )
    requested_at = datetime.now(UTC)
    await pods.app.said_count(1)

    assert paused_until is not None
    assert requested_at >= paused_until
    assert (pods.calls_of("first", "say"), pods.calls_of("second", "say")) == (0, 1)


def holds_a_long_pause_with_the_turn_due(kept: KeptTurns) -> bool:
    return kept.unanswered == REFUSALS_BEFORE_A_LONG_PAUSE and kept.paused_until is not None and bool(kept.due)
