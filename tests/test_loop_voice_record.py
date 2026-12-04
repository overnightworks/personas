"""The whole runner, the record of a hold: each continue_speaking and stop_speaking sent for him, his or the runner's
own stop of a hold his turn left undecided, is handed to the record with its hold, its line and style, the changes he
was told and the app's answer."""

from __future__ import annotations

import asyncio
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion
from agents.floor import HoldEnding
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL, SpeakRefusal
from agents.member_outcomes import status_code

from personas.decision import TURN_CANCELLED_CODE
from personas.entries import HoldAnswer, HoldDecisionSent, NotDecided, Unanswered
from personas.reporting import Event
from tests.support.call import ADDRESSED, CALL_PLACE, PLACE_ID, say_in_the_call
from tests.support.history import url_of
from tests.support.hopin import CALL, LIMIT_SECONDS
from tests.support.store import ScriptedStore
from tests.support.voice import (
    HOLD_ID,
    SAID,
    SECOND_HOLD,
    TWO_SENTENCES,
    a_voice_call,
    calling_while_held,
    continuing,
    decided,
    deciding,
    ended_by,
    held_in_the_first_sentence,
    refusing,
)
from tests.support.wire import hangs_once_entered, refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

LINE = "Right, one moment."
STYLE = "louder and angrier"
BOB_SAYS = ("Bob", "no, wait")


def sent_for_him(runner) -> list[HoldDecisionSent]:
    return [each for _, each in runner.histories.untold() if isinstance(each, HoldDecisionSent)]


async def kept(runner, count: int) -> list[tuple[str, HoldEnding, str | None, str | None, int | None, object]]:
    """The decisions handed to the record once ``count`` were: each hold, ending, line, style, told changes, outcome."""
    await runner.histories.until_written(lambda: len(sent_for_him(runner)) >= count)
    return [
        (each.hold_id, each.ending, each.line, each.style, each.told_changes, each.outcome)
        for each in sent_for_him(runner)
    ]


@pytest.mark.parametrize(
    ("reply", "tool_ending", "line", "style"),
    [
        pytest.param(deciding(CONTINUE_SPEAKING_TOOL), HoldEnding.CONTINUED, None, None, id="continue"),
        pytest.param(deciding(STOP_SPEAKING_TOOL), HoldEnding.STOPPED, None, None, id="stop"),
        pytest.param(
            continuing({"finish": True}),
            HoldEnding.FINISHED,
            None,
            None,
            id="finish",
        ),
        pytest.param(continuing({"line": LINE}), HoldEnding.SAID_THEN_CONTINUED, LINE, None, id="line"),
        pytest.param(
            continuing({"line": LINE, "style": STYLE}), HoldEnding.SAID_THEN_CONTINUED, LINE, STYLE, id="styled line"
        ),
    ],
)
async def test_each_decision_of_his_is_handed_to_the_record_with_its_hold_line_and_style_and_that_the_app_took_it(
    runner, reply, tool_ending, line, style
):
    """TURNS-133, TURNS-134."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, reply, completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)

    assert await kept(runner, 1) == [(HOLD_ID, tool_ending, line, style, None, HoldAnswer.DECIDED)]
    (sent,) = sent_for_him(runner)
    assert (sent.app, sent.place) == (url_of(runner, 0), CALL_PLACE)


@pytest.mark.parametrize("tool", [CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL], ids=["continue", "stop"])
async def test_a_decision_told_fewer_changes_than_the_app_counted_is_kept_as_stale_with_the_count_it_was_told(
    runner, tool
):
    """TURNS-133, TURNS-134."""
    runner.remember_in(ScriptedStore())
    runner.app.count_worded_changes()
    runner.app.words_before_decision.append((("Ada", "wait a moment please"),))
    await held_in_the_first_sentence(
        runner, completion(TWO_SENTENCES), deciding(tool, time=1), deciding(tool, time=2), completion()
    )
    ending = HoldEnding.CONTINUED if tool == CONTINUE_SPEAKING_TOOL else HoldEnding.STOPPED

    assert await kept(runner, 2) == [
        (HOLD_ID, ending, None, None, 1, NotDecided.STALE),
        (HOLD_ID, ending, None, None, 2, HoldAnswer.DECIDED),
    ]


async def test_a_decision_the_app_refuses_as_not_interrupted_is_kept_as_gone(runner):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    runner.app.new_holds_before_decision.append((SECOND_HOLD, BOB_SAYS))
    await held_in_the_first_sentence(
        runner,
        completion(TWO_SENTENCES),
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("[silent]"),
        deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD),
        completion(),
        completion(),
    )

    (first, *_) = await kept(runner, 2)

    assert first == (HOLD_ID, HoldEnding.CONTINUED, None, None, None, NotDecided.GONE)


async def test_a_decision_the_app_does_not_answer_is_kept_with_the_code_of_the_failure_and_the_one_made_again_after_it(
    runner,
):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    await held_in_the_first_sentence(
        runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), deciding(STOP_SPEAKING_TOOL), completion()
    )
    runner.app.script(CALL, refuses_with_a_server_error)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.CONTINUED, None, None, None, Unanswered(status_code(HTTPStatus.INTERNAL_SERVER_ERROR))),
        (HOLD_ID, HoldEnding.STOPPED, None, None, None, HoldAnswer.DECIDED),
    ]


async def test_a_line_the_app_refuses_is_kept_as_refused_and_the_stop_that_follows_as_the_runners_own(runner):
    """TURNS-134, TURNS-135."""
    runner.remember_in(ScriptedStore())
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TOO_LONG))
    await a_voice_call(runner, continuing({"line": LINE}), completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.SAID_THEN_CONTINUED, LINE, None, None, HoldAnswer.REFUSED),
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED),
    ]


async def test_the_runners_own_stop_of_a_hold_his_turn_left_undecided_is_kept_as_dropped_with_no_changes(runner):
    """TURNS-135."""
    runner.remember_in(ScriptedStore())
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), completion("[silent]"))

    assert await kept(runner, 1) == [(HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED)]


async def test_the_runners_own_stop_by_a_later_read_of_a_hold_a_turn_left_undecided_is_kept_once(runner):
    """TURNS-135."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, completion("[silent]"))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 1) == [(HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED)]


async def test_without_a_memory_no_decision_of_a_hold_is_handed_to_the_record(runner):
    """TURNS-138."""
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(TWO_SENTENCES))
    say_in_the_call(runner, ADDRESSED)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)
    await runner.app.spoken_count(1)
    await runner.histories.until_written(lambda: bool(runner.histories.turns))

    assert runner.histories.untold() == []


async def test_a_stop_of_a_hold_whose_call_failed_is_kept_as_unanswered_and_the_stop_sent_again_as_decided(runner):
    """TURNS-134, TURNS-135."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, completion("[silent]"))
    runner.app.script(CALL, refuses_with_a_server_error)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until(Event.BACKOFF)
    runner.sleeps.let_through()
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, Unanswered(status_code(HTTPStatus.INTERNAL_SERVER_ERROR))),
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED),
    ]


@pytest.mark.parametrize(
    "reply", [deciding(CONTINUE_SPEAKING_TOOL), continuing({"line": LINE})], ids=["decision", "line"]
)
async def test_a_decision_his_stop_cuts_in_flight_is_kept_as_cancelled(runner, reply):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    deciding_round = await calling_while_held(runner, reply, hold_round=True)
    entered = asyncio.Event()
    runner.app.script(CALL, hangs_once_entered(entered))
    deciding_round.set()
    async with asyncio.timeout(LIMIT_SECONDS):
        await entered.wait()

    runner.task.cancel()
    await ended_by(runner.task)

    assert [outcome for *_, outcome in await kept(runner, 1)] == [Unanswered(TURN_CANCELLED_CODE)]
