"""The whole runner, text while his hold is undecided: it answers the hold instead of the rest he had not said."""

from __future__ import annotations

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL, SpeakRefusal
from agents.tools import ToolOutcome

from personas.failures import leaves_of
from personas.reporting import Event
from personas.speech import DropReason
from tests.support.app_driving import settled
from tests.support.call import PLACE_ID
from tests.support.hopin import CALL
from tests.support.openers import opener_whose_request_raises
from tests.support.voice import (
    FIRST,
    HOLD_ID,
    REFUSALS,
    SAID,
    SECOND,
    SECOND_HOLD,
    THREE_SENTENCES,
    a_voice_call,
    calling_while_held,
    decided,
    deciding,
    ended_by,
    held_in_the_first_sentence,
    refused_ends_the_hold_as_the_app_says,
    refusing,
    sentences_spoken,
)
from tests.support.wire import refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

ANSWER_FIRST, ANSWER_REST = "I hear you.", "Go on."
ANSWER = f"{ANSWER_FIRST} {ANSWER_REST}"


async def answered_in_the_round(runner, *replies):
    """A spoken turn whose first sentence plays, whose second waits for it at the app and whose third is unsent, held
    by the app; the turn told the hold that follows it makes the first of the replies."""
    await held_in_the_first_sentence(runner, completion(THREE_SENTENCES), *replies)


async def test_a_round_that_replies_with_text_answers_instead_and_the_rest_follows_plain(runner):
    """TURNS-27, TURNS-31, TURNS-64, TURNS-66, TURNS-67, LOG-17, LOG-36."""
    await answered_in_the_round(runner, completion(ANSWER))

    assert await decided(runner) == ["answered"]
    runner.app.end_sentence()
    await runner.app.spoken_count(3)

    assert runner.app.speaks_naming_holds == [
        (FIRST, None),
        (SECOND, None),
        (ANSWER_FIRST, HOLD_ID),
        (ANSWER_REST, None),
    ]
    assert sentences_spoken(runner) == [FIRST, ANSWER_FIRST, ANSWER_REST]
    assert runner.reports.codes_of(Event.SPEECH_DROPPED) == [DropReason.REPLACED.value]
    assert [each.sentences for each in runner.reports.changes_of(Event.SPEECH_DROPPED)] == [1]
    assert runner.app.hold_calls == []
    assert Event.SPEAK_REFUSED not in [event for event, _ in runner.reports.reported()]


async def test_text_then_a_decision_call_in_one_reply_answers_instead_and_the_call_is_answered_decided(runner):
    """TURNS-27, TURNS-31, TURNS-65."""
    stopping = tool_round(tool_call("stop-call", STOP_SPEAKING_TOOL, {"id": HOLD_ID}), content=ANSWER_FIRST)
    await answered_in_the_round(runner, stopping, completion("[silent]"))

    assert await decided(runner) == ["answered"]
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == []
    assert [each for each, hold in runner.app.speaks_naming_holds if hold] == [ANSWER_FIRST]
    (result,) = runner.gateway.tool_results(3)
    assert "this hold is decided" in result


async def test_text_in_the_round_after_his_decision_says_nothing(runner):
    """TURNS-27."""
    await answered_in_the_round(runner, deciding(STOP_SPEAKING_TOOL), completion("Nothing to add."))

    assert await decided(runner) == ["stopped"]
    await runner.reports.until_a_turn_completed()

    assert all(hold is None for _, hold in runner.app.speaks_naming_holds)
    assert "Nothing to add." not in [text for text, _ in runner.app.speaks_naming_holds]


@REFUSALS
async def test_a_first_answer_sentence_the_app_refused_sends_no_further_one_and_ends_the_hold_as_the_app_says(
    runner, refusal, outcome, stops
):
    """TURNS-27, LOG-17."""
    await refused_ends_the_hold_as_the_app_says(
        runner, lambda: answered_in_the_round(runner, completion(ANSWER)), refusal, outcome, stops, unsent=ANSWER_REST
    )


async def test_a_first_answer_sentence_refused_as_stale_ends_the_hold_undecided_and_stops_him(runner):
    """TURNS-27, TURNS-31, TURNS-68, TURNS-69."""
    await refused_ends_the_hold_as_the_app_says(
        runner,
        lambda: answered_in_the_round(runner, completion(ANSWER)),
        SpeakRefusal.STALE,
        "dropped",
        [(STOP_SPEAKING_TOOL, HOLD_ID)],
        unsent=ANSWER_REST,
    )


@pytest.mark.parametrize(
    ("beside_parked_run", "said"),
    [(True, ["before", "waits"]), (False, [])],
    ids=["round beside his parked run", "turn told the hold"],
)
async def test_a_first_answer_sentence_refused_as_not_interrupted_drops_nothing_and_the_new_hold_is_decided_first(
    runner, beside_parked_run, said
):
    """TURNS-27, TURNS-31, TURNS-47, TURNS-62, TURNS-68, TURNS-69, TURNS-70, LOG-17."""
    runner.app.new_holds_before_decision.append((SECOND_HOLD, ("Bob", "no, wait")))
    if beside_parked_run:
        await calling_while_held(
            runner,
            completion(ANSWER),
            deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD),
            completion("[silent]"),
            completion("done"),
        )
    else:
        await a_voice_call(runner, completion(ANSWER), deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD), completion())
        runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner) == ["continued"]
    await runner.reports.until_a_turn_completed()

    assert (CONTINUE_SPEAKING_TOOL, SECOND_HOLD) in runner.app.hold_calls
    assert Event.SPEECH_DROPPED not in [event for event, _ in runner.reports.reported()]
    assert [text for *_, text in runner.app.said] == said


async def test_a_new_hold_during_his_answer_starts_no_round_and_is_told_to_his_next_turn(runner):
    """TURNS-27, TURNS-30."""
    await a_voice_call(runner, completion(ANSWER), completion("[silent]"))
    answering = runner.app.hold_next_speak()
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.app.until_called(1)
    runner.app.hold(PLACE_ID, "hold-2", ("Bob", "no, stop"))
    await settled(runner.app)
    assert runner.gateway.arrivals == 1
    answering.set()

    assert await decided(runner, 2) == ["answered", "dropped"]

    assert runner.gateway.hold_told(2)["id"] == "hold-2"


async def test_a_turn_told_a_hold_that_replies_with_text_answers_instead_and_later_words_start_no_decision(runner):
    """TURNS-27, TURNS-30."""
    await a_voice_call(runner, completion(ANSWER))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == ["answered"]
    await runner.app.spoken_count(2)
    runner.app.talk_over(PLACE_ID, SAID, ("Bo", "me too"))
    await runner.app.until_window_read(PLACE_ID, runner.app.window_reads(PLACE_ID) + 1)

    assert runner.app.speaks_naming_holds == [(ANSWER_FIRST, HOLD_ID), (ANSWER_REST, None)]
    assert runner.app.hold_calls == []
    assert runner.gateway.arrivals == 1
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == ["answered"]


async def test_a_turn_told_a_hold_whose_first_answer_sentence_failed_without_an_answer_stops_him_and_sends_no_more(
    runner,
):
    """TURNS-27, LOG-17."""
    await a_voice_call(runner, completion(ANSWER))
    runner.app.script(CALL, refuses_with_a_server_error)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner) == ["dropped"]
    await runner.reports.until_a_turn_completed()
    assert runner.reports.codes_of(Event.HELD_APP_FAILED) != []
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert sentences_spoken(runner) == []


async def test_a_round_beside_his_parked_run_that_replies_with_text_cuts_the_run_and_answers_instead(runner):
    """TURNS-27, TURNS-31, TURNS-64, TURNS-65, LOG-17."""
    deciding_round = await calling_while_held(runner, completion(ANSWER), hold_round=True)
    await runner.gateway.until_requested(3)
    deciding_round.set()

    assert await decided(runner) == ["answered"]
    runner.app.end_sentence()
    await runner.app.spoken_count(3)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.arrivals == number
    assert runner.app.speaks_naming_holds == [(FIRST, None), (ANSWER_FIRST, HOLD_ID), (ANSWER_REST, None)]
    assert [text for *_, text in runner.app.said] == ["before"]
    assert runner.app.hold_calls == []


async def test_text_then_a_decision_call_in_the_round_beside_his_parked_run_is_answered_decided(runner):
    """TURNS-27, TURNS-31, TURNS-65."""
    stopping = tool_round(tool_call("stop-call", STOP_SPEAKING_TOOL, {"id": HOLD_ID}), content=ANSWER_FIRST)
    deciding_round = await calling_while_held(runner, stopping, completion("[silent]"), hold_round=True)
    await runner.gateway.until_requested(3)
    deciding_round.set()

    assert await decided(runner) == ["answered"]
    await runner.reports.until_a_turn_completed()

    (number,) = runner.gateway.rounds()
    (result,) = runner.gateway.tool_results(number + 1)
    assert "this hold is decided" in result
    assert runner.app.hold_calls == []
    assert [text for text, hold in runner.app.speaks_naming_holds if hold] == [ANSWER_FIRST]
    assert [text for *_, text in runner.app.said] == ["before"]


@pytest.mark.parametrize("written", [False, True], ids=["spoken", "written"])
async def test_the_first_answer_sentence_enters_the_history_and_is_the_sentence_that_plays_only_when_spoken(
    runner, written
):
    """TURNS-27, TURNS-30, LOG-17."""
    await a_voice_call(runner, completion(ANSWER), completion("[silent]"))
    runner.app.written_speaks = int(written)
    answering = runner.app.hold_next_speak()
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.app.until_called(1)
    runner.app.hold(PLACE_ID, "hold-2", ("Bob", "no, stop"))
    await settled(runner.app)
    answering.set()

    assert await decided(runner, 2) == ["answered", "dropped"]
    await runner.reports.until_a_turn_completed(count=2)

    told = runner.gateway.hold_told(2)
    assert told.get("sentence") == (None if written else ANSWER_FIRST)
    assert told["unsaid"] == [ANSWER_REST]
    outcome = {"answered": True, **({"written": True} if written else {})}
    said = [
        (each["text"], each["outcome"])
        for line in runner.gateway.heard_in(2)
        for each in line.get("entries", [])
        if each["entry"] == "speech"
    ]
    assert said == [(ANSWER_FIRST, outcome)]


async def test_a_refused_first_answer_sentence_beside_his_parked_run_asks_the_app_to_stop_him_once(runner):
    """TURNS-27, LOG-17."""
    deciding_round = await calling_while_held(runner, completion(ANSWER), hold_round=True)
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TOO_LONG))
    runner.app.hold_outcomes.append(ToolOutcome("the app failed", is_error=True))
    await runner.gateway.until_requested(3)
    deciding_round.set()

    await runner.reports.until(Event.HELD_APP_FAILED)
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert len(runner.reports.codes_of(Event.HELD_APP_FAILED)) == 1
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []


async def test_a_defect_in_the_request_of_the_first_answer_sentence_ends_the_runner_loud(runner):
    """TURNS-27."""
    defect = ValueError("a defect")
    runner.open_session = opener_whose_request_raises("speak", defect, after=2)
    await answered_in_the_round(runner, completion(ANSWER))

    ended = await ended_by(runner.task)

    assert list(leaves_of(ended)) == [defect]
