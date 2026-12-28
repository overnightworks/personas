"""The whole runner, a spoken turn held while he speaks: his round decides to go on or stop."""

from __future__ import annotations

import json
from dataclasses import replace
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_round
from agents.member import (
    CONTINUE_SPEAKING_TOOL,
    SPEAK_TOOL,
    STOP_SPEAKING_TOOL,
    ContinueSpeakingRefusal,
    SpeakRefusal,
    StopSpeakingRefusal,
    VoiceState,
    hold_place,
)
from agents.member_outcomes import Unreachable, status_code
from agents.tools import ToolOutcome
from agents.turn import FailureCode
from anyio import BrokenResourceError

from personas.holds import ROUND_CALLS
from personas.reporting import Event
from tests.support.app_driving import said_texts, settled, window_read_after
from tests.support.call import ADDRESSED, PLACE_ID, say_in_the_call
from tests.support.configfiles import PERSONA_MAX_DURATION_SECONDS
from tests.support.fakes import COMPLETED_TURN, failed_turn
from tests.support.gateway import BUDGET_SPENT, say, speaks_and_says
from tests.support.hopin import CALL, SAY_TOOL
from tests.support.openers import opener_whose_close_adds_a_defect, opener_whose_requests_raise_together
from tests.support.voice import (
    FIRST,
    HOLD_ID,
    SAID,
    SECOND,
    SECOND_ANSWER,
    SECOND_HOLD,
    SECOND_HOLD_DECISIONS,
    THIRD,
    THREE_SENTENCES,
    TWO_SENTENCES,
    a_voice_call,
    calling_while_held,
    decided,
    deciding,
    ended_by,
    heard_after_the_second_hold,
    held_in_the_first_sentence,
    holding_sentence_ends,
    leaf_names_of,
    play_out,
    refusing,
    sentences_spoken,
)
from tests.support.wire import cuts, refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


async def test_a_hold_is_told_once_with_what_was_said_over_him_and_what_he_had_not_said(runner):
    """TURNS-29, TURNS-101, TURNS-30, TURNS-95."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion())

    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.hold_told(number) == {
        "id": HOLD_ID,
        "talked_over": [{"name": SAID[0], "text": SAID[1]}],
        "unsaid": [SECOND],
    }


HEARD_PLACES = pytest.mark.parametrize(
    ("place", "told"),
    [
        pytest.param(
            hold_place(FIRST, 5), {"heard": "part", "said": "First", "rest": " sentence."}, id="heard in part"
        ),
        pytest.param(hold_place(FIRST, 0), {"heard": "none", "rest": FIRST}, id="nothing heard"),
        pytest.param(hold_place(FIRST, None), {"heard": "unknown", "sentence": FIRST}, id="unknown"),
        pytest.param(hold_place(None, None), {}, id="between sentences"),
    ],
)


@HEARD_PLACES
async def test_a_hold_with_a_place_tells_where_every_listener_heard_his_sentence_to(runner, place, told):
    """TURNS-29, TURNS-101, TURNS-94."""
    runner.app.hold_places[PLACE_ID] = place
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion())

    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.hold_told(number) == {
        "id": HOLD_ID,
        "talked_over": [{"name": SAID[0], "text": SAID[1]}],
        **told,
        "unsaid": [SECOND],
    }


async def test_a_record_of_talking_over_before_the_hold_changes_nothing_he_does(runner):
    """TURNS-29."""
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion(TWO_SENTENCES), completion())
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    runner.app.talk_over_unheld(PLACE_ID, SAID)
    await window_read_after(runner)

    assert runner.app.hold_calls == []
    runner.app.end_sentence()
    await runner.app.spoken_count(2)
    assert sentences_spoken(runner) == [FIRST, SECOND]
    assert runner.gateway.rounds() == []


async def test_the_round_is_asked_over_his_history_and_the_turns_tools_with_one_call_per_reply(runner):
    """TURNS-30."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion())

    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert '"woke"' in runner.gateway.told_in(number)
    assert runner.gateway.offered_tools(number) == runner.gateway.offered_tools(1)


async def test_a_continue_lets_the_rest_play_and_his_unsent_sentences_follow(runner):
    """TURNS-31, TURNS-52."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion())

    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(2)
    runner.app.end_sentence()
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]
    assert sentences_spoken(runner) == [FIRST, SECOND]


async def test_a_stop_drops_the_unsent_sentences_and_tells_him_what_was_left_unsaid(runner):
    """TURNS-31, TURNS-52."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(STOP_SPEAKING_TOOL), completion())

    assert await decided(runner) == ["stopped"]
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert sentences_spoken(runner) == [FIRST]
    (number,) = runner.gateway.rounds()
    (result,) = [json.loads(each) for each in runner.gateway.tool_results(number + 1)]
    assert result == {"stopped": True, "unsaid": [SECOND]}
    assert Event.SPEAK_REFUSED not in [event for event, _ in runner.reports.reported()]


@pytest.mark.parametrize("reply", [completion("[silent]"), BUDGET_SPENT], ids=["silent", "failed round"])
async def test_a_round_that_makes_no_decision_stops_him_with_the_id_and_says_nothing(runner, reply):
    """TURNS-31, TURNS-53."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), reply)

    assert await decided(runner) == ["dropped"]
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert sentences_spoken(runner) == [FIRST]


async def test_a_round_whose_calls_are_spent_without_a_decision_is_cut_and_the_hold_ends_dropped(runner):
    """TURNS-83, TURNS-84."""
    calls_allowed = ROUND_CALLS
    past_the_bound = [tool_round(say(f"early {each}", PLACE_ID)) for each in range(calls_allowed + 1)]
    await calling_while_held(runner, *past_the_bound, completion("[silent]"))

    assert await decided(runner) == ["dropped"]
    await runner.reports.until_a_turn_ended()

    (number,) = runner.gateway.rounds()
    assert runner.gateway.arrivals == number - 1 + calls_allowed + 1
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


async def test_a_round_that_makes_no_decision_whose_stop_the_app_cannot_take_reports_no_decision(runner):
    deciding_round = await calling_while_held(runner, completion("[silent]"), hold_round=True)
    await runner.gateway.until_requested(3)
    runner.app.script(CALL, refuses_with_a_server_error)
    deciding_round.set()

    await runner.reports.until(Event.HELD_APP_FAILED)

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    assert runner.reports.codes_of(Event.HELD_APP_FAILED) == [status_code(HTTPStatus.INTERNAL_SERVER_ERROR)]


async def test_a_decision_for_a_hold_already_decided_starts_no_round(runner):
    await held_in_the_first_sentence(
        runner,
        completion("First sentence. Second sentence. Third sentence."),
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("[silent]"),
    )
    await decided(runner)
    arrivals = runner.gateway.arrivals

    runner.app.hold(PLACE_ID, HOLD_ID, ("Ada", "still talking"))
    await window_read_after(runner)
    assert runner.gateway.arrivals == arrivals


@SECOND_HOLD_DECISIONS
async def test_a_second_hold_in_one_spoken_turn_after_he_went_on_is_decided_as_the_first(runner, reply, outcome):
    """TURNS-47."""
    await held_in_the_first_sentence(
        runner,
        completion("First sentence. Second sentence. Third sentence."),
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("[silent]"),
        reply,
        completion("[silent]"),
    )
    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(2)

    runner.app.hold(PLACE_ID, SECOND_HOLD, ("Bob", "no, wait"))
    assert await decided(runner, 2) == ["continued", outcome]
    heard = heard_after_the_second_hold(outcome, [FIRST, SECOND], [THIRD])
    await play_out(runner, len(heard))
    await runner.reports.until_a_turn_completed()

    assert sentences_spoken(runner) == heard
    assert len(runner.gateway.rounds()) == 2


@SECOND_HOLD_DECISIONS
async def test_a_second_hold_in_a_turn_told_the_hold_is_decided_as_the_first(runner, reply, outcome):
    """TURNS-47."""
    holding_sentence_ends(runner)
    await a_voice_call(
        runner,
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("First sentence. Second sentence. Third sentence."),
        reply,
        completion("[silent]"),
    )
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(1)

    runner.app.hold(PLACE_ID, SECOND_HOLD, ("Bob", "no, wait"))
    assert await decided(runner, 2) == ["continued", outcome]
    heard = heard_after_the_second_hold(outcome, [FIRST], [SECOND, THIRD])
    await play_out(runner, len(heard))
    await runner.reports.until_a_turn_completed()

    assert sentences_spoken(runner) == heard


@pytest.mark.parametrize("arrival", ["words", "record gone"])
async def test_a_hold_without_words_starts_no_round_until_it_has_words_or_its_record_is_gone(runner, arrival):
    await held_in_the_first_sentence(
        runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion(), said=(("Ada", ""),)
    )
    await window_read_after(runner)
    assert runner.gateway.arrivals == 1

    if arrival == "words":
        runner.app.talk_over(PLACE_ID, SAID)
    else:
        runner.app.end_record(PLACE_ID)
    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.hold_told(number)["talked_over"] == [
        {"name": SAID[0], "text": SAID[1] if arrival == "words" else ""}
    ]


async def test_a_call_made_while_a_hold_stands_waits_and_goes_out_after_a_continue(runner):
    """TURNS-31, TURNS-54."""
    await calling_while_held(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(), completion())

    await decided(runner)
    await runner.app.said_count(2)

    assert [tool for tool in runner.app.calls if tool != SPEAK_TOOL] == [SAY_TOOL, CONTINUE_SPEAKING_TOOL, SAY_TOOL]
    assert said_texts(runner) == ["before", "waits"]


async def test_a_call_made_while_a_hold_stands_goes_out_once_he_continues_though_the_window_still_states_the_hold(
    runner,
):
    """TURNS-31, TURNS-54."""
    runner.app.hold_outcomes.append(ToolOutcome(json.dumps({"continued": True}), is_error=False))
    await calling_while_held(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(), completion())

    await decided(runner)
    await runner.app.said_count(2)

    assert PLACE_ID in runner.app.holds
    assert said_texts(runner) == ["before", "waits"]
    assert FailureCode.LIMIT_EXCEEDED.value not in [code for _, code in runner.reports.reported() if code]


async def test_words_said_over_him_after_a_round_was_told_the_hold_are_told_once_at_his_waiting_call(runner):
    """TURNS-32."""
    more = ("Ada", "wait a moment, please")
    second_try = tool_round(say("second try", PLACE_ID))
    deciding_round = await calling_while_held(
        runner, deciding(CONTINUE_SPEAKING_TOOL), second_try, completion("done"), completion("done"), hold_round=True
    )
    await runner.gateway.until_requested(3)
    runner.app.talk_over(PLACE_ID, more)
    await settled(runner.app)
    deciding_round.set()
    await runner.app.said_count(2)

    assert said_texts(runner) == ["before", "second try"]
    held = {
        text
        for number in range(1, len(runner.gateway.requests) + 1)
        for text in runner.gateway.held_result_texts(number)
    }
    assert [json.loads(each) for each in held] == [{"sent": False, "talked_over": [{"name": more[0], "text": more[1]}]}]


async def test_a_call_made_while_a_hold_stands_is_never_sent_after_a_stop_and_he_is_told_so(runner):
    """TURNS-31, TURNS-54."""
    await calling_while_held(runner, deciding(STOP_SPEAKING_TOOL), completion())

    await decided(runner)
    await runner.reports.until_a_turn_ended()

    assert runner.reports.turn_endings == [COMPLETED_TURN]
    assert said_texts(runner) == ["before"]
    (number,) = runner.gateway.rounds()
    assert runner.gateway.hold_told(number)["call_waiting"] == {
        "tool": SAY_TOOL,
        "arguments": {"place": PLACE_ID, "text": "waits"},
    }
    (result,) = [json.loads(each) for each in runner.gateway.tool_results(number + 1)]
    assert result == {"stopped": True, "unsaid": [], "call_dropped": SAY_TOOL}


async def test_a_call_made_while_a_hold_stands_is_never_sent_after_a_round_that_decides_nothing(runner):
    """TURNS-31, TURNS-54."""
    await calling_while_held(runner, completion("[silent]"))

    assert await decided(runner) == ["dropped"]
    await runner.reports.until_a_turn_ended()

    assert runner.reports.turn_endings == [COMPLETED_TURN]
    assert said_texts(runner) == ["before"]


@pytest.mark.parametrize(
    "round_replies",
    [[deciding(STOP_SPEAKING_TOOL), completion("done")], [completion("[silent]")]],
    ids=["a stop", "no decision"],
)
async def test_a_call_already_sent_when_a_hold_cuts_the_speech_runs_to_its_answer_and_enters_with_it(
    runner, round_replies
):
    """TURNS-31, TURNS-54."""
    holding_sentence_ends(runner)
    await a_voice_call(
        runner,
        tool_round(say("before", PLACE_ID), content=FIRST),
        *round_replies,
        completion("done"),
        completion("done"),
    )
    answer = runner.app.hold_next_say()
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    await runner.app.spoken_count(1)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_answered(2)
    answer.set()
    await runner.reports.until_a_turn_ended()
    say_in_the_call(runner, f"{ADDRESSED} Again.")
    await runner.gateway.until_turns(2)

    assert said_texts(runner) == ["before"]
    (act,) = runner.gateway.turns()[1].told("act")
    assert act["tool"] == SAY_TOOL
    assert act["outcome"]["answered"] is True


async def test_a_stop_while_his_reply_is_still_streaming_ends_the_turn_and_speaks_no_more(runner):
    holding_sentence_ends(runner)
    await a_voice_call(runner, deciding(STOP_SPEAKING_TOOL), completion())
    reply = runner.gateway.pause_request(1, "First sentence. Sec", "ond sentence.")
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(1)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    await decided(runner)
    await runner.reports.until_a_turn_ended()

    assert runner.reports.turn_endings == [COMPLETED_TURN]
    assert not reply.finished
    assert sentences_spoken(runner) == [FIRST]


@pytest.mark.parametrize("declared", [True, False], ids=["the app declares them", "an app from before the hold"])
async def test_his_own_call_to_either_decision_outside_a_round_is_answered_locally_and_never_sent(runner, declared):
    runner.app.declares_hold_tools = declared
    replies = [deciding(CONTINUE_SPEAKING_TOOL), deciding(STOP_SPEAKING_TOOL, "hold-2"), completion("done")]
    await a_voice_call(runner, *replies)
    say_in_the_call(runner, ADDRESSED, spoken=True)

    await runner.gateway.until_answered(3)

    assert runner.app.hold_calls == []
    assert {CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL} <= set(runner.gateway.offered_tools(1, speaking=True))
    assert len(runner.gateway.tool_results(3)) == 2


@pytest.mark.parametrize("aloud", [True, False], ids=["spoken", "written"])
async def test_no_request_carries_parallel_tool_calls(runner, aloud):
    """TURNS-131."""
    runner.app.state_voice(PLACE_ID, VoiceState.AVAILABLE if aloud else VoiceState.UNAVAILABLE)
    await a_voice_call(runner, completion("done"))
    say_in_the_call(runner, ADDRESSED)

    await runner.gateway.until_turns(1)

    assert "parallel_tool_calls" not in runner.gateway.body_of(1)


async def test_a_speaking_tool_called_in_a_written_turn_is_answered_apart_and_never_sent(runner):
    """TURNS-129, TURNS-130."""
    runner.app.state_voice(PLACE_ID, VoiceState.UNAVAILABLE)
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion("done"))
    say_in_the_call(runner, ADDRESSED)

    await runner.gateway.until_answered(2)

    assert runner.app.hold_calls == []
    assert {CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL} <= set(runner.gateway.offered_tools(1, speaking=True))
    (result,) = runner.gateway.tool_results(2)
    assert "spoken turn" in result


@pytest.mark.parametrize("hold_model", ["text/hold-low", None], ids=["set", "unset"])
async def test_the_round_runs_on_the_hold_model_when_one_is_set_and_on_his_own_model_otherwise(runner, hold_model):
    """TURNS-96, CONFIG-17."""
    runner.config = replace(
        runner.config, agents=tuple(replace(each, hold_model=hold_model) for each in runner.config.agents)
    )
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion())

    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.body_of(number)["model"] == (hold_model or runner.gateway.body_of(1)["model"])


async def held_in_a_told_turn(runner, *replies):
    """Held in the first sentence of a turn told the hold; the returned release is a no-op."""
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), *replies)
    return lambda: None


async def held_in_a_round(runner, *replies):
    """Held while a round waits to decide; the returned release lets the round go."""
    deciding_round = await calling_while_held(runner, *replies, hold_round=True)
    return deciding_round.set


@pytest.mark.parametrize(
    ("held", "replies"),
    [
        (held_in_a_told_turn, (deciding(CONTINUE_SPEAKING_TOOL), deciding(STOP_SPEAKING_TOOL), completion())),
        (
            held_in_a_round,
            (
                deciding(CONTINUE_SPEAKING_TOOL),
                deciding(STOP_SPEAKING_TOOL),
                completion("[silent]"),
                completion("[silent]"),
            ),
        ),
    ],
    ids=["a turn told the hold", "a round"],
)
async def test_a_decision_the_app_could_not_take_is_told_to_him_as_not_made_and_he_decides_again(runner, held, replies):
    release = await held(runner, *replies)
    runner.app.script(CALL, refuses_with_a_server_error)
    release()

    assert await decided(runner) == ["stopped"]

    (number,) = runner.gateway.rounds()
    (failed,) = runner.gateway.tool_results(number + 1)
    assert failed.startswith("Error")
    assert runner.reports.codes_of(Event.HELD_APP_FAILED) == [status_code(HTTPStatus.INTERNAL_SERVER_ERROR)]
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


async def test_a_turn_told_the_hold_refuses_a_call_of_his_that_is_no_decision_and_a_second_decision(runner):
    replies = [
        tool_round(say("early", PLACE_ID)),
        deciding(CONTINUE_SPEAKING_TOOL),
        deciding(STOP_SPEAKING_TOOL),
        completion(),
    ]
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), *replies)

    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(2)
    runner.app.end_sentence()
    await runner.reports.until_a_turn_completed()

    (number,) = runner.gateway.rounds()
    results = runner.gateway.tool_results(number + 3)
    assert [result.startswith("Error") for result in results] == [True, False, True]
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]
    assert runner.app.said == []


async def test_a_round_refuses_a_call_of_his_that_is_no_decision_and_a_second_decision(runner):
    deciding_round = await calling_while_held(
        runner,
        tool_round(say("early", PLACE_ID)),
        deciding(CONTINUE_SPEAKING_TOOL),
        deciding(STOP_SPEAKING_TOOL),
        completion("[silent]"),
        completion("[silent]"),
        hold_round=True,
    )
    deciding_round.set()

    assert await decided(runner) == ["continued"]
    await runner.reports.until_a_turn_completed()

    (number,) = runner.gateway.rounds()
    results = runner.gateway.tool_results(number + 3)
    assert [result.startswith("Error") for result in results] == [True, False, True]
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]
    assert "early" not in said_texts(runner)


@pytest.mark.parametrize(
    "held",
    [held_in_a_round, held_in_a_told_turn],
    ids=["a round", "a turn told the hold"],
)
async def test_a_decision_whose_call_fails_beside_a_defect_ends_the_runner_loud_with_both(runner, held):
    runner.open_session = opener_whose_close_adds_a_defect(RuntimeError, only_close=1, inner=runner.real_session)
    release = await held(runner, deciding(CONTINUE_SPEAKING_TOOL))
    runner.app.script(CALL, cuts)
    release()

    assert runner.task is not None
    ended = await ended_by(runner.task)

    assert leaf_names_of(ended) == [RuntimeError.__name__, Unreachable.__name__]
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []


async def test_a_decision_whose_call_fails_beside_a_speak_that_fails_ends_the_runner_loud_with_both(runner):
    speak_turns_behind_the_decision = 5
    defects = {
        "continue_speaking": (KeyError("decision"), 0),
        "speak": (BrokenResourceError(), speak_turns_behind_the_decision),
    }
    runner.open_session = opener_whose_requests_raise_together(defects, inner=runner.real_session)
    await a_voice_call(runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    ended = await ended_by(runner.task)

    assert leaf_names_of(ended) == [BrokenResourceError.__name__, KeyError.__name__]
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []


async def test_a_relayed_call_that_fails_beside_a_decision_that_fails_ends_the_runner_loud_with_both(runner):
    defects = {"continue_speaking": (BrokenResourceError(), 0), "invoke": (KeyError("call"), 6)}
    runner.open_session = opener_whose_requests_raise_together(defects, inner=runner.real_session)
    await a_voice_call(runner, tool_round(say("before", PLACE_ID), content=FIRST), deciding(CONTINUE_SPEAKING_TOOL))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.gateway.until_answered(1)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    ended = await ended_by(runner.task)

    assert leaf_names_of(ended) == [BrokenResourceError.__name__, KeyError.__name__]


@pytest.mark.parametrize("wordless", [False, True], ids=["a hold", "a wordless hold"])
async def test_a_call_made_while_a_hold_stands_ends_the_turn_limit_exceeded_at_its_deadline_and_is_never_sent(
    runner, wordless
):
    """TURNS-28, TURNS-31, TURNS-54, TURNS-56."""
    await calling_while_held(runner, completion(), words=False, wordless=wordless)
    runner.clock.time += PERSONA_MAX_DURATION_SECONDS
    runner.sleeps.release.set()
    await runner.reports.until(Event.PAUSED)
    await runner.reports.until_a_turn_ended()

    assert runner.reports.reported()[-1] == (Event.PAUSED, FailureCode.LIMIT_EXCEEDED.value)
    assert runner.reports.turn_endings == [failed_turn(FailureCode.LIMIT_EXCEEDED)]
    assert said_texts(runner) == ["before"]


async def test_a_relayed_call_that_fails_beside_a_speak_that_fails_ends_the_runner_loud_with_both(runner):
    speak_turns_behind_the_call = 5
    defects = {
        "invoke": (KeyError("call"), 0),
        "speak": (BrokenResourceError(), speak_turns_behind_the_call),
    }
    runner.open_session = opener_whose_requests_raise_together(defects, inner=runner.real_session)
    await a_voice_call(runner, *speaks_and_says(PLACE_ID, FIRST, "Written.", after="[silent]"))
    say_in_the_call(runner, ADDRESSED, spoken=True)

    ended = await ended_by(runner.task)

    assert leaf_names_of(ended) == [BrokenResourceError.__name__, KeyError.__name__]


async def test_a_round_sends_no_stop_for_its_hold_once_it_was_decided_though_an_older_one_was_decided_since(runner):
    """TURNS-53."""
    holding_sentence_ends(runner)
    await a_voice_call(
        runner,
        deciding(CONTINUE_SPEAKING_TOOL),
        deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD),
        completion("[silent]"),
        completion("[silent]"),
    )
    told_turn, round_again = runner.gateway.hold_request(1), runner.gateway.hold_request(3)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, SECOND_HOLD, ("Bob", "no, wait"))
    assert await decided(runner) == ["continued"]
    await runner.gateway.until_requested(3)

    runner.app.hold_outcomes.append(ToolOutcome(json.dumps({"continued": True}), is_error=False))
    told_turn.set()
    assert await decided(runner, 2) == ["continued", "continued"]
    round_again.set()
    await runner.reports.until_a_turn_completed()

    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, SECOND_HOLD), (CONTINUE_SPEAKING_TOOL, HOLD_ID)]


async def test_a_call_waits_for_a_newer_hold_that_stands_when_the_older_one_the_turn_was_told_is_decided(runner):
    """TURNS-54."""
    holding_sentence_ends(runner)
    await a_voice_call(
        runner,
        deciding(CONTINUE_SPEAKING_TOOL),
        tool_round(say("waits", PLACE_ID)),
        deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD),
        completion("[silent]"),
    )
    told_turn, newer_round = runner.gateway.hold_request(1), runner.gateway.hold_request(2)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, SECOND_HOLD, ("Bob", "no, wait"))
    await runner.gateway.until_requested(2)

    runner.app.hold_outcomes.append(ToolOutcome(json.dumps({"continued": True}), is_error=False))
    told_turn.set()
    assert await decided(runner) == ["continued"]
    await runner.gateway.until_answered(2)
    await settled(runner.app)
    assert said_texts(runner) == []

    newer_round.set()
    await runner.app.said_count(1)

    assert said_texts(runner) == ["waits"]
    assert await decided(runner, 2) == ["continued", "continued"]


@pytest.mark.parametrize(
    ("reply", "outcome", "why", "answers"),
    [
        pytest.param(deciding(STOP_SPEAKING_TOOL), "stopped", "stopped", [], id="his stop"),
        pytest.param(completion(SECOND_ANSWER), "answered", "replaced", [SECOND_ANSWER], id="his answer"),
    ],
)
async def test_a_sentence_the_app_answers_held_after_it_took_his_decision_is_dropped_and_never_sent_again(
    runner, reply, outcome, why, answers
):
    """TURNS-212, TURNS-31, TURNS-61, TURNS-64."""
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion(TWO_SENTENCES), reply, completion())
    first = runner.app.hold_next_speak()
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(1)
    second = runner.app.hold_next_speak()
    first.set()
    await runner.app.until_called(2)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == [outcome]

    runner.app.speak_outcomes.append(refusing(SpeakRefusal.HELD))
    second.set()
    await runner.reports.until(Event.SPEECH_DROPPED)
    await window_read_after(runner)

    assert [text for text, _ in runner.app.speaks_naming_holds] == [FIRST, SECOND, *answers]
    assert runner.reports.codes_of(Event.SPEECH_DROPPED) == [why]


async def test_a_go_on_the_app_refuses_as_not_active_decides_nothing_and_keeps_nothing_over_the_pause(runner):
    """TURNS-53, TURNS-213."""
    runner.app.hold_outcomes.extend(
        [refusing(ContinueSpeakingRefusal.NOT_ACTIVE), refusing(StopSpeakingRefusal.NOT_ACTIVE)]
    )
    await held_in_the_first_sentence(
        runner, completion(THREE_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]")
    )
    await runner.app.until_called(4)
    await runner.reports.until(Event.SPEECH_DROPPED)

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    assert runner.reports.codes_of(Event.SPEECH_DROPPED) == ["stopped"]
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID), (STOP_SPEAKING_TOOL, HOLD_ID)]
    assert [text for text, _ in runner.app.speaks_naming_holds] == [FIRST, SECOND]


async def test_a_turn_told_the_hold_speaks_nothing_once_the_app_refuses_its_decision_as_not_active(runner):
    """TURNS-213."""
    runner.app.hold_outcomes.extend([refusing(StopSpeakingRefusal.NOT_ACTIVE)] * 4)
    holding_sentence_ends(runner)
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(TWO_SENTENCES))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until_a_turn_completed()

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    assert runner.app.speaks_naming_holds == []


async def test_an_answer_the_app_refuses_as_not_active_stops_nothing_and_keeps_nothing_over_the_pause(runner):
    """TURNS-213, TURNS-68."""
    runner.app.speak_outcomes.extend([None, None, refusing(SpeakRefusal.NOT_ACTIVE)])
    await held_in_the_first_sentence(runner, completion(THREE_SENTENCES), completion("I hear you."))
    await runner.reports.until(Event.SPEECH_DROPPED)
    await window_read_after(runner)

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    assert runner.reports.codes_of(Event.SPEECH_DROPPED) == ["stopped"]
    assert runner.app.hold_calls == []
    assert [text for text, _ in runner.app.speaks_naming_holds] == [FIRST, SECOND, "I hear you."]


@pytest.mark.parametrize(
    ("reply", "speak_outcomes", "hold_outcomes", "answers"),
    [
        pytest.param(
            deciding(CONTINUE_SPEAKING_TOOL),
            [],
            [refusing(ContinueSpeakingRefusal.NOT_ACTIVE), refusing(StopSpeakingRefusal.NOT_ACTIVE)],
            [],
            id="his decision",
        ),
        pytest.param(
            completion(SECOND_ANSWER),
            [None, refusing(SpeakRefusal.NOT_ACTIVE)],
            [],
            [SECOND_ANSWER],
            id="his answer",
        ),
    ],
)
async def test_the_parked_run_is_cut_once_the_app_refuses_as_not_active(
    runner, reply, speak_outcomes, hold_outcomes, answers
):
    """TURNS-213."""
    runner.app.speak_outcomes.extend(speak_outcomes)
    runner.app.hold_outcomes.extend(hold_outcomes)

    await calling_while_held(runner, reply, completion("[silent]"), completion("More."))
    await runner.reports.until_a_turn_ended()

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    assert said_texts(runner) == ["before"]
    assert [text for text, _ in runner.app.speaks_naming_holds] == [FIRST, *answers]
