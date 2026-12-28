"""The whole runner, a hold that no spoken turn of his runs at: his next turn decides it."""

from __future__ import annotations

from dataclasses import replace

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import (
    CONTINUE_SPEAKING_TOOL,
    SPEAK_TOOL,
    STOP_SPEAKING_TOOL,
    ContinueSpeakingRefusal,
    PartialSpeech,
    SpeakRefusal,
    StopSpeakingRefusal,
    VoiceState,
    hold_place,
)
from agents.tools import ToolOutcome

from personas.decision import LOAD_TOOLS_TOOL, READ_SKILL_TOOL
from personas.recall import RECALL_TOOL
from personas.reporting import Event
from personas.speech import DropReason
from tests.support.app_driving import settled, window_read_after
from tests.support.call import ADDRESSED, PLACE_ID, say_in_the_call
from tests.support.configfiles import PERSONA_MAX_DURATION_SECONDS
from tests.support.gateway import BUDGET_SPENT, say
from tests.support.hopin import CALL, SAY_TOOL, SKILLS_GET
from tests.support.openers import opener_running_after
from tests.support.realm import LIFETIME_SECONDS
from tests.support.skills import Shelf, a_skill_file
from tests.support.store import ScriptedStore
from tests.support.voice import (
    SECOND_HOLD,
    TWO_SENTENCES,
    a_voice_call,
    decided,
    holding_sentence_ends,
    refusing,
    sentences_spoken,
)
from tests.support.wire import refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


HOLD_ID = "hold-1"
SAID = ("Ada", "wait a moment")
FIRST, SECOND = TWO_SENTENCES.split(". ")[0] + ".", TWO_SENTENCES.split(". ")[1]
DECISIONS = [
    pytest.param(CONTINUE_SPEAKING_TOOL, "continued", id="continue"),
    pytest.param(STOP_SPEAKING_TOOL, "stopped", id="stop"),
]


def deciding(tool: str, hold_id: str = HOLD_ID):
    return tool_round(tool_call(f"{tool}-{hold_id}", tool, {"id": hold_id}))


def calls_of_voice(runner) -> list[str]:
    return [each for each in runner.app.calls if each in {SPEAK_TOOL, CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL}]


@pytest.mark.parametrize(("tool", "outcome"), DECISIONS)
async def test_a_hold_with_words_where_no_turn_of_his_speaks_makes_his_turn_due_and_that_turn_decides_it(
    runner, tool, outcome
):
    """TURNS-30, TURNS-31, TURNS-53, LOG-17."""
    await a_voice_call(runner, deciding(tool), completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == [outcome]
    await runner.app.spoken_count(2)

    assert runner.app.hold_calls == [(tool, HOLD_ID)]
    (number,) = runner.gateway.rounds()
    assert number == 1
    assert runner.gateway.hold_told(number) == {
        "id": HOLD_ID,
        "talked_over": [{"name": SAID[0], "text": SAID[1]}],
        "unsaid": [],
    }
    assert sentences_spoken(runner) == [FIRST, SECOND]
    assert calls_of_voice(runner) == [tool, SPEAK_TOOL, SPEAK_TOOL]
    assert Event.SPEAK_REFUSED not in [event for event, _ in runner.reports.reported()]


async def test_a_hold_decision_in_the_turns_own_app_goes_under_the_token_his_loop_holds(runner):
    """TURNS-190."""
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner) == ["continued"]
    assert len(runner.realm.issued_for[runner.config.apps[0].scope]) == 1


async def test_a_token_that_becomes_due_while_the_window_is_read_is_asked_for_again_before_the_runners_own_stop(runner):
    """TURNS-191."""
    passed: list[bool] = []

    def the_lifetime_passes_once_his_turn_ended() -> None:
        if runner.reports.turn_endings and not passed:
            passed.append(True)
            runner.clock.time += LIFETIME_SECONDS
            runner.app.bearers.clear()

    runner.open_session = opener_running_after(
        the_lifetime_passes_once_his_turn_ended, "read_place", of_url=runner.app_url, inner=runner.real_session
    )
    await a_voice_call(runner, completion("[silent]"))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.app.until_called(1)

    assert runner.app.refusals.empty()
    assert len(runner.realm.issued_for[runner.config.apps[0].scope]) == 2
    assert await decided(runner) == ["dropped"]
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


@pytest.mark.parametrize("arrival", ["words", "record gone"])
async def test_a_hold_without_words_makes_no_turn_due_until_it_has_words_or_its_record_is_gone(runner, arrival):
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]"))

    runner.app.hold(PLACE_ID, HOLD_ID, ("Ada", ""))
    await window_read_after(runner)
    assert runner.gateway.arrivals == 0
    if arrival == "words":
        runner.app.talk_over(PLACE_ID, SAID)
    else:
        runner.app.end_record(PLACE_ID)

    assert await decided(runner) == ["continued"]
    assert runner.gateway.hold_told(1)["talked_over"] == [
        {"name": "Ada", "text": SAID[1] if arrival == "words" else ""}
    ]


async def test_a_hold_left_standing_when_his_speech_ends_is_decided_by_his_next_turn_who_is_told_the_sentence(runner):
    """TURNS-31, TURNS-53."""
    runner.app.hold_places[PLACE_ID] = hold_place(FIRST, None)
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion(FIRST), deciding(STOP_SPEAKING_TOOL), completion("[silent]"))
    answer = runner.app.hold_next_speak()
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(1)
    runner.app.hold(PLACE_ID, HOLD_ID, ("Ada", ""))
    await window_read_after(runner)
    answer.set()
    await runner.reports.until_a_turn_completed()
    assert runner.app.hold_calls == []

    runner.app.end_record(PLACE_ID)

    assert await decided(runner) == ["stopped"]
    (number,) = runner.gateway.rounds()
    assert runner.gateway.hold_told(number)["sentence"] == FIRST
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


def with_a_skill_to_read(runner) -> None:
    runner.app.shelf = Shelf({"hopin": a_skill_file("hopin")})


@pytest.mark.parametrize(
    ("early", "arrange", "block_reads"),
    [
        (say("early", PLACE_ID), lambda runner: None, 0),
        (tool_call("early-read", READ_SKILL_TOOL, {"skill": "hopin"}), with_a_skill_to_read, 1),
        (tool_call("early-load", LOAD_TOOLS_TOOL, {"skill": "hopin"}), with_a_skill_to_read, 1),
    ],
    ids=["say", "read_skill", "load_tools"],
)
async def test_every_other_call_of_a_turn_told_a_hold_is_answered_deciding_first_until_he_decides(
    runner, early, arrange, block_reads
):
    """TURNS-31, TURNS-52."""
    arrange(runner)
    replies = [
        tool_round(early),
        deciding(CONTINUE_SPEAKING_TOOL),
        deciding(STOP_SPEAKING_TOOL),
        completion("[silent]"),
    ]
    await a_voice_call(runner, *replies)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until_a_turn_completed()

    results = runner.gateway.tool_results(4)
    assert [each.startswith("Error") for each in results] == [True, False, True]
    assert SAY_TOOL not in runner.app.calls
    assert runner.app.log.count(SKILLS_GET) == block_reads
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]


@pytest.mark.parametrize("reply", [completion("[silent]"), BUDGET_SPENT], ids=["silent", "failed turn"])
async def test_a_turn_that_ends_without_a_decision_drops_what_waited_and_the_next_read_stops_him_once(runner, reply):
    """TURNS-31, TURNS-53, LOG-17, LOG-46."""
    await a_voice_call(runner, reply)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == ["dropped"]
    arrivals = runner.gateway.arrivals
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await window_read_after(runner, 2)

    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == ["dropped"]
    assert sentences_spoken(runner) == []
    assert runner.gateway.arrivals == arrivals


async def test_a_turn_told_a_hold_that_ends_undecided_drops_the_rest_of_an_ended_turn_and_the_stop_sends_none(runner):
    """TURNS-31, TURNS-53, LOG-17."""
    await a_voice_call(runner, completion(TWO_SENTENCES), completion("[silent]"))
    answer = runner.app.hold_next_speak()
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(1)
    runner.app.hold(PLACE_ID, HOLD_ID, ("Ada", ""))
    await window_read_after(runner)
    answer.set()
    await runner.reports.until_a_turn_completed()
    runner.app.end_record(PLACE_ID)
    assert await decided(runner) == ["dropped"]

    await runner.reports.until(Event.SPEECH_DROPPED)
    await window_read_after(runner)

    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]
    assert runner.reports.codes_of(Event.SPEECH_DROPPED) == [DropReason.STOPPED.value]
    assert [each.sentences for each in runner.reports.changes_of(Event.SPEECH_DROPPED)] == [1]
    assert sentences_spoken(runner) == [FIRST]


@pytest.mark.parametrize(
    ("reply", "outcome", "spoken"),
    [
        pytest.param(deciding(STOP_SPEAKING_TOOL, "hold-2"), "stopped", [], id="stopped"),
        pytest.param(completion("[silent]"), "dropped", [], id="dropped"),
        pytest.param(completion(FIRST), "answered", [FIRST], id="answered instead"),
    ],
)
async def test_a_round_for_a_newer_hold_that_cuts_the_turn_logs_the_older_hold_the_turn_was_told(
    runner, reply, outcome, spoken
):
    """TURNS-31, TURNS-53, LOG-17."""
    await a_voice_call(runner, reply)
    runner.gateway.pause_request(1, "[sil", "ent]")

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, "hold-2", ("Bob", "no, stop"))

    assert await decided(runner, 2) == [outcome, "dropped"]
    assert [each.hold_id for each in runner.reports.changes_of(Event.HOLD_DECIDED)] == ["hold-2", HOLD_ID]
    assert sentences_spoken(runner) == spoken


@pytest.mark.parametrize(
    ("reply", "outcomes", "refused"),
    [
        pytest.param(
            completion("[silent]"), "hold_outcomes", refusing(StopSpeakingRefusal.NOT_ACTIVE), id="stop not_active"
        ),
        pytest.param(
            completion("[silent]"),
            "hold_outcomes",
            ToolOutcome("the app failed", is_error=True),
            id="stop unanswered",
        ),
        pytest.param(completion(FIRST), "speak_outcomes", refusing(SpeakRefusal.NOT_ACTIVE), id="answer not_active"),
    ],
)
async def test_a_round_that_cuts_the_turn_without_deciding_the_newer_hold_logs_the_older_hold_it_was_told(
    runner, reply, outcomes, refused
):
    """TURNS-53, TURNS-213, LOG-17."""
    await a_voice_call(runner, reply)
    runner.gateway.pause_request(1, "[sil", "ent]")
    getattr(runner.app, outcomes).append(refused)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, "hold-2", ("Bob", "no, stop"))
    await runner.reports.until_a_turn_completed()

    assert [each.hold_id for each in runner.reports.changes_of(Event.HOLD_DECIDED)] == [HOLD_ID]


async def test_a_round_for_a_newer_hold_logs_no_line_for_the_older_hold_the_turn_already_decided(runner):
    """TURNS-31, TURNS-53, LOG-17."""
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), deciding(STOP_SPEAKING_TOOL, "hold-2"))
    resumed = runner.gateway.pause_request(2, "Still ", "thinking.")

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(2)
    runner.app.hold(PLACE_ID, "hold-2", ("Bob", "no, stop"))
    assert await decided(runner, 2) == ["continued", "stopped"]
    resumed.release()
    await runner.reports.until_a_turn_completed()

    assert runner.reports.codes_of(Event.HOLD_DECIDED) == ["continued", "stopped"]


async def test_a_stop_the_app_refuses_because_no_such_hold_stands_decides_nothing_and_a_new_hold_gets_its_round(runner):
    """TURNS-31, TURNS-61, LOG-17."""
    await a_voice_call(runner, completion("[silent]"), completion("[silent]"))
    runner.app.hold_outcomes.append(refusing(StopSpeakingRefusal.NOT_INTERRUPTED))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await settled(runner.app)
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    runner.app.hold(PLACE_ID, SECOND_HOLD, SAID)

    assert await decided(runner) == ["dropped"]
    assert (STOP_SPEAKING_TOOL, SECOND_HOLD) in runner.app.hold_calls


NOT_INTERRUPTED_REFUSALS = pytest.mark.parametrize(
    ("tool", "refusal"),
    [
        pytest.param(CONTINUE_SPEAKING_TOOL, ContinueSpeakingRefusal.NOT_INTERRUPTED, id="continue"),
        pytest.param(STOP_SPEAKING_TOOL, StopSpeakingRefusal.NOT_INTERRUPTED, id="stop"),
    ],
)


@NOT_INTERRUPTED_REFUSALS
async def test_a_decision_for_a_hold_that_no_longer_stands_decides_nothing_and_he_is_told_so(runner, tool, refusal):
    """TURNS-31, TURNS-62, LOG-17."""
    await a_voice_call(runner, deciding(tool), completion("[silent]"))
    runner.app.hold_outcomes.append(refusing(refusal))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    await runner.reports.until_a_turn_completed()
    assert runner.gateway.tool_results(2) == ['{"gone": true}']
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []


@NOT_INTERRUPTED_REFUSALS
async def test_a_turn_told_a_hold_whose_decision_the_app_voided_keeps_the_rest_of_its_reply_and_it_plays_after_the_hold(
    runner, tool, refusal
):
    """TURNS-31, TURNS-62, LOG-17."""
    await a_voice_call(runner, deciding(tool), completion(TWO_SENTENCES))
    runner.app.hold_outcomes.append(refusing(refusal))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until_a_turn_completed()
    runner.app.go_on(PLACE_ID)

    await runner.app.spoken_count(2)
    assert sentences_spoken(runner) == [FIRST, SECOND]
    assert Event.SPEECH_DROPPED not in [event for event, _ in runner.reports.reported()]
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []


async def test_a_stop_whose_call_failed_is_sent_again_by_a_later_read_and_decided_once(runner):
    """TURNS-31, TURNS-53, TURNS-61, LOG-17."""
    await a_voice_call(runner, completion("[silent]"))
    runner.app.script(CALL, refuses_with_a_server_error)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until(Event.BACKOFF)
    assert runner.reports.codes_of(Event.HOLD_DECIDED) == []
    runner.sleeps.let_through()
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner) == ["dropped"]
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


async def test_a_hold_id_that_comes_again_in_a_new_window_generation_is_a_new_hold_that_is_decided(runner):
    """TURNS-31, TURNS-53, LOG-17."""
    await a_voice_call(runner, completion("[silent]"), completion("[silent]"))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == ["dropped"]

    runner.app.join(PLACE_ID)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner, 2) == ["dropped", "dropped"]
    assert [each.hold_id for each in runner.reports.changes_of(Event.HOLD_DECIDED)] == [HOLD_ID, HOLD_ID]
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID), (STOP_SPEAKING_TOOL, HOLD_ID)]


async def test_a_turn_told_a_hold_answers_the_lookup_that_it_decides_first_and_spends_no_lookup(runner):
    """TURNS-31, TURNS-52."""
    store = ScriptedStore()
    runner.remember_in(store)
    await a_voice_call(
        runner,
        tool_round(tool_call("look", RECALL_TOOL, {"text": "anything"})),
        tool_round(say("early", PLACE_ID)),
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("[silent]"),
    )

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)

    lookup, other = runner.gateway.tool_results(3)
    assert lookup.startswith("Error")
    assert lookup == other
    assert store.searches == []


async def test_a_hold_joins_the_lines_already_due_into_one_written_turn_that_is_offered_both_decisions(runner):
    runner.app.state_voice(PLACE_ID, VoiceState.UNAVAILABLE)
    await a_voice_call(runner, completion("done"), deciding(STOP_SPEAKING_TOOL), completion("[silent]"))
    answer = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await window_read_after(runner)
    say_in_the_call(runner, "Are you still there?")
    await window_read_after(runner)
    answer.set()

    assert await decided(runner) == ["stopped"]
    (number,) = runner.gateway.rounds()
    assert number == 2
    assert "Are you still there?" in runner.gateway.told_in(number)
    assert {CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL} <= set(runner.gateway.offered_tools(number, speaking=True))
    assert runner.app.hold_calls == [(STOP_SPEAKING_TOOL, HOLD_ID)]


async def test_a_hold_the_turn_was_told_starts_no_round_beside_it_when_more_is_said_over_him(runner):
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]"))
    answer = runner.gateway.hold_request(1)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.talk_over(PLACE_ID, SAID, ("Bo", "me too"))
    await window_read_after(runner)
    answer.set()

    assert await decided(runner) == ["continued"]
    await runner.reports.until_a_turn_completed()
    assert runner.gateway.rounds() == [1]
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]


@pytest.mark.parametrize("hold_model", ["text/hold-low", None], ids=["set", "unset"])
async def test_the_turn_that_decides_runs_on_the_hold_model_when_one_is_set_and_on_his_own_model_otherwise(
    runner, hold_model
):
    """TURNS-96, CONFIG-17."""
    runner.config = replace(
        runner.config, agents=tuple(replace(each, hold_model=hold_model) for each in runner.config.agents)
    )
    await a_voice_call(runner, completion("Here."), deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]"))
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed()

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)

    (number,) = runner.gateway.rounds()
    assert runner.gateway.body_of(number)["model"] == (hold_model or runner.gateway.body_of(1)["model"])


async def test_a_sentence_answered_as_held_stays_first_among_the_unsent_unlogged_until_his_decision(runner):
    """TURNS-27."""
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]"))
    reply = runner.gateway.pause_request(1, "One", ". Two.")
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.gateway.until_requested(1)
    runner.app.holds[PLACE_ID] = (HOLD_ID, (PartialSpeech(name=SAID[0], text=SAID[1]),))
    reply.release()
    await runner.reports.until_a_turn_completed()
    await settled(runner.app)

    assert runner.app.spoken == []
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(2)

    assert sentences_spoken(runner) == ["One.", "Two."]
    assert Event.SPEAK_REFUSED not in [event for event, _ in runner.reports.reported()]
    assert runner.gateway.hold_told(2)["unsaid"] == ["One.", "Two."]


async def test_sentences_past_their_bound_wait_at_a_hold_and_a_continue_gives_them_the_deciding_turns_bound(runner):
    """TURNS-28, TURNS-106, TURNS-31."""
    holding_sentence_ends(runner)
    third = "Third sentence."
    await a_voice_call(
        runner, completion(f"{TWO_SENTENCES} {third}"), deciding(CONTINUE_SPEAKING_TOOL), completion("[silent]")
    )
    deciding_turn = runner.gateway.hold_request(2)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    runner.clock.time += PERSONA_MAX_DURATION_SECONDS
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(2)
    runner.app.end_sentence()
    await runner.app.spoken_count(2)
    await settled(runner.app)
    assert Event.SPEECH_DROPPED not in [event for event, _ in runner.reports.reported()]

    deciding_turn.set()
    assert await decided(runner) == ["continued"]
    await runner.app.spoken_count(3)

    assert sentences_spoken(runner) == [FIRST, SECOND, third]
    assert Event.SPEECH_DROPPED not in [event for event, _ in runner.reports.reported()]
