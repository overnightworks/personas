"""The whole runner, his finish of a hold: ``continue_speaking`` with ``finish`` lets only the rest of the held sentence
play and drops what he had not said; an app that serves no ``finish`` is sent nothing and he is told so."""

from __future__ import annotations

import json

import pytest
from agents.backend.fake_gateway import completion
from agents.member import CONTINUE_SPEAKING_TOOL

from personas.holds import FINISH_ALONE_TEXT, NOT_SERVED_TEXT
from personas.reporting import Event
from personas.speech import DropReason
from tests.support.call import PLACE_ID
from tests.support.hopin import SAY_TOOL
from tests.support.voice import (
    FIRST,
    HOLD_ID,
    SAID,
    SECOND,
    THIRD,
    THREE_SENTENCES,
    a_voice_call,
    calling_while_held,
    continuing,
    decided,
    deciding,
    held_in_the_first_sentence,
    sentences_spoken,
)

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


async def test_a_finish_plays_the_rest_of_the_held_sentence_and_drops_what_he_had_not_said(runner):
    """TURNS-31, TURNS-49, LOG-17."""
    await held_in_the_first_sentence(
        runner, completion(THREE_SENTENCES), continuing({"finish": True}), completion("[silent]")
    )

    assert await decided(runner) == ["finished"]
    await runner.reports.until(Event.SPEECH_DROPPED)

    assert runner.app.finished_holds == [HOLD_ID]
    assert sentences_spoken(runner) == [FIRST]
    assert [text for text, _ in runner.app.speaks_naming_holds] == [FIRST, SECOND]
    (dropped,) = runner.reports.changes_of(Event.SPEECH_DROPPED)
    assert (dropped.code, dropped.sentences) == (DropReason.STOPPED.value, 1)


@pytest.mark.parametrize("undeclared_arguments", [frozenset({"finish"})])
async def test_a_finish_the_app_does_not_serve_is_told_to_him_and_the_hold_stays_his_to_decide(runner):
    """TURNS-31, TURNS-50, LOG-17."""
    await a_voice_call(
        runner, continuing({"finish": True}), deciding(CONTINUE_SPEAKING_TOOL, time=2), completion("[silent]")
    )
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await decided(runner) == ["continued"]

    (told,) = runner.gateway.tool_results(2)
    assert NOT_SERVED_TEXT in told
    assert runner.app.finished_holds == []
    assert runner.app.hold_calls == [(CONTINUE_SPEAKING_TOOL, HOLD_ID)]


async def test_a_finish_beside_a_parked_run_cuts_it_and_tells_him_what_was_dropped(runner):
    """TURNS-31, TURNS-49, TURNS-54."""
    await calling_while_held(runner, continuing({"finish": True}), completion())

    await decided(runner)
    await runner.reports.until_a_turn_ended()

    assert runner.app.finished_holds == [HOLD_ID]
    assert [text for _, _, text in runner.app.said] == ["before"]
    (number,) = runner.gateway.rounds()
    (result,) = [json.loads(each) for each in runner.gateway.tool_results(number + 1)]
    assert result == {"stopped": True, "unsaid": [], "call_dropped": SAY_TOOL}


async def test_a_finish_in_the_told_turn_tells_him_what_was_dropped(runner):
    """TURNS-31, TURNS-49."""
    await held_in_the_first_sentence(
        runner, completion(THREE_SENTENCES), continuing({"finish": True}), completion("[silent]")
    )

    await decided(runner)
    await runner.reports.until_a_turn_completed()

    (told,) = runner.gateway.tool_results(3)
    result = json.loads(told)
    assert result["stopped"] is True
    assert THIRD in result["unsaid"]


async def test_a_finish_with_a_line_decides_nothing_in_a_round_beside_a_parked_run(runner):
    """TURNS-31, TURNS-51."""
    await calling_while_held(runner, continuing({"finish": True, "line": "One moment."}), completion("[silent]"))

    await runner.reports.until_a_turn_ended()

    (number,) = runner.gateway.rounds()
    (told,) = runner.gateway.tool_results(number + 1)
    assert FINISH_ALONE_TEXT in told
    assert runner.app.finished_holds == []


async def test_a_finish_with_a_line_decides_nothing_in_the_turn_told_the_hold(runner):
    """TURNS-31, TURNS-51."""
    await a_voice_call(runner, continuing({"finish": True, "line": "One moment."}), completion("[silent]"))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    await runner.reports.until_a_turn_completed()

    (told,) = runner.gateway.tool_results(2)
    assert FINISH_ALONE_TEXT in told
    assert runner.app.hold_calls == []
    assert runner.app.speaks_naming_holds == []
