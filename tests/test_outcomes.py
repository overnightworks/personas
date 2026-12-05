"""What the record keeps of how a request of his ended: the app's answer, or the code of the failure that left it
unanswered."""

from __future__ import annotations

import asyncio

import pytest
from agents.backend import TurnStopKind, TurnStopped
from agents.floor import HoldEnding
from agents.member import SpeakRefusal, Spoken, Written
from agents.member_outcomes import StatusFailure, Unreachable
from agents.tools import ToolOutcome
from agents.turn import FailureCode

from personas.entries import Answered, HoldAnswer, NotDecided, Unanswered
from personas.failures import NETWORK_FAILURE_CODE
from personas.outcomes import TURN_CANCELLED_CODE, act_outcome, hold_answer, line_answer, speech_outcome
from tests.support.pictures import a_picture


@pytest.mark.parametrize(
    ("ended", "cancelling", "expected"),
    [
        pytest.param(HoldEnding.STOPPED, False, HoldAnswer.DECIDED, id="a hold that ended as decided"),
        pytest.param(NotDecided.STALE, False, NotDecided.STALE, id="a decision told too few changes"),
        pytest.param(NotDecided.GONE, False, NotDecided.GONE, id="a hold that no longer stood"),
        pytest.param(NotDecided.NOT_SERVED, False, NotDecided.NOT_SERVED, id="a finish the app does not serve"),
        pytest.param(StatusFailure(502), False, Unanswered("http_502"), id="a failure"),
        pytest.param(StatusFailure(502), True, Unanswered(TURN_CANCELLED_CODE), id="a failure while cancelled"),
    ],
)
def test_how_a_decision_of_a_hold_ended_decides_the_answer_the_record_keeps(ended, cancelling, expected):
    """TURNS-134."""
    assert hold_answer(ended, cancelling=cancelling) == expected


@pytest.mark.parametrize(
    ("answered", "cancelling", "expected"),
    [
        pytest.param(Spoken(spoken=True), False, HoldAnswer.DECIDED, id="a spoken line"),
        pytest.param(Written(written=True), False, HoldAnswer.DECIDED, id="a written line"),
        pytest.param(SpeakRefusal.STALE, False, NotDecided.STALE, id="a line told too few changes"),
        pytest.param(SpeakRefusal.NOT_INTERRUPTED, False, NotDecided.GONE, id="a line of a hold that no longer stood"),
        pytest.param(SpeakRefusal.TOO_LONG, False, HoldAnswer.REFUSED, id="a line refused for another reason"),
        pytest.param(StatusFailure(502), False, Unanswered("http_502"), id="a failure"),
        pytest.param(StatusFailure(502), True, Unanswered(TURN_CANCELLED_CODE), id="a failure while cancelled"),
    ],
)
def test_how_a_short_line_was_answered_decides_the_answer_the_record_keeps(answered, cancelling, expected):
    """TURNS-134."""
    assert line_answer(answered, cancelling=cancelling) == expected


@pytest.mark.parametrize(
    ("ended", "cancelling", "expected"),
    [
        pytest.param(
            ToolOutcome("posted", is_error=False),
            True,
            Answered("posted", is_error=False),
            id="an answer while cancelled",
        ),
        pytest.param(ToolOutcome("gone", is_error=True), False, Answered("gone", is_error=True), id="an error answer"),
        pytest.param(
            ToolOutcome("seen", is_error=False, image=a_picture()),
            False,
            Answered("seen", is_error=False, image_shown=True),
            id="an answer with a picture",
        ),
        pytest.param(StatusFailure(502), True, Unanswered(TURN_CANCELLED_CODE), id="a failure while cancelled"),
        pytest.param(StatusFailure(502), False, Unanswered("http_502"), id="a failure"),
        pytest.param(Unreachable("cut"), False, Unanswered(NETWORK_FAILURE_CODE), id="an unreachable app"),
        pytest.param(asyncio.CancelledError(), True, Unanswered(TURN_CANCELLED_CODE), id="a cancellation"),
        pytest.param(asyncio.CancelledError(), False, Unanswered(TURN_CANCELLED_CODE), id="an unasked cancellation"),
        pytest.param(RuntimeError("defect"), True, Unanswered(TURN_CANCELLED_CODE), id="another error while cancelled"),
        pytest.param(RuntimeError("defect"), False, None, id="another error"),
    ],
)
def test_how_a_request_ended_decides_the_outcome_of_the_act_it_made(ended, cancelling, expected):
    assert act_outcome(ended, cancelling=cancelling) == expected


GIVEN_UP = TurnStopped(TurnStopKind.FAILED, FailureCode.LIMIT_EXCEEDED)


@pytest.mark.parametrize(
    ("ended", "cancelling", "expected"),
    [
        pytest.param(Spoken(spoken=True), True, Spoken(spoken=True), id="a spoken sentence while cancelled"),
        pytest.param(Written(written=True), True, Written(written=True), id="a written sentence while cancelled"),
        pytest.param(SpeakRefusal.NOT_ACTIVE, False, SpeakRefusal.NOT_ACTIVE, id="a refusal"),
        pytest.param(StatusFailure(502), True, Unanswered(TURN_CANCELLED_CODE), id="a failure while cancelled"),
        pytest.param(StatusFailure(502), False, Unanswered("http_502"), id="a failure"),
        pytest.param(asyncio.CancelledError(), True, Unanswered(TURN_CANCELLED_CODE), id="a cancellation"),
        pytest.param(RuntimeError("defect"), True, Unanswered(TURN_CANCELLED_CODE), id="another error while cancelled"),
        pytest.param(RuntimeError("defect"), False, None, id="another error"),
        pytest.param(
            GIVEN_UP, False, Unanswered(FailureCode.LIMIT_EXCEEDED.value), id="a request given up at the deadline"
        ),
        pytest.param(
            GIVEN_UP, True, Unanswered(TURN_CANCELLED_CODE), id="a request given up at the deadline, cancelled"
        ),
    ],
)
def test_how_a_speak_request_ended_decides_the_outcome_of_the_sentence_it_sent(ended, cancelling, expected):
    assert speech_outcome(ended, cancelling=cancelling) == expected
