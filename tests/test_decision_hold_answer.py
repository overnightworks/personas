"""What the record keeps of the app's answer to his decision of a hold: decided, why the app took none, or the code of
the failure that left it unanswered."""

from __future__ import annotations

import pytest
from agents.floor import HoldEnding
from agents.member import SpeakRefusal, Spoken, Written
from agents.member_outcomes import StatusFailure

from personas.decision import TURN_CANCELLED_CODE, hold_answer, line_answer
from personas.entries import HoldAnswer, Unanswered
from personas.speech import NotDecided


@pytest.mark.parametrize(
    ("ended", "cancelling", "expected"),
    [
        pytest.param(HoldEnding.STOPPED, False, HoldAnswer.DECIDED, id="a hold that ended as decided"),
        pytest.param(NotDecided.STALE, False, HoldAnswer.STALE, id="a decision told too few changes"),
        pytest.param(NotDecided.GONE, False, HoldAnswer.GONE, id="a hold that no longer stood"),
        pytest.param(NotDecided.NOT_SERVED, False, HoldAnswer.NOT_SERVED, id="a finish the app does not serve"),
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
        pytest.param(SpeakRefusal.STALE, False, HoldAnswer.STALE, id="a line told too few changes"),
        pytest.param(SpeakRefusal.NOT_INTERRUPTED, False, HoldAnswer.GONE, id="a line of a hold that no longer stood"),
        pytest.param(SpeakRefusal.TOO_LONG, False, HoldAnswer.REFUSED, id="a line refused for another reason"),
        pytest.param(StatusFailure(502), False, Unanswered("http_502"), id="a failure"),
        pytest.param(StatusFailure(502), True, Unanswered(TURN_CANCELLED_CODE), id="a failure while cancelled"),
    ],
)
def test_how_a_short_line_was_answered_decides_the_answer_the_record_keeps(answered, cancelling, expected):
    """TURNS-134."""
    assert line_answer(answered, cancelling=cancelling) == expected
