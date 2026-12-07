"""What a turn logs of its failure and its ending."""

from __future__ import annotations

import pytest
from agents.member_outcomes import StatusFailure, Unreachable
from agents.turn import FailureCode, RejectionCode
from logline import Outcome

from personas.decision import (
    DEFECT_REASON,
    NO_FINAL_EVENT_REASON,
    Ended,
    EndedFor,
    remaining_seconds,
    turn_ending,
)
from personas.failures import NETWORK_FAILURE_CODE


@pytest.mark.parametrize(
    ("ended", "ending"),
    [
        pytest.param({"answered": True}, Ended(Outcome.OK), id="an answer"),
        pytest.param({}, EndedFor(Outcome.FAILED, NO_FINAL_EVENT_REASON), id="events that end without a final event"),
        pytest.param(
            {"error": Unreachable("down")}, EndedFor(Outcome.FAILED, NETWORK_FAILURE_CODE), id="a failed call"
        ),
        pytest.param(
            {"error": BaseExceptionGroup("session", [Unreachable("down"), StatusFailure(502)])},
            EndedFor(Outcome.FAILED, NETWORK_FAILURE_CODE),
            id="failed calls in a group",
        ),
        pytest.param({"error": RuntimeError("bug")}, EndedFor(Outcome.FAILED, DEFECT_REASON), id="a defect"),
        pytest.param(
            {"error": ExceptionGroup("session", [Unreachable("down"), RuntimeError("bug")])},
            EndedFor(Outcome.FAILED, DEFECT_REASON),
            id="a defect beside a failed call",
        ),
        pytest.param(
            {"stop_code": RejectionCode.BUDGET_SPENT.value},
            EndedFor(Outcome.REFUSED, RejectionCode.BUDGET_SPENT.value),
            id="a stop the gateway refused",
        ),
        pytest.param(
            {"stop_code": FailureCode.LIMIT_EXCEEDED.value},
            EndedFor(Outcome.FAILED, FailureCode.LIMIT_EXCEEDED.value),
            id="a stop that failed",
        ),
        pytest.param(
            {"stop_code": RejectionCode.BUSY.value, "error": Unreachable("late answer")},
            EndedFor(Outcome.REFUSED, RejectionCode.BUSY.value),
            id="a reported stop beside the failure that left with it",
        ),
        pytest.param({"cancelled": True}, Ended(Outcome.CANCELLED), id="a cancellation"),
        pytest.param(
            {"cancelled": True, "answered": True},
            Ended(Outcome.OK),
            id="a cancellation in the teardown of an answered turn",
        ),
        pytest.param(
            {"error": RuntimeError("bug"), "answered": True},
            Ended(Outcome.OK),
            id="an error in the teardown of an answered turn",
        ),
    ],
)
def test_a_turn_ends_with_the_outcome_and_reason_its_ending_gives(ended, ending):
    given = {"cancelled": False, "error": None, "stop_code": None, "answered": False} | ended

    assert turn_ending(**given) == ending


@pytest.mark.parametrize(
    ("now", "remaining"),
    [(1000.0, 30.0), (1012.5, 17.5), (1030.0, 0.0), (1100.0, 0.0)],
    ids=["at the start", "part way", "at the deadline", "long past it"],
)
def test_what_is_left_of_a_turns_longest_duration_is_never_below_zero(now, remaining):
    assert remaining_seconds(now, 1000.0, 30) == remaining
