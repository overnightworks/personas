"""The pure rule of when the loop renews its token for the failures a turn ended with."""

from __future__ import annotations

import pytest
from agents.member_outcomes import StatusFailure, Unreachable

from personas.decision import renews_after


@pytest.mark.parametrize(
    ("leaves", "already_renewed", "renews"),
    [
        ((StatusFailure(401),), False, True),
        ((StatusFailure(401),), True, False),
        ((StatusFailure(403), StatusFailure(401)), False, False),
        ((Unreachable("down"), StatusFailure(401)), False, True),
        ((StatusFailure(500),), False, False),
        ((StatusFailure(401), ValueError("a defect")), False, False),
    ],
    ids=[
        "a first 401",
        "a second 401",
        "a refusal beside a first 401",
        "a first 401 beside a network failure",
        "a server error",
        "a defect beside a first 401",
    ],
)
def test_the_loop_renews_only_for_a_first_401_that_no_refusal_or_defect_goes_with(leaves, already_renewed, renews):
    assert renews_after(leaves, already_renewed=already_renewed) is renews
