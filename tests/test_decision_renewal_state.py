from __future__ import annotations

from http import HTTPStatus

import pytest
from agents.member_outcomes import StatusFailure, Unreachable

from personas.decision import (
    Cut,
    Renewal,
    cut_after_turn,
    renewal_after_pass,
    renewal_after_renew_reaction,
    renewal_after_suspension,
    renewal_after_turn,
)

RENEWED = Renewal(after_401=True)
RENEWED_AND_PENDING = Renewal(after_401=True, turn_pending=True)


@pytest.mark.parametrize(
    ("before", "after"),
    [
        (Renewal(), Renewal()),
        (RENEWED, Renewal()),
        (RENEWED_AND_PENDING, RENEWED_AND_PENDING),
    ],
    ids=["nothing to forget", "a pass forgets the renewal", "a pass keeps the renewal of a turn that redoes"],
)
def test_a_served_pass_ends_the_count_unless_a_turn_renews(before, after):
    assert renewal_after_pass(before) == after


@pytest.mark.parametrize(
    ("before", "cancelled", "error", "after"),
    [
        (RENEWED, False, None, Renewal()),
        (RENEWED, True, None, RENEWED),
        (Renewal(), False, StatusFailure(401), Renewal(after_401=False, turn_pending=True)),
        (RENEWED, False, StatusFailure(401), RENEWED),
        (RENEWED_AND_PENDING, False, None, Renewal()),
        (Renewal(), False, StatusFailure(500), Renewal()),
        (RENEWED, False, ValueError("a defect"), RENEWED),
        (Renewal(), False, ExceptionGroup("turn", [StatusFailure(401)]), Renewal(turn_pending=True)),
    ],
    ids=[
        "a turn that went through ends the count",
        "a cancelled turn keeps the count",
        "a first 401 marks the renewal pending",
        "a second 401 is not renewed",
        "a turn that went through clears a pending renewal",
        "a server error renews nothing",
        "a defect renews nothing and keeps the count",
        "a 401 among a group's leaves marks the renewal pending",
    ],
)
def test_an_ended_turn_sets_the_renewal_from_its_error(before, cancelled, error, after):
    assert renewal_after_turn(before, cancelled=cancelled, error=error) == after


def test_a_cancelled_turn_clears_a_pending_renewal():
    ended = renewal_after_turn(RENEWED_AND_PENDING, cancelled=True, error=None)

    assert ended == RENEWED


@pytest.mark.parametrize(
    ("before", "after"),
    [(Renewal(), RENEWED), (Renewal(turn_pending=True), RENEWED_AND_PENDING)],
    ids=["a renewal is counted", "the pending turn renewal stays"],
)
def test_a_renew_reaction_counts_the_renewal(before, after):
    assert renewal_after_renew_reaction(before) == after


def test_a_suspension_forgets_every_renewal():
    assert renewal_after_suspension() == Renewal()


@pytest.mark.parametrize(
    ("yielded", "cancelled", "answered", "cancel_requested", "error", "already_renewed", "cut"),
    [
        (True, True, False, False, None, False, Cut.SPOKEN),
        (True, True, False, True, None, False, Cut.SPOKEN),
        (True, True, True, False, None, False, Cut.NONE),
        (True, False, False, False, None, False, Cut.NONE),
        (False, True, False, False, None, False, Cut.PLAIN),
        (False, True, False, True, None, False, Cut.NONE),
        (False, True, True, False, None, False, Cut.NONE),
        (False, False, False, False, None, False, Cut.NONE),
        (False, False, False, False, Unreachable("down"), False, Cut.FAILED),
        (False, False, True, False, Unreachable("down"), False, Cut.NONE),
        (False, False, False, False, StatusFailure(HTTPStatus.FORBIDDEN), False, Cut.NONE),
        (False, False, False, False, ValueError("a defect"), False, Cut.NONE),
        (False, False, False, False, StatusFailure(HTTPStatus.UNAUTHORIZED), False, Cut.FAILED),
        (False, False, False, False, StatusFailure(HTTPStatus.UNAUTHORIZED), True, Cut.NONE),
    ],
    ids=[
        "a yielded cancelled turn cuts for spoken words",
        "a yielded turn cuts for spoken words though its cancellation was asked for",
        "an answered yielded turn does not cut",
        "a yielded turn that was not cancelled does not cut",
        "a cancelled unanswered turn cuts plainly",
        "a cancelled turn whose cancellation was asked for does not cut",
        "an answered cancelled turn does not cut",
        "a turn that was not cancelled does not cut",
        "a turn that failed on a request the loop backs off for cuts for the failure",
        "an answered turn whose session then failed does not cut",
        "a turn that failed on a request the loop suspends for does not cut",
        "a turn that failed on a defect does not cut",
        "a turn that failed on a first 401 cuts for the failure",
        "a turn that failed on a 401 with the renewed token does not cut",
    ],
)
def test_an_ended_turn_cuts_by_how_it_ended(
    yielded, cancelled, answered, cancel_requested, error, already_renewed, cut
):
    chosen = cut_after_turn(
        yielded=yielded,
        cancelled=cancelled,
        answered=answered,
        cancel_requested=cancel_requested,
        error=error,
        already_renewed=already_renewed,
    )

    assert chosen is cut
