"""What a turn does with the call invitations a standing holds."""

from __future__ import annotations

import secrets

import pytest
from agents.member import (
    AcceptInvitationRefusal,
    FigureRef,
    PlaceRef,
    Standing,
    StandingState,
)
from agents.member_outcomes import UnrecognisedRefusal

from personas.decision import (
    Accept,
    Memory,
    after_refusal,
    forget_gone,
    left_out_for,
)
from tests.support.history import TABLE, accepts_here, serving
from tests.support.standings import PLACE, active, invited

TRANSIENT_REFUSALS = [
    AcceptInvitationRefusal.SPONSOR_AWAY,
    AcceptInvitationRefusal.TWO_SEATS,
    AcceptInvitationRefusal.BUSY,
    UnrecognisedRefusal.UNRECOGNISED,
]


def test_an_invited_call_standing_is_accepted_with_its_place_invitation_and_epoch():
    held = (invited("room-7", "inv-3", epoch=4),)

    assert accepts_here(held, Memory(), takes_turns=False) == (Accept(PlaceRef(kind="call", id="room-7"), "inv-3", 4),)


def test_every_accept_brings_the_figure_the_agent_has():
    figure = FigureRef(url="https://figures.test/figure.glb", sha256=secrets.token_hex(32))
    held = (invited("room-7", "inv-3"), invited("table-1", "inv-4", kind="table", serves_view=True))

    accepts = accepts_here(held, Memory(), takes_turns=True, figure=figure)

    assert [accept.figure for accept in accepts] == [figure, figure]


@pytest.mark.parametrize(
    "standing",
    [
        active("room-7"),
        Standing(place=PlaceRef(kind="call", id="room-7"), state=StandingState.PAUSED),
        invited("table-1", "inv-3", kind="table"),
    ],
    ids=["active", "paused", "another kind of place"],
)
def test_a_standing_that_is_no_call_invitation_is_not_accepted(standing):
    assert accepts_here((standing,), Memory(), takes_turns=False) == ()


def test_a_stale_invitation_is_never_accepted_again():
    first = invited("room-7", "inv-3")
    memory, _ = after_refusal(
        Memory(), accepts_here((first,), Memory(), takes_turns=False)[0], AcceptInvitationRefusal.STALE_INVITATION
    )

    assert accepts_here((first,), memory, takes_turns=False) == ()
    assert accepts_here((invited("room-7", "inv-4"),), memory, takes_turns=False) == (
        Accept(PlaceRef(kind="call", id="room-7"), "inv-4", 0),
    )


@pytest.mark.parametrize("refusal", TRANSIENT_REFUSALS)
def test_any_other_refusal_is_accepted_again_at_the_next_read(refusal):
    standing = invited("room-7", "inv-3")
    attempt = accepts_here((standing,), Memory(), takes_turns=False)[0]
    memory, _ = after_refusal(Memory(), attempt, refusal)

    assert accepts_here((standing,), memory, takes_turns=False) == (attempt,)


def test_a_repeated_refusal_is_news_once_and_a_changed_one_is_news_again():
    attempt = Accept(PlaceRef(kind="call", id="room-7"), "inv-3", 0)
    memory, first = after_refusal(Memory(), attempt, AcceptInvitationRefusal.BUSY)
    memory, repeated = after_refusal(memory, attempt, AcceptInvitationRefusal.BUSY)
    _, changed = after_refusal(memory, attempt, AcceptInvitationRefusal.SPONSOR_AWAY)

    assert (first, repeated, changed) == (True, False, True)


def test_what_is_remembered_of_an_invitation_that_left_the_standing_is_dropped():
    attempt = Accept(PlaceRef(kind="call", id="room-7"), "inv-3", 0)
    memory, _ = after_refusal(Memory(), attempt, AcceptInvitationRefusal.STALE_INVITATION)
    memory, _ = after_refusal(
        memory, Accept(PlaceRef(kind="call", id="room-8"), "inv-4", 0), AcceptInvitationRefusal.BUSY
    )

    forgotten = forget_gone(memory, (invited("room-8", "inv-4"),))

    assert forgotten.refused == {"inv-4": AcceptInvitationRefusal.BUSY}


def test_a_stale_invitation_stays_refused_when_a_read_leaves_it_out_and_a_later_one_holds_it_again():
    standing = invited("room-7", "inv-3")
    memory, _ = after_refusal(
        Memory(), Accept(PlaceRef(kind="call", id="room-7"), "inv-3", 0), AcceptInvitationRefusal.STALE_INVITATION
    )

    memory = forget_gone(memory, ())

    assert accepts_here((standing,), memory, takes_turns=False) == ()


@pytest.mark.parametrize("serves_view", [False, True], ids=["not yet serving a view", "serving a view"])
def test_an_invited_place_that_is_no_call_is_accepted_wherever_the_loop_takes_turns_whether_or_not_it_serves_a_view(
    serves_view,
):
    standing = invited("table-1", "inv-3", kind="table", serves_view=serves_view)

    assert accepts_here((standing,), Memory(), takes_turns=True) == (Accept(TABLE, "inv-3", 0),)
    assert accepts_here((standing,), Memory(), takes_turns=False) == ()


def test_an_invited_call_that_serves_a_view_is_accepted_only_where_the_loop_takes_turns():
    standing = invited("room-7", "inv-3", serves_view=True)

    assert accepts_here((standing,), Memory(), takes_turns=True) == (Accept(PLACE, "inv-3", 0),)
    assert accepts_here((standing,), Memory(), takes_turns=False) == ()


@pytest.mark.parametrize("kind", ["table", "call"])
def test_an_invitation_the_loop_leaves_out_is_news_once_with_its_standing_and_news_again_in_a_new_invitation(kind):
    standing = invited("place-1", "inv-3", kind=kind, serves_view=True)
    memory, first = left_out_for((standing,), Memory(), takes_turns=False)
    memory, repeated = left_out_for((standing,), memory, takes_turns=False)
    _, renewed = left_out_for((invited("place-1", "inv-4", kind=kind, serves_view=True),), memory, takes_turns=False)

    assert (first, repeated, len(renewed)) == ((standing,), (), 1)


@pytest.mark.parametrize(
    ("standing", "takes_turns"),
    [
        (invited("room-7", "inv-3"), False),
        (invited("table-1", "inv-3", kind="table"), True),
        (active("table-1", "table"), False),
    ],
    ids=["a call", "a table the loop takes", "a standing that is no invitation"],
)
def test_an_invitation_the_loop_accepts_or_holds_is_no_news_of_being_left_out(standing, takes_turns):
    assert left_out_for((standing,), Memory(), takes_turns=takes_turns)[1] == ()


def test_an_invitation_left_out_is_reported_again_after_the_standing_stopped_holding_it():
    standing = invited("table-1", "inv-3", kind="table")
    memory, _ = left_out_for((standing,), Memory(), takes_turns=False)

    memory = forget_gone(memory, ())

    assert left_out_for((standing,), memory, takes_turns=False)[1] == (standing,)


def test_an_invited_view_place_whose_invitation_was_refused_as_stale_is_not_accepted_again():
    standing = serving(state=StandingState.INVITED)
    memory, _ = after_refusal(
        Memory(), accepts_here((standing,), Memory(), takes_turns=True)[0], AcceptInvitationRefusal.STALE_INVITATION
    )

    assert accepts_here((standing,), memory, takes_turns=True) == ()


def test_an_accept_shows_neither_its_looks_nor_its_voice_in_its_repr():
    voice = f"Voice_{secrets.token_hex(6)}"
    figure = FigureRef(url=f"https://figures.test/{secrets.token_hex(6)}.glb", sha256=secrets.token_hex(32))

    video_look = f"Look_{secrets.token_hex(6)}"

    shown = repr(Accept(PlaceRef(kind="call", id="room-7"), "inv-3", 4, figure, (voice,), video_look=video_look))

    assert voice not in shown
    assert figure.url not in shown
    assert figure.sha256 not in shown
    assert video_look not in shown
