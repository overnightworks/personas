"""Who listened to a turn of his, the circle the window served at his latest read without him, and whom an act of his
reached."""

from __future__ import annotations

import secrets

import pytest
from agents.member import PartyKind

from personas.circles import listeners, narrowed, there_throughout
from personas.entries import Stamp
from tests.support.standings import party

HIM = party(secrets.token_hex(8), PartyKind.AGENT)
ADA = party(secrets.token_hex(8))
BO = party(secrets.token_hex(8), PartyKind.AGENT)


@pytest.mark.parametrize(
    ("present", "heard"),
    [
        ((ADA, HIM, BO), (ADA, BO)),
        ((HIM,), ()),
        ((), ()),
        ((BO, ADA), (BO, ADA)),
        ((party(HIM.principal.sub), HIM), (party(HIM.principal.sub),)),
    ],
    ids=[
        "a person and an agent of any owner listen, in the order the window gave",
        "he alone leaves an empty circle",
        "an empty present leaves an empty circle",
        "he is not listed, so everyone listens",
        "his owner, a person of his principal, listens while he is left out",
    ],
)
def test_the_listeners_are_the_present_without_him(present, heard):
    assert listeners(HIM, present) == heard


@pytest.mark.parametrize(
    ("him", "present"),
    [(HIM, None), (None, (ADA, BO)), (None, None)],
    ids=["no present served", "he is not granted yet", "neither is known"],
)
def test_the_listeners_are_unknown_where_the_present_or_he_is(him, present):
    assert listeners(him, present) is None


CY = party(secrets.token_hex(8))


def stamped(audience, present):
    return Stamp(speaker=HIM, audience=audience, present=present, origin=HIM)


@pytest.mark.parametrize(
    ("audience", "circle", "heard"),
    [
        ((ADA, BO, HIM), (ADA,), (ADA, HIM)),
        ((ADA, HIM), (ADA, BO), (ADA, HIM)),
        ((HIM, BO, ADA), (ADA, BO), (HIM, BO, ADA)),
        ((ADA, HIM), None, None),
        (None, (ADA,), None),
        ((ADA, HIM), (), (HIM,)),
        ((ADA, BO), (BO,), (BO,)),
    ],
    ids=[
        "who came after the turn began is left out",
        "who left is not added",
        "the order served stays",
        "an unknown circle makes the audience unknown",
        "an unknown audience stays unknown",
        "an empty circle leaves him alone",
        "he is not added where he was not served",
    ],
)
def test_a_narrowed_stamp_keeps_of_its_audience_him_and_the_circle_and_the_rest_as_it_was(audience, circle, heard):
    """TURNS-208, TURNS-210."""
    present = (ADA, BO, CY, HIM)

    assert narrowed(stamped(audience, present), circle) == stamped(heard, present)


@pytest.mark.parametrize(
    ("sent", "answered", "stayed"),
    [
        ((ADA, BO, HIM), (HIM, BO), (BO, HIM)),
        ((ADA, HIM), (CY, HIM, ADA), (ADA, HIM)),
        (None, (ADA, HIM), None),
        ((ADA, HIM), None, None),
    ],
    ids=["who left is dropped", "who came is not added", "unknown when it was sent", "unknown when it was taken"],
)
def test_a_stamp_there_throughout_names_those_present_both_when_it_went_out_and_when_it_was_taken(
    sent, answered, stayed
):
    """TURNS-207, TURNS-210."""
    assert there_throughout(stamped(sent, sent), stamped(answered, answered)) == stamped(stayed, stayed)
