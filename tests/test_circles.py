"""Who listened to a turn of his: the circle the window served at his latest read, without him."""

from __future__ import annotations

import secrets

import pytest
from agents.member import PartyKind

from personas.circles import listeners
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
