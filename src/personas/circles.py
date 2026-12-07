"""Who a place's circle held when he acted in it: pure values with no process, network or clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agents.member_party import Party, PartyKind

from personas.entries import Stamp

if TYPE_CHECKING:
    from agents.member_party import Parties
    from agents.turn import Principal


def his_party(principal: Principal) -> Party:
    """The account his realm granted, as the party every act of his comes from."""
    return Party(principal=principal, kind=PartyKind.AGENT)


def own_stamp(him: Party | None, present: Parties | None) -> Stamp:
    """The stamp of an act of his: he is its speaker and origin, and ``present``, as the window served it, is both
    its audience and who was present. Each part is unknown where it is not given: he before his first grant, the
    circle where the window served none."""
    return Stamp(speaker=him, audience=present, present=present, origin=him)
