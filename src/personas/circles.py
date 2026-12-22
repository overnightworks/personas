"""Who a place's circle held when he acted in it: pure values with no process, network or clock."""

from __future__ import annotations

from typing import TYPE_CHECKING

from agents.member import Party, PartyKind

from personas.entries import Stamp

if TYPE_CHECKING:
    from agents.member import Parties
    from agents.turn import Principal


def his_party(principal: Principal) -> Party:
    """The account his realm granted, as the party every act of his comes from."""
    return Party(principal=principal, kind=PartyKind.AGENT)


def listeners(him: Party | None, present: Parties | None) -> Parties | None:
    """Who listened to a turn of his: the parties of ``present``, in the order the window gave them, except him. Unknown
    where the present or he is."""
    if him is None or present is None:
        return None
    return tuple(party for party in present if party != him)


def own_stamp(him: Party | None, present: Parties | None) -> Stamp:
    """The stamp of an act of his: he is its speaker and origin, and ``present``, as the window served it, is both
    its audience and who was present. Each part is unknown where it is not given: he before his first grant, the
    circle where the window served none."""
    return Stamp(speaker=him, audience=present, present=present, origin=him)
