"""Who a place's circle held when he acted in it, and whom an act of his reached: pure values with no process,
network or clock."""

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


def narrowed(stamp: Stamp, circle: Parties | None) -> Stamp:
    """``stamp`` with its audience cut to its speaker and the parties of ``circle``, in the order served, so it adds
    nobody; the audience is unknown where the circle or the audience is."""
    allowed = None
    if circle is not None:
        allowed = circle if stamp.speaker is None else (*circle, stamp.speaker)
    return Stamp(stamp.speaker, _among(stamp.audience, allowed), stamp.present, stamp.origin)


def there_throughout(sent: Stamp, answered: Stamp) -> Stamp:
    """``sent``, the stamp of what went out, with its audience and present cut to the parties still present in
    ``answered``, the stamp read when its request ended; both are unknown where either present is."""
    stayed = None if sent.present is None else answered.present
    return Stamp(sent.speaker, _among(sent.audience, stayed), _among(sent.present, stayed), sent.origin)


def _among(parties: Parties | None, allowed: Parties | None) -> Parties | None:
    if parties is None or allowed is None:
        return None
    return tuple(party for party in parties if party in allowed)
