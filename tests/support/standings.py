"""What an app scripts for a member: his subject, his standings (invited to a place, active in it or paused there) and
the windows of lines it shows him."""

from __future__ import annotations

import secrets
from dataclasses import dataclass, field
from datetime import UTC, datetime

from agents.member import (
    Invitation,
    ParentPlace,
    Parties,
    Party,
    PartyKind,
    PlaceEntry,
    PlaceRef,
    PlaceWindow,
    Standing,
    StandingState,
    hold_place,
)
from agents.turn import Principal

from tests.support.hopin_places import ISSUER

APP = "https://app.test/mcp"
AGENT = "agent-mozart"
SECOND_AGENT = "agent-ada"
AGENT_SUBJECT = "agent-subject"
SECOND_SUBJECT = "ada-subject"
BACH_AGENT = "agent-bach"
BACH_SUBJECT = "agent-subject-2"
BACH_NAME = "Bach"
GENERATION = "generation-1"
PLACE = PlaceRef(kind="call", id="room-7")
NO_PLACE = hold_place(None, None)


def invited(
    place_id: str,
    invitation_id: str,
    epoch: int = 0,
    kind: str = "call",
    *,
    serves_view: bool = False,
    parent: ParentPlace | None = None,
) -> Standing:
    invitation = Invitation(id=invitation_id, epoch=epoch, expires_at=datetime(2099, 1, 1, tzinfo=UTC))
    return Standing(
        place=PlaceRef(kind=kind, id=place_id),
        state=StandingState.INVITED,
        invitation=invitation,
        serves_view=serves_view,
        parent=parent,
    )


def active(place_id: str, kind: str = "call", *, serves_view: bool = False) -> Standing:
    return Standing(place=PlaceRef(kind=kind, id=place_id), state=StandingState.ACTIVE, serves_view=serves_view)


def paused(place_id: str, kind: str = "call", *, serves_view: bool = False) -> Standing:
    """The sponsor is away: the member keeps the place and its window, and nobody reads it meanwhile."""
    return Standing(place=PlaceRef(kind=kind, id=place_id), state=StandingState.PAUSED, serves_view=serves_view)


def party(subject: str, kind: PartyKind = PartyKind.PERSON) -> Party:
    """The party an app names by the subject, in the app's one realm."""
    return Party(principal=Principal(iss=ISSUER, sub=subject), kind=kind)


def line(
    seq: int,
    text: str,
    *,
    own: bool = False,
    spoken: bool = False,
    act: bool = False,
    continues: bool = False,
    name: str = "Ada",
    by: Party | None = None,
    audience: Parties | None = None,
    present: Parties | None = None,
    origin: Party | None = None,
) -> PlaceEntry:
    return PlaceEntry(
        seq=seq,
        kind="message",
        name=name,
        text=text,
        own=own,
        spoken=spoken,
        cut=False,
        act=act,
        continues=continues,
        by=by,
        audience=audience,
        present=present,
        origin=origin,
    )


def window_of(*lines: PlaceEntry, generation: str = GENERATION, present: Parties | None = None) -> PlaceWindow:
    return PlaceWindow(generation=generation, starts_at=lines[0].seq if lines else 1, entries=lines, present=present)


@dataclass(frozen=True)
class Subjects:
    """The accounts of one scenario, generated for it: Ada speaks to Bo, Cy is also there, Bo's agent relays it."""

    ada: str = field(default_factory=lambda: secrets.token_hex(8))
    bo: str = field(default_factory=lambda: secrets.token_hex(8))
    cy: str = field(default_factory=lambda: secrets.token_hex(8))

    def said_over(self) -> dict[str, object]:
        """The party fields of what Ada says to Bo with Cy there, as a partial utterance states them."""
        ada, bo, cy = party(self.ada), party(self.bo), party(self.cy)
        return {"by": ada, "audience": (ada, bo), "present": (ada, bo, cy)}

    def stamps(self) -> dict[str, object]:
        return {**self.said_over(), "origin": party(self.bo, PartyKind.AGENT)}

    def all(self) -> tuple[str, str, str]:
        return self.ada, self.bo, self.cy
