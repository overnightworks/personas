"""The places a fake app keeps for its members: who stands where, the lines and the view of each place, and the
signal of each change once it is visible."""

from __future__ import annotations

import asyncio
import secrets
from dataclasses import dataclass, field
from typing import Any

from agents.mcp_server.listen import ResourceChanges
from agents.mcp_server.memory_place_store import InMemoryPlaceStore
from agents.member import STANDING_URI, Parties, Party, PlaceView, Standing, place_view_uri, place_window_uri
from agents.turn import Principal

ISSUER = "https://realm.test/realms/test"
WINDOW_LINES = 100
"""How many of a place's newest lines its window holds, as hopin's chat window does."""
ACCEPTED_NAME = "Mozart"


@dataclass(frozen=True)
class Line:
    """A line of a place, as the app keeps it: who said it and what name it shows."""

    seq: int
    author: str
    name: str
    text: str
    spoken: bool = False
    cut: bool = False
    act: bool = False
    continues: bool = False
    traceparent: str | None = None
    by: Party | None = None
    audience: Parties | None = None
    present: Parties | None = None
    origin: Party | None = None
    """Who said it, whom it reached, who was at the place and whose call made it, as the app serves them to an agent
    account."""


@dataclass
class AppPlaces:
    """Who stands where, and what each place holds: its lines, its generation and its view."""

    standings: dict[str, list[Standing]] = field(default_factory=dict[str, list[Standing]])
    lines: dict[str, list[Line]] = field(default_factory=dict[str, list[Line]])
    generations: dict[str, str] = field(default_factory=dict[str, str])
    vanished: set[str] = field(default_factory=set[str])
    changes: ResourceChanges = field(default_factory=lambda: ResourceChanges(InMemoryPlaceStore()))
    views: dict[str, PlaceView] = field(default_factory=dict[str, PlaceView])
    present: dict[str, Parties] = field(default_factory=dict[str, Parties])
    """Who is at each place, as the app serves its window to an agent account."""
    content: set[str] = field(default_factory=lambda: {ACCEPTED_NAME})
    parties: dict[str, Party] = field(default_factory=dict[str, Party])
    """Who the app names on every line an account said, unless the line is stamped otherwise."""

    def __post_init__(self) -> None:
        self._announcing: set[asyncio.Task[None]] = set()

    def _announce(self, principal: Principal, uri: str) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return  # before any loop runs nothing listens, and a loop's first sweep reads the state
        task = loop.create_task(self.changes.changed(principal, uri))
        self._announcing.add(task)
        task.add_done_callback(self._announcing.discard)

    def stand(self, subject: str, *standings: Standing) -> None:
        """Sets the subject's standings and signals the change, as an app does once the state is visible."""
        self.standings[subject] = list(standings)
        for each in standings:
            self.content.update([each.invitation.id] if each.invitation else [])
        self._announce(Principal(iss=ISSUER, sub=subject), STANDING_URI)

    def speak(
        self,
        place_id: str,
        author: str,
        name: str,
        text: str,
        *,
        spoken: bool = False,
        cut: bool = False,
        act: bool = False,
        continues: bool = False,
        traceparent: str | None = None,
        by: Party | None = None,
        audience: Parties | None = None,
        present: Parties | None = None,
        origin: Party | None = None,
    ) -> int:
        """Adds a line, entered in ``traceparent`` and stamped as given, to a place and signals its window to every
        member standing there, once it is visible."""
        place_lines = self.lines.setdefault(place_id, [])
        seq = place_lines[-1].seq + 1 if place_lines else 1
        place_lines.append(
            Line(
                seq,
                author,
                name,
                text,
                spoken,
                cut,
                act,
                continues,
                traceparent,
                by or self.parties.get(author),
                audience,
                present,
                origin,
            )
        )
        del place_lines[:-WINDOW_LINES]
        self.content.add(text)
        self._signal_window(place_id)
        return seq

    def _signal_window(self, place_id: str) -> None:
        for subject, standings in self.standings.items():
            for each in standings:
                if each.place.id == place_id:
                    self._announce(Principal(iss=ISSUER, sub=subject), place_window_uri(each.place))

    def show_view(
        self,
        place_id: str,
        revision: int,
        state: dict[str, Any],
        *,
        awaits_you: bool = True,
        traceparent: str | None = None,
        audience: Parties | None = None,
        signals: bool = True,
    ) -> None:
        """Sets a place's view, moved in ``traceparent`` and shown to the audience, for every member standing there and
        signals it, as an app does once it is visible, unless it ``signals`` nothing."""
        self.views[place_id] = PlaceView(
            revision=revision, awaits_you=awaits_you, state=dict(state), traceparent=traceparent, audience=audience
        )
        self.content.update(value for value in state.values() if isinstance(value, str))
        if not signals:
            return
        for subject, standings in self.standings.items():
            for each in standings:
                if each.place.id == place_id and each.serves_view:
                    self._announce(Principal(iss=ISSUER, sub=subject), place_view_uri(each.place))

    def join(self, place_id: str) -> None:
        """A join gives the place a new, existing window: a fresh generation, numbered from seq 1, with no old line."""
        self.generations[place_id] = f"generation-{secrets.token_hex(4)}"
        self.lines[place_id] = []
        self.vanished.discard(place_id)
