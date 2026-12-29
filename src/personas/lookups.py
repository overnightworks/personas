"""The agent's lookup of what its own place held before its history, and how each lookup is kept."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from personas.entries import LookupMade, LookupRefusal
from personas.holds import DECIDING_FIRST_TEXT
from personas.present import ToolAnswer, looked_up, told_refusal
from personas.recall import (
    LOOKUPS_SPENT_TEXT,
    STORE_DID_NOT_ANSWER_TEXT,
    LookupRefused,
    line_search,
    lookup_asked,
    lookup_result,
    swept_before,
)
from personas.task_record import relaying

if TYPE_CHECKING:
    from agents.member import PlaceRef
    from agents.turn import JsonObject, Principal

    from personas.admission import Admitted
    from personas.clock import Clock
    from personas.config import AgentCredentials, AppTarget
    from personas.entries import DerivedFrom, Stamp
    from personas.held_tools import Calls, HoldBack
    from personas.mind import Mind
    from personas.recall import LookupAsked
    from personas.remembering import Recollection, Remembering


@dataclass(frozen=True)
class Lookups:
    """Looks up for one agent in one app through the loop's ``Remembering`` and keeps each lookup in his mind."""

    agent: AgentCredentials
    app: AppTarget
    mind: Mind
    clock: Clock
    remembering: Remembering

    async def look(
        self,
        memory: Recollection,
        calls: Calls,
        admitted: Admitted,
        hold: HoldBack,
        _principal: Principal,
        arguments: JsonObject,
        derived_from: DerivedFrom,
    ) -> ToolAnswer:
        """Looks up what the agent's own place held before its history: nothing enters the history, and a lookup is
        never held back by what arrived, only by a hold he has not decided. Each lookup is kept with what it asked for,
        the ids of the hits its result shows or why it gave none."""
        place = admitted.place
        stamp = self.mind.own_act(self.app.at(place))[1]
        lookup = memory.lookup
        if hold.deciding_first:
            return self._refused(place, stamp, LookupRefusal.DECIDING_FIRST, DECIDING_FIRST_TEXT, derived_from)
        if not calls.take():
            return self._refused(place, stamp, LookupRefusal.SPENT, LOOKUPS_SPENT_TEXT, derived_from)
        asked = lookup_asked(arguments, lookup.result_bytes)
        if isinstance(asked, LookupRefused):
            return self._refused(place, stamp, asked.refusal, asked.why, derived_from)
        search = line_search(
            self.agent.client_id,
            self.app.mcp_url,
            place,
            admitted.history,
            asked,
            lookup.result_bytes,
            admitted.at,
            swept_before(admitted.at, memory.keep_days),
        )
        with relaying():
            found = await self.remembering.search(memory, search)
        if found is None:
            return self._refused(
                place, stamp, LookupRefusal.STORE_UNAVAILABLE, STORE_DID_NOT_ANSWER_TEXT, derived_from, asked
            )
        result = lookup_result(found, lookup.result_bytes)
        self._kept(place, stamp, derived_from, asked, hits=tuple(hit.id for hit in result.hits))
        return looked_up(result)

    def _kept(
        self,
        place: PlaceRef,
        stamp: Stamp,
        derived_from: DerivedFrom,
        asked: LookupAsked | None,
        *,
        hits: tuple[int, ...] = (),
        refusal: LookupRefusal | None = None,
    ) -> None:
        self.mind.decided(
            LookupMade(
                self.app.mcp_url,
                place,
                self.clock.wall(),
                None if asked is None else asked.text,
                hits,
                refusal,
                derived_from,
                stamp,
                person=None if asked is None else asked.person,
                since=None if asked is None else asked.since,
                before=None if asked is None else asked.before,
            )
        )

    def _refused(
        self,
        place: PlaceRef,
        stamp: Stamp,
        refusal: LookupRefusal,
        why: str,
        derived_from: DerivedFrom,
        asked: LookupAsked | None = None,
    ) -> ToolAnswer:
        self._kept(place, stamp, derived_from, asked, refusal=refusal)
        return told_refusal(why)
