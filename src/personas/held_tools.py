"""What a turn holds of the apps' tools, and what a call of it passes: its app's bound and the hold-back of a call for
news that arrived since the turn's admission."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

from personas.decision import call_within_bound, offered_declarations
from personas.holds import DECIDING_FIRST_TEXT, deciding_first
from personas.present import (
    NO_SUCH_SKILL_TEXT,
    AnswerTool,
    AppOffer,
    arrived_since,
    deferred_by_app,
    ending_turn,
    held_told,
    listed_skill_named,
    listed_skills,
    loading,
    told_answer,
    told_refusal,
    tools_to_load,
    went_on_told,
    words_over_him,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping
    from contextlib import AbstractContextManager

    from agents.member import PartialSpeech, Parties
    from agents.tools import ToolDeclaration
    from agents.turn import JsonObject, Principal

    from personas.config import AppTarget
    from personas.entries import DerivedFrom, History
    from personas.holds import HoldInbox, TurnHold
    from personas.present import Arrived, Deferred, ListedSkill, ToolAnswer
    from personas.tool_lists import Listed

LOADS_SPENT_TEXT: Final = "no more tools can be loaded in this turn"
NOTHING_WAITS_TEXT: Final = "no tool of this skill waits to be loaded"
NO_ACTIVE_PLACE_TEXT: Final = "you hold no active place at this app now"


@dataclass
class Calls:
    """How many calls an app took in this turn, against its own bound."""

    bound: int
    made: int = 0
    closed: bool = False

    def take(self) -> bool:
        if self.closed or not call_within_bound(self.made, self.bound):
            return False
        self.made += 1
        return True

    def close(self) -> None:
        """The app takes no more calls in this turn."""
        self.closed = True


@dataclass
class HoldBack:
    """Whether a call of the turn is held back: once, when a line not his own entered his history since the turn's
    admission, and again when people said words over him that no round told him."""

    admitted: History = field(repr=False)
    inbox: HoldInbox | None
    listeners: Parties | None = field(repr=False)
    """Who listened to the turn, none where that is unknown: an act of the turn reaches nobody else."""
    told: TurnHold | None = None
    spent: bool = False
    went_on_to_tell: Callable[[], bool] = field(default=lambda: False, repr=False)

    @property
    def deciding_first(self) -> bool:
        return deciding_first(self.told)

    def holding(self, current: History) -> Arrived | None:
        """What arrived for the first call that finds news; every later call of the turn is let through."""
        if self.spent:
            return None
        arrived = arrived_since(current, self.admitted)
        self.spent = arrived is not None
        return arrived

    def not_sent(self, current: History) -> ToolAnswer | None:
        """The result of a call that is not sent, or ``None`` when the call goes on."""
        if self.deciding_first:
            return told_refusal(DECIDING_FIRST_TEXT)
        arrived = self.holding(current)
        if arrived is not None:
            return held_told(arrived)
        if words := self.said_over_him():
            return words_over_him(words)
        return None

    def sending(self) -> AbstractContextManager[None]:
        """The call of the turn is on its way to its app until its answer."""
        return nullcontext() if self.inbox is None else self.inbox.sending()

    def said_over_him(self) -> tuple[PartialSpeech, ...]:
        return () if self.inbox is None else self.inbox.untold()

    def telling_went_on(self, answer: ToolAnswer) -> ToolAnswer:
        """The result of a call that went out, which says besides that a sound without words held him and he went on,
        when no round or turn has told him."""
        if self.inbox is None or not self.went_on_to_tell():
            return answer
        return went_on_told(answer)


@dataclass(frozen=True)
class TurnOffer:
    """What the listings of a turn's apps give it: the skills they list, the tools they offer and the tools of those
    that are sent deferred."""

    skills: Mapping[str, ListedSkill]
    offers: tuple[AppOffer, ...]
    deferred: Deferred

    @classmethod
    def of(
        cls, apps: Iterable[AppTarget], lists: Iterable[Listed], left_out: Callable[[AppTarget, int], None]
    ) -> TurnOffer:
        """What the listings of ``apps`` give the turn: their skills, in the order given, and of each app that listed
        its tools every tool but the runner's reserved names and those an earlier app holds, whose count is passed to
        ``left_out``."""
        paired = tuple(zip(apps, lists, strict=True))
        taken = frozenset[str]()
        offers: list[AppOffer] = []
        for app, listed in paired:
            if (declared := listed.tools) is None:
                continue
            offered, count = offered_declarations(declared, taken)
            left_out(app, count)
            taken |= {each.name for each in offered}
            offers.append(AppOffer(app.mcp_url, offered, listed.skills))
        skills = listed_skills((app.mcp_url, listed.skills) for app, listed in paired)
        return cls(skills, tuple(offers), deferred_by_app(offers))


@dataclass
class ToolLoads:
    """The loads of a turn: the skills it lists, the tools each app sends deferred and the ones already loaded, whether
    a round he was told or an earlier load of the turn loaded them, against the bound of its loads. ``reached`` says
    whether a call may reach an app by its URL. ``enter`` keeps a load in his history, with the skill's app and
    name."""

    skills: Mapping[str, ListedSkill]
    deferred: Deferred
    loaded: set[str]
    calls: Calls
    hold: HoldBack
    reached: Callable[[str], bool]
    enter: Callable[[str, str, tuple[str, ...], DerivedFrom], None] = field(repr=False)

    async def load(  # NOSONAR(S7503) async handler
        self, _principal: Principal, arguments: JsonObject, derived_from: DerivedFrom
    ) -> ToolAnswer:
        """Loads the tools of a skill this turn listed that its app sends deferred and that nothing loaded yet, and
        enters the load into his history. It sends no request and is never held back by what arrived, only by a hold he
        has not decided. A name no line holds, a call past the bound and a skill of an app no call may reach answer an
        error; a skill with nothing waiting answers so, and enters nothing."""
        if self.hold.deciding_first:
            return told_refusal(DECIDING_FIRST_TEXT)
        if not self.calls.take():
            return told_refusal(LOADS_SPENT_TEXT)
        listed = listed_skill_named(self.skills, arguments)
        if listed is None:
            return told_refusal(NO_SUCH_SKILL_TEXT)
        if not self.reached(listed.app):
            return told_refusal(NO_ACTIVE_PLACE_TEXT)
        tools = tools_to_load(listed.skill, self.deferred.get(listed.app, ()), self.loaded)
        if not tools:
            return told_answer(NOTHING_WAITS_TEXT)
        self.loaded.update(tools)
        self.enter(listed.app, listed.skill.name, tools, derived_from)
        return loading(tools)


def loaded_something(answer: ToolAnswer) -> bool:
    """Whether the answer of a ``load_tools`` call loaded tools, which enters his history; a load that found nothing
    waiting enters nothing."""
    return bool(answer.loads)


def any_answer(_answer: ToolAnswer) -> bool:
    """Whether the answer of any other call enters his history, which every answer that is no error does."""
    return True


@dataclass(frozen=True)
class ViewEnding:
    """Asks the turn a view woke to end after its round, once the answer that is the round's last enters his history
    and the view no longer waits for him. ``rests`` reads the view. A call of the turn held back leaves the turn going:
    the hold-back holds no later news, so a later round could end without it."""

    hold: HoldBack
    rests: Callable[[], Awaitable[bool]]

    def wrapping(self, tool: AnswerTool, entering: Callable[[ToolAnswer], bool]) -> AnswerTool:
        """The tool, whose answer asks for the turn's end when it is no error, ``entering`` says it enters his history,
        no call of the turn was held back and the view rests after it; the view is not read otherwise."""

        async def handler(principal: Principal, arguments: JsonObject, derived_from: DerivedFrom) -> ToolAnswer:
            answer = await tool.handler(principal, arguments, derived_from)
            if answer.is_error or self.hold.spent or not entering(answer) or not await self.rests():
                return answer
            return ending_turn(answer)

        return AnswerTool(tool.declaration, handler)


@dataclass(frozen=True)
class HeldTools:
    """What a turn holds: the hand tools of every app that answered, the calls the turn may make in all and the tools
    each app sends deferred."""

    tools: tuple[AnswerTool, ...]
    max_tool_calls: int | None
    deferred: Deferred
    inbox: HoldInbox | None = None
    told: TurnHold | None = None

    @property
    def deferred_names(self) -> frozenset[str]:
        return frozenset(name for names in self.deferred.values() for name in names)

    @property
    def deciding_first(self) -> bool:
        return deciding_first(self.told)

    @property
    def declarations(self) -> tuple[ToolDeclaration, ...]:
        return tuple(each.declaration for each in self.tools)
