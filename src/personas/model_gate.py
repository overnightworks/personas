"""The one place the model is reached: it builds each request from the persona and a ``Told`` and runs it on a backend
of its own, and renders the tools' ``ToolAnswer``s as the backend's outcomes, so no other module holds a backend, a
``Turn``, a ``TurnRequest``, a ``HandTool`` or a ``ToolOutcome``. It is also the one place that says whose words and
views a request held until now, over its ``Told`` and every answer it showed (``derived_from``)."""

from __future__ import annotations

from contextlib import aclosing, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

from agents.agent_file import TurnRequest
from agents.backend import TurnPerson
from agents.backend.gateway import GatewayBackend
from agents.tools import HandTool, ToolOutcome
from agents.turn import Turn
from agents.voice.reply import REPLY_RULES

from personas.decision import TURN_ROLE
from personas.entries import FORM_TEXT, YIELD_TEXT
from personas.present import derived_from, skill_lines

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, AsyncIterator, Callable, Iterable, Mapping
    from contextlib import AbstractAsyncContextManager

    from agents.agent_file import AgentDefinition
    from agents.backend import AgentBackend, GroupSource, TurnEvent
    from agents.config import AgentConfig
    from agents.tools import ToolDeclaration
    from agents.turn import JsonObject, Principal

    from personas.entries import DerivedFrom
    from personas.present import AnswerPart, AnswerTool, ListedSkill, Told, ToolAnswer

# The backend a request runs on, which the gate closes when the request ends.
type BackendFactory = Callable[[Iterable[HandTool]], AbstractAsyncContextManager[AgentBackend]]


def _hand_tool(tool: AnswerTool, shown: list[AnswerPart]) -> HandTool:
    async def handler(principal: Principal, arguments: JsonObject) -> ToolOutcome:
        answer: ToolAnswer = await tool.handler(principal, arguments, derived_from(shown))
        shown.extend(answer.parts)
        return ToolOutcome(answer.content, answer.is_error, answer.image, answer.loads, ends_turn=answer.ends_turn)

    return HandTool(tool.declaration, handler)


@dataclass(frozen=True)
class ModelRun:
    """A request while it runs: the ``events`` the model gives and, at any point of them, whose words and views it held
    until then, which the entries its events yield keep."""

    events: AsyncIterator[TurnEvent]
    shown: list[AnswerPart]

    @property
    def derived_from(self) -> DerivedFrom:
        return derived_from(self.shown)


@dataclass(frozen=True)
class TurnCall:
    """What a request is made of besides what it tells and the tools that answer it: who it is for, the skills listed
    in the persona's front, the tools it declares and deferred, the calls it may make, and whether a reply holds one
    call. ``model`` overrides the persona's, when it is set."""

    principal: Principal
    groups: GroupSource
    skills: Mapping[str, ListedSkill]
    declarations: tuple[ToolDeclaration, ...]
    deferred: frozenset[str]
    max_tool_calls: int | None
    one_call_per_reply: bool
    model: str | None


@dataclass(frozen=True)
class RoundBounds:
    """How a round beside a turn differs from the turn's own request: the model it names, if it names one, its time and
    its calls."""

    model: str | None
    max_duration_seconds: int
    max_tool_calls: int


class AgentGate:
    """The model as one agent's persona reaches it."""

    def __init__(self, persona: AgentDefinition, backends: BackendFactory) -> None:
        self._persona = persona
        self._backends = backends

    @property
    def model(self) -> str | None:
        return self._persona.model

    @property
    def max_duration_seconds(self) -> int:
        return self._persona.max_duration_seconds

    def _request_of(self, call: TurnCall, told: Told, round_bounds: RoundBounds | None) -> TurnRequest:
        persona = self._persona
        front = [persona.prompt, REPLY_RULES, YIELD_TEXT, FORM_TEXT, *filter(None, [skill_lines(call.skills.values())])]
        model = call.model or persona.model
        max_duration_seconds, max_tool_calls = persona.max_duration_seconds, call.max_tool_calls
        if round_bounds is not None:
            model = round_bounds.model or model
            max_duration_seconds, max_tool_calls = round_bounds.max_duration_seconds, round_bounds.max_tool_calls
        return TurnRequest(
            agent=persona.name,
            turn=Turn(system="\n\n".join(front), messages=list(told.messages)),
            roles=persona.roles,
            tools=call.declarations,
            deferred_tools=call.deferred,
            model=model,
            max_duration_seconds=max_duration_seconds,
            max_tool_calls=max_tool_calls,
            one_call_per_reply=call.one_call_per_reply,
        )

    @asynccontextmanager
    async def events(
        self, call: TurnCall, told: Told, tools: Iterable[AnswerTool], round_bounds: RoundBounds | None = None
    ) -> AsyncGenerator[ModelRun]:
        """A request that tells ``told`` to the model and answers its calls with ``tools``, on a backend that closes
        with the block; ``round_bounds`` makes it the round beside a turn."""
        request = self._request_of(call, told, round_bounds)
        person = TurnPerson(call.principal, TURN_ROLE, call.groups)
        shown = list(told.parts)
        hand_tools = [_hand_tool(each, shown) for each in tools]
        async with self._backends(hand_tools) as backend, aclosing(backend.run(request, person)) as events:
            yield ModelRun(events, shown)


class ModelGate:
    """The model behind its gateway: the backend every agent's requests run on."""

    def __init__(self, backends: BackendFactory) -> None:
        self._backends = backends

    @classmethod
    def at(cls, gateway: AgentConfig) -> ModelGate:
        """The gate to the model gateway ``gateway`` names."""
        return cls(lambda tools: GatewayBackend(gateway, tools=tools))

    def of(self, persona: AgentDefinition) -> AgentGate:
        return AgentGate(persona, self._backends)
