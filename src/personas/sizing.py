"""What a turn's input weighs, for the turn's end line."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

from agents.turn import ToolRound, TurnMessage, TurnRole

from personas.entries import InputSizes, message_bytes, picture_bytes, told_bytes
from personas.present import AnswerTool, loaded_by

if TYPE_CHECKING:
    from collections.abc import Collection, Iterable

    from agents.tools import ToolDeclaration
    from agents.turn import JsonObject, Principal

    from personas.entries import DerivedFrom
    from personas.present import Told, ToolAnswer

_MODEL_FACING: Final = {"name", "description", "parameters"}
_RESULT_ROLE: Final = "tool"


def _message_bytes(message: TurnMessage | ToolRound) -> int:
    """The bytes of a message as told: its text, or a round's calls and results."""
    if isinstance(message, TurnMessage):
        return message_bytes(message.role.value, message.text)
    return sum(
        message_bytes(TurnRole.ASSISTANT.value, call.arguments) + message_bytes(_RESULT_ROLE, call.result)
        for call in message.calls
    )


class Sizing:
    """What the turn's input weighs: the request's tools and told messages once it is built, and every tool result
    relayed back to the model, held and refused calls included. Only bytes are kept."""

    def __init__(self) -> None:
        self._request: tuple[int, int] | None = None
        self._declared: dict[str, int] = {}
        self._loaded = 0
        self._results = 0
        self._images = 0
        self._own_span = 0

    def request_built(
        self,
        declarations: Iterable[ToolDeclaration],
        deferred: Collection[str],
        told: Told,
    ) -> None:
        """The tools the model is shown: those not ``deferred`` and each one a round in ``told`` loaded."""
        self._declared = {
            each.name: told_bytes(each.model_dump(mode="json", include=_MODEL_FACING)) for each in declarations
        }
        shown = loaded_by(told.messages).union(self._declared.keys() - set(deferred))
        self._request = (sum(self._declared[name] for name in shown), sum(map(_message_bytes, told.messages)))

    def own_span_told(self, told: Told) -> None:
        """The bytes of the turn's own span of the history, which the messages the runner adds after it do not weigh."""
        self._own_span = sum(map(_message_bytes, told.own_span_messages))

    def measuring(self, tool: AnswerTool) -> AnswerTool:
        """The tool with a handler that counts the result it returns."""

        async def handler(principal: Principal, arguments: JsonObject, derived_from: DerivedFrom) -> ToolAnswer:
            answer = await tool.handler(principal, arguments, derived_from)
            self._loaded += sum(self._declared[name] for name in answer.loads)
            self._results += message_bytes(_RESULT_ROLE, answer.content)
            self._images += picture_bytes(answer.image)
            return answer

        return AnswerTool(tool.declaration, handler)

    def sizes(self) -> InputSizes | None:
        """The weights, or none while the request is not built."""
        if self._request is None:
            return None
        return InputSizes(
            self._request[0] + self._loaded, self._request[1], self._results, self._images, self._own_span
        )
