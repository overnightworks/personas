"""The model gateway as the library's scripted fake, with a way to hold a request and to read what a turn was asked."""

from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING

import httpx2
from agents.backend.fake_gateway import FakeGateway, Reply, completion, tool_call, tool_round
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL

from personas.decision import LOAD_TOOLS_CALLS, LOAD_TOOLS_TOOL, READ_SKILL_CALLS, READ_SKILL_TOOL
from personas.present import ROUND_CALL_PREFIX
from personas.recall import RECALL_TOOL
from tests.support.call import PLACE_ID
from tests.support.history import TABLE
from tests.support.hopin import LIMIT_SECONDS, PLAY_TOOL, SAY_TOOL
from tests.support.told import read_message, read_result
from tests.support.waiting import until_changed

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from types import TracebackType

    from agents.agent_file import TurnRequest
    from agents.backend import TurnEvent, TurnPerson
    from agents.backend.gateway import GatewayBackend
    from agents.tools import JsonObject


class RoundBackend:
    """A gateway backend that notes when its host closes it.

    With ``defect`` its close raises that defect in place of the error that ended its turn.
    """

    def __init__(self, inner: GatewayBackend, *, defect: Exception | None = None) -> None:
        self._inner = inner
        self._defect = defect
        self.closed = asyncio.Event()

    def run(self, request: TurnRequest, person: TurnPerson) -> AsyncIterator[TurnEvent]:
        return self._inner.run(request, person)

    async def __aenter__(self) -> RoundBackend:
        return self

    async def __aexit__(
        self, _error_type: type[BaseException] | None, error: BaseException | None, _trace: TracebackType | None
    ) -> None:
        await self._inner.aclose()
        self.closed.set()
        if isinstance(error, Exception) and self._defect is not None:
            raise self._defect from None


ERROR_MARK = "Error: "
"""How the gateway shows the model an error result."""
MESSAGES_OF_A_FIRST_ROUND = 2
"""A turn's first round holds at least its header and its own message after the persona."""
BUDGET_SPENT = Reply(
    status=HTTPStatus.UNPROCESSABLE_ENTITY,
    body=json.dumps({"error": {"type": "budget_exceeded", "code": "422"}}).encode(),
)
"""The gateway's refusal once the agent's budget is spent."""


def counted(prompt: int, cached: int, written: int, completed: int) -> dict[str, object]:
    """A usage chunk as the gateway sends it."""
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completed,
        "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
    }


def says(place_id: str, *texts: str, tool: str = SAY_TOOL) -> list[Reply]:
    """A model that answers each turn with one call of the tool with the next text and then a closing word."""
    replies: list[Reply] = []
    for text in texts:
        replies.append(tool_round(tool_call(f"call-{len(replies)}", tool, {"place": place_id, "text": text})))
        replies.append(completion("done"))
    return replies


def speaks_and_says(place_id: str, spoken: str, written: str, *, after: str = "") -> list[Reply]:
    """A model that writes the spoken text and calls ``say`` with the written one in the same round, and closes with
    the text after, when there is one."""
    call = tool_call("call-0", SAY_TOOL, {"place": place_id, "text": written})
    return [tool_round(call, content=spoken), completion(*([after] if after else []))]


def say(text: str, place_id: str = PLACE_ID, tool: str = SAY_TOOL):
    """A call of the line tool that says the text, in the call place unless another is named."""
    return tool_call(secrets.token_hex(4), tool, {"place": place_id, "text": text})


def play(text: str):
    """A call of the line tool of the table, at his table."""
    return say(text, TABLE.id, PLAY_TOOL)


def reading(skill: str, call_id: str = "model-read"):
    """A call of ``read_skill`` for the skill."""
    return tool_call(call_id, READ_SKILL_TOOL, {"skill": skill})


def loading(skill: str, call_id: str = "model-load"):
    """A call of ``load_tools`` for the skill."""
    return tool_call(call_id, LOAD_TOOLS_TOOL, {"skill": skill})


def recalling(text: str = "", **more):
    """A call of the lookup."""
    return tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": text, **more})


def reads_and_loads_the_bounds_allow() -> list[Reply]:
    """The rounds of a model that calls ``read_skill`` once a round until the turn's bound for it is spent and then
    ``load_tools`` likewise; a name no line holds takes a call as a skill does."""
    return [
        *(tool_round(reading("none", secrets.token_hex(4))) for _ in range(READ_SKILL_CALLS)),
        *(tool_round(loading("none", secrets.token_hex(4))) for _ in range(LOAD_TOOLS_CALLS)),
    ]


def says_after_a_hold(place_id: str, text: str, *, tool: str = SAY_TOOL) -> list[Reply]:
    """A model that answers a turn with one call of the tool with the text, calls it again when the first was not sent,
    and then closes."""
    arguments = {"place": place_id, "text": text}
    return [
        tool_round(tool_call("call-0", tool, arguments)),
        tool_round(tool_call("call-1", tool, arguments)),
        completion("done"),
    ]


class PausedReply:
    """A model reply written in pieces: the first piece arrives at once, each later one when the test releases it."""

    def __init__(self, *pieces: str) -> None:
        events = [each + b"\n\n" for each in completion(*pieces).body.split(b"\n\n") if each]
        self._pieces = events[: len(pieces)]
        self._ending = b"".join(events[len(pieces) :])
        self._gates = [asyncio.Event() for _ in pieces]
        self._gates[0].set()
        self._cut = False
        self.finished = False
        """Whether the reply was written to its end."""

    def release(self) -> None:
        """Lets the next piece arrive."""
        next(gate for gate in self._gates if not gate.is_set()).set()

    def cut(self) -> None:
        """Ends the reply with a piece the gateway cannot read, once the pieces released so far are written."""
        self._cut = True
        for gate in self._gates:
            gate.set()

    async def stream(self) -> AsyncIterator[bytes]:
        for gate, piece in zip(self._gates, self._pieces, strict=True):
            await gate.wait()
            if self._cut:
                yield b"data: {\n\n"
                return
            yield piece
        self.finished = True
        yield self._ending


class _Written(httpx2.AsyncByteStream):
    def __init__(self, reply: PausedReply) -> None:
        self._reply = reply

    def __aiter__(self) -> AsyncIterator[bytes]:
        return self._reply.stream()


@dataclass(frozen=True)
class TurnOpening:
    """What a turn's first request told the gateway: the persona, the user messages it was told as parsed and as sent,
    the header first and the turn's own last, and whom it is for."""

    system: str
    messages: list[JsonObject]
    texts: tuple[str, ...]
    user: str

    @property
    def header(self) -> JsonObject:
        return self.messages[0]

    @property
    def own(self) -> JsonObject:
        """The turn's own message, the last."""
        return self.messages[-1]

    @property
    def own_told(self) -> list[list[object]]:
        """The entries of the turn's own message as the request carried them, arrays as told."""
        return json.loads(self.texts[-1])["entries"]

    @property
    def room(self) -> JsonObject:
        """The header's name and day, what woke the turn and every entry told in any message, in the order told."""
        entries = [each for message in self.messages[1:] for each in message["entries"]]
        return {
            **{key: value for key, value in self.header.items() if key != "older_dropped"},
            "history": {"older_dropped": self.header["older_dropped"], "entries": entries},
            "woke": self.own["woke"],
        }

    @property
    def missed(self) -> bool:
        """Whether the turn was told that lines older than the ones it saw were missed."""
        return bool(self.room["woke"]["missed"])

    @property
    def aloud(self) -> bool:
        """Whether the turn was told that its answer is heard aloud."""
        return bool(self.room["woke"].get("aloud", False))

    def told(self, *kinds: str) -> list[JsonObject]:
        """The entries of the history the turn was told, those of these kinds, in the order told."""
        return [each for each in self.room["history"]["entries"] if each["entry"] in kinds]

    def is_for(self, entry: JsonObject) -> bool:
        """Whether the turn is for this entry: a line of its woke seqs or the view of its woke revision."""
        woke = self.own["woke"]
        return (
            entry["app"] == woke["app"]
            and entry.get("place") == woke["place"]
            and (
                (entry["entry"] == "line" and entry["seq"] in woke.get("seqs", []))
                or (entry["entry"] == "view" and entry["revision"] == woke.get("revision"))
            )
        )

    @property
    def for_entries(self) -> list[JsonObject]:
        """The entries the turn is for, in the order told."""
        return [each for each in self.room["history"]["entries"] if self.is_for(each)]

    def told_own(self, *kinds: str) -> list[JsonObject]:
        """The entries of the turn's own message, those of these kinds, in the order told."""
        return [each for each in self.own["entries"] if each["entry"] in kinds]

    @property
    def woke_seqs(self) -> list[int]:
        """The seqs of the lines the turn is for."""
        return list(self.own["woke"].get("seqs", []))


def _is_runner_round(message: JsonObject) -> bool:
    """Whether the message is a part of a round the runner wrote: a call of a skill read or a load of tools, or its
    result."""
    if message["role"] == "tool":
        return message["tool_call_id"].startswith(ROUND_CALL_PREFIX)
    calls = message.get("tool_calls")
    return (
        message["role"] == "assistant"
        and bool(calls)
        and all(each["id"].startswith(ROUND_CALL_PREFIX) for each in calls)
    )


def _opens_a_turn(messages: list[JsonObject]) -> bool:
    """A turn's first round ends with the turn's own user message and the rounds the runner appended after it; every
    later round adds the model's calls and results after those. The rounds of skills read in earlier turns stand among
    the messages before."""
    told = messages[1:]
    while told and _is_runner_round(told[-1]):
        told.pop()
    return len(told) >= MESSAGES_OF_A_FIRST_ROUND and told[-1]["role"] == "user" and '"woke"' in told[-1]["content"]


def _user_messages(body: JsonObject) -> list[JsonObject]:
    """The user messages a request carried after the system text, in order; the rounds of skills read are none."""
    return [each for each in body["messages"][1:] if each["role"] == "user"]


def _rounds_in(messages: list[JsonObject], skill: str | None) -> list[list[JsonObject]]:
    """The tool rounds among the messages, in order; with ``skill``, those whose calls name that skill."""
    return [
        [message, *messages[index + 1 : index + 1 + len(message["tool_calls"])]]
        for index, message in enumerate(messages)
        if message["role"] == "assistant"
        and message.get("tool_calls")
        and (
            skill is None
            or all(json.loads(each["function"]["arguments"]).get("skill") == skill for each in message["tool_calls"])
        )
    ]


def referenced(result: list[JsonObject]) -> list[str]:
    """The names a tool result of the wire references, in order."""
    return [part["tool_name"] for part in result]


class Gateway(FakeGateway):
    """Answers like the library's fake; a test may hold the next request until it releases it."""

    def __init__(self, *replies: Reply) -> None:
        super().__init__(*replies)
        self._holds: dict[int, asyncio.Event] = {}
        self._arrivals = 0
        self._arrived = asyncio.Event()
        self._answered = asyncio.Event()
        self.cancelling_at_arrival: list[int] = []
        """The cancel requests pending on the task that made each request, in arrival order: a turn's own task."""
        self.users_at_arrival: list[str] = []
        """The ``user`` of each request in arrival order, a held request included."""
        self._scripts: dict[str, list[Reply]] = {}
        self._pauses: dict[int, PausedReply] = {}

    @property
    def arrivals(self) -> int:
        """How many requests arrived, a held one included."""
        return self._arrivals

    def script_for(self, user: str, *replies: Reply) -> None:
        """The requests of this ``user`` take their replies from these, each the next one and the last repeating,
        whatever the other users are answered."""
        self._scripts[user] = list(replies)

    def pause_request(self, number: int, *pieces: str) -> PausedReply:
        """The request that arrives as this number (from one) is answered with a reply of these pieces, which takes none
        of the scripted replies."""
        self._pauses[number] = PausedReply(*pieces)
        return self._pauses[number]

    def hold_request(self, number: int) -> asyncio.Event:
        """The request that arrives as this number (from one) waits, once it arrived, until the event is set."""
        self._holds[number] = asyncio.Event()
        return self._holds[number]

    async def handle_async_request(self, request):
        self._arrivals += 1
        number = self._arrivals
        task = asyncio.current_task()
        self.cancelling_at_arrival.append(task.cancelling() if task is not None else 0)
        await request.aread()
        self.users_at_arrival.append(json.loads(request.content)["user"])
        held = self._holds.pop(self._arrivals, None)
        self._arrived.set()
        if held is not None:
            await held.wait()
        await request.aread()
        paused = self._pauses.pop(number, None)
        script = self._scripts.get(json.loads(request.content)["user"])
        if paused is not None:
            self.requests.append(request)
            response = httpx2.Response(
                HTTPStatus.OK, headers={"content-type": "text/event-stream"}, stream=_Written(paused)
            )
        elif script is None:
            response = await super().handle_async_request(request)
        else:
            self.requests.append(request)
            reply = script.pop(0) if len(script) > 1 else script[0]
            response = httpx2.Response(reply.status, headers=dict(reply.headers), content=reply.body)
        self._answered.set()
        return response

    async def until_requested(self, count: int) -> None:
        """Returns once this many requests arrived; fails after the limit."""
        await until_changed(self._arrived, lambda: self._arrivals >= count, f"{count} arrival(s)", LIMIT_SECONDS)

    async def until_answered(self, count: int) -> None:
        """Returns once this many requests were answered; fails after the limit."""
        await until_changed(
            self._answered, lambda: len(self.requests) >= count, f"{count} request(s) answered", LIMIT_SECONDS
        )

    async def until_turns(self, count: int, why: str | None = None) -> None:
        """Returns once this many turns (of this kind, when told: ``lines`` or ``view``) have been answered their first
        round; fails after the limit."""
        await until_changed(
            self._answered, lambda: len(self.turns(why)) >= count, f"{count} turn(s) opened", LIMIT_SECONDS
        )

    def turns(self, why: str | None = None) -> list[TurnOpening]:
        """The turns' first requests in arrival order, all or those whose message says they woke for this reason; a
        voice decision's request is no turn."""
        return [opening for opening in self.openings() if why is None or opening.room.get("woke", {}).get("why") == why]

    async def until_written_turn(self, place_id: str, seq: int, user: str | None = None) -> TurnOpening:
        """The first written turn (of this ``user``, when told) at this place whose message marks this line new, once
        it was answered its first round; fails after the limit. Lines taken while another turn runs join one turn, so
        how many turns precede it is not told."""

        def for_the_line() -> TurnOpening | None:
            return next(
                (
                    each
                    for each in self.turns("lines")
                    if each.room["woke"]["place"]["id"] == place_id
                    and seq in each.woke_seqs
                    and user in (None, each.user)
                ),
                None,
            )

        await until_changed(
            self._answered,
            lambda: for_the_line() is not None,
            f"the first round of the turn that woke at {place_id} for line {seq}",
            LIMIT_SECONDS,
        )
        found = for_the_line()
        assert found is not None
        return found

    def openings(self) -> list[TurnOpening]:
        bodies = [json.loads(request.content) for request in self.requests]
        return [
            TurnOpening(
                body["messages"][0]["content"],
                [read_message(json.loads(each["content"])) for each in _user_messages(body)],
                tuple(each["content"] for each in _user_messages(body)),
                body["user"],
            )
            for body in bodies
            if _opens_a_turn(body["messages"])
        ]

    def system_of(self, request_number: int) -> str:
        """The system text the request that arrived as this number (from one) carried."""
        return json.loads(self.requests[request_number - 1].content)["messages"][0]["content"]

    def told_in(self, request_number: int) -> str:
        """Everything but the system text that the request that arrived as this number (from one) carried."""
        messages = json.loads(self.requests[request_number - 1].content)["messages"]
        return "\n".join(message["content"] for message in messages[1:] if isinstance(message["content"], str))

    def heard_in(self, request_number: int) -> list[JsonObject]:
        """Every line the request that arrived as this number (from one) told, as written, in order."""
        messages = json.loads(self.requests[request_number - 1].content)["messages"]
        return [
            read_message(json.loads(each))
            for message in messages
            if message["role"] == "user"
            for each in message["content"].splitlines()
        ]

    def body_of(self, request_number: int) -> JsonObject:
        """The request that arrived as this number (from one), as the gateway received it."""
        return json.loads(self.requests[request_number - 1].content)

    def rounds(self) -> list[int]:
        """The numbers (from one) of the requests that tell him he is held, whether a round beside his parked run or the
        first of a turn that starts with the hold: the last message of each does."""
        return [
            number
            for number, _ in enumerate(self.requests, start=1)
            if str(self.body_of(number)["messages"][-1]["content"]).startswith('{"held"')
        ]

    def hold_told(self, request_number: int) -> JsonObject:
        """What the request that arrived as this number (from one) told him of the hold."""
        return json.loads(self.body_of(request_number)["messages"][-1]["content"])["held"]

    def user_of(self, request_number: int) -> str:
        """The ``user`` the request that arrived as this number (from one) carried."""
        return json.loads(self.requests[request_number - 1].content)["user"]

    def tool_results(self, request_number: int, *, rounds: bool = False) -> list[str | list[JsonObject]]:
        """The tool messages the request that arrived as this number (from one) carried, in order: the text of one
        that is only text, the parts of one that holds a picture. The results of the runner's own rounds, a skill read
        or a load of tools it told, are left out unless ``rounds``."""
        messages = json.loads(self.requests[request_number - 1].content)["messages"]
        return [
            message["content"]
            for message in messages
            if message["role"] == "tool" and (rounds or not _is_runner_round(message))
        ]

    def tool_rounds(self, request_number: int, *, skill: str | None = None) -> list[list[JsonObject]]:
        """The tool rounds the request that arrived as this number (from one) told, the runner's own among them: each
        assistant message with its calls and the tool results after it; with ``skill``, those whose calls name it."""
        return _rounds_in(self.body_of(request_number)["messages"], skill)

    def appended_rounds(self, request_number: int) -> list[list[JsonObject]]:
        """The tool rounds that end the request that arrived as this number (from one) after the turn's own message: the
        runner's block, when the turn appended one."""
        messages = self.body_of(request_number)["messages"]
        own = max(
            index for index, each in enumerate(messages) if each["role"] == "user" and '"woke"' in each["content"]
        )
        return _rounds_in(messages[own + 1 :], None)

    def deferred_tools(self, request_number: int) -> list[str]:
        """The names of the tools the request that arrived as this number (from one) sent deferred, in order."""
        tools = self.body_of(request_number)["tools"]
        return [each["function"]["name"] for each in tools if each.get("defer_loading")]

    def pictures_in(self, request_number: int) -> list[str]:
        """The data URL of each picture the tool messages of the request that arrived as this number (from one)
        carried, in order."""
        return [
            part["image_url"]["url"]
            for result in self.tool_results(request_number)
            if not isinstance(result, str)
            for part in result
            if part["type"] == "image_url"
        ]

    def held_result_texts(self, request_number: int) -> list[str]:
        """The tool results of the request that arrived as this number (from one) that are a held call's, unparsed."""
        return [
            each
            for each in self.tool_results(request_number)
            if isinstance(each, str) and each.startswith('{"sent":false')
        ]

    def held_results(self, request_number: int) -> list[dict]:
        """The tool results of the request that arrived as this number (from one) that are a held call's, as the model
        read them."""
        return [read_result(each) for each in self.held_result_texts(request_number)]

    def offered_tools(self, request_number: int = 1, *, speaking: bool = False, reading: bool = False) -> list[str]:
        """The names of the tools the request that arrived as this number (from one) offered, in the order offered;
        the two speaking tools and the skills' ``read_skill`` and ``load_tools``, which every request holds, only when
        asked for."""
        names = [
            tool["function"]["name"] for tool in json.loads(self.requests[request_number - 1].content).get("tools", [])
        ]
        left_out = {
            *(() if speaking else (CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL)),
            *(() if reading else (READ_SKILL_TOOL, LOAD_TOOLS_TOOL)),
        }
        return [name for name in names if name not in left_out]

    def round_sizes(self) -> list[int]:
        """The number of messages of each request in arrival order, those of the runner's own rounds left out: a turn's
        rounds grow, a new turn starts at two."""
        return [
            sum(not _is_runner_round(message) for message in json.loads(request.content)["messages"])
            for request in self.requests
        ]

    def users(self) -> set[str]:
        """The ``user`` every request carried."""
        return {json.loads(request.content)["user"] for request in self.requests}


def words(count: int) -> list[str]:
    return [secrets.token_hex(4) for _ in range(count)]
