"""An app that serves agents' own MCP front on a loopback socket, behind the gate a host has.

The front, its resources and its change signal are the library's; the app's standings and
the accept tool are scripted. A test may script the answer to a request method to misbehave once.
Its places live in ``hopin_places`` and its voice in ``hopin_voice``.
"""

from __future__ import annotations

import asyncio
import copy
import json
import secrets
from collections import defaultdict
from contextlib import asynccontextmanager, contextmanager
from dataclasses import dataclass, field
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from agents.mcp_server import Caller, PersonRequest, PersonTool
from agents.mcp_server.person import McpPersonFront
from agents.mcp_wire import MCP_ENDPOINT_PATH, PROTOCOL_VERSION
from agents.member import (
    ACCEPT_INVITATION_TOOL,
    DECLINE_INVITATION_TOOL,
    SET_TURN_STATE_TOOL,
    SPEAK_TOOL,
    STANDING_URI,
    AcceptInvitationArguments,
    DeclineInvitationArguments,
    FigureRef,
    Interrupted,
    MemberStanding,
    PlaceEntry,
    PlaceRef,
    PlaceView,
    PlaceWindow,
    SetTurnStateArguments,
    SetTurnStateRefusal,
    SetTurnStateRefused,
    Standing,
    StandingState,
    TalkedOver,
    WentOn,
    place_ref_from_view_uri,
    place_ref_from_window_uri,
    place_view_uri,
    place_window_uri,
)
from agents.tools import ToolDeclaration, ToolEffect, ToolOutcome, tool_parameters
from agents.turn import JsonObject, Principal
from mcp_types import DiscoverResult, ResourcesCapability, ServerCapabilities, ToolsCapability

from tests.support.hopin_places import ACCEPTED_NAME, ISSUER
from tests.support.hopin_voice import CONTINUE_DECLARATION, SPEAK_DECLARATION, STOP_DECLARATION, AppVoice
from tests.support.loopback import serving
from tests.support.pictures import base64_of
from tests.support.standings import GENERATION, NO_PLACE
from tests.support.waiting import until_changed, until_notified, until_set
from tests.support.wire import ConnectionCutError, Handler, Reply, Rpc

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterator

    from tests.support.skills import Shelf


LIMIT_SECONDS = 10


_SUBJECT_KEY = "test.subject"

DISCOVER = "server/discover"
LISTEN = "subscriptions/listen"
READ = "resources/read"
CALL = "tools/call"
LIST_TOOLS = "tools/list"
SKILLS_LIST = "skills/list"
SKILLS_GET = "skills/get"
NO_METHOD = ""
"""The key a request that carries no JSON-RPC message, a stream reconnect, is scripted and logged under."""
INITIALIZE = "initialize"
ACKNOWLEDGED = "acknowledged"

SAY_TOOL = "say"
PLAY_TOOL = "play"

_SAY_DECLARATION = ToolDeclaration(
    name=SAY_TOOL,
    description="Says a line in a call.",
    parameters={
        "type": "object",
        "properties": {"place": {"type": "string"}, "text": {"type": "string"}},
        "required": ["place", "text"],
    },
    effect=ToolEffect.SIDE_EFFECTING,
)

_ACCEPT_DECLARATION = ToolDeclaration(
    name=ACCEPT_INVITATION_TOOL,
    description="Joins the place an invitation is for.",
    parameters=tool_parameters(AcceptInvitationArguments),
    effect=ToolEffect.SIDE_EFFECTING,
)

_DECLINE_DECLARATION = ToolDeclaration(
    name=DECLINE_INVITATION_TOOL,
    description="Turns down the invitation to a place.",
    parameters=DeclineInvitationArguments.model_json_schema(),
    effect=ToolEffect.SIDE_EFFECTING,
)


def _drop_property(schema: object, name: str) -> None:
    """Removes the property ``name`` from every object schema inside ``schema``."""
    if isinstance(schema, dict):
        schema.get("properties", {}).pop(name, None)
        for value in schema.values():
            _drop_property(value, name)
    elif isinstance(schema, list):
        for value in schema:
            _drop_property(value, name)


def a_traceparent() -> str:
    """A W3C ``traceparent`` of a new, sampled trace, as an app stores the trace a line entered or a view moved in."""
    return f"00-{secrets.token_hex(16)}-{secrets.token_hex(8)}-01"


def trace_id_of(traceparent: str) -> str:
    return traceparent.split("-")[1]


def look_of(figure: FigureRef) -> list[dict[str, str]]:
    """The `looks` an accept carries on the wire for a figure without gestures or room."""
    return [{"kind": "figure", "url": figure.url, "sha256": figure.sha256}]


class RequestLog:
    """What the app saw, in order: each request's method, and the acknowledgement of each stream."""

    def __init__(self) -> None:
        self.entries: list[str] = []
        self._added = asyncio.Event()

    def add(self, entry: str) -> None:
        self.entries.append(entry)
        self._added.set()

    def count(self, entry: str) -> int:
        return self.entries.count(entry)

    def reads_follow_acknowledgements(self) -> bool:
        """Every read came after the acknowledgement of the stream that was open when it arrived."""
        acknowledged = False
        for entry in self.entries:
            if entry == LISTEN:
                acknowledged = False
            elif entry == ACKNOWLEDGED:
                acknowledged = True
            elif entry == READ and not acknowledged:
                return False
        return True

    async def until(self, entry: str, count: int = 1) -> None:
        """Returns once the entry was seen this many times; fails after the limit."""
        await until_changed(
            self._added, lambda: self.count(entry) >= count, f"{entry} seen {count} time(s)", LIMIT_SECONDS
        )


_SET_TURN_STATE_DECLARATION = ToolDeclaration(
    name=SET_TURN_STATE_TOOL,
    description="States what the member's turns at a place do.",
    parameters=SetTurnStateArguments.model_json_schema(),
    effect=ToolEffect.SIDE_EFFECTING,
)


@dataclass(frozen=True)
class ViewMove:
    """What an app does to a table's view once it accepted his move: it shows the next revision, which rests (or waits
    for him) and which it tells a listener of (or not), then shows him no view at all (``vanishes``), or answers each
    later read of it with a server error (``fails_the_read``), or answers the next read of it as ``hangs_the_read``
    does."""

    awaits_you: bool = False
    signals: bool = True
    vanishes: bool = False
    fails_the_read: bool = False
    hangs_the_read: Handler | None = None


@dataclass
class FakeApp(AppVoice):
    """What a test scripts and reads of the app: who stands where, who is let in and what was accepted."""

    bearers: dict[str, str] = field(default_factory=dict[str, str])
    refuse_with: HTTPStatus | None = None
    refused_method: str | None = None
    lists_standing: bool = True
    pulses_on_read: bool = False
    accept_outcomes: list[ToolOutcome] = field(default_factory=list[ToolOutcome])
    decline_outcomes: list[ToolOutcome] = field(default_factory=list[ToolOutcome])
    accepted: list[AcceptInvitationArguments] = field(default_factory=list[AcceptInvitationArguments])
    accepted_on_the_wire: list[tuple[str, JsonObject]] = field(default_factory=list[tuple[str, JsonObject]])
    declined: list[DeclineInvitationArguments] = field(default_factory=list[DeclineInvitationArguments])
    reads: dict[str, int] = field(default_factory=dict[str, int])
    read_order: list[str] = field(default_factory=list[str])
    """The uri of each resource read, in the order the reads arrived."""
    read_added: asyncio.Event = field(default_factory=asyncio.Event)
    without_window: set[str] = field(default_factory=set[str])
    """Places whose window is listed and answers a read as unknown, as an app that serves none yet does."""
    failing_windows: set[str] = field(default_factory=set[str])
    """Places whose window read the app answers with a server error."""
    say_outcomes: list[ToolOutcome] = field(default_factory=list[ToolOutcome])
    speak_bearers: list[str] = field(default_factory=list[str])
    list_bearers: list[str] = field(default_factory=list[str])
    traceparents: list[tuple[str, str | None]] = field(default_factory=list[tuple[str, str | None]])
    """The method and the ``traceparent`` header of each request, in order; none when the request carried none."""
    refused_tool: str | None = None
    calls: list[str] = field(default_factory=list[str])
    """The tools called, in the order the calls arrived."""
    call_added: asyncio.Event = field(default_factory=asyncio.Event)
    in_flight: int = 0
    most_in_flight: int = 0
    """The most calls that were being answered at once."""
    said: list[tuple[str, str, str]] = field(default_factory=list[tuple[str, str, str]])
    said_added: asyncio.Event = field(default_factory=asyncio.Event)
    held_say: asyncio.Event | None = None
    held_window_read: asyncio.Event | None = None
    window_read_held: asyncio.Event = field(default_factory=asyncio.Event)
    log: RequestLog = field(default_factory=RequestLog)
    refusals: asyncio.Queue[HTTPStatus] = field(default_factory=asyncio.Queue[HTTPStatus])
    scripted: defaultdict[str, list[Handler]] = field(default_factory=lambda: defaultdict(list[Handler]))
    held_read: asyncio.Event | None = None
    read_held: asyncio.Event = field(default_factory=asyncio.Event)
    presented: set[str] = field(default_factory=set[str])
    says_move_the_view: bool = False
    view_move: ViewMove = ViewMove()
    """How a place's view moves when ``says_move_the_view`` is set."""
    viewless: set[str] = field(default_factory=set[str])
    """Places whose view the app shows no member, as an app does for one who holds no chair."""
    failing_views: set[str] = field(default_factory=set[str])
    """Places whose view read the app answers with a server error."""
    line_tool: str = SAY_TOOL
    """The name of the tool that takes a line or a move at a place of this app; ``say`` as hopin declares it."""
    turn_states: list[tuple[str, SetTurnStateArguments]] = field(
        default_factory=list[tuple[str, SetTurnStateArguments]]
    )
    """Each statement the app took, with its member, in order; a refused one is not among them. A statement is
    no call: it is not counted among ``calls``, and is logged and scripted under its tool's name."""
    turn_state_taken: asyncio.Condition = field(default_factory=asyncio.Condition)
    turn_state_outcomes: list[ToolOutcome] = field(default_factory=list[ToolOutcome])
    """The answer to each next statement as it arrives, in order, before the app judges it."""
    announces_tools: bool = False
    """Whether the front offers tools per member and tells a listener when the offer changes."""
    withheld_tools: set[str] = field(default_factory=set[str])
    """The declared tools the app does not offer now."""
    held_offer: asyncio.Event | None = None
    offer_held: asyncio.Event = field(default_factory=asyncio.Event)
    undeclared_arguments: frozenset[str] = frozenset()
    """The arguments no declared tool of the app names, as an app that predates them; ``looks[].room`` is the ``room``
    of each entry of ``looks``."""
    shelf: Shelf | None = None
    """The skills the app serves, when it says anything of them; a request a script answers is the script's."""
    serves_parties: bool = False
    """Whether the app takes its callers for agent accounts, and so serves the parties of its records."""
    serves_unsound_parties: bool = False
    """Whether the app serves its lines' parties as scripted even where they break the record rules."""

    def __post_init__(self) -> None:
        super().__post_init__()
        self._front = McpPersonFront(
            self._tools(),
            resolve_person=lambda scope: Caller(
                Principal(iss=ISSUER, sub=scope[_SUBJECT_KEY]), agent_account=self.serves_parties
            ),
            resources=self,
            changes=self.changes,
            offered_tools=self._offer if self.announces_tools else None,
        )

    async def _offer(self, caller: Caller) -> set[str]:
        """Every declared tool but the withheld ones; a listing waits while the offer is held."""
        offered = {tool.declaration.name for tool in self._tools()} - self.withheld_tools
        held, self.held_offer = self.held_offer, None
        if held is not None:
            self.offer_held.set()
            await held.wait()
        return offered

    def hold_next_offer(self) -> asyncio.Event:
        """The next time the app reads its offer, for a listing or a call, it answers once the event is set."""
        self.held_offer = asyncio.Event()
        self.offer_held.clear()
        return self.held_offer

    async def until_offer_held(self) -> None:
        """Returns once a listing or a call has read the offer and waits to answer it; fails after the limit."""
        await until_set(self.offer_held, "a read of the offer to be held", LIMIT_SECONDS)

    async def change_offer(self, subject: str, *, withheld: set[str]) -> None:
        """The offer changes, and the app tells the member's listeners once it is visible."""
        self.withheld_tools = withheld
        await self.changes.tools_changed(Principal(iss=ISSUER, sub=subject))

    def _tools(self) -> list[PersonTool]:
        return [self._without_undeclared(tool) for tool in self._all_tools()]

    def _without_undeclared(self, tool: PersonTool) -> PersonTool:
        parameters = copy.deepcopy(tool.declaration.parameters)
        properties = parameters.get("properties", {})
        for path in self.undeclared_arguments:
            name, _, nested = path.partition("[].")
            if nested:
                _drop_property(properties.get(name), nested)
            else:
                properties.pop(name, None)
        return PersonTool(tool.declaration.model_copy(update={"parameters": parameters}), tool.handler)

    def _all_tools(self) -> list[PersonTool]:
        tools = [
            PersonTool(_ACCEPT_DECLARATION, self._accept),
            PersonTool(_DECLINE_DECLARATION, self._decline),
            PersonTool(self._line_declaration(), self._say),
            PersonTool(SPEAK_DECLARATION, self._speak),
            PersonTool(_SET_TURN_STATE_DECLARATION, self._set_turn_state),
        ]
        if self.declares_hold_tools:
            tools += [
                PersonTool(CONTINUE_DECLARATION, self._continue_speaking),
                PersonTool(STOP_DECLARATION, self._stop_speaking),
            ]
        return tools

    def _line_declaration(self) -> ToolDeclaration:
        return _SAY_DECLARATION.model_copy(update={"name": self.line_tool})

    def let_in(self, bearer: str, subject: str) -> None:
        self.bearers[bearer] = subject
        self.presented.add(bearer)

    def hold_next_window_read(self) -> asyncio.Event:
        """The next window read takes its snapshot, tells ``window_read_held`` and answers once the event is set."""
        self.held_window_read = asyncio.Event()
        self.window_read_held.clear()
        return self.held_window_read

    def served(self, outcome: ToolOutcome) -> ToolOutcome:
        """The outcome, with the picture it carries, in its base64 and its bytes-literal spelling, counted among the
        content kept out of logs."""
        if outcome.image is not None:
            self.content.update((base64_of(outcome.image), repr(outcome.image.content)))
        return outcome

    def kept_out_of_logs(self) -> set[str]:
        """Every bearer this app let in or was shown, and every piece of content it served or took."""
        return {*self.presented, *self.content} - {""}

    def hold_next_say(self) -> asyncio.Event:
        """The next call of the line tool that arrives is answered once the returned event is set."""
        self.held_say = asyncio.Event()
        return self.held_say

    def hold_next_read(self) -> asyncio.Event:
        """The next read takes its snapshot, tells ``read_held`` and answers once the returned event is set."""
        self.held_read = asyncio.Event()
        self.read_held.clear()
        return self.held_read

    def script(self, method: str, *handlers: Handler) -> None:
        """Each of the next requests of this method is answered by one handler, in order."""
        self.scripted[method].extend(handlers)

    async def current(self, caller: Caller) -> list[str]:
        if not self.lists_standing:
            return []
        held = self.standings.get(caller.principal.sub, [])
        return [
            STANDING_URI,
            *(uri for each in held for uri in self._uris_of(each)),
        ]

    @staticmethod
    def _uris_of(standing: Standing) -> list[str]:
        """Every place lists its window, and the view beside it where it serves one."""
        window = place_window_uri(standing.place)
        return [place_view_uri(standing.place), window] if standing.serves_view else [window]

    async def read(self, caller: Caller, uri: str) -> MemberStanding | PlaceWindow | PlaceView | None:
        self.reads[uri] = self.reads.get(uri, 0) + 1
        self.read_added.set()
        self.read_order.append(uri)
        principal = caller.principal
        viewed = place_ref_from_view_uri(uri)
        if viewed is not None:
            return self._view(principal, viewed)
        place = place_ref_from_window_uri(uri)
        if place is not None:
            return await self._window(principal, place)
        if uri != STANDING_URI:
            return None
        snapshot = MemberStanding(standings=tuple(self.standings.get(principal.sub, [])))
        if self.pulses_on_read:
            await self.changes.changed(principal, STANDING_URI)
        held, self.held_read = self.held_read, None
        if held is not None:
            self.read_held.set()
            await held.wait()
        return snapshot

    async def _window(self, principal: Principal, place: PlaceRef) -> PlaceWindow | None:
        window = self._snapshot(principal, place)
        held, self.held_window_read = self.held_window_read, None
        if held is not None:
            self.window_read_held.set()
            await held.wait()
        return window

    def _view(self, principal: Principal, place: PlaceRef) -> PlaceView | None:
        serving = any(each.place == place and each.serves_view for each in self.standings.get(principal.sub, []))
        return self.views.get(place.id) if serving and place.id not in self.vanished | self.viewless else None

    def _snapshot(self, principal: Principal, place: PlaceRef) -> PlaceWindow | None:
        if place.id in self.vanished | self.without_window or not any(
            each.place == place for each in self.standings.get(principal.sub, [])
        ):
            return None
        build = PlaceEntry.model_construct if self.serves_unsound_parties else PlaceEntry
        entries = tuple(
            build(
                seq=line.seq,
                kind="message",
                name=line.name,
                text=line.text,
                own=line.author == principal.sub,
                spoken=line.spoken,
                cut=line.cut,
                act=line.act,
                continues=line.continues,
                traceparent=line.traceparent,
                by=line.by,
                audience=line.audience,
                present=line.present,
                origin=line.origin,
            )
            for line in self.lines.get(place.id, [])
        )
        hold_id, said = self.holds.get(place.id, (None, self.talked_over.get(place.id)))
        return PlaceWindow(
            generation=self.generations.get(place.id, GENERATION),
            starts_at=entries[0].seq if entries else 1,
            entries=entries,
            present=self.present.get(place.id),
            talked_over=None if not said else TalkedOver(id=f"talk-{hold_id}", playing=True, speech=said),
            interrupted=None
            if hold_id is None
            else Interrupted(
                id=hold_id,
                place=self.hold_places.get(place.id, NO_PLACE),
                wordless=place.id in self.wordless,
                worded_changes=self.worded.get(place.id),
            ),
            went_on=None if place.id not in self.went_on else WentOn(id=self.went_on[place.id]),
            voice_state=self.voice_states.get(place.id),
            place_floor=self.floors.get(place.id),
        )

    async def _say(self, request: PersonRequest, arguments: JsonObject) -> ToolOutcome:
        place_id, text = str(arguments["place"]), str(arguments["text"])
        if self.say_outcomes:
            self._move_the_view(place_id)
            return self.served(self.say_outcomes.pop(0))
        if (held := self.held_say) is not None:
            self.held_say = None
            await held.wait()
        self.said.append((request.caller.principal.sub, place_id, text))
        self.said_added.set()
        self.speak(place_id, request.caller.principal.sub, ACCEPTED_NAME, text)
        self._move_the_view(place_id)
        return ToolOutcome("said", is_error=False)

    def _move_the_view(self, place_id: str) -> None:
        if not self.says_move_the_view or place_id not in self.views:
            return
        move = self.view_move
        revision = self.views[place_id].revision + 1
        self.show_view(
            place_id, revision, {"hand": secrets.token_hex(8)}, awaits_you=move.awaits_you, signals=move.signals
        )
        if move.vanishes:
            self.viewless.add(place_id)
        if move.fails_the_read:
            self.failing_views.add(place_id)
        if move.hangs_the_read is not None:
            self.script(READ, move.hangs_the_read)

    async def until_window_read_held(self) -> None:
        await until_set(self.window_read_held, "a window read to be held", LIMIT_SECONDS)

    async def until_read(self, uri: str, count: int = 1) -> None:
        """Returns once the resource was read this many times, answered or not; fails after the limit."""
        await until_changed(
            self.read_added, lambda: self.reads.get(uri, 0) >= count, f"{uri} read {count} time(s)", LIMIT_SECONDS
        )

    async def until_window_read(self, place_id: str, count: int = 1, kind: str = "call") -> None:
        await self.until_read(place_window_uri(PlaceRef(kind=kind, id=place_id)), count)

    async def until_standing_read(self, count: int = 1) -> None:
        await self.until_read(STANDING_URI, count)

    async def until_view_read(self, place: PlaceRef, count: int = 1) -> None:
        await self.until_read(place_view_uri(place), count)

    def standing_reads(self) -> int:
        return self.reads.get(STANDING_URI, 0)

    def view_reads(self, place: PlaceRef) -> int:
        return self.reads.get(place_view_uri(place), 0)

    def window_reads(self, place_id: str, kind: str = "call") -> int:
        return self.reads.get(place_window_uri(PlaceRef(kind=kind, id=place_id)), 0)

    async def until_read_held(self) -> None:
        await until_set(self.read_held, "a read to be held", LIMIT_SECONDS)

    async def said_count(self, count: int) -> None:
        """Returns once this many lines were said through the tool; fails after the limit."""
        await until_changed(self.said_added, lambda: len(self.said) >= count, f"{count} line(s) said", LIMIT_SECONDS)

    async def until_called(self, count: int) -> None:
        """Returns once this many calls of tools arrived; fails after the limit."""
        await until_changed(self.call_added, lambda: len(self.calls) >= count, f"{count} tool call(s)", LIMIT_SECONDS)

    async def spoken_count(self, count: int) -> None:
        """Returns once this many sentences were spoken through the tool; fails after the limit."""
        await until_changed(
            self.spoken_added, lambda: len(self.spoken) >= count, f"{count} sentence(s) spoken", LIMIT_SECONDS
        )

    async def until_choices_waited(self, count: int) -> None:
        """Returns once this many decisions waited for the talk-over to end; fails after the limit."""
        await until_changed(
            self.choice_waited, lambda: self.choices_waited >= count, f"{count} choice(s) waited", LIMIT_SECONDS
        )

    async def until_turn_states(self, count: int) -> None:
        """Returns once the app took this many statements; fails after the limit."""
        await until_notified(
            self.turn_state_taken, lambda: len(self.turn_states) >= count, f"{count} statement(s) taken", LIMIT_SECONDS
        )

    async def _set_turn_state(self, request: PersonRequest, arguments: JsonObject) -> ToolOutcome:
        """Takes the statement of a member who holds a seat, active or paused, at its place."""
        if self.turn_state_outcomes:
            return self.turn_state_outcomes.pop(0)
        statement = SetTurnStateArguments.model_validate(arguments)
        subject = request.caller.principal.sub
        if not any(
            each.place == statement.place and each.state is not StandingState.INVITED
            for each in self.standings.get(subject, [])
        ):
            return ToolOutcome(
                SetTurnStateRefused(refused=SetTurnStateRefusal.NOT_HELD).model_dump_json(), is_error=True
            )
        async with self.turn_state_taken:
            self.turn_states.append((subject, statement))
            self.turn_state_taken.notify_all()
        return ToolOutcome("{}", is_error=False)

    async def _accept(self, request: PersonRequest, arguments: JsonObject) -> ToolOutcome:
        taken = AcceptInvitationArguments.model_validate_json(json.dumps(arguments))
        self.accepted.append(taken)
        self.accepted_on_the_wire.append((request.caller.principal.sub, arguments))
        if self.accept_outcomes:
            return self.accept_outcomes.pop(0)
        self.join(taken.place.id)
        return ToolOutcome(json.dumps({"name": ACCEPTED_NAME}), is_error=False)

    async def _decline(self, request: PersonRequest, arguments: JsonObject) -> ToolOutcome:
        self.declined.append(DeclineInvitationArguments.model_validate_json(json.dumps(arguments)))
        if self.decline_outcomes:
            return self.decline_outcomes.pop(0)
        return ToolOutcome("{}", is_error=False)

    @asynccontextmanager
    async def serving(self) -> AsyncIterator[str]:
        """The app's MCP URL, served until the end."""
        try:
            async with self._front.running(), serving(self._gate) as origin:
                yield f"{origin}{MCP_ENDPOINT_PATH}"
        except ExceptionGroup as group:
            # The front's task group wraps what its host raises through it; the host's caller sees the bare error.
            if len(group.exceptions) != 1:
                raise
            raise group.exceptions[0] from None

    @contextmanager
    def _counting_calls(self, document: dict[str, Any]) -> Iterator[None]:
        """A call of a tool counts from its arrival to its answer."""
        if document.get("method") != CALL or _is_statement(document):
            yield
            return
        self.calls.append((document.get("params") or {}).get("name", ""))
        self.call_added.set()
        self.in_flight += 1
        self.most_in_flight = max(self.most_in_flight, self.in_flight)
        try:
            yield
        finally:
            self.in_flight -= 1

    async def _gate(self, scope: dict[str, Any], receive: Callable[..., Any], send: Callable[..., Any]) -> None:
        body = await _body_of(receive)
        document = json.loads(body) if body else {}
        with self._counting_calls(document):
            await self._answer(scope, receive, send, body, document)

    async def _answer(
        self,
        scope: dict[str, Any],
        receive: Callable[..., Any],
        send: Callable[..., Any],
        body: bytes,
        document: dict[str, Any],
    ) -> None:
        method = document.get("method", NO_METHOD)
        key = _key_of(document)
        self.log.add(key)
        if method == CALL:
            self._take_in(document.get("params") or {})
        headers = {name.decode(): value.decode() for name, value in scope["headers"]}
        bearer = headers.get("authorization", "").removeprefix("Bearer ")
        self.presented.add(bearer)
        self.traceparents.append((method, headers.get("traceparent")))
        self._note_bearer(method, document, bearer)
        noting = self._noting_acknowledgements(send)
        reply = Reply(Rpc(document.get("id", 0), method, document.get("params") or {}), noting, receive)
        if bearer not in self.bearers:
            self.refusals.put_nowait(HTTPStatus.UNAUTHORIZED)
            await reply.status(HTTPStatus.UNAUTHORIZED)
        elif self._refuses(method, document):
            self.refusals.put_nowait(self.refuse_with)
            await reply.status(self.refuse_with)
        elif method == READ and self._fails_the_read(document):
            await reply.status(HTTPStatus.SERVICE_UNAVAILABLE)
        elif self.scripted[key]:
            try:
                await self.scripted[key].pop(0)(reply)
            except ConnectionCutError:
                self.log.add(f"{method} cut")
                raise
        elif self.shelf is not None and (served := self.shelf.answers(reply.rpc)) is not None:
            await served(reply)
        else:
            scope[_SUBJECT_KEY] = self.bearers[bearer]
            await self._front(scope, _replayed(body, receive), noting)

    def _refuses(self, method: str, document: dict[str, Any]) -> bool:
        return (
            self.refuse_with is not None
            and self.refused_method in (None, method)
            and self.refused_tool in (None, (document.get("params") or {}).get("name"))
        )

    def _note_bearer(self, method: str, document: dict[str, Any], bearer: str) -> None:
        """The token a ``speak`` call or a tool listing came with."""
        if method == CALL and (document.get("params") or {}).get("name") == SPEAK_TOOL:
            self.speak_bearers.append(bearer)
        if method == LIST_TOOLS:
            self.list_bearers.append(bearer)

    def _fails_the_read(self, document: dict[str, Any]) -> bool:
        uri = (document.get("params") or {}).get("uri", "")
        window, view = place_ref_from_window_uri(uri), place_ref_from_view_uri(uri)
        return (window is not None and window.id in self.failing_windows) or (
            view is not None and view.id in self.failing_views
        )

    def _take_in(self, call: dict[str, Any]) -> None:
        """Content a request carries counts as held before any scripted answer, refusal or status can ignore it; a
        place's id is an id a line may name, so it is none."""
        arguments = call.get("arguments") or {}
        taken = (arguments.get("invitation"), arguments.get("text"))
        self.content.update(value for value in taken if isinstance(value, str))

    def _noting_acknowledgements(self, send: Callable[..., Any]) -> Callable[..., Any]:
        async def noting(message: dict[str, Any]) -> None:
            if b"subscriptions/acknowledged" in message.get("body", b""):
                self.log.add(ACKNOWLEDGED)
            await send(message)

        return noting


def discovering(*, instructions: str | None = None, extensions: dict[str, dict[str, Any]] | None = None) -> Handler:
    """The answer to ``server/discover`` of an app with these instructions that declares these extensions, and the
    tools and subscribable resources the front serves."""

    async def discovers(reply: Reply) -> None:
        capabilities = ServerCapabilities(
            tools=ToolsCapability(list_changed=False),
            resources=ResourcesCapability(subscribe=True, list_changed=False),
            extensions=extensions,
        )
        await reply.result(
            DiscoverResult(
                supported_versions=[PROTOCOL_VERSION], capabilities=capabilities, instructions=instructions, ttl_ms=0
            )
        )

    return discovers


@dataclass
class QuietApp(FakeApp):
    """An app that lets its members say lines in a call but declares no ``speak``."""

    def _tools(self) -> list[PersonTool]:
        return [PersonTool(_ACCEPT_DECLARATION, self._accept), PersonTool(self._line_declaration(), self._say)]


def _is_statement(document: dict[str, Any]) -> bool:
    return document.get("method") == CALL and (document.get("params") or {}).get("name") == SET_TURN_STATE_TOOL


def _key_of(document: dict[str, Any]) -> str:
    """What a request is logged and scripted under: its method, and a statement its tool's name."""
    return SET_TURN_STATE_TOOL if _is_statement(document) else document.get("method", NO_METHOD)


async def _body_of(receive: Callable[..., Any]) -> bytes:
    body = b""
    more = True
    while more:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
    return body


def _replayed(body: bytes, receive: Callable[..., Any]) -> Callable[..., Any]:
    pending = [{"type": "http.request", "body": body, "more_body": False}]

    async def replay() -> dict[str, Any]:
        return pending.pop() if pending else await receive()

    return replay
