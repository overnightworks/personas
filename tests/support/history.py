"""What the tests of the history share: the places, the lines and the message a turn is told, as the gateway saw it."""

from __future__ import annotations

import secrets
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial

from agents.floor import HoldEnding
from agents.member import PlaceRef, PlaceView, SetTurnStateArguments, Spoken, Standing, StandingState
from agents.skills import Skill, SkillIdentity, SkillLoad
from agents.tools import ToolDeclaration

from personas.decision import accepts_for
from personas.entries import (
    ActDone,
    Answered,
    Entry,
    History,
    HistoryDelta,
    HoldAnswer,
    HoldDecisionSent,
    KeptLine,
    LookupMade,
    SaidAloud,
    SkillRead,
    ToolsLoaded,
    TurnStateStated,
    ViewSeen,
    Visit,
)
from personas.present import EMPTY_PRESENT, Present, taken_into
from personas.recall import Hit, lookup_result
from tests.support.standings import APP, invited

TABLE = PlaceRef(kind="table", id="table-1")
OTHER_TABLE = PlaceRef(kind="table", id="table-2")
OTHER_CALL_ID = "room-9"
SPEAKER = "Ada"
REMARK = "Play the jack."


AT = "2026-11-10T08:16:40Z"
"""When an entry is read or done while a test's clock stands where it starts."""


def after_start(seconds: int) -> str:
    """When an entry is read or done this many seconds after a test's clock starts."""
    return (datetime.fromisoformat(AT) + timedelta(seconds=seconds)).strftime("%Y-%m-%dT%H:%M:%SZ")


def bounded_history(config, history_bytes: int):
    """The configuration with a history that holds this many bytes and keeps all of them in a step."""
    return replace(config, history_bytes=history_bytes, history_keep_bytes=history_bytes)


def a_state() -> dict[str, str]:
    return {"hand": secrets.token_hex(8)}


STATE_BYTES = len('{"hand":"0123456789abcdef"}')
"""The size of every state ``waits`` shows, as a history counts it."""


def told_line_bytes(text: str, *, seq: int = 1, name: str = SPEAKER, own: bool = False, spoken: bool = False) -> int:
    """The bytes a line counts in the history's bound: its array without app, place and age, its text as given, with no
    further escape."""
    marks = ",".join(f'"{mark}":true' for mark, held in (("own", own), ("spoken", spoken)) if held)
    told = f'["line",{seq},"{name}","message","{text}"' + (f",{{{marks}}}]" if marks else "]")
    return len(told.encode())


def wait_reasons(entry_log) -> list[object]:
    """What each turn's wait names as having kept it waiting, in the order the turns started."""
    return [line["wait_reason"] for line in entry_log.events("turn_wait.ended")]


def turn_order(runner) -> list[tuple[int, str]]:
    """Each turn in the order it was asked of the model: the index of its app and why it ran."""
    apps = [each.mcp_url for each in runner.config.apps]
    return [(apps.index(each.room["woke"]["app"]), each.room["woke"]["why"]) for each in runner.gateway.turns()]


def url_of(runner, number: int) -> str:
    return runner.config.apps[number].mcp_url


def entries_at(runner, kind: type, number: int):
    """The entries of this kind his history holds for the app that stands at this place in the configuration."""
    return [
        each for each in runner.histories.entries() if isinstance(each, kind) and each.app == url_of(runner, number)
    ]


def entry(
    app_url: str,
    place_id: str,
    text: str,
    *,
    seq: int = 1,
    at: str = AT,
    name: str = SPEAKER,
    own: bool = False,
    spoken: bool = False,
    place_kind: str = "call",
    act: bool = False,
) -> dict[str, object]:
    told: dict[str, object] = {
        "entry": "line",
        "app": app_url,
        "place": {"kind": place_kind, "id": place_id},
        "at": at,
        "seq": seq,
        "name": name,
        "kind": "message",
        "text": text,
        "own": own,
        "spoken": spoken,
    }
    return told | {"act": True} if act else told


def view_entry(
    app_url: str,
    state: dict[str, str],
    *,
    revision: int,
    awaits_you: bool = True,
    at: str = AT,
) -> dict[str, object]:
    return {
        "entry": "view",
        "app": app_url,
        "place": {"kind": TABLE.kind, "id": TABLE.id},
        "at": at,
        "revision": revision,
        "awaits_you": awaits_you,
        "state": state,
    }


def answered(text: str, *, is_error: bool = False, image: bool = False) -> dict[str, object]:
    told: dict[str, object] = {"answered": True, "is_error": is_error, "text": text}
    return told | {"image": True} if image else told


def unanswered(code: str) -> dict[str, object]:
    return {"answered": False, "code": code}


def act_entry(
    app_url: str, tool: str, arguments: dict[str, object], outcome: dict[str, object], *, at: str = AT
) -> dict[str, object]:
    return {"entry": "act", "app": app_url, "at": at, "tool": tool, "arguments": arguments, "outcome": outcome}


def woke_at_table(app_url: str, revision: int, *, missed: bool = False) -> dict[str, object]:
    woke = {"why": "view", "app": app_url, "place": {"kind": TABLE.kind, "id": TABLE.id}, "revision": revision}
    return woke | {"missed": True} if missed else woke


def woke_at_lines(app_url: str, place_id: str, seqs: list[int], *, missed: bool = False) -> dict[str, object]:
    return {"why": "lines", "app": app_url, "place": {"kind": "call", "id": place_id}, "missed": missed, "seqs": seqs}


def turns_woken_by(runner, why: str):
    return runner.gateway.turns(why)


def view_turns(runner):
    return turns_woken_by(runner, "view")


def written_turns(runner):
    return turns_woken_by(runner, "lines")


def histories(runner) -> list[object]:
    return [opening.room["history"] for opening in view_turns(runner)]


def history_of(entries: list[dict[str, object]], *, older_dropped: bool = False) -> dict[str, object]:
    return {"older_dropped": older_dropped, "entries": entries}


LATER = datetime(2026, 11, 10, 18, 0, tzinfo=UTC)


ONCE_DROPPED = History((), left_out=1, heard=0)
"""A history whose bound dropped one entry and that holds none."""


MORNING = Visit(APP, PlaceRef(kind="call", id="room-7"), "morning")


NOON = Visit(APP, PlaceRef(kind="call", id="room-8"), "noon")


ROOMY_BYTES = 10_000


EMPTY_HISTORY = EMPTY_PRESENT.history


def history_holding(entries):
    """The history that took in these entries in order, with a bound none of them reaches."""
    return taken_into(EMPTY_PRESENT, entries, ROOMY_BYTES, ROOMY_BYTES).history


def a_view(revision: int, *, awaits_you: bool = True) -> PlaceView:
    return PlaceView(revision=revision, awaits_you=awaits_you, state={"hand": secrets.token_hex(4)})


accepts_here = partial(accepts_for, app=APP)


def a_view_taken_in(generation: str | None) -> ViewSeen:
    return ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={}), LATER, generation=generation)


def a_view_seen(revision: int, *, size: int | None = None) -> ViewSeen:
    state = {"hand": "x" * size} if size is not None else {"hand": secrets.token_hex(4)}
    return ViewSeen(APP, TABLE, PlaceView(revision=revision, awaits_you=False, state=state), LATER)


def said(
    seq: int, text: str, *, name: str = "Bo", visit: Visit = MORNING, spoken: bool = False, act: bool = False
) -> KeptLine:
    return KeptLine(visit, seq, LATER, name, "message", text, own=False, spoken=spoken, cut=False, act=act)


def an_act(*, arguments=None, outcome=None, tool="say", app=APP, room=None, at=LATER - timedelta(seconds=9)) -> ActDone:
    return ActDone(
        app,
        tool,
        {"text": "hi"} if arguments is None else arguments,
        outcome or Answered("posted", is_error=False),
        at,
        room,
    )


def a_statement(*, thinking=True, outcome=None, app=APP, place=TABLE, at=LATER - timedelta(seconds=9)):
    """A ``set_turn_state`` stated for him, by default one that says a turn is running and that the app took."""
    return TurnStateStated(app, SetTurnStateArguments(place=place, thinking=thinking), outcome, at)


def a_hold_decision(
    *, ending=HoldEnding.CONTINUED, outcome=HoldAnswer.DECIDED, line=None, style=None, place=TABLE, app=APP
) -> HoldDecisionSent:
    """A decision of a hold sent for him, by default a continue that the app took, with no line and no told changes."""
    return HoldDecisionSent(app, place, "hold-1", ending, None, outcome, LATER - timedelta(seconds=9), line, style)


def hits_found(found) -> tuple[Hit, ...]:
    """The hits of a search that found the entries, the row id of each its position from one."""
    return tuple(Hit(row, entry) for row, entry in enumerate(found, start=1))


def result_of_lookup(found, result_bytes: int):
    """The result of a lookup that found the entries."""
    return lookup_result(hits_found(found), result_bytes)


def a_lookup(*, text="red fox", hits=(3, 5), refusal=None, place=TABLE, app=APP, **asked) -> LookupMade:
    """A lookup of his, by default one for words whose result showed two hits; ``asked`` gives the person and the
    range."""
    return LookupMade(app, place, LATER - timedelta(seconds=9), text, hits, refusal, **asked)


def history_gained(delta: HistoryDelta) -> tuple[Entry, ...]:
    """The entries the delta hands the record that its history holds: those from ``left_out`` on."""
    return delta.kept[max(delta.left_out - delta.kept_first, 0) :]


def a_sentence(*, text="Guten Tag.", outcome=None, generation=None, at=LATER - timedelta(seconds=9)) -> SaidAloud:
    return SaidAloud(
        APP, MORNING.place, text, Spoken(spoken=True) if outcome is None else outcome, at, generation=generation
    )


def message_texts(messages) -> list[str]:
    """The texts of messages that hold no round."""
    return [each.text for each in messages]


def a_skill_read(
    *, name="greeting", body="Greet people by name.", call_id="call-body", at=LATER - timedelta(seconds=9), app=APP
) -> SkillRead:
    return SkillRead(app, name, f"skill://{name}/SKILL.md", body, at, call_id)


def a_skill_of(name: str, *tools: str) -> Skill:
    """A skill of this name that names these tools."""
    identity = SkillIdentity(server=name, uri=f"skill://{name}/SKILL.md")
    return Skill(identity=identity, name=name, description="Does things.", body="", tools=tools, load=SkillLoad.AT_JOIN)


def a_declaration(name: str) -> ToolDeclaration:
    """A tool of this name that takes no arguments."""
    return ToolDeclaration(name=name, description=name, parameters={"type": "object"})


def a_tools_load(
    *, tools=("say", "play"), at=LATER - timedelta(seconds=9), app=APP, skill="greeting", call_id="call-load"
) -> ToolsLoaded:
    return ToolsLoaded(app, skill, tools, at, call_id)


def a_marked_present() -> tuple[str, Present]:
    """A marker, and a present whose history holds a view state, an act and a line that each carry it."""
    marker = secrets.token_hex(8)
    view = ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={"hand": marker}), LATER)
    act = ActDone(APP, "say", {"text": marker}, Answered(marker, is_error=False), LATER)
    line = KeptLine(MORNING, 1, LATER, marker, "message", marker, own=False, spoken=False, cut=False, act=False)
    return marker, taken_into(EMPTY_PRESENT, (line, view, act), ROOMY_BYTES, ROOMY_BYTES)


def serving(place: PlaceRef = TABLE, *, state: StandingState = StandingState.ACTIVE) -> Standing:
    if state is StandingState.INVITED:
        return invited(place.id, "inv-3", kind=place.kind, serves_view=True)
    return Standing(place=place, state=state, serves_view=True)
