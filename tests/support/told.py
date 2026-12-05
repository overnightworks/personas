"""The one reader of a told entry: it names the fields of the array form from the production tuples and gives each
entry as an object with its app, place and time resolved from the message's frame."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from personas.entries import ENTRY_FIELDS, EntryKind, told_time

if TYPE_CHECKING:
    from agents.tools import JsonObject


def _time_of(text: str) -> datetime:
    return datetime.strptime(text, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=UTC)


def read_entry(told: list[object], frame: JsonObject | None = None) -> JsonObject:
    """The entry as an object: ``entry``, its fields by name, its marks as booleans, and ``app``, ``at`` and, unless it
    is a call, ``place``, from the object of the entry or from the ``frame`` (the message's ``at`` and ``woke``)."""
    kind = EntryKind(told[0])
    fields = ENTRY_FIELDS[kind]
    facts: JsonObject = dict(zip(fields, told[1 : 1 + len(fields)], strict=True))
    marks: JsonObject = told[1 + len(fields)] if len(told) > 1 + len(fields) else {}
    read: JsonObject = {"entry": kind.value, "app": marks.get("app", frame["woke"]["app"] if frame else None)}
    if "at" in marks:
        read["at"] = marks["at"]
    else:
        read["at"] = told_time(_time_of(frame["at"]) - timedelta(seconds=marks.get("ago", 0)))
    if kind is not EntryKind.ACT:
        read["place"] = marks.get("place", frame["woke"]["place"] if frame else None)
    read |= {name: value for name, value in facts.items() if name != "text" or kind is not EntryKind.ACT}
    if kind is EntryKind.LINE:
        read |= {"own": marks.get("own", False), "spoken": marks.get("spoken", False)}
        read |= {mark: True for mark in ("cut", "act") if mark in marks}
    elif kind is EntryKind.ACT:
        read |= {"outcome": _act_outcome(facts["text"], marks)}
    elif kind is EntryKind.SPEECH:
        read |= {"outcome": _speech_outcome(marks)}
    return read


def _act_outcome(text: object, marks: JsonObject) -> JsonObject:
    if "code" in marks:
        return {"answered": False, "code": marks["code"]}
    outcome: JsonObject = {"answered": True, "is_error": marks.get("is_error", False), "text": text}
    return outcome | {"image": True} if marks.get("image") else outcome


def _speech_outcome(marks: JsonObject) -> JsonObject:
    if "code" in marks:
        return {"answered": False, "code": marks["code"]}
    return {"answered": True} | {key: marks[key] for key in ("written", "refused") if key in marks}


def read_entries(told: list[list[object]], frame: JsonObject | None = None) -> list[JsonObject]:
    """The entries of a message, a held call's arrivals or a lookup's result."""
    return [read_entry(each, frame) for each in told]


def read_message(message: JsonObject) -> JsonObject:
    """The message with its ``entries`` read, under its own frame where it names what woke him."""
    if "entries" not in message:
        return message
    frame = message if "woke" in message else None
    return {**message, "entries": read_entries(message["entries"], frame)}


def read_result(text: str) -> JsonObject:
    """A held call's result or a lookup's result as parsed, with the entries it tells read: each is told whole."""
    result = json.loads(text)
    if "entries" in result:
        return result | {"entries": read_entries(result["entries"])}
    if "arrived" in result:
        return result | {"arrived": result["arrived"] | {"entries": read_entries(result["arrived"]["entries"])}}
    return result


def marks_of(told: list[object]) -> JsonObject:
    """The object that ends a told entry, none when it has none."""
    fields = ENTRY_FIELDS[EntryKind(told[0])]
    return told[1 + len(fields)] if len(told) > 1 + len(fields) else {}
