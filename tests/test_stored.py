"""The forms the store keeps what an agent took in, did and said in: every kind of entry as JSON, his answered turns,
and the rows of the record and of its untold lines."""

from __future__ import annotations

import json
import secrets
from dataclasses import replace
from datetime import timedelta, timezone

import pytest
from agents.member import (
    PartyKind,
    PlaceView,
    SpeakRefusal,
    Written,
)

from personas.entries import (
    Answered,
    KeptLine,
    Lines,
    Room,
    Stamp,
    TurnTold,
    Unanswered,
    ViewSeen,
    Waiting,
    WindowRead,
    entry_size,
    is_told,
    taken_lines,
    told_entry,
    view_taken,
)
from personas.speech import Sentence, SpeechRecord
from personas.stored import (
    ARGUMENTS_PATH,
    KIND_OF_ENTRY,
    KIND_OF_UNTOLD,
    NAME_PATH,
    OUTCOME_TEXT_PATH,
    SEQ_PATH,
    TEXT_PATH,
    TOOL_PATH,
    VIEW_STATE_PATH,
    entry_from_stored,
    entry_restored,
    history_first,
    record_rows,
    stored_entry,
    stored_turn,
    turn_from_stored,
    untold_line_rows,
    untold_lines,
    untold_rows,
)
from tests.support.history import (
    LATER,
    MORNING,
    NOON,
    TABLE,
    a_hold_decision,
    a_lookup,
    a_sentence,
    a_skill_read,
    a_statement,
    a_tools_load,
    a_view_seen,
    a_view_taken_in,
    an_act,
    said,
)
from tests.support.standings import APP, line, party, window_of


@pytest.mark.parametrize(
    ("entry", "path"),
    [
        (said(1, "spoken"), TEXT_PATH),
        (a_sentence(), TEXT_PATH),
        (a_view_taken_in(None), VIEW_STATE_PATH),
        (an_act(), TOOL_PATH),
        (an_act(), ARGUMENTS_PATH),
        (an_act(outcome=Answered("seen", is_error=False)), OUTCOME_TEXT_PATH),
        (said(1, "spoken"), SEQ_PATH),
        (said(1, "spoken"), NAME_PATH),
    ],
    ids=["line text", "sentence text", "view state", "tool", "arguments", "outcome text", "line seq", "line name"],
)
def test_a_path_a_lookup_reads_names_a_field_the_stored_form_of_its_kind_writes(entry, path) -> None:
    stored = stored_entry(entry)
    for key in path:
        assert isinstance(stored, dict)
        assert key in stored
        stored = stored[key]


@pytest.mark.parametrize(
    "entry",
    [
        KeptLine(MORNING, 2**70, LATER, "Ada", "message", "a\x00b \ud800", own=False, spoken=True, cut=True, act=True),
        said(1, "plain"),
        ViewSeen(
            APP,
            TABLE,
            PlaceView(revision=3, awaits_you=False, state={"z": 1.5, "a": [1, None, "x"]}, traceparent=None),
            LATER.astimezone(timezone(timedelta(hours=2))),
        ),
        an_act(arguments={"z": 0.1, "a": {"b": [True]}}, outcome=Answered("seen", is_error=True, image_shown=True)),
        an_act(outcome=Unanswered("cancelled")),
        ViewSeen(APP, TABLE, PlaceView(revision=3, awaits_you=True, state={}), LATER, generation="morning"),
        an_act(app="https://other.test/mcp", room=Room(APP, MORNING.place, "morning")),
        an_act(room=Room(APP, MORNING.place, None)),
        a_sentence(),
        a_sentence(generation="morning"),
        a_sentence(outcome=Written(written=True)),
        a_sentence(outcome=SpeakRefusal.HELD),
        a_sentence(outcome=Unanswered("network")),
        a_skill_read(),
        a_tools_load(),
    ],
    ids=[
        "line with every mark",
        "plain line",
        "view",
        "act answered",
        "act unanswered",
        "view with a visit",
        "act to another app with its room and visit",
        "act with a room and no visit",
        "sentence spoken",
        "sentence with a visit",
        "sentence written",
        "sentence refused",
        "sentence unanswered",
        "skill read",
        "tools loaded",
    ],
)
def test_every_entry_kind_comes_back_from_its_stored_json_as_it_went_in(entry):
    stored = json.dumps(stored_entry(entry))

    back = entry_from_stored(json.loads(stored))

    assert back == entry
    assert json.dumps(stored_entry(back)) == stored
    if is_told(entry):
        assert json.dumps(told_entry(back)) == json.dumps(told_entry(entry))


@pytest.mark.parametrize("kind", ["view", "act", "sentence"])
def test_an_entry_stored_without_its_room_or_visit_loads_with_none_and_is_told_and_sized_as_one_with_them(kind):
    kept = {
        "view": ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={}), LATER, generation="morning"),
        "act": an_act(room=Room(APP, MORNING.place, "morning")),
        "sentence": a_sentence(generation="morning"),
    }[kind]
    stored = stored_entry(kept)
    for key in ("room", "generation"):
        stored.pop(key, None)

    loaded = entry_from_stored(stored)

    assert getattr(loaded, "room", None) is None
    assert getattr(loaded, "generation", None) is None
    if is_told(kept):
        assert json.dumps(told_entry(kept)) == json.dumps(told_entry(loaded))
    assert entry_size(kept) == entry_size(loaded)


@pytest.mark.parametrize(
    "turn",
    [
        TurnTold(LATER, APP, NOON.place, Lines("noon", frozenset({1, 2**65}), missed=True, traceparent="tp"), True, 7),
        TurnTold(LATER, APP, TABLE, Waiting(4), aloud=False, through=0),
        TurnTold(LATER, APP, TABLE, Waiting(4), aloud=False, through=0, listeners=(party("ada"), party("bo"))),
        TurnTold(LATER, APP, TABLE, Waiting(4), aloud=False, through=0, listeners=()),
    ],
    ids=["for lines", "at a view", "with listeners", "with an empty circle"],
)
def test_an_answered_turn_comes_back_from_its_stored_json_and_its_listeners_as_it_went_in(turn):
    stored = json.dumps(stored_turn(turn))

    back = turn_from_stored(json.loads(stored), turn.listeners)

    assert back == turn


def test_the_stored_json_of_a_turn_names_no_listener_and_a_json_without_the_key_loads_with_those_it_is_given():
    marker = secrets.token_hex(8)
    turn = TurnTold(LATER, APP, TABLE, Waiting(4), aloud=False, through=0, listeners=(party(marker),))

    stored = stored_turn(turn)

    assert marker not in json.dumps(stored)
    del stored["listeners"]
    assert turn_from_stored(stored, None) == replace(turn, listeners=None)
    assert turn_from_stored(stored, turn.listeners) == turn


@pytest.mark.parametrize(
    "stored",
    [stored_entry(said(1, "plain")) | {"entry": "dream"}, None, ["plain"], "plain"],
    ids=["unknown kind", "null", "array", "string"],
)
def test_a_stored_value_that_names_no_kind_of_entry_is_refused(stored):
    with pytest.raises(ValueError, match="no kind of entry"):
        entry_from_stored(stored)


@pytest.mark.parametrize(
    ("entry", "own", "speaker"),
    [
        (replace(said(1, "mine"), own=True), True, None),
        (said(1, "yours", name="Bo"), False, "Bo"),
        (a_view_taken_in("morning"), False, None),
        (an_act(), True, None),
        (a_sentence(), True, None),
    ],
    ids=["his own line", "another's line", "view", "call", "sentence"],
)
def test_a_record_row_says_who_said_or_did_the_entry_and_names_only_another_line_speaker(entry, own, speaker):
    (row,) = record_rows(7, (entry,))

    assert (row.own, row.speaker) == (own, speaker)


@pytest.mark.parametrize(
    ("entry", "kind", "at", "place"),
    [
        (said(1, "hello"), "line", LATER, MORNING.place),
        (a_view_taken_in("morning"), "view", LATER, TABLE),
        (an_act(room=Room(APP, TABLE, "morning")), "act", LATER - timedelta(seconds=9), TABLE),
        (a_sentence(generation="morning"), "speech", LATER - timedelta(seconds=9), MORNING.place),
    ],
    ids=["line", "view", "call", "sentence"],
)
def test_a_record_row_holds_the_entry_its_kind_its_time_and_the_room_it_was_taken_in(entry, kind, at, place):
    (row,) = record_rows(7, (entry,))

    assert (row.ordinal, row.kind, row.at, row.entry) == (7, kind, at, stored_entry(entry))
    assert (row.app, row.place) == (APP, place)


@pytest.mark.parametrize(
    ("entry", "room"),
    [
        (an_act(app="https://target.test/mcp"), ("https://target.test/mcp", None, None)),
        (
            an_act(app="https://target.test/mcp", room=Room(APP, TABLE, "morning")),
            (APP, TABLE, "morning"),
        ),
    ],
    ids=[
        "a call a release before the room took: its target app and no place or visit",
        "a call made in a room: that room",
    ],
)
def test_a_record_row_of_a_call_has_the_room_it_was_made_in_else_its_target_app(entry, room):
    (row,) = record_rows(0, (entry,))

    kept_room = (row.app, row.place, row.generation)
    assert kept_room == room


def test_the_record_keeps_a_row_of_every_entry_at_the_ordinal_the_entry_has_in_the_history():
    entries = (said(1, "a"), a_skill_read(), an_act(), a_tools_load(), a_sentence())

    rows = record_rows(10, entries)

    assert [(row.ordinal, row.kind) for row in rows] == [
        (10, "line"),
        (11, "skill"),
        (12, "act"),
        (13, "load"),
        (14, "speech"),
    ]


@pytest.mark.parametrize(
    "entry_of",
    [
        lambda stamp, derived_from: replace(a_skill_read(), stamp=stamp, derived_from=derived_from),
        lambda stamp, derived_from: replace(a_tools_load(), stamp=stamp, derived_from=derived_from),
    ],
    ids=["a skill read", "a tools load"],
)
def test_a_record_row_of_a_skill_or_a_load_is_his_own_in_its_app_with_no_place_and_names_the_stamp_only_in_columns(
    entry_of,
):
    secret = secrets.token_hex(8)
    who = party(secret)
    entry = entry_of(Stamp(who, (who,), (who,), who), (who.principal,))

    (row,) = record_rows(3, (entry,))

    assert (row.app, row.place, row.generation, row.own, row.speaker) == (APP, None, None, True, None)
    assert (row.stamp, row.derived_from) == (entry.stamp, entry.derived_from)
    assert secret not in json.dumps(row.entry)
    assert entry_from_stored(row.entry) == entry_of(Stamp(), None)


@pytest.mark.parametrize(
    ("taken", "held", "untold"),
    [
        ([], [], [1, 2, 3]),
        ([1, 2, 3], [], []),
        ([2], [], [1, 3]),
        ([], [2], [1, 3]),
        ([1], [3], [2]),
    ],
    ids=[
        "a read that took nothing, as after a pause or a restart: every kept line",
        "a read that took every line: none",
        "a read that took some: the others",
        "the lines the record holds are left out",
        "those the read took and those the record holds are both left out",
    ],
)
def test_the_untold_lines_are_those_the_read_did_not_take_and_the_record_does_not_hold(taken, held, untold):
    window = window_of(line(1, "a"), line(2, "b"), line(3, "c"), generation="morning")
    read = WindowRead("agent", APP, MORNING.place, window, LATER, frozenset(taken))

    lines = untold_lines(read, window.entries, frozenset(held))

    assert [kept.seq for kept in lines] == untold


def test_an_untold_row_is_the_row_a_told_line_of_the_same_read_would_be_with_no_ordinal():
    """The record has one shape for a line, told or not."""
    said_by_ada = line(4, "hello", by=party("ada"))
    read = WindowRead("agent", APP, MORNING.place, window_of(said_by_ada, generation="morning"), LATER)

    (untold,) = untold_line_rows(read, MORNING.generation, read.window.entries)
    (told,) = record_rows(0, taken_lines(MORNING, (said_by_ada,), LATER))

    assert untold == replace(told, ordinal=None)


def a_stamp(secret: str) -> Stamp:
    """A stamp that names the same account in each of its four fields, under the one subject."""
    who = party(secret)
    return Stamp(who, (who,), (who,), party(secret, PartyKind.AGENT))


def a_view_of(secret: str) -> PlaceView:
    return PlaceView(revision=1, awaits_you=True, state={}, audience=(party(secret),))


@pytest.mark.parametrize(
    "row_of",
    [
        lambda stamp: record_rows(0, (replace(an_act(), stamp=stamp),))[0],
        lambda stamp: record_rows(0, (replace(a_sentence(), stamp=stamp),))[0],
        lambda stamp: untold_rows(0, (replace(a_statement(), stamp=stamp),))[0],
        lambda stamp: untold_rows(0, (replace(a_hold_decision(), stamp=stamp),))[0],
        lambda stamp: untold_rows(0, (replace(a_lookup(), stamp=stamp),))[0],
    ],
    ids=["a call", "a sentence", "a turn state", "a hold decision", "a lookup"],
)
def test_a_record_row_of_an_act_of_his_carries_its_stamp_and_its_entry_names_no_account(row_of):
    secret = secrets.token_hex(8)

    row = row_of(a_stamp(secret))

    assert row.stamp == a_stamp(secret)
    assert row.principals() == a_stamp(secret).principals()
    assert secret not in json.dumps(row.entry)


def test_a_record_row_carries_the_stamp_of_its_entry_and_its_entry_names_no_account():
    secret = secrets.token_hex(8)
    stamped = replace(said(1, "hello"), stamp=a_stamp(secret))
    seen = view_taken(ViewSeen(APP, TABLE, a_view_of(secret), LATER), "morning", (party(secret),))

    rows = record_rows(0, (stamped, seen))

    assert [row.stamp for row in rows] == [stamped.stamp, seen.stamp]
    assert all(secret not in json.dumps(row.entry) for row in rows)


@pytest.mark.parametrize(
    "row_of",
    [
        lambda derived: record_rows(0, (replace(an_act(), derived_from=derived),))[0],
        lambda derived: record_rows(0, (replace(a_sentence(), derived_from=derived),))[0],
        lambda derived: untold_rows(0, (replace(a_lookup(), derived_from=derived),))[0],
        lambda derived: untold_rows(0, (replace(a_hold_decision(), derived_from=derived),))[0],
    ],
    ids=["a call", "a sentence", "a lookup", "a hold decision"],
)
@pytest.mark.parametrize(
    "derived",
    [None, (), (party("derived-ada").principal, party("derived-bo").principal)],
    ids=["unknown", "nobody", "two"],
)
def test_a_record_row_carries_the_people_its_request_held_and_its_entry_names_none(row_of, derived):
    row = row_of(derived)

    assert row.derived_from == derived
    assert row.principals() == (derived or ())
    assert not any(key in json.dumps(row.entry) for key in ("derived-ada", "derived-bo"))


def test_an_entry_a_request_yielded_is_kept_in_the_history_with_its_people_and_comes_back_equal():
    derived = (party("ada").principal, party("bo").principal)
    yielded = [replace(each, derived_from=derived) for each in (an_act(), a_sentence(), a_skill_read(), a_tools_load())]

    assert [entry_from_stored(stored_entry(each)) for each in yielded] == yielded


def test_an_entry_kept_before_requests_named_their_people_is_loaded_as_derived_from_unknown():
    stored = {key: value for key, value in stored_entry(an_act()).items() if key != "derived_from"}

    assert entry_from_stored(stored) == an_act()


def test_a_statement_the_runner_made_is_recorded_with_no_people_since_no_request_yielded_it():
    (row,) = untold_rows(0, (a_statement(),))

    assert row.derived_from is None


def test_a_stamped_entry_is_kept_in_the_history_as_it_is_and_comes_back_equal():
    stamped = replace(said(1, "hello"), stamp=a_stamp("ada"))
    seen = view_taken(ViewSeen(APP, TABLE, a_view_of("ada"), LATER), "morning", (party("ada"),))

    assert [entry_from_stored(stored_entry(each)) for each in (stamped, seen)] == [stamped, seen]


@pytest.mark.parametrize(
    "own", [an_act, a_sentence, a_skill_read, a_tools_load], ids=["a call", "a sentence", "a skill read", "a tool load"]
)
def test_an_act_of_his_is_kept_in_the_history_with_its_stamp_and_comes_back_equal(own):
    stamped = replace(own(), stamp=a_stamp("ada"))

    assert entry_from_stored(stored_entry(stamped)) == stamped


def without_its_stamp(stored: dict[str, object]) -> dict[str, object]:
    return {key: value for key, value in stored.items() if key != "stamp"}


@pytest.mark.parametrize(
    ("change", "loaded"),
    [
        pytest.param(
            lambda stored: stored | {"a_future_key": [1]}, said(1, "hello"), id="a key this release does not know"
        ),
        pytest.param(without_its_stamp, said(1, "hello"), id="a line kept before the stamps"),
        pytest.param(without_its_stamp, an_act(), id="a call kept before his acts were stamped"),
        pytest.param(without_its_stamp, a_sentence(), id="a sentence kept before his acts were stamped"),
        pytest.param(without_its_stamp, a_skill_read(), id="a skill read kept before his acts were stamped"),
        pytest.param(without_its_stamp, a_tools_load(), id="a tool load kept before his acts were stamped"),
    ],
)
def test_an_entry_stored_by_another_release_loads_as_the_entry_it_names(change, loaded):
    assert entry_from_stored(change(stored_entry(loaded))) == loaded


@pytest.mark.parametrize(
    "built",
    [
        lambda secret: a_stamp(secret),
        lambda secret: replace(said(1, "hello"), stamp=a_stamp(secret)),
        lambda secret: view_taken(ViewSeen(APP, TABLE, a_view_of(secret), LATER), "morning", (party(secret),)),
        lambda secret: record_rows(0, (replace(said(1, "hello"), stamp=a_stamp(secret)),))[0],
        *(
            (lambda secret, own=own: replace(own(), stamp=a_stamp(secret)))
            for own in (an_act, a_sentence, a_skill_read, a_tools_load, a_statement, a_hold_decision, a_lookup)
        ),
        lambda secret: untold_rows(0, (replace(a_lookup(), stamp=a_stamp(secret)),))[0],
        lambda secret: WindowRead("agent", APP, TABLE, window_of(line(1, "x", by=party(secret))), LATER),
        lambda secret: Sentence("hello", 1.0, 1.0, (party(secret).principal,), listeners=(party(secret),)),
        lambda secret: SpeechRecord(unsent=(Sentence("hello", 1.0, 1.0, listeners=(party(secret),)),)),
    ],
    ids=[
        "stamp",
        "line",
        "view",
        "record row",
        "a call",
        "a sentence of his",
        "a skill read",
        "a tool load",
        "a turn state",
        "a hold decision",
        "a lookup",
        "an untold row",
        "window read",
        "sentence",
        "speech record",
    ],
)
def test_no_account_of_a_stamp_shows_in_the_repr_of_what_holds_it(built):
    secret = secrets.token_hex(8)

    assert secret not in repr(built(secret))


def test_no_kind_of_an_untold_entry_is_the_kind_of_a_history_entry():
    assert set(KIND_OF_UNTOLD.values()).isdisjoint(KIND_OF_ENTRY.values())


@pytest.mark.parametrize(
    ("held", "record_last", "first"),
    [
        ([4, 5, 6], 6, 4),
        ([0], 0, 0),
        ([2, 3], 3, 2),
        ([], 7, 8),
        ([], None, 0),
    ],
    ids=["a history inside the record", "one entry", "rows below it left no json", "no entry held", "no row at all"],
)
def test_the_first_entry_of_his_history_is_the_lowest_ordinal_the_record_holds_with_its_json(held, record_last, first):
    assert history_first(held, record_last) == first


@pytest.mark.parametrize(
    ("held", "record_last"),
    [([4, 6], 6), ([4, 5, 7, 8], 8), ([4, 5], 6), ([0], 9)],
    ids=["a hole of one", "a hole inside a longer history", "a row above it", "a row far above it"],
)
def test_rows_that_hold_a_hole_or_a_row_above_his_history_are_a_value_no_write_made(held, record_last):
    with pytest.raises(ValueError, match="history"):
        history_first(held, record_last)


@pytest.mark.parametrize(
    "entry",
    [
        said(1, "hello"),
        a_view_seen(2),
        an_act(),
        a_sentence(),
        a_skill_read(),
        a_tools_load(),
    ],
    ids=["line", "view", "call", "sentence", "skill read", "tools load"],
)
def test_the_entry_of_a_stored_json_has_the_stamp_and_the_derived_from_its_columns_name(entry):
    stamp = a_stamp("ada")
    derived = (party("bo").principal,)
    given = replace(entry, stamp=stamp, **({"derived_from": derived} if hasattr(entry, "derived_from") else {}))
    (row,) = record_rows(0, [given])

    restored = entry_restored(json.loads(json.dumps(row.entry)), row.stamp, row.derived_from)

    assert restored == given
