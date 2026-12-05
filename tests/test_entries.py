"""What the history keeps of an agent: taken lines and the entries that show nothing of their content in a repr."""

from __future__ import annotations

import json
import secrets
from dataclasses import replace
from datetime import timedelta, timezone

import pytest
from agents.member import (
    PlaceEntry,
    PlaceView,
    SpeakRefusal,
    Written,
)
from agents.member_party import PartyKind

from personas.entries import (
    UNSTAMPED,
    ActDone,
    Answered,
    KeptLine,
    Lines,
    ReadMark,
    Room,
    Stamp,
    TurnTold,
    Unanswered,
    ViewSeen,
    Waiting,
    WindowRead,
    entry_room,
    entry_size,
    is_told,
    lines_past,
    taken_lines,
    told_entry,
    view_taken,
)
from personas.speech import Sentence, SpeechRecord
from personas.stored import (
    KIND_OF_ENTRY,
    KIND_OF_UNTOLD,
    entry_from_stored,
    record_rows,
    stored_entry,
    stored_turn,
    turn_from_stored,
    untold_line_rows,
    untold_lines,
    untold_rows,
)
from tests.support.history import (
    APP,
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
    an_act,
    history_holding,
    said,
)
from tests.support.standings import line, party, window_of
from tests.support.told import read_entry


def test_taken_lines_are_the_visits_lines_as_kept_with_the_time_of_the_read():
    entries = (
        PlaceEntry(seq=4, kind="message", name="Ada", text="four", own=False),
        PlaceEntry(seq=5, kind="message", name="Mozart", text="five", own=True, spoken=True),
    )

    assert taken_lines(MORNING, entries, LATER) == (
        KeptLine(MORNING, 4, LATER, "Ada", "message", "four", own=False, spoken=False, cut=False, act=False),
        KeptLine(MORNING, 5, LATER, "Mozart", "message", "five", own=True, spoken=True, cut=False, act=False),
    )


def test_a_line_that_is_an_act_is_kept_as_one_and_told_with_the_mark_while_any_other_line_is_told_without_the_key():
    """TURNS-11."""
    acting = PlaceEntry(seq=1, kind="message", name="Ada", text="took a card", own=False, act=True)
    talking = PlaceEntry(seq=2, kind="message", name="Ada", text="good luck", own=False)

    kept_act, kept_talk = taken_lines(MORNING, (acting, talking), LATER)

    assert kept_act.act is True
    assert read_entry(told_entry(kept_act))["act"] is True
    assert "act" not in read_entry(told_entry(kept_talk))


def test_a_history_its_lines_and_its_views_show_no_name_no_text_and_no_state_in_their_repr():
    marker = secrets.token_hex(8)
    line = said(1, marker, name=marker)
    view = ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={"hand": marker}), LATER)

    assert marker not in repr(history_holding((line, view)))
    assert marker not in repr(line)
    assert marker not in repr(view)


@pytest.mark.parametrize(
    ("answered", "told"),
    [
        (Answered("seen", is_error=False), {"answered": True, "is_error": False, "text": "seen"}),
        (
            Answered("seen", is_error=False, image_shown=True),
            {"answered": True, "is_error": False, "text": "seen", "image": True},
        ),
        (Answered("seen", is_error=True), {"answered": True, "is_error": True, "text": "seen"}),
        (Unanswered("timeout"), {"answered": False, "code": "timeout"}),
    ],
    ids=["no picture, no key", "a picture, told as image", "an error, told as is_error", "no answer, told as code"],
)
def test_an_answer_is_told_with_a_mark_only_where_it_holds(answered, told):
    """TURNS-13."""
    act = ActDone(APP, "look", {}, answered, LATER)

    assert read_entry(told_entry(act))["outcome"] == told


def test_an_act_shows_no_arguments_and_no_answer_in_its_repr_nor_in_the_history_that_holds_it():
    marker = secrets.token_hex(8)
    act = an_act(arguments={"text": marker}, outcome=Answered(marker, is_error=False))

    assert marker not in repr(act)
    assert marker not in repr(act.outcome)
    assert marker not in repr(history_holding((act,)))


def test_a_spoken_sentence_shows_no_text_in_its_repr_nor_in_the_history_that_holds_it():
    marker = secrets.token_hex(8)
    sentence = a_sentence(text=marker)

    assert marker not in repr(sentence)
    assert marker not in repr(history_holding((sentence,)))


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


def test_a_skill_read_shows_no_body_in_its_repr_nor_in_the_history_that_holds_it():
    marker = secrets.token_hex(8)
    skill = a_skill_read(body=marker)

    assert marker not in repr(skill)
    assert marker not in repr(history_holding((skill,)))


@pytest.mark.parametrize(
    "turn",
    [
        TurnTold(LATER, APP, NOON.place, Lines("noon", frozenset({1, 2**65}), missed=True, traceparent="tp"), True, 7),
        TurnTold(LATER, APP, TABLE, Waiting(4), aloud=False, through=0),
    ],
    ids=["for lines", "at a view"],
)
def test_an_answered_turn_comes_back_from_its_stored_json_as_it_went_in(turn):
    stored = json.dumps(stored_turn(turn))

    back = turn_from_stored(json.loads(stored))

    assert back == turn


@pytest.mark.parametrize(
    "stored",
    [stored_entry(said(1, "plain")) | {"entry": "dream"}, None, ["plain"], "plain"],
    ids=["unknown kind", "null", "array", "string"],
)
def test_a_stored_value_that_names_no_kind_of_entry_is_refused(stored):
    with pytest.raises(ValueError, match="no kind of entry"):
        entry_from_stored(stored)


def a_view_taken_in(generation: str | None) -> ViewSeen:
    return ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={}), LATER, generation=generation)


@pytest.mark.parametrize(
    ("entry", "room"),
    [
        (said(1, "hello"), Room(MORNING.app, MORNING.place, MORNING.generation)),
        (a_view_taken_in("morning"), Room(APP, TABLE, "morning")),
        (a_view_taken_in(None), Room(APP, TABLE, None)),
        (a_sentence(generation="morning"), Room(APP, MORNING.place, "morning")),
        (a_sentence(), Room(APP, MORNING.place, None)),
        (an_act(app="https://other.test/mcp", room=Room(APP, TABLE, "morning")), Room(APP, TABLE, "morning")),
        (an_act(), None),
        (a_skill_read(), None),
        (a_tools_load(), None),
    ],
    ids=[
        "line: its visit",
        "view: its app, place and visit",
        "view without a visit",
        "sentence: its app, place and visit",
        "sentence without a visit",
        "call: the room of the turn that made it, not its target",
        "call a release before the room took",
        "skill read",
        "tools loaded",
    ],
)
def test_an_entry_was_taken_in_the_room_its_visit_or_its_own_fields_state(entry, room):
    assert entry_room(entry) == room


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


def test_the_record_keeps_what_a_turn_is_told_and_every_row_has_the_ordinal_its_entry_has_in_the_history():
    entries = (said(1, "a"), a_skill_read(), an_act(), a_tools_load(), a_sentence())

    rows = record_rows(10, entries)

    assert [(row.ordinal, row.kind) for row in rows] == [(10, "line"), (12, "act"), (14, "speech")]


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


def test_a_taken_line_is_stamped_as_the_app_gave_it_and_unstamped_where_it_gave_none():
    ada, bo = party("ada"), party("bo", PartyKind.AGENT)
    stamped = line(1, "stamped", by=ada, audience=(ada, bo), present=(ada, bo, party("cy")), origin=bo)

    kept_stamped, kept_plain = taken_lines(MORNING, (stamped, line(2, "plain")), LATER)

    assert kept_stamped.stamp == Stamp(ada, (ada, bo), (ada, bo, party("cy")), bo)
    assert kept_plain.stamp == UNSTAMPED


def test_a_stamp_names_each_account_once_whatever_its_kind_or_field():
    person = party("ada")
    stamp = Stamp(person, (person,), (person, party("ada", PartyKind.AGENT), party("bo")), party("bo"))

    assert stamp.principals() == (person.principal, party("bo").principal)


@pytest.mark.parametrize(
    ("audience", "window_present", "present"),
    [
        (
            (party("ada"), party("bo")),
            (party("ada"), party("bo"), party("cy")),
            (party("ada"), party("bo"), party("cy")),
        ),
        ((party("ada"), party("bo")), (party("ada"), party("cy")), (party("ada"), party("cy"), party("bo"))),
        ((party("ada"), party("bo")), None, None),
        (None, (party("ada"), party("cy")), (party("ada"), party("cy"))),
        ((party("ada"),), (), (party("ada"),)),
    ],
    ids=[
        "everyone of the audience is still there: the window's",
        "someone left between the two reads: in the audience only",
        "the window gave none: unknown",
        "the view gave no audience: the window's",
        "nobody is there any more: the audience alone",
    ],
)
def test_a_view_was_seen_by_its_audience_with_the_window_present_united_with_it(audience, window_present, present):
    seen = ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={}, audience=audience), LATER)

    taken = view_taken(seen, "morning", window_present)

    assert (taken.stamp, taken.generation) == (Stamp(audience=audience, present=present), "morning")


def test_the_view_a_history_keeps_holds_no_party_and_the_rest_of_it_as_it_was_read():
    audience = (party("ada"),)
    view = PlaceView(revision=2, awaits_you=False, state={"hand": 1}, audience=audience)

    taken = view_taken(ViewSeen(APP, TABLE, view, LATER), None, None)

    assert taken.view == PlaceView(revision=2, awaits_you=False, state={"hand": 1})


def test_a_call_and_a_sentence_are_recorded_unstamped():
    rows = record_rows(0, (an_act(), a_sentence()))

    assert [row.stamp for row in rows] == [UNSTAMPED, UNSTAMPED]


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
    ("change", "loaded"),
    [
        (lambda stored: stored | {"a_future_key": [1]}, said(1, "hello")),
        (lambda stored: {key: value for key, value in stored.items() if key != "stamp"}, said(1, "hello")),
    ],
    ids=["a key this release does not know", "an entry kept before the stamps"],
)
def test_an_entry_stored_by_another_release_loads_as_the_entry_it_names(change, loaded):
    assert entry_from_stored(change(stored_entry(loaded))) == loaded


@pytest.mark.parametrize(
    ("mark", "kept"),
    [
        (None, [1, 2, 3]),
        (ReadMark("morning", 2), [3]),
        (ReadMark("another visit", 2), [1, 2, 3]),
        (ReadMark("morning", 3), []),
        (ReadMark("morning", 99), []),
    ],
    ids=[
        "no mark: the whole window",
        "the same visit: the lines above the mark",
        "another visit: the whole window",
        "every line at the mark",
        "every line below the mark",
    ],
)
def test_a_read_keeps_the_lines_above_the_marks_seq_in_the_same_visit_and_all_of_them_in_another(mark, kept):
    window = window_of(line(1, "a"), line(2, "b"), line(3, "c"), generation="morning")

    assert [each.seq for each in lines_past(window, mark)] == kept


@pytest.mark.parametrize(
    "built",
    [
        lambda secret: a_stamp(secret),
        lambda secret: replace(said(1, "hello"), stamp=a_stamp(secret)),
        lambda secret: view_taken(ViewSeen(APP, TABLE, a_view_of(secret), LATER), "morning", (party(secret),)),
        lambda secret: record_rows(0, (replace(said(1, "hello"), stamp=a_stamp(secret)),))[0],
        lambda secret: WindowRead("agent", APP, TABLE, window_of(line(1, "x", by=party(secret))), LATER),
        lambda secret: Sentence("hello", 1.0, 1.0, (party(secret).principal,)),
        lambda secret: SpeechRecord(unsent=(Sentence("hello", 1.0, 1.0, (party(secret).principal,)),)),
    ],
    ids=["stamp", "line", "view", "record row", "window read", "sentence", "speech record"],
)
def test_no_account_of_a_stamp_shows_in_the_repr_of_what_holds_it(built):
    secret = secrets.token_hex(8)

    assert secret not in repr(built(secret))


def test_no_kind_of_an_untold_entry_is_the_kind_of_a_history_entry():
    assert set(KIND_OF_UNTOLD.values()).isdisjoint(KIND_OF_ENTRY.values())
