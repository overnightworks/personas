"""What the history keeps of an agent: taken lines and the entries that show nothing of their content in a repr."""

from __future__ import annotations

import secrets

import pytest
from agents.member import (
    PartyKind,
    PlaceEntry,
    PlaceView,
)

from personas.entries import (
    UNSTAMPED,
    ActDone,
    Answered,
    HistoryDelta,
    KeptLine,
    Lines,
    ReadMark,
    Room,
    Stamp,
    TurnTold,
    Unanswered,
    ViewSeen,
    entry_room,
    lines_past,
    taken_lines,
    told_entry,
    view_taken,
)
from tests.support.history import (
    APP,
    LATER,
    MORNING,
    TABLE,
    a_sentence,
    a_skill_read,
    a_tools_load,
    a_view_taken_in,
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


def test_a_turn_and_a_delta_that_hold_it_show_no_listener_in_their_repr():
    marker = secrets.token_hex(8)
    turn = TurnTold(
        LATER,
        APP,
        MORNING.place,
        Lines("morning", frozenset({1}), missed=False),
        aloud=True,
        through=1,
        listeners=(party(marker),),
    )

    assert marker not in repr(turn)
    assert marker not in repr(HistoryDelta(0, (), 0, (turn,), 0))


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


@pytest.mark.parametrize(
    "build",
    [lambda marker: a_sentence(text=marker), lambda marker: a_skill_read(body=marker)],
    ids=["a spoken sentence", "a skill read"],
)
def test_a_sentence_or_a_skill_read_shows_no_text_in_its_repr_nor_in_the_history_that_holds_it(build):
    marker = secrets.token_hex(8)
    entry = build(marker)

    assert marker not in repr(entry)
    assert marker not in repr(history_holding((entry,)))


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
