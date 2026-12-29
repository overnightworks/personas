"""The memory's search against a real Postgres: what of the record it finds by their words, in which room, and which
lines no turn was told it finds; and whom the rows it keeps name and how far each place's reading has been kept."""

from __future__ import annotations

import asyncio
import secrets
from collections import Counter
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from agents.member import PartyKind, PlaceEntry, PlaceRef, PlaceView, Spoken
from sqlalchemy import Text, cast, column, event, literal_column, text
from sqlalchemy.ext.asyncio import create_async_engine

from personas.entries import (
    NO_TURNS_KEPT,
    ActDone,
    Answered,
    HistoryDelta,
    KeptLine,
    Room,
    SaidAloud,
    Stamp,
    ToldEntry,
    UntoldEntry,
    ViewSeen,
    Visit,
    stamp_of,
    view_taken,
)
from personas.failures import STORE_CONFLICT_CODE, AgentRowsDefectError, StoreDefectError, StoreUnavailableError
from personas.memory import LINES_PER_KEEP, PostgresLineStore, PostgresMemory
from personas.recall import lookup_asked
from tests.support.call import PLACE_ID
from tests.support.fakes import WALL_START
from tests.support.history import a_hold_decision, a_lookup, a_sentence, a_statement
from tests.support.memory_search import a_read_in, a_search, a_visit, entries_found, texts_found
from tests.support.postgres import (
    PARTY_COLUMNS,
    an_owner_row,
    kept_lines,
    kept_marks,
    kept_people,
    kept_record,
    people_by_subject,
    run_sql,
    uncommitted,
    uncommitted_behind_a_lock,
    uncommitted_session,
    until_a_statement_waits,
)
from tests.support.standings import AGENT, APP, SECOND_AGENT, line, party
from tests.support.stores import store_over

if TYPE_CHECKING:
    from personas.history_store import PostgresHistoryStore

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]


CALL_ROOM = PlaceRef(kind="call", id=PLACE_ID)
VISIT = "visit-1"


def hours_in(hours: float) -> datetime:
    return WALL_START + timedelta(hours=hours)


def a_view_of(state: dict[str, object], *, hours: float = 1, generation: str | None = VISIT) -> ViewSeen:
    return ViewSeen(APP, CALL_ROOM, PlaceView(revision=2, awaits_you=True, state=state), hours_in(hours), generation)


def a_call_of(
    tool: str, arguments: dict[str, object], result: str, *, hours: float = 1, room: Room | None = None
) -> ActDone:
    made_in = Room(APP, CALL_ROOM, VISIT) if room is None else room
    return ActDone(APP, tool, arguments, Answered(result, is_error=False), hours_in(hours), made_in)


def a_sentence_of(text: str, *, hours: float = 1, generation: str | None = VISIT) -> SaidAloud:
    return SaidAloud(APP, CALL_ROOM, text, Spoken(spoken=True), hours_in(hours), generation)


def a_line_of(seq: int, text: str, *, hours: float = 1, generation: str = VISIT) -> KeptLine:
    return KeptLine(
        Visit(APP, CALL_ROOM, generation),
        seq,
        hours_in(hours),
        "Ada",
        "message",
        text,
        own=False,
        spoken=False,
        cut=False,
        act=False,
    )


async def recorded(
    histories: PostgresHistoryStore,
    *entries: ToldEntry,
    client_id: str = AGENT,
    first: int = 0,
    decisions: tuple[UntoldEntry, ...] = (),
) -> None:
    """The record takes these entries at the ordinals from ``first``, as his history took them, and the decisions of
    his that no turn is told."""
    generation = await histories.take_over(client_id)
    delta = HistoryDelta(0, (), 0, kept_first=first, kept=tuple(entries), untold_first=0, untold=decisions)
    await histories.write(client_id, generation, delta, NO_TURNS_KEPT)


A_CALL = a_call_of("auction", {"amount": "seventeen"}, "accepted")


@pytest.mark.parametrize(
    ("words", "found"),
    [
        pytest.param("zebra", a_view_of({"hand": "zebra", "bid": 12}), id="a view revision by a value of its state"),
        pytest.param("12", a_view_of({"hand": "zebra", "bid": 12}), id="a view revision by a number of its state"),
        pytest.param("auction", A_CALL, id="a call by its tool"),
        pytest.param(
            "seventeen", a_call_of("auction", {"amount": "seventeen"}, "accepted"), id="a call by an argument"
        ),
        pytest.param("accepted", a_call_of("auction", {"amount": "seventeen"}, "accepted"), id="a call by its result"),
        pytest.param("Morgen", a_sentence_of("Guten Morgen"), id="a sentence"),
    ],
)
async def test_an_entry_that_left_his_history_is_found_by_a_word_of_its_own_kind_in_the_turns_room(
    store, histories, words, found
):
    """TURNS-39, TURNS-40."""
    await recorded(
        histories,
        a_view_of({"hand": "zebra", "bid": 12}),
        A_CALL,
        a_sentence_of("Guten Morgen"),
        a_line_of(1, "something else"),
    )

    assert await entries_found(store, a_search(words)) == (found,)


@pytest.mark.parametrize(
    "name",
    [
        *("hand", "bid", "amount", "arguments", "outcome", "tool", "text", "is_error", "view", "act", "speech"),
        *("line", "message", "Ada", "app", "test", "mcp", "call", "room", "visit", "state", "revision", "kind"),
    ],
)
async def test_a_key_a_kind_an_app_or_a_place_name_matches_nothing(store, histories, name):
    """TURNS-40, TURNS-87."""
    await recorded(
        histories,
        a_view_of({"hand": "zebra", "bid": 12}),
        A_CALL,
        a_sentence_of("Guten Morgen"),
        a_line_of(1, "something else"),
    )

    assert await entries_found(store, a_search(name)) == ()


async def test_every_word_must_match_in_one_entry_and_no_word_gives_every_entry_of_every_kind_newest_first(
    store, histories
):
    """TURNS-40."""
    view = a_view_of({"hand": "red fox"}, hours=1)
    call = a_call_of("auction", {"amount": "red"}, "fox sold", hours=2)
    sentence = a_sentence_of("a red dog", hours=3)
    await recorded(histories, view, call, sentence)

    assert await entries_found(store, a_search("red fox")) == (call, view)
    assert await entries_found(store, a_search("")) == (sentence, call, view)
    assert await entries_found(store, a_search("red dog fox")) == ()


async def test_a_search_finds_no_row_older_than_the_time_it_names_held_by_ordinal_or_as_a_line_no_turn_was_told(
    store, histories
):
    """TURNS-17."""
    await recorded(histories, a_sentence_of("red old", hours=1), a_sentence_of("red young", hours=50))
    visit = a_visit("unheld")
    await store.keep(a_read_in(visit, line(1, "red unheld old"), hours_after_start=2))
    await store.keep(a_read_in(visit, line(1, "red unheld old"), line(2, "red unheld young"), hours_after_start=52))
    search = a_search("red", first_read_before=WALL_START + timedelta(days=10), not_older_than=hours_in(24))

    assert texts_found(await entries_found(store, search)) == ["red unheld young", "red young"]


async def test_a_search_gives_only_the_entries_below_the_ordinal_his_history_begins_at_whatever_their_time(
    store, histories
):
    """TURNS-40."""
    first, second, third = a_sentence_of("one", hours=5), a_sentence_of("two", hours=4), a_sentence_of("three", hours=1)
    await recorded(histories, first, second, third)

    below_two = await entries_found(store, a_search(first_ordinal=2, first_read_before=hours_in(0)))
    newest_one = await entries_found(store, a_search(rows=1))

    assert below_two == (first, second)
    assert newest_one == (first,)


@pytest.mark.parametrize(
    ("person", "found"),
    [
        ("Anna", ["meier", "schmidt"]),
        ("Schmidt", ["schmidt"]),
        ("schmidt ANNA", ["schmidt"]),
        ("anna schmidt", ["schmidt"]),
        ("Johanna", ["johanna"]),
        ("Ann", []),
        ("Anna Weber", []),
        ("\U0001f3b2", ["die"]),
        ("mozart", ["his own"]),
        ("An\x00na", []),
    ],
    ids=[
        "one of its words, which two people share",
        "its other word",
        "all its words in another order and case",
        "the whole name in another case",
        "a name that holds the asked one is another",
        "no match inside a longer word",
        "a word the name lacks",
        "as told where it holds no word",
        "his own lines",
        "a U+0000",
    ],
)
async def test_a_person_matches_the_lines_of_those_whose_name_equals_it_or_holds_every_word_of_it(store, person, found):
    """TURNS-215."""
    said = [
        ("schmidt", "Anna Schmidt", False),
        ("meier", "Anna Meier", False),
        ("johanna", "Johanna", False),
        ("die", "\U0001f3b2", False),
        ("his own", "Mozart", True),
    ]
    for seq, (words, name, own) in enumerate(said, start=1):
        await store.keep(a_read_in(a_visit(VISIT), line(seq, words, name=name, own=own), hours_after_start=seq))

    assert sorted(texts_found(await entries_found(store, a_search(person=person)))) == sorted(found)


async def test_a_person_matches_no_view_call_or_sentence_whatever_it_holds(store, histories):
    """TURNS-215."""
    await recorded(
        histories,
        a_view_of({"name": "Ada", "hand": "Ada"}),
        a_call_of("Ada", {"to": "Ada"}, "Ada", hours=2),
        a_sentence_of("Ada", hours=3),
        a_line_of(1, "her line", hours=4),
    )

    assert texts_found(await entries_found(store, a_search("", person="Ada"))) == ["her line"]


A_DAY = datetime(2026, 11, 9, tzinfo=UTC)
AN_INSTANT = timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("given", "first_inside", "first_after"),
    [
        ("2026-11-09", A_DAY, A_DAY + timedelta(days=1)),
        ("2026-11-09T12:00:05Z", A_DAY + timedelta(hours=12, seconds=5), A_DAY + timedelta(hours=12, seconds=6)),
    ],
    ids=["a day", "a second"],
)
async def test_a_range_of_one_value_holds_it_from_its_first_to_its_last_instant_for_told_entries_and_untold_lines(
    store, histories, given, first_inside, first_after
):
    """TURNS-216."""
    instants = {
        "just before": first_inside - AN_INSTANT,
        "first": first_inside,
        "last": first_after - AN_INSTANT,
        "just after": first_after,
    }
    await recorded(
        histories,
        *(a_sentence(text=f"told {when}", at=at, generation=VISIT) for when, at in instants.items()),
    )
    for seq, (when, at) in enumerate(instants.items(), start=1):
        await store.keep(a_read_in(a_visit("unheld"), line(seq, f"untold {when}"), start=at))
    asked = lookup_asked({"text": "", "since": given, "until": given}, 100)

    found = await entries_found(
        store, a_search(not_older_than=asked.since, before=asked.before, first_read_before=A_DAY + timedelta(days=9))
    )

    assert sorted(each.text for each in found) == ["told first", "told last", "untold first", "untold last"]


async def test_a_person_a_range_and_words_narrow_one_search_together(store):
    """TURNS-40, TURNS-215, TURNS-216."""
    for seq, (words, name) in enumerate(
        [("red fox", "Ada"), ("red hen", "Ada"), ("red fox too", "Bo"), ("red fox again", "Ada")], start=1
    ):
        await store.keep(a_read_in(a_visit(VISIT), line(seq, words, name=name), hours_after_start=seq))

    found = await entries_found(store, a_search("fox", person="Ada", not_older_than=hours_in(1), before=hours_in(4)))

    assert texts_found(found) == ["red fox"]


@pytest.mark.parametrize(
    "arguments",
    [{"since": "0001-01-01"}, {"until": "9999-12-30"}, {"since": "0001-01-01T00:00:00Z", "until": "9999-12-30"}],
    ids=["the first day", "the day before the last", "both ends"],
)
async def test_a_range_at_the_ends_of_the_calendar_is_searched(store, arguments):
    await store.keep(a_read_in(a_visit(VISIT), line(1, "a line")))
    asked = lookup_asked({"text": ""} | arguments, 100)

    found = await entries_found(store, a_search(not_older_than=asked.since, before=asked.before))

    assert texts_found(found) == ["a line"]


async def test_a_search_gives_no_entry_of_another_agent_app_place_or_kind_of_place(store, histories):
    """TURNS-39."""
    elsewhere = [
        replace(a_sentence_of("Said"), app="https://other.test/mcp"),
        replace(a_sentence_of("Said"), place=PlaceRef(kind="call", id="room-9")),
        replace(a_sentence_of("Said"), place=PlaceRef(kind="table", id=PLACE_ID)),
    ]
    await recorded(histories, a_sentence_of("Said here"), *elsewhere)
    await recorded(histories, a_sentence_of("Said to another agent"), client_id=SECOND_AGENT)

    assert await entries_found(store, a_search("Said")) == (a_sentence_of("Said here"),)


async def test_a_call_without_a_room_is_given_to_no_search_and_a_view_and_a_sentence_without_a_visit_are_found(
    store, histories
):
    """TURNS-39."""
    from_before_the_room = ActDone(APP, "auction", {}, Answered("accepted", is_error=False), hours_in(1), None)
    unvisited_view = a_view_of({"hand": "zebra"}, generation=None)
    unvisited_sentence = a_sentence_of("Guten Morgen", generation=None)
    await recorded(histories, from_before_the_room, unvisited_view, unvisited_sentence)

    assert await entries_found(store, a_search("")) == (unvisited_sentence, unvisited_view)
    assert await entries_found(store, a_search("auction")) == ()


async def test_a_line_both_his_history_and_a_read_kept_is_given_once_matched_by_its_visit_and_seq_not_by_time(
    store, histories
):
    """TURNS-88."""
    in_both = a_line_of(1, "In both tables", hours=5)
    await store.keep(a_read_in(a_visit(VISIT), line(1, "In both tables"), line(2, "Only a line"), hours_after_start=1))
    await store.keep(a_read_in(a_visit("another"), line(1, "In both tables"), hours_after_start=2))
    await recorded(histories, in_both)

    found = await entries_found(store, a_search("both"))

    assert found == (in_both, replace(in_both, visit=a_visit("another"), first_read_at=hours_in(2)))
    assert texts_found(await entries_found(store, a_search("Only"))) == ["Only a line"]


@pytest.mark.parametrize(
    ("told", "left_out"),
    [
        (a_line_of(1, "red fox"), {"first_ordinal": 0}),
        (a_line_of(1, "other words"), {}),
        (replace(a_line_of(1, "red fox"), name="Bo"), {"person": "Ada"}),
        (a_line_of(1, "red fox", hours=1), {"not_older_than": hours_in(3)}),
        (a_line_of(1, "red fox", hours=9), {"before": hours_in(7)}),
    ],
    ids=[
        "at or after the ordinal his history begins",
        "by the words",
        "by the person",
        "as older than the time named",
        "as new as the end named",
    ],
)
async def test_an_untold_twin_of_a_told_line_the_search_leaves_out_is_left_out_too(store, histories, told, left_out):
    """TURNS-88."""
    await store.keep(a_read_in(a_visit(VISIT), line(1, "red fox"), hours_after_start=5))
    search = a_search("fox", **left_out)
    assert texts_found(await entries_found(store, search)) == ["red fox"]

    await recorded(histories, told)

    assert await entries_found(store, search) == ()


@pytest.mark.parametrize(
    ("client_id", "app", "place"),
    [
        (SECOND_AGENT, APP, CALL_ROOM),
        (AGENT, "https://other.test/mcp", CALL_ROOM),
        (AGENT, APP, PlaceRef(kind="call", id="room-9")),
        (AGENT, APP, PlaceRef(kind="table", id=PLACE_ID)),
    ],
    ids=["another agent", "another app", "another place", "another kind of place"],
)
async def test_a_told_line_of_another_room_hides_no_untold_line_of_the_same_visit_and_seq(
    store, histories, client_id, app, place
):
    """TURNS-88."""
    await store.keep(a_read_in(a_visit(VISIT), line(1, "Untold")))
    await recorded(histories, replace(a_line_of(1, "Told"), visit=Visit(app, place, VISIT)), client_id=client_id)

    assert texts_found(await entries_found(store, a_search())) == ["Untold"]


async def test_an_untold_line_is_found_only_before_the_time_his_history_begins(store, histories):
    """TURNS-88."""
    await store.keep(a_read_in(a_visit(VISIT), line(1, "Before"), hours_after_start=1))
    await store.keep(a_read_in(a_visit(VISIT), line(2, "After"), hours_after_start=3))
    await recorded(histories, a_sentence_of("Recorded", hours=4))

    found = await entries_found(store, a_search(first_read_before=hours_in(2)))

    assert [getattr(each, "text", None) for each in found] == ["Recorded", "Before"]


async def test_a_read_keeps_without_an_ordinal_only_the_lines_his_history_did_not_take_and_moves_its_mark_past_all(
    store, database
):
    """TURNS-88."""
    read = a_read_in(a_visit(VISIT), line(1, "Taken"), line(2, "Said in a pause"), line(3, "Taken too"))

    await store.keep(replace(read, taken=frozenset({1, 3})))

    assert kept_lines(database, "seq", "text", "ordinal") == [(2, "Said in a pause", None)]
    assert kept_marks(database, "generation", "seq") == [(VISIT, 3)]


async def test_an_untold_line_is_found_with_the_marks_the_window_gave_it(store):
    """TURNS-40."""
    marks = [
        PlaceEntry(seq=1, kind="message", name="Mozart", text="mine", own=True, spoken=True),
        PlaceEntry(seq=2, kind="message", name="Ada", text="cut off", own=False, spoken=True, cut=True),
        PlaceEntry(seq=3, kind="message", name="Ada", text="took a card", own=False, act=True),
    ]
    await store.keep(a_read_in(a_visit(VISIT), *marks))

    found = await entries_found(store, a_search())

    assert [(each.seq, each.own, each.spoken, each.cut, each.act) for each in found if isinstance(each, KeptLine)] == [
        (3, False, False, False, True),
        (2, False, True, True, False),
        (1, True, True, False, False),
    ]


async def test_a_place_with_no_mark_keeps_of_its_visit_only_the_lines_the_record_does_not_hold(
    store, histories, database
):
    await recorded(histories, a_line_of(1, "Told"))

    await store.keep(a_read_in(a_visit(VISIT), line(1, "Told"), line(2, "Untold")))

    assert kept_lines(database, "seq", "ordinal") == [(1, 0), (2, None)]


async def test_an_untold_line_and_a_told_one_are_given_newest_first_in_one_search(store, histories):
    await store.keep(a_read_in(a_visit(VISIT), line(1, "First, untold"), hours_after_start=1))
    await recorded(histories, a_line_of(2, "Second, told", hours=2), a_sentence_of("Third, said", hours=3))

    found = await entries_found(store, a_search(first_read_before=hours_in(4)))

    assert [getattr(each, "text", None) for each in found] == ["Third, said", "Second, told", "First, untold"]


async def test_a_record_row_that_is_no_entry_is_a_store_defect_that_holds_none_of_its_words(store, histories, database):
    await recorded(histories, a_sentence_of("Guten Morgen"))
    run_sql(database, """UPDATE kept_entries SET entry = '{"entry": "speech", "text": "Guten Morgen", "app": 1}'""")

    with pytest.raises(AgentRowsDefectError) as defect:
        await entries_found(store, a_search("Morgen"))

    assert "Morgen" not in str(defect.value)
    assert defect.value.__cause__ is None


def two_people() -> tuple[str, str]:
    """The subjects of two accounts, generated for one test."""
    return secrets.token_hex(8), secrets.token_hex(8)


def a_circle_of(ada: str, bo: str) -> PlaceEntry:
    """A line of a place Ada said to Bo, with Cy there too, on a relayed call of Bo's agent."""
    cy = secrets.token_hex(8)
    return line(
        1,
        "stamped",
        by=party(ada),
        audience=(party(ada), party(bo)),
        present=(party(ada), party(bo), party(cy)),
        origin=party(bo, PartyKind.AGENT),
    )


async def test_a_stamped_window_names_each_person_once_per_agent_and_two_agents_meeting_her_hold_two_rows(
    store, database
):
    ada, bo = two_people()
    window = (a_circle_of(ada, bo),)

    await store.keep(a_read_in(a_visit(VISIT), *window))
    await store.keep(a_read_in(a_visit("another"), *window))
    await store.keep(a_read_in(a_visit(VISIT), *window, client_id=SECOND_AGENT))

    assert Counter(owner for owner, *_ in kept_people(database, "client_id")) == {AGENT: 3, SECOND_AGENT: 3}
    assert people_by_subject(database, AGENT)[ada] != people_by_subject(database, SECOND_AGENT)[ada]


def a_line_in_a_room_of_six(seq: int) -> PlaceEntry:
    circle = tuple(party(secrets.token_hex(8)) for _ in range(6))
    return line(
        seq,
        f"line {seq}",
        by=circle[0],
        audience=circle,
        present=circle,
        origin=party(secrets.token_hex(8), PartyKind.AGENT),
    )


def a_window_of_lines_in_rooms_of_six(lines: int) -> tuple[PlaceEntry, ...]:
    return tuple(a_line_in_a_room_of_six(seq) for seq in range(1, lines + 1))


async def test_a_place_with_no_mark_keeps_no_line_the_record_holds_past_its_first_batch(store, histories, database):
    told_past_the_first_batch = LINES_PER_KEEP + 1
    await recorded(histories, a_line_of(told_past_the_first_batch, "Told"))

    await store.keep(a_read_in(a_visit(VISIT), *(line(seq, f"line {seq}") for seq in range(1, LINES_PER_KEEP + 6))))

    seqs = [seq for seq, _ in kept_lines(database, "seq", "ordinal")]
    assert sorted(seqs) == list(range(1, LINES_PER_KEEP + 6))
    assert (told_past_the_first_batch, 0) in kept_lines(database, "seq", "ordinal")


async def test_a_keep_that_fails_after_its_first_batch_keeps_that_batch_and_the_next_read_goes_on_from_the_mark(
    store, database
):
    window = a_window_of_lines_in_rooms_of_six(LINES_PER_KEEP + 5)
    run_sql(
        database,
        """CREATE FUNCTION refuse_a_line() RETURNS trigger LANGUAGE plpgsql AS $$
        BEGIN
            IF CAST(NEW.entry->>'seq' AS numeric) = :seq THEN
                RAISE EXCEPTION 'refused';
            END IF;
            RETURN NEW;
        END $$""".replace(":seq", str(LINES_PER_KEEP + 1)),
    )
    run_sql(
        database,
        "CREATE TRIGGER refuse BEFORE INSERT ON kept_entries FOR EACH ROW EXECUTE FUNCTION refuse_a_line()",
    )

    with pytest.raises(StoreDefectError):
        await store.keep(a_read_in(a_visit(VISIT), *window))

    assert len(kept_lines(database, "seq")) == LINES_PER_KEEP
    assert kept_marks(database, "generation", "seq") == [(VISIT, LINES_PER_KEEP)]

    run_sql(database, "DROP TRIGGER refuse ON kept_entries")
    await store.keep(a_read_in(a_visit(VISIT), *window))

    assert [seq for (seq,) in kept_lines(database, "seq")] == list(range(1, LINES_PER_KEEP + 6))
    assert kept_marks(database, "generation", "seq") == [(VISIT, LINES_PER_KEEP + 5)]


async def test_concurrent_keeps_of_different_visits_of_one_place_over_several_batches_each_end_with_their_whole_window(
    store, database
):
    window = tuple(line(seq, f"line {seq}") for seq in range(1, LINES_PER_KEEP + 6))
    visits = [f"visit {number}" for number in range(6)]

    async with asyncio.timeout(20):
        await asyncio.gather(*(store.keep(a_read_in(a_visit(visit), *window)) for visit in visits))

    assert Counter(generation for generation, _ in kept_lines(database, "generation", "seq")) == {
        visit: len(window) for visit in visits
    }


async def test_the_columns_of_a_kept_line_name_each_party_by_people_id_and_kind_and_no_row_holds_an_account(
    store, database
):
    ada, bo = two_people()
    await store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo)))

    ids = people_by_subject(database, AGENT)
    ((speaker, audience, present, origin),) = kept_lines(database, *PARTY_COLUMNS)

    assert speaker == {"people_id": ids[ada], "kind": "person"}
    assert audience == [{"people_id": ids[ada], "kind": "person"}, {"people_id": ids[bo], "kind": "person"}]
    assert [each["people_id"] for each in present][:2] == [ids[ada], ids[bo]]
    assert origin == {"people_id": ids[bo], "kind": "agent"}
    assert ada not in str(kept_lines(database, cast(literal_column("lines"), Text))) + str(kept_lines(database, "text"))


async def test_a_search_gives_a_kept_line_the_stamp_its_row_names(store):
    ada, bo = two_people()
    stamped = a_circle_of(ada, bo)
    await store.keep(a_read_in(a_visit(VISIT), stamped))

    (hit,) = await store.search(a_search())

    assert hit.entry.stamp == stamp_of(stamped)


@pytest.mark.parametrize(
    "named",
    [
        pytest.param(("anna", "peter"), id="of the two people a request held"),
        pytest.param((), id="of no people, as a request that held none of their words yields"),
        pytest.param(None, id="of none known, as a request that held a part of unknown stamp yields"),
    ],
)
async def test_a_search_gives_a_recorded_entry_the_stamp_and_the_derived_from_its_row_names(histories, store, named):
    anna, peter = two_people()
    people = {"anna": party(anna), "peter": party(peter)}
    derived_from = None if named is None else tuple(people[each].principal for each in named)
    stamped = stamp_of(a_circle_of(anna, peter))
    await recorded(histories, replace(A_CALL, stamp=stamped, derived_from=derived_from))

    (hit,) = await store.search(a_search())

    assert hit.entry == replace(A_CALL, stamp=stamped, derived_from=derived_from)


async def test_a_search_reads_a_row_written_before_its_stamp_columns_existed_as_unstamped_and_unknown(
    histories, store, database
):
    anna, peter = two_people()
    stamped = stamp_of(a_circle_of(anna, peter))
    await recorded(histories, replace(A_CALL, stamp=stamped, derived_from=(party(anna).principal,)))
    run_sql(
        database,
        "UPDATE kept_entries SET speaker_id = NULL, audience = NULL, present = NULL, origin = NULL, "
        "derived_from = NULL",
    )

    (hit,) = await store.search(a_search())

    assert hit.entry == A_CALL


@pytest.mark.parametrize(
    "gone",
    [
        pytest.param(0, id="the speaker"),
        pytest.param(1, id="a listener"),
        pytest.param(2, id="a person present"),
        pytest.param(3, id="the origin"),
        pytest.param(4, id="a person the request was derived from"),
    ],
)
async def test_a_search_over_a_row_naming_a_person_that_is_gone_is_a_store_defect_that_names_no_account(
    histories, store, database, gone
):
    subjects = [secrets.token_hex(8) for _ in range(5)]
    speaker, listener, present, origin, derived = (party(subject) for subject in subjects)
    stamped = Stamp(speaker, (speaker, listener), (speaker, listener, present), origin)
    await recorded(histories, replace(A_CALL, stamp=stamped, derived_from=(derived.principal,)))
    run_sql(database, "DELETE FROM people WHERE sub = :sub", {"sub": subjects[gone]})

    with pytest.raises(AgentRowsDefectError) as defect:
        await store.search(a_search())

    assert subjects[gone] not in str(defect.value)
    assert defect.value.__cause__ is None


async def test_a_search_over_a_row_naming_a_person_of_another_agent_is_a_store_defect_that_names_no_account(
    histories, store, database
):
    ours, theirs = secrets.token_hex(8), secrets.token_hex(8)
    await recorded(histories, replace(A_CALL, stamp=Stamp(party(ours), None, None, None)))
    await recorded(histories, replace(A_CALL, stamp=Stamp(party(theirs), None, None, None)), client_id=SECOND_AGENT)
    run_sql(
        database,
        """UPDATE kept_entries SET speaker_id = jsonb_build_object('people_id', :person, 'kind', 'person')
        WHERE client_id = :client_id""",
        {"person": people_by_subject(database, SECOND_AGENT)[theirs], "client_id": AGENT},
    )

    with pytest.raises(AgentRowsDefectError) as defect:
        await store.search(a_search())

    assert theirs not in str(defect.value)
    assert defect.value.__cause__ is None


@pytest.mark.parametrize(
    "column_written",
    [
        pytest.param("""speaker_id = '{"people_id": %(person)d, "kind": "bogus"}'""", id="a_kind_no_party_has"),
        pytest.param("""speaker_id = '{"kind": "person"}'""", id="a_party_without_its_people_id"),
        pytest.param("speaker_id = '[]'", id="a_list_where_a_party_belongs"),
        pytest.param("audience = '5'", id="a_number_where_the_audience_belongs"),
        pytest.param("audience = '{}'", id="an_audience_that_is_an_empty_object"),
        pytest.param("""audience = '""'""", id="an_audience_that_is_empty_text"),
        pytest.param("present = '{}'", id="a_present_that_is_an_empty_object"),
        pytest.param("""present = '""'""", id="a_present_that_is_empty_text"),
        pytest.param("""speaker_id = '{"people_id": "%(person)d", "kind": "person"}'""", id="a_people_id_that_is_text"),
        pytest.param("""speaker_id = '{"people_id": true, "kind": "person"}'""", id="a_people_id_that_is_a_flag"),
        pytest.param(
            """speaker_id = '{"people_id": %(person)d.0, "kind": "person"}'""", id="a_people_id_that_is_a_whole_float"
        ),
        pytest.param("derived_from = '[%(person)d.0]'", id="a_derived_from_person_that_is_a_whole_float"),
        pytest.param("derived_from = '{}'", id="a_derived_from_that_is_an_object"),
    ],
)
async def test_a_search_over_a_row_whose_party_column_no_write_made_is_a_store_defect_that_names_no_account(
    histories, store, database, column_written
):
    subject = secrets.token_hex(8)
    await recorded(histories, replace(A_CALL, stamp=Stamp(party(subject), None, None, None)))
    (person,) = people_by_subject(database).values()
    assert person == 1 or "true" not in column_written, "a flag reads as person 1, so the seeded person must be it"
    run_sql(database, "UPDATE kept_entries SET " + column_written % {"person": person})

    with pytest.raises(AgentRowsDefectError) as defect:
        await store.search(a_search())

    assert subject not in str(defect.value)
    assert defect.value.__cause__ is None


async def test_a_search_reads_the_people_of_its_rows_as_they_stood_when_it_read_the_rows(histories, database):
    subject = secrets.token_hex(8)
    stamped = Stamp(party(subject), None, None, None)
    await recorded(histories, replace(A_CALL, stamp=stamped))

    def erase_after_the_rows_are_read(_connection, _cursor, statement, *_rest):
        if statement.startswith("SELECT kept_entries.id"):
            run_sql(database, "DELETE FROM people WHERE sub = :sub", {"sub": subject})

    def engine_erasing(*arguments, **keywords):
        engine = create_async_engine(*arguments, **keywords)
        event.listen(engine.sync_engine, "after_cursor_execute", erase_after_the_rows_are_read)
        return engine

    async with store_over(database, PostgresLineStore, engine_factory=engine_erasing) as store:
        (hit,) = await store.search(a_search())

    assert hit.entry.stamp == stamped
    assert subject not in people_by_subject(database)


async def test_a_line_the_app_stamped_nothing_on_is_kept_with_no_stamp_and_names_no_person(store, database):
    await store.keep(a_read_in(a_visit(VISIT), line(1, "plain")))

    assert kept_lines(database, *PARTY_COLUMNS) == [(None, None, None, None)]
    assert kept_people(database, "id") == []


async def test_an_entry_the_record_takes_names_its_people_by_id_and_holds_no_account_in_its_json(histories, database):
    ada, bo = two_people()
    stamped = replace(a_line_of(1, "stamped"), stamp=stamp_of(a_circle_of(ada, bo)))
    view = ViewSeen(
        APP, CALL_ROOM, PlaceView(revision=2, awaits_you=True, state={}, audience=(party(ada),)), hours_in(1), VISIT
    )
    seen = view_taken(view, VISIT, (party(bo),))

    await recorded(histories, stamped, seen, A_CALL, a_sentence_of("Said"))

    ids = people_by_subject(database, AGENT)
    rows = kept_record(database, "kind", "speaker_id", "audience", "present", "origin")
    by_kind = {kind: (speaker, audience, present, origin) for kind, speaker, audience, present, origin in rows}
    assert by_kind["line"][0] == {"people_id": ids[ada], "kind": "person"}
    assert by_kind["view"][1:3] == (
        [{"people_id": ids[ada], "kind": "person"}],
        [{"people_id": ids[bo], "kind": "person"}, {"people_id": ids[ada], "kind": "person"}],
    )
    assert by_kind["act"] == by_kind["speech"] == (None, None, None, None)
    assert ada not in str(kept_record(database, cast(column("entry"), Text)))


async def test_erasing_one_agent_deletes_his_people_and_leaves_another_agents_and_every_mark(store, database):
    ada, bo = two_people()
    await store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo)))
    await store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo), client_id=SECOND_AGENT))

    async with store_over(database, PostgresMemory) as memory:
        await memory.erase_agent(AGENT)

    assert {owner for (owner,) in kept_people(database, "client_id")} == {SECOND_AGENT}
    assert len(kept_marks(database, "client_id")) == 2


async def test_erasing_every_agent_deletes_every_people_row_and_keeps_every_mark(store, database):
    ada, bo = two_people()
    await store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo)))
    await store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo), client_id=SECOND_AGENT))

    async with store_over(database, PostgresMemory) as memory:
        await memory.erase_all()

    assert kept_people(database, "id") == []
    assert len(kept_marks(database, "client_id")) == 2


@pytest.mark.parametrize(
    "erase", [lambda memory: memory.erase_agent(AGENT), lambda memory: memory.erase_all()], ids=["agent", "all"]
)
async def test_an_erase_waits_for_a_keep_in_flight_and_deletes_the_person_it_added(store, database, erase):
    ada, bo = two_people()
    an_owner_row(database)
    async with store_over(database, PostgresMemory) as memory:
        with uncommitted_behind_a_lock(database, "kept_entries", []) as commit:
            keeping = asyncio.create_task(store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo))))
            await until_a_statement_waits(database)
            erasing = asyncio.create_task(erase(memory))
            await until_a_statement_waits(database, count=2)
            commit()
        await asyncio.gather(keeping, erasing)

    assert kept_people(database, "id") == []
    assert kept_lines(database, "seq") == []


@pytest.mark.parametrize(
    "erase", [lambda memory: memory.erase_agent(AGENT), lambda memory: memory.erase_all()], ids=["agent", "all"]
)
@pytest.mark.parametrize("visit", [VISIT, "visit\x00one"], ids=["plain generation", "generation with a NUL"])
async def test_a_window_still_open_after_an_erase_keeps_only_the_lines_said_after_it(store, database, erase, visit):
    await store.keep(a_read_in(a_visit(visit), line(1, "before"), line(2, "before too")))
    async with store_over(database, PostgresMemory) as memory:
        await erase(memory)

    await store.keep(a_read_in(a_visit(visit), line(1, "before"), line(2, "before too"), line(3, "after")))

    assert kept_lines(database, "text") == [("after",)]


async def test_a_new_visit_keeps_its_whole_window_and_the_mark_moves_to_it(store, database):
    await store.keep(a_read_in(a_visit(VISIT), line(1, "one"), line(2, "two")))

    await store.keep(a_read_in(a_visit("another"), line(1, "one"), line(2, "two")))

    assert len(kept_lines(database, "text")) == 4
    assert kept_marks(database, "generation", "seq") == [("another", 2)]


async def test_a_window_read_again_at_or_below_its_mark_keeps_nothing_and_leaves_the_mark(store, database):
    await store.keep(a_read_in(a_visit(VISIT), line(1, "one"), line(2, "two"), line(3, "three")))

    await store.keep(a_read_in(a_visit(VISIT), line(1, "one"), line(2, "two")))

    assert kept_marks(database, "generation", "seq") == [(VISIT, 3)]
    assert len(kept_lines(database, "text")) == 3


async def test_a_keep_that_meets_a_mark_another_pod_moved_further_in_its_visit_leaves_the_mark_where_it_is(
    store, database
):
    marked_at_five = text(
        "INSERT INTO read_marks (client_id, app, place_kind, place_id, generation, seq)"
        " VALUES (:client_id, :app, 'call', :place_id, :generation, 5)"
    ).bindparams(client_id=AGENT, app=APP, place_id=PLACE_ID, generation=VISIT)
    with uncommitted(database, [marked_at_five]) as commit:
        keeping = asyncio.create_task(store.keep(a_read_in(a_visit(VISIT), *(line(seq, "x") for seq in range(1, 5)))))
        await until_a_statement_waits(database)
        commit()
    await keeping

    assert kept_marks(database, "generation", "seq") == [(VISIT, 5)]


async def test_a_keep_adds_the_people_of_its_window_in_account_order_whatever_order_the_app_names_them(store, database):
    late, early = "zz" + secrets.token_hex(8), "aa" + secrets.token_hex(8)
    stamped = line(1, "stamped", by=party(late), audience=(party(late), party(early)))

    await store.keep(a_read_in(a_visit(VISIT), stamped))

    ids = people_by_subject(database, AGENT)
    assert ids[early] < ids[late]


async def test_a_write_with_kept_and_untold_rows_resolves_their_people_together_in_account_order(histories, database):
    first, second, third, fourth = (f"{prefix}{secrets.token_hex(8)}" for prefix in ("aa", "bb", "cc", "dd"))
    kept_line = replace(a_line_of(1, "stamped"), stamp=stamp_of(line(1, "stamped", by=party(second))))
    kept_act = replace(A_CALL, derived_from=(party(fourth).principal,))
    lookup = replace(a_lookup(app=APP, place=CALL_ROOM), derived_from=(party(first).principal, party(second).principal))
    hold = replace(a_hold_decision(app=APP, place=CALL_ROOM), derived_from=(party(third).principal,))

    await recorded(histories, kept_line, kept_act, decisions=(lookup, hold))

    ids = people_by_subject(database, AGENT)
    assert [ids[sub] for sub in (first, second, third, fourth)] == sorted(ids.values())
    by_kind = {
        kind: (speaker, derived)
        for kind, speaker, derived in kept_record(database, "kind", "speaker_id", "derived_from")
    }
    assert by_kind == {
        "line": ({"people_id": ids[second], "kind": "person"}, None),
        "act": (None, [ids[fourth]]),
        "lookup": (None, [ids[first], ids[second]]),
        "hold_decision": (None, [ids[third]]),
    }


async def test_a_write_with_kept_and_untold_rows_locks_an_earlier_untold_person_before_a_later_kept_one(
    store, histories, database
):
    early, late = "aa" + secrets.token_hex(8), "zz" + secrets.token_hex(8)
    await store.keep(
        a_read_in(a_visit(VISIT), line(1, "earlier", by=party(early), audience=(party(early), party(late))))
    )
    generation = await histories.take_over(AGENT)
    kept_line = replace(a_line_of(2, "later"), stamp=stamp_of(line(2, "later", by=party(late))))
    lookup = replace(a_lookup(app=APP, place=CALL_ROOM), derived_from=(party(early).principal,))
    delta = HistoryDelta(0, (), 0, kept_first=0, kept=(kept_line,), untold_first=0, untold=(lookup,))
    lock_earliest = 'SELECT id FROM people ORDER BY iss COLLATE "C", sub COLLATE "C" LIMIT 1 FOR UPDATE'

    with uncommitted_session(database, [lock_earliest]) as holder:
        writing = asyncio.create_task(histories.write(AGENT, generation, delta, NO_TURNS_KEPT))
        async with asyncio.timeout(10):
            await until_a_statement_waits(database)
        # If kept had locked ``late`` before untold asked for ``early``, locking ``late`` here would fail or deadlock.
        holder.execute(text("SELECT id FROM people WHERE sub = :sub FOR UPDATE NOWAIT"), {"sub": late})
        holder.commit()
    await writing

    ids = people_by_subject(database, AGENT)
    rows = kept_record(database, "ordinal", "kind", "speaker_id", "derived_from")
    assert (0, "line", {"people_id": ids[late], "kind": "person"}, None) in rows
    assert (None, "lookup", None, [ids[early]]) in rows


async def test_two_stores_keeping_the_same_window_at_once_keep_each_line_once(database):
    async with store_over(database, PostgresLineStore) as first, store_over(database, PostgresLineStore) as second:
        read = a_read_in(a_visit(VISIT), *(line(seq, f"line {seq}") for seq in range(1, 6)))

        await asyncio.gather(first.keep(read), second.keep(read))

    assert kept_lines(database, "seq") == [(seq,) for seq in range(1, 6)]
    assert kept_marks(database, "seq") == [(5,)]


async def test_two_stores_keeping_one_place_at_once_over_rounds_abort_no_keep(database):
    patient = replace(database, write_seconds=120.0)
    async with store_over(patient, PostgresLineStore) as first, store_over(patient, PostgresLineStore) as second:
        failures: list[BaseException] = []

        async def keep_rounds(store: PostgresLineStore, agent: str, people: tuple, tag: str) -> None:
            for round_ in range(6):
                lines = [
                    line(1 + round_ * 2 + each, f"{tag}{round_}{each}", by=people[0], audience=people, present=people)
                    for each in range(2)
                ]
                try:
                    await store.keep(a_read_in(a_visit(VISIT), *lines, client_id=agent))
                except Exception as error:
                    failures.append(error)

        for attempt in range(6):
            people = tuple(party(secrets.token_hex(4)) for _ in range(300))
            await asyncio.gather(
                keep_rounds(first, f"agent-{attempt}", people, "a"),
                keep_rounds(second, f"agent-{attempt}", people, "b"),
            )

    assert failures == []


async def test_a_keep_chosen_as_a_deadlock_victim_leaves_as_a_store_conflict(store, database):
    """LOG-20."""
    ada, bo = two_people()
    an_owner_row(database)
    renewal = text("UPDATE agent_owner SET generation = generation + 1 WHERE client_id = :client_id").bindparams(
        client_id=AGENT
    )
    with uncommitted_session(database, ["LOCK TABLE kept_entries IN ACCESS EXCLUSIVE MODE"]) as holder:
        keeping = asyncio.create_task(store.keep(a_read_in(a_visit(VISIT), a_circle_of(ada, bo))))
        await until_a_statement_waits(database)
        # The renewal waits for the keep's share lock on the owner row while the keep waits for the kept_entries table.
        renewing = asyncio.create_task(asyncio.to_thread(holder.execute, renewal))
        with pytest.raises(StoreUnavailableError) as ended:
            await keeping
        await renewing

    assert ended.value.code == STORE_CONFLICT_CODE


async def test_a_keep_the_database_ends_with_a_serialization_failure_leaves_as_a_store_conflict(store, database):
    """LOG-20."""
    run_sql(
        database,
        """CREATE FUNCTION fail_serialization() RETURNS trigger LANGUAGE plpgsql AS
        $$ BEGIN RAISE EXCEPTION 'serialization' USING ERRCODE = '40001'; END $$""",
    )
    run_sql(
        database,
        "CREATE TRIGGER fail_serialization BEFORE INSERT ON kept_entries"
        " FOR EACH ROW EXECUTE FUNCTION fail_serialization()",
    )
    ada, bo = two_people()
    reading = a_read_in(a_visit(VISIT), a_circle_of(ada, bo))

    with pytest.raises(StoreUnavailableError) as ended:
        await store.keep(reading)

    assert ended.value.code == STORE_CONFLICT_CODE


@pytest.mark.parametrize(
    "decision",
    [a_statement, a_hold_decision, a_lookup],
    ids=["a statement", "a decision of a hold", "a lookup"],
)
async def test_a_search_gives_the_entries_of_the_room_without_the_decisions_he_made_there_and_raises_nothing(
    store, histories, decision
):
    """TURNS-40, TURNS-88, TURNS-138."""
    sentence = a_sentence_of("Guten Morgen", hours=2)
    await recorded(histories, sentence, decisions=(decision(app=APP, place=CALL_ROOM),))

    assert await entries_found(store, a_search()) == (sentence,)


async def test_a_hit_is_given_with_the_id_of_the_row_that_holds_it(store, histories, database):
    """TURNS-136."""
    await recorded(histories, a_sentence_of("Guten Morgen"), a_sentence_of("Guten Abend", hours=1))

    hits = await store.search(a_search("Morgen"))

    assert [hit.id for hit in hits] == [
        row_id
        for (row_id, text) in kept_record(database, "id", column("entry").op("->>")("text"))
        if text == "Guten Morgen"
    ]
