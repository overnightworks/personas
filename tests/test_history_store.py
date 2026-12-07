"""The history's store against a real Postgres: an agent's entries and answered turns in order, fenced by the
generation of the pod that owns the agent."""

from __future__ import annotations

import asyncio
import json
import secrets
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from agents.member import PlaceRef, PlaceView, VoiceState
from agents.member_party import PartyKind
from sqlalchemy import column, text

from personas import record_columns
from personas.entries import (
    NO_TURNS_KEPT,
    HistoryDelta,
    KeptCheckpoint,
    KeptDue,
    KeptHistory,
    KeptTurns,
    Lines,
    Reading,
    Room,
    Stamp,
    TurnTold,
    ViewSeen,
)
from personas.failures import STORE_DEFECT_CODE, OrdinalReusedError, StaleGenerationError, StoreDefectError
from personas.memory import PostgresMemory
from personas.stored import entry_from_stored, stored_entry
from tests.support.history import (
    APP,
    LATER,
    MORNING,
    TABLE,
    a_hold_decision,
    a_sentence,
    a_skill_read,
    a_tools_load,
    a_view,
    an_act,
    said,
)
from tests.support.postgres import (
    STAMP_COLUMNS,
    kept_history,
    kept_people,
    kept_record,
    people_by_subject,
    run_sql,
    uncommitted,
    uncommitted_behind_a_lock,
    until_a_statement_waits,
)
from tests.support.standings import party

if TYPE_CHECKING:
    from personas.config import DatabaseTarget

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

AGENT = "agent-mozart"
OTHER_AGENT = "agent-ada"
LIMIT_SECONDS = 10
HIM = party(secrets.token_hex(8), PartyKind.AGENT)
ADA = party(secrets.token_hex(8))


def a_turn(through: int, minutes: int = 0) -> TurnTold:
    occasion = Lines(MORNING.generation, frozenset({through}), missed=False)
    return TurnTold(LATER + timedelta(minutes=minutes), APP, MORNING.place, occasion, aloud=True, through=through)


def appended(first: int, *entries, told=(), first_told: int = 0, left_out: int = 0) -> HistoryDelta:
    return HistoryDelta(first, tuple(entries), first_told, tuple(told), left_out)


def recorded(first: int, *entries, left_out: int = 0) -> HistoryDelta:
    """A delta that appends the entries to his history, from the ordinal ``first``, and hands them to the record."""
    return HistoryDelta(first, tuple(entries), 0, (), left_out, kept_first=first, kept=tuple(entries))


def written_by_an_older_release(database: DatabaseTarget, first: int, *entries) -> None:
    """Entries in his history that a release before the record's ``history_json`` wrote, from the ordinal ``first``."""
    for ordinal, each in enumerate(entries, start=first):
        run_sql(
            database,
            "INSERT INTO history_entries VALUES (:client_id, :ordinal, now(), :stored)",
            {"client_id": AGENT, "ordinal": ordinal, "stored": json.dumps(stored_entry(each))},
        )


HISTORY_JSON_IS_NULL = column("history_json").is_(None)
STAMPED = Stamp(HIM, (HIM, ADA), (HIM, ADA), HIM)


async def test_a_new_owner_gets_the_next_generation_and_reading_it_gives_the_same(histories):
    assert await histories.generation(AGENT) is None

    first = await histories.take_over(AGENT)
    second = await histories.take_over(AGENT)

    assert second > first
    assert await histories.generation(AGENT) == second
    assert await histories.generation(OTHER_AGENT) is None


async def test_the_history_loads_every_appended_entry_and_answered_turn_in_order_and_no_other_agents(histories):
    view = ViewSeen(APP, TABLE, a_view(3), LATER)
    mine = await histories.take_over(AGENT)
    others = await histories.take_over(OTHER_AGENT)

    await histories.write(AGENT, mine, appended(0, said(1, "first"), an_act(), told=[a_turn(2)]), NO_TURNS_KEPT)
    await histories.write(OTHER_AGENT, others, appended(0, said(1, "not his")), NO_TURNS_KEPT)
    await histories.write(
        AGENT, mine, appended(2, view, a_sentence(), told=[a_turn(4, minutes=1)], first_told=1), NO_TURNS_KEPT
    )

    assert await histories.load(AGENT) == KeptHistory(
        0, (said(1, "first"), an_act(), view, a_sentence()), 0, (a_turn(2), a_turn(4, minutes=1))
    )


async def test_an_act_of_his_loads_with_its_stamp_after_a_takeover_and_one_kept_before_the_stamps_loads_unstamped(
    histories, database
):
    stamp = Stamp(HIM, (HIM, ADA), (HIM, ADA), HIM)
    acts = [replace(each, stamp=stamp) for each in (an_act(), a_sentence(), a_skill_read(), a_tools_load())]
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, *acts), NO_TURNS_KEPT)
    stored = {key: value for key, value in stored_entry(an_act(tool="older")).items() if key != "stamp"}
    run_sql(
        database,
        "INSERT INTO history_entries VALUES (:client_id, :ordinal, now(), :stored)",
        {"client_id": AGENT, "ordinal": len(acts), "stored": json.dumps(stored)},
    )

    loaded = await histories.load(AGENT)

    assert loaded.entries == (*acts, an_act(tool="older"))


async def test_answered_turns_load_in_the_order_they_were_appended_whatever_their_wall_time(histories):
    mine = await histories.take_over(AGENT)
    at_the_same_time = [a_turn(1), a_turn(2)]
    earlier = a_turn(2, minutes=-1)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=at_the_same_time), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, appended(2, told=[earlier], first_told=2), NO_TURNS_KEPT)

    assert (await histories.load(AGENT)).told == (*at_the_same_time, earlier)


async def test_an_agent_with_no_history_loads_an_empty_one(histories):
    assert await histories.load(AGENT) == KeptHistory(0, (), 0, ())


async def test_entries_that_left_the_history_and_the_turns_that_told_only_them_are_gone_after_the_write(histories):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=[a_turn(1), a_turn(2, 1)]), NO_TURNS_KEPT
    )

    await histories.write(
        AGENT, mine, appended(2, said(3, "c"), told=[a_turn(3, 2)], first_told=2, left_out=1), NO_TURNS_KEPT
    )

    assert await histories.load(AGENT) == KeptHistory(1, (said(2, "b"), said(3, "c")), 1, (a_turn(2, 1), a_turn(3, 2)))


async def test_a_load_that_meets_a_write_in_flight_gives_the_history_before_or_after_it_never_a_mix(
    histories, database
):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=[a_turn(1), a_turn(2, 1)]), NO_TURNS_KEPT
    )
    before = await histories.load(AGENT)
    first_left = ("DELETE FROM history_entries WHERE ordinal < 1", "DELETE FROM answered_turns WHERE through <= 1")

    with uncommitted_behind_a_lock(database, "answered_turns", first_left) as commit:
        loading = asyncio.create_task(histories.load(AGENT))
        async with asyncio.timeout(LIMIT_SECONDS):
            await until_a_statement_waits(database)
        commit()
        loaded = await loading

    assert loaded in (before, await histories.load(AGENT))


async def test_a_delta_written_again_after_an_unknown_outcome_changes_nothing(histories):
    mine = await histories.take_over(AGENT)
    delta = appended(0, said(1, "once"), told=[a_turn(1)])
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)

    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)

    assert await histories.load(AGENT) == KeptHistory(0, (said(1, "once"),), 0, (a_turn(1),))


@pytest.mark.parametrize("taken_over", [True, False], ids=["taken over since", "never owned"])
async def test_a_write_with_a_generation_that_is_not_current_is_refused_and_changes_nothing(histories, taken_over):
    stale = 0
    if taken_over:
        stale = await histories.take_over(AGENT)
        current = await histories.take_over(AGENT)
        await histories.write(AGENT, current, appended(0, said(1, "kept"), told=[a_turn(1)]), NO_TURNS_KEPT)
    before = await histories.load(AGENT)
    delta = appended(1, said(2, "stale"), told=[a_turn(2, 1)], first_told=1, left_out=1)

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, delta, KeptTurns(unanswered=1))

    assert await histories.load(AGENT) == before


@pytest.mark.parametrize("seqs", [frozenset({3}), frozenset[int]()], ids=["with a line", "a hold with no line"])
async def test_the_turns_written_last_load_with_the_history_whether_a_delta_came_with_them_or_not(histories, seqs):
    mine = await histories.take_over(AGENT)
    due = KeptDue(APP, TABLE, Lines("first-generation", seqs, missed=bool(seqs), traceparent=None))
    reading = Reading("first-generation", 3, VoiceState.UNAVAILABLE)
    await histories.write(AGENT, mine, appended(0, said(1, "kept")), KeptTurns((KeptCheckpoint(APP, TABLE, None),)))
    paused = KeptTurns((KeptCheckpoint(APP, TABLE, reading),), (due,), 2, LATER)

    await histories.write(AGENT, mine, None, paused)

    assert await histories.load(AGENT) == KeptHistory(0, (said(1, "kept"),), 0, (), paused)


def some_turns() -> KeptTurns:
    reading = Reading("first-generation", 3, VoiceState.UNAVAILABLE)
    due = KeptDue(APP, TABLE, Lines("first-generation", frozenset({4}), missed=False, traceparent=None))
    return KeptTurns((KeptCheckpoint(APP, TABLE, reading),), (due,), 1, LATER)


async def nothing_between(database: DatabaseTarget) -> None:
    pass


async def erased(database: DatabaseTarget) -> None:
    memory = PostgresMemory(database)
    try:
        await memory.erase_agent(AGENT)
    finally:
        await memory.close()


async def taken_over_by_a_release_that_keeps_no_turns(database: DatabaseTarget) -> None:
    run_sql(database, "UPDATE agent_owner SET generation = generation + 1")


@pytest.mark.parametrize(
    ("between", "resumed"),
    [
        (nothing_between, some_turns()),
        (erased, some_turns()),
        (taken_over_by_a_release_that_keeps_no_turns, NO_TURNS_KEPT),
    ],
    ids=["nothing", "an erase", "a release that keeps no turns"],
)
async def test_a_takeover_resumes_the_turns_unless_a_release_that_keeps_none_served_him_since(
    histories, database, between, resumed
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, None, some_turns())
    await between(database)

    await histories.take_over(AGENT)

    assert (await histories.load(AGENT)).turns == resumed


@pytest.mark.parametrize(
    "stored",
    ['{"entry": "dream", "text": "held"}', "null", '["held"]', '"held"'],
    ids=["unknown kind", "null", "array", "string"],
)
async def test_a_stored_entry_that_is_no_entry_loads_as_a_defect_that_holds_none_of_it(histories, database, stored):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "kept")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE history_entries SET entry = :stored", {"stored": stored})

    with pytest.raises(StoreDefectError) as defect:
        await histories.load(AGENT)

    assert "held" not in str(defect.value)
    assert defect.value.__cause__ is None


ROW_COLUMNS = ("ordinal", "kind", "app", "place_kind", "place_id", "generation", "own", "speaker")


async def test_every_entry_is_kept_with_its_ordinal_its_kind_the_room_it_was_taken_in_and_who_said_or_did_it(
    histories, database
):
    mine = await histories.take_over(AGENT)
    own_line = replace(said(1, "mine"), own=True)
    view = ViewSeen(APP, TABLE, a_view(2), LATER, generation="morning")
    call = an_act(app="https://target.test/mcp", room=Room(APP, TABLE, "evening"))
    entries = (own_line, said(2, "yours", name="Bo"), view, call, a_sentence(generation="morning"), a_skill_read())

    await histories.write(AGENT, mine, recorded(5, *entries), NO_TURNS_KEPT)

    assert kept_record(database, *ROW_COLUMNS) == [
        (5, "line", APP, "call", "room-7", "morning", True, None),
        (6, "line", APP, "call", "room-7", "morning", False, "Bo"),
        (7, "view", APP, "table", "table-1", "morning", False, None),
        (8, "act", APP, "table", "table-1", "evening", True, None),
        (9, "speech", APP, "call", "room-7", "morning", True, None),
        (10, "skill", APP, None, None, None, True, None),
    ]


async def test_a_call_a_release_before_the_room_took_is_kept_under_its_target_app_without_place_or_visit(
    histories, database
):
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, recorded(0, an_act(app="https://target.test/mcp")), NO_TURNS_KEPT)

    assert kept_record(database, *ROW_COLUMNS) == [(0, "act", "https://target.test/mcp", None, None, None, True, None)]


async def test_the_record_holds_the_entry_as_json_with_a_call_s_arguments_and_result(histories, database):
    mine = await histories.take_over(AGENT)
    call = an_act(arguments={"card": "jack"}, room=Room(APP, TABLE, "morning"))

    await histories.write(AGENT, mine, recorded(0, call), NO_TURNS_KEPT)

    ((stored,),) = kept_record(database, "entry")
    assert stored == json.loads(json.dumps(stored_entry(call)))
    assert stored["arguments"] == {"card": "jack"}
    assert stored["outcome"]["text"] == "posted"


async def test_what_the_cut_drops_from_his_history_stays_in_the_record_and_so_does_what_entered_and_left_between_writes(
    histories, database
):
    mine = await histories.take_over(AGENT)
    view = ViewSeen(APP, TABLE, a_view(3), LATER)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), view), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, recorded(2, said(2, "b"), said(3, "c"), left_out=3), NO_TURNS_KEPT)

    assert (await histories.load(AGENT)).first == 3
    assert [(ordinal, kind) for ordinal, kind, *_ in kept_record(database, *ROW_COLUMNS)] == [
        (0, "line"),
        (1, "view"),
        (2, "line"),
        (3, "line"),
    ]


async def test_a_delta_that_hands_over_entries_the_history_has_no_more_keeps_them_and_changes_nothing_else(
    histories, database
):
    mine = await histories.take_over(AGENT)
    delta = HistoryDelta(5, (), 0, (), 5, kept_first=2, kept=(said(1, "a"), said(2, "b")))

    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [2, 3]
    assert await histories.load(AGENT) == KeptHistory(4, (), 0, ())


async def test_a_delta_that_hands_over_nothing_to_keep_leaves_the_record_as_it_is(histories, database):
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, appended(0, said(1, "a")), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal") == []


async def test_writing_an_entry_again_at_its_ordinal_changes_nothing_and_the_held_row_keeps_its_first_form(
    histories, database
):
    mine = await histories.take_over(AGENT)
    first = said(1, "as first written")
    await histories.write(AGENT, mine, recorded(0, first), NO_TURNS_KEPT)
    again = replace(first, text="as a later release writes it", name="Ada")

    await histories.write(AGENT, mine, recorded(0, again), NO_TURNS_KEPT)
    await histories.write(AGENT, mine, recorded(0, first), NO_TURNS_KEPT)

    ((stored, speaker),) = kept_record(database, "entry", "speaker")
    assert (stored["text"], speaker) == ("as first written", "Bo")


@pytest.mark.parametrize(
    "reused",
    [
        replace(said(1, "later"), first_read_at=LATER + timedelta(minutes=1)),
        ViewSeen(APP, TABLE, a_view(1), LATER),
    ],
    ids=["another time", "another kind"],
)
async def test_an_ordinal_reused_with_another_time_or_kind_is_a_store_defect_that_takes_nothing_of_the_write(
    histories, database, reused
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "held")), NO_TURNS_KEPT)
    delta = HistoryDelta(1, (said(2, "new"),), 0, (), 0, kept_first=0, kept=(reused, said(2, "new")))

    with pytest.raises(OrdinalReusedError) as defect:
        await histories.write(AGENT, mine, delta, KeptTurns(unanswered=3))

    assert str(defect.value) == STORE_DEFECT_CODE
    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [0]
    assert await histories.load(AGENT) == KeptHistory(0, (said(1, "held"),), 0, ())


async def test_text_no_text_column_takes_is_kept_with_a_replacement_so_the_write_goes_through(histories, database):
    mine = await histories.take_over(AGENT)
    line = replace(
        said(1, "a\x00b \ud800"), name="Ada\x00", visit=replace(MORNING, place=PlaceRef(kind="c", id="r\x00"))
    )

    await histories.write(AGENT, mine, recorded(0, line), NO_TURNS_KEPT)

    ((stored, speaker, place_id),) = kept_record(database, "entry", "speaker", "place_id")
    assert (stored["text"], speaker, place_id) == ("a\ufffdb \ufffd", "Ada\ufffd", "r\ufffd")


async def test_a_call_s_arguments_are_kept_with_a_replacement_for_what_jsonb_refuses_in_a_list_a_value_or_a_key(
    histories, database
):
    mine = await histories.take_over(AGENT)
    call = an_act(arguments={"k\x00ey": ["a\x00b", {"inner": "\ud800", "count": 2}]})

    await histories.write(AGENT, mine, recorded(0, call), NO_TURNS_KEPT)

    ((stored,),) = kept_record(database, "entry")
    assert stored["arguments"] == {"k\ufffdey": ["a\ufffdb", {"inner": "\ufffd", "count": 2}]}


async def test_a_delta_with_more_entries_than_one_statement_takes_is_kept_whole(histories, database):
    count = record_columns.RECORD_ROWS_PER_STATEMENT + 1
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, recorded(0, *(said(seq, "a") for seq in range(count))), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == list(range(count))


async def test_a_write_the_generation_refuses_keeps_nothing(histories, database):
    stale = await histories.take_over(AGENT)
    await histories.take_over(AGENT)
    delta = recorded(0, said(1, "stale"))

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, delta, NO_TURNS_KEPT)

    assert kept_record(database, "ordinal") == []


async def test_kept_records_count_each_agents_entries_by_kind_with_their_first_and_last_time(histories):
    mine, others = await histories.take_over(AGENT), await histories.take_over(OTHER_AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), an_act(), said(2, "b")), NO_TURNS_KEPT)
    await histories.write(OTHER_AGENT, others, recorded(0, a_sentence()), NO_TURNS_KEPT)

    kept = await histories.kept_records(AGENT)

    assert [(each.client_id, each.kind, each.entries) for each in kept] == [(AGENT, "act", 1), (AGENT, "line", 2)]
    assert (kept[0].first_at, kept[0].last_at) == (an_act().at, an_act().at)
    assert (kept[1].first_at, kept[1].last_at) == (LATER, LATER)
    assert [each.client_id for each in await histories.kept_records(None)] == [OTHER_AGENT, AGENT, AGENT]


BOTH_SETTINGS = pytest.mark.parametrize("keeping_record", [True, False], ids=["with a memory", "without a memory"])


def one_of_each_kind():
    return (
        said(1, "line"),
        ViewSeen(APP, TABLE, a_view(1), LATER),
        an_act(),
        a_sentence(),
        a_skill_read(),
        a_tools_load(),
    )


@BOTH_SETTINGS
async def test_a_takeover_writes_back_every_entry_his_history_holds_as_a_row_that_holds_its_json_though_nothing_changed(
    histories, database, keeping_record
):
    entries = one_of_each_kind()
    written_by_an_older_release(database, 3, *entries)

    await histories.take_over(AGENT)

    rows = kept_record(database, "ordinal", "kind", "kept", "history_json")
    assert [(ordinal, kind, kept) for ordinal, kind, kept, _ in rows] == [
        (3, "line", keeping_record),
        (4, "view", keeping_record),
        (5, "act", keeping_record),
        (6, "speech", keeping_record),
        (7, "skill", False),
        (8, "load", False),
    ]
    assert [entry_from_stored(json.loads(stored)) for *_, stored in rows] == list(entries)


async def test_the_json_of_a_row_is_the_text_his_history_holds_whatever_its_keys_numbers_and_characters(
    histories, database
):
    state = {"z": 1e20, "a": ["b\x00c", {"y": 1, "x": 2}], "n\x00": None}
    entries = (
        ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state=state), LATER),
        an_act(arguments=state),
        said(1, "ä\x00 \ud800 ♠"),
    )
    written_by_an_older_release(database, 0, *entries)

    await histories.take_over(AGENT)

    stored = kept_record(database, "history_json")
    assert stored == kept_history(database, "entry")
    assert [entry_from_stored(json.loads(str(text))) for (text,) in stored] == list(entries)


async def test_the_json_of_a_row_names_no_account_though_the_entry_carried_a_stamp_and_a_request(histories, database):
    mine = await histories.take_over(AGENT)
    call = replace(an_act(), stamp=STAMPED, derived_from=(ADA.principal,))

    await histories.write(AGENT, mine, recorded(0, call), NO_TURNS_KEPT)

    ((stored, entry),) = kept_record(database, "history_json", "entry")
    assert ADA.principal.sub not in str(stored)
    assert ADA.principal.sub not in json.dumps(entry)
    assert json.loads(str(stored)) == entry


@BOTH_SETTINGS
async def test_taking_an_entry_after_a_takeover_keeps_its_row_unless_it_is_a_skill_a_load_or_nothing_is_kept(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, recorded(0, *one_of_each_kind()), NO_TURNS_KEPT)

    assert kept_record(database, "kind", "kept", HISTORY_JSON_IS_NULL) == [
        ("line", keeping_record, False),
        ("view", keeping_record, False),
        ("act", keeping_record, False),
        ("speech", keeping_record, False),
        ("skill", False, False),
        ("load", False, False),
    ]


def delta_that_lets_go(first: int, left_out: int) -> HistoryDelta:
    return HistoryDelta(first, (), 0, (), left_out)


async def test_the_cut_deletes_the_rows_nothing_keeps_and_a_skill_and_a_load_and_the_others_lose_their_json(
@BOTH_SETTINGS
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (said(1, "a"), said(2, "b"), a_skill_read(), a_tools_load(), said(3, "c"), said(4, "d"))
    await histories.write(AGENT, mine, recorded(0, *entries), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, delta_that_lets_go(6, 5), NO_TURNS_KEPT)

    left = [0, 1, 4, 5] if keeping_record else [5]
    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == [(ordinal, ordinal < 5) for ordinal in left]


async def test_what_the_cut_leaves_a_row_that_holds_no_json_is_no_concern_of_it(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), said(2, "b")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET history_json = NULL, kept = false")

    await histories.write(AGENT, mine, delta_that_lets_go(2, 2), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [0, 1]


@BOTH_SETTINGS
async def test_an_entry_that_entered_and_left_between_two_writes_leaves_a_row_only_when_the_record_is_kept(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (said(1, "a"), said(2, "b"), said(3, "c"))

    await histories.write(AGENT, mine, recorded(0, *entries, left_out=2), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == (
        [(0, True), (1, True), (2, False)] if keeping_record else [(2, False)]
    )


@BOTH_SETTINGS
async def test_a_delta_written_again_after_a_lost_acknowledgement_leaves_the_rows_and_people_of_the_first_write(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (replace(said(1, "a"), stamp=STAMPED), said(2, "b"))
    delta = recorded(0, *entries)
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    people = kept_people(database, "id")

    await histories.write(AGENT, mine, replace(delta, left_out=1), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == ([0, 1] if keeping_record else [1])
    assert kept_people(database, "id") == (people if keeping_record else [])


def named_by_rows(database: DatabaseTarget) -> set[int]:
    """The people ids the rows of the record name, in their party columns and ``derived_from``."""
    named: set[int] = set()
    for speaker, audience, present, origin, derived_from in kept_record(database, *STAMP_COLUMNS, "derived_from"):
        parties = [speaker, origin, *(audience or ()), *(present or ())]
        named |= {each["people_id"] for each in parties if each is not None} | set(derived_from or ())
    return named


async def test_a_cut_frees_the_people_only_the_rows_it_deleted_named_and_keeps_those_a_row_left_names(
    histories, database
):
    only_him = replace(said(1, "a"), stamp=Stamp(HIM, (HIM,), (HIM,), HIM))
    both = replace(said(2, "b"), stamp=Stamp(ADA, (HIM, ADA), (HIM, ADA), None))
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, only_him, both, said(3, "c")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false")

    await histories.write(AGENT, mine, delta_that_lets_go(3, 1), NO_TURNS_KEPT)

    assert set(people_by_subject(database).values()) == named_by_rows(database)
    assert set(people_by_subject(database)) == {HIM.principal.sub, ADA.principal.sub}


async def test_a_cut_keeps_a_person_a_decision_with_no_ordinal_names_and_frees_the_others(histories, database):
    mine = await histories.take_over(AGENT)
    decision = replace(a_hold_decision(), stamp=Stamp(ADA, None, None, None))
    entries = (
        replace(said(1, "a"), stamp=Stamp(ADA, (HIM,), None, None)),
        replace(said(2, "b"), stamp=Stamp(HIM, None, None, None)),
    )
    delta = replace(recorded(0, *entries), untold_first=0, untold=(decision,))
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false WHERE ordinal IS NOT NULL")

    await histories.write(AGENT, mine, delta_that_lets_go(2, 2), NO_TURNS_KEPT)

    assert set(people_by_subject(database)) == {ADA.principal.sub}
    assert named_by_rows(database) == set(people_by_subject(database).values())


async def test_a_line_keep_that_names_a_person_a_cut_frees_ends_with_the_person_kept(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, recorded(0, replace(said(1, "a"), stamp=Stamp(ADA, None, None, None)), said(2, "b")), NO_TURNS_KEPT
    )
    run_sql(database, "UPDATE kept_entries SET kept = false")
    ada = people_by_subject(database)[ADA.principal.sub]
    keep = [
        "SELECT client_id FROM agent_owner WHERE client_id = 'agent-mozart' FOR SHARE",
        text(
            "INSERT INTO kept_entries (client_id, at, kind, app, own, entry, speaker_id) VALUES ('agent-mozart', now(),"
            " 'line', 'app', false, '{}', CAST(:speaker AS jsonb))"
        ).bindparams(speaker=json.dumps({"people_id": ada, "kind": "person"})),
    ]

    with uncommitted(database, keep) as commit:
        cutting = asyncio.create_task(histories.write(AGENT, mine, delta_that_lets_go(2, 1), NO_TURNS_KEPT))
        async with asyncio.timeout(LIMIT_SECONDS):
            await until_a_statement_waits(database)
        commit()
        await cutting

    assert people_by_subject(database) == {ADA.principal.sub: ada}
    assert named_by_rows(database) == {ada}


async def written_by_a_runner_without_a_memory(other_histories, *entries) -> int:
    generation = await other_histories.take_over(AGENT)
    await other_histories.write(AGENT, generation, recorded(0, *entries), NO_TURNS_KEPT)
    return generation


async def test_a_takeover_with_a_memory_keeps_every_row_a_runner_without_one_wrote_except_a_skill_and_a_load(
    histories, other_histories, database
):
    await written_by_a_runner_without_a_memory(other_histories, *one_of_each_kind())
    assert {kept for *_, kept in kept_record(database, "ordinal", "kept")} == {False}

    await histories.take_over(AGENT)

    assert kept_record(database, "kind", "kept") == [
        ("line", True),
        ("view", True),
        ("act", True),
        ("speech", True),
        ("skill", False),
        ("load", False),
    ]


async def test_what_a_runner_without_a_memory_wrote_stays_kept_once_a_takeover_with_one_took_it(
    histories, other_histories, database
):
    await written_by_a_runner_without_a_memory(other_histories, said(1, "a"), said(2, "b"), said(3, "c"))
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, delta_that_lets_go(3, 2), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", "kept", HISTORY_JSON_IS_NULL) == [
        (0, True, True),
        (1, True, True),
        (2, True, False),
    ]


@BOTH_SETTINGS
async def test_a_takeover_cuts_the_json_below_the_first_entry_his_history_holds_a_history_an_older_release_cut(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), said(2, "b"), said(3, "c")), NO_TURNS_KEPT)
    run_sql(database, "DELETE FROM history_entries WHERE ordinal < 2")

    await histories.take_over(AGENT)

    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == (
        [(0, True), (1, True), (2, False)] if keeping_record else [(2, False)]
    )


@BOTH_SETTINGS
async def test_a_takeover_cuts_the_json_of_every_row_when_an_older_release_emptied_his_history(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), said(2, "b")), NO_TURNS_KEPT)
    run_sql(database, "DELETE FROM history_entries")

    await histories.take_over(AGENT)

    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == ([(0, True), (1, True)] if keeping_record else [])


@BOTH_SETTINGS
async def test_a_history_an_older_release_cut_and_wrote_beside_the_record_holds_json_for_every_entry_after_a_takeover(
    histories, database
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, said(1, "a"), said(2, "b"), said(3, "c")), NO_TURNS_KEPT)
    # An older release cuts his history and appends to it, and keeps a row without the json for each entry.
    run_sql(database, "UPDATE kept_entries SET history_json = NULL")
    run_sql(database, "DELETE FROM history_entries WHERE ordinal < 1")
    written_by_an_older_release(database, 3, said(4, "d"))
    run_sql(
        database,
        "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry)"
        " VALUES (:client_id, 3, :at, 'line', 'app', false, CAST(:entry AS jsonb))",
        {"client_id": AGENT, "at": LATER, "entry": json.dumps(stored_entry(said(4, "d")))},
    )

    await histories.take_over(AGENT)

    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == [(0, True), (1, False), (2, False), (3, False)]


def stored_without(key: str):
    def shaped(stored: dict) -> dict:
        return {name: value for name, value in stored.items() if name != key}

    return shaped


@pytest.mark.parametrize(
    ("entry", "as_older_release_stored_it"),
    [
        (replace(an_act(room=Room(APP, TABLE, "evening")), stamp=STAMPED, derived_from=(ADA.principal,)), dict),
        (an_act(room=Room(APP, TABLE, "evening")), stored_without("stamp")),
        (an_act(), stored_without("room")),
    ],
    ids=["kept without history_json", "before the stamps", "before the room"],
)
async def test_a_takeover_brings_a_row_without_json_to_the_current_form_and_keeps_its_parties_and_requests(
    histories, database, entry, as_older_release_stored_it
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, recorded(0, entry), NO_TURNS_KEPT)
    older = json.dumps(as_older_release_stored_it(stored_entry(replace(entry, stamp=Stamp(), derived_from=None))))
    run_sql(database, "UPDATE history_entries SET entry = :older", {"older": older})
    run_sql(database, "UPDATE kept_entries SET history_json = NULL, entry = CAST(:older AS jsonb)", {"older": older})
    held_as = kept_record(database, *STAMP_COLUMNS, "derived_from", "app", "own")

    await histories.take_over(AGENT)

    ((stored, brought),) = kept_record(database, "history_json", "entry")
    assert json.loads(str(stored)) == brought
    assert brought["entry"] == "act"
    assert {"stamp", "room"} <= brought.keys()
    assert kept_record(database, *STAMP_COLUMNS, "derived_from", "app", "own") == held_as


@pytest.mark.parametrize(
    "reused",
    [
        replace(said(1, "later"), first_read_at=LATER + timedelta(minutes=1)),
        ViewSeen(APP, TABLE, a_view(1), LATER),
    ],
    ids=["another time", "another kind"],
)
async def test_a_takeover_over_a_record_that_holds_another_time_or_kind_at_an_ordinal_is_refused_and_takes_nothing(
    histories, database, reused
):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, HistoryDelta(0, (), 0, (), 0, kept_first=0, kept=(reused,)), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET history_json = NULL")
    written_by_an_older_release(database, 0, said(1, "held"))

    with pytest.raises(OrdinalReusedError) as defect:
        await histories.take_over(AGENT)

    assert str(defect.value) == STORE_DEFECT_CODE
    assert await histories.generation(AGENT) == mine
    assert kept_record(database, HISTORY_JSON_IS_NULL) == [(True,)]


async def test_a_write_of_a_generation_a_takeover_renewed_is_refused_and_changes_nothing_of_what_it_wrote_back(
    histories, database
):
    stale = await histories.take_over(AGENT)
    await histories.write(AGENT, stale, recorded(0, said(1, "a")), NO_TURNS_KEPT)
    await histories.take_over(AGENT)
    held = kept_record(database, "ordinal", "history_json")

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, recorded(1, said(2, "b"), left_out=1), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", "history_json") == held
