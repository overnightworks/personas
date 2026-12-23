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
from agents.member import Parties, PartyKind, PlaceRef, PlaceView, VoiceState
from sqlalchemy import Text, column, text
from sqlalchemy import cast as sql_cast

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
from personas.failures import (
    STORE_DEFECT_CODE,
    AgentRowsDefectError,
    OrdinalReusedError,
    StaleGenerationError,
)
from personas.memory import PostgresMemory
from personas.stored import stored_entry, stored_turn
from tests.support.history import (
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
    HISTORY_JSON_IS_NULL,
    answered_turn_rows,
    kept_history,
    kept_people,
    kept_record,
    named_by_id,
    named_by_rows,
    people_by_subject,
    run_sql,
    uncommitted,
    uncommitted_behind_a_lock,
    until_a_statement_waits,
)
from tests.support.standings import AGENT, APP, SECOND_AGENT, party

if TYPE_CHECKING:
    from sqlalchemy import TextClause

    from personas.config import DatabaseTarget

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

LIMIT_SECONDS = 10
HIM = party(secrets.token_hex(8), PartyKind.AGENT)
ADA = party(secrets.token_hex(8))
BO = party(secrets.token_hex(8))


def a_turn(through: int, minutes: int = 0, listeners: Parties | None = None) -> TurnTold:
    occasion = Lines(MORNING.generation, frozenset({through}), missed=False)
    return TurnTold(
        LATER + timedelta(minutes=minutes),
        APP,
        MORNING.place,
        occasion,
        aloud=True,
        through=through,
        listeners=listeners,
    )


def appended(first: int, *entries, told=(), first_told: int = 0, left_out: int = 0) -> HistoryDelta:
    """A delta that appends the entries to his history, from the ordinal ``first``, and hands them to the record."""
    return HistoryDelta(first_told, tuple(told), left_out, kept_first=first, kept=tuple(entries))


STAMPED = Stamp(HIM, (HIM, ADA), (HIM, ADA), HIM)
BOTH_SETTINGS = pytest.mark.parametrize("keeping_record", [True, False], ids=["with a memory", "without a memory"])


async def test_a_new_owner_gets_the_next_generation_and_reading_it_gives_the_same(histories):
    assert await histories.generation(AGENT) is None

    first = await histories.take_over(AGENT)
    second = await histories.take_over(AGENT)

    assert second > first
    assert await histories.generation(AGENT) == second
    assert await histories.generation(SECOND_AGENT) is None


async def test_the_history_loads_every_appended_entry_and_answered_turn_in_order_and_no_other_agents(histories):
    view = ViewSeen(APP, TABLE, a_view(3), LATER)
    mine = await histories.take_over(AGENT)
    others = await histories.take_over(SECOND_AGENT)

    await histories.write(AGENT, mine, appended(0, said(1, "first"), an_act(), told=[a_turn(2)]), NO_TURNS_KEPT)
    await histories.write(SECOND_AGENT, others, appended(0, said(1, "not his")), NO_TURNS_KEPT)
    await histories.write(
        AGENT, mine, appended(2, view, a_sentence(), told=[a_turn(4, minutes=1)], first_told=1), NO_TURNS_KEPT
    )

    assert await histories.load(AGENT) == KeptHistory(
        0, (said(1, "first"), an_act(), view, a_sentence()), 0, (a_turn(2), a_turn(4, minutes=1))
    )


async def test_answered_turns_load_in_the_order_they_were_appended_whatever_their_wall_time(histories):
    mine = await histories.take_over(AGENT)
    at_the_same_time = [a_turn(1), a_turn(2)]
    earlier = a_turn(2, minutes=-1)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=at_the_same_time), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, appended(2, told=[earlier], first_told=2), NO_TURNS_KEPT)

    assert (await histories.load(AGENT)).told == (*at_the_same_time, earlier)


async def test_a_write_inserts_no_history_entries_row_and_his_history_loads_from_the_record(histories, database):
    mine = await histories.take_over(AGENT)
    entries = (said(1, "a"), an_act())

    await histories.write(AGENT, mine, appended(0, *entries, told=[a_turn(2)]), NO_TURNS_KEPT)

    assert kept_history(database, "ordinal") == []
    assert await histories.load(AGENT) == KeptHistory(0, entries, 0, (a_turn(2),))


async def test_an_agent_with_no_history_loads_an_empty_one(histories):
    assert await histories.load(AGENT) == KeptHistory(0, (), 0, ())


@BOTH_SETTINGS
async def test_a_history_of_every_kind_with_its_stamps_and_requests_loads_from_the_record_alone(
    histories, database, keeping_record
):
    people = (ADA.principal,)
    entries = (
        replace(said(1, "a"), stamp=STAMPED),
        replace(ViewSeen(APP, TABLE, a_view(1), LATER), stamp=STAMPED),
        replace(an_act(), stamp=STAMPED, derived_from=people),
        replace(a_sentence(), stamp=STAMPED, derived_from=()),
        replace(a_skill_read(), stamp=STAMPED, derived_from=people),
        replace(a_tools_load(), stamp=STAMPED, derived_from=None),
    )
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(3, *entries, told=[a_turn(8)], first_told=2), NO_TURNS_KEPT)

    assert await histories.load(AGENT) == KeptHistory(3, entries, 2, (a_turn(8),))


async def test_a_row_with_no_party_columns_and_no_derived_from_loads_unstamped_and_unknown(histories, database):
    mine = await histories.take_over(AGENT)
    stamped = replace(an_act(), stamp=STAMPED, derived_from=(ADA.principal,))
    await histories.write(AGENT, mine, appended(0, stamped), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET speaker_id = NULL, audience = NULL, present = NULL, origin = NULL")
    run_sql(database, "UPDATE kept_entries SET derived_from = NULL")

    assert (await histories.load(AGENT)).entries == (an_act(),)


async def test_what_only_the_history_entries_table_holds_is_no_part_of_his_history_and_a_takeover_adds_no_row(
    histories, database
):
    run_sql(
        database,
        "INSERT INTO history_entries VALUES (:client_id, 0, now(), :stored)",
        {"client_id": AGENT, "stored": json.dumps(stored_entry(said(1, "only here")))},
    )

    await histories.take_over(AGENT)

    assert kept_record(database, "ordinal") == []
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


async def test_a_load_that_meets_a_delete_of_a_person_between_its_statements_gives_the_history_before_it(
    histories, database
):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, appended(0, replace(said(1, "a"), stamp=STAMPED), told=[a_turn(1)]), NO_TURNS_KEPT
    )
    before = await histories.load(AGENT)
    left = ("DELETE FROM kept_entries", "DELETE FROM people")

    with uncommitted_behind_a_lock(database, "people", left) as commit:
        loading = asyncio.create_task(histories.load(AGENT))
        async with asyncio.timeout(LIMIT_SECONDS):
            await until_a_statement_waits(database)
        commit()
        loaded = await loading

    assert loaded == before
    assert before.entries == (replace(said(1, "a"), stamp=STAMPED),)
    assert await histories.load(AGENT) == KeptHistory(0, (), 0, (a_turn(1),))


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
    ("stored", "read"),
    [(None, None), ("null", None), ("[]", ())],
    ids=["sql null stays unknown", "json null stays unknown", "an empty list stays nobody"],
)
async def test_a_party_list_column_that_names_no_one_loads_as_it_was_written(histories, database, stored, read):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, appended(0, replace(said(1, "a"), stamp=STAMPED), told=[a_turn(1)]), some_turns()
    )
    run_sql(
        database,
        "UPDATE kept_entries SET audience = CAST(:stored AS jsonb), present = CAST(:stored AS jsonb)",
        {"stored": stored},
    )
    run_sql(database, "UPDATE answered_turns SET listeners = CAST(:stored AS jsonb)", {"stored": stored})

    loaded = await histories.load(AGENT)

    stamp = loaded.entries[0].stamp
    assert (stamp.audience, stamp.present, loaded.told[0].listeners) == (read, read, read)


NO_ENTRY = pytest.mark.parametrize(
    "stored",
    ['{"entry": "dream", "text": "held"}', "null", '["held"]', '"held"', "not json held"],
    ids=["unknown kind", "null", "array", "string", "no json"],
)


@NO_ENTRY
async def test_a_stored_entry_that_is_no_entry_loads_as_a_defect_that_holds_none_of_it(histories, database, stored):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "kept")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET history_json = :stored", {"stored": stored})

    with pytest.raises(AgentRowsDefectError) as defect:
        await histories.load(AGENT)

    assert str(defect.value) == STORE_DEFECT_CODE
    assert defect.value.__cause__ is None


def setting_listeners(value: str) -> TextClause:
    return text("UPDATE answered_turns SET listeners = CAST(:listeners AS jsonb)").bindparams(listeners=value)


LISTENERS_RUINED_BY_NO_WRITE = {
    "a turn's listeners that are no list": setting_listeners('{"people_id": 1, "kind": "person"}'),
    "a turn's listener without an id": setting_listeners('[{"kind": "person"}]'),
    "a turn's listener id that is no number": setting_listeners('[{"people_id": "x", "kind": "person"}]'),
    "a turn's listener that is no object": setting_listeners("[1]"),
}


PARTY_LISTS_THAT_ARE_NO_LIST = {
    "an audience that is an empty object": "UPDATE kept_entries SET audience = CAST('{}' AS jsonb)",
    "an audience that is empty text": """UPDATE kept_entries SET audience = CAST('""' AS jsonb)""",
    "a present that is an empty object": "UPDATE kept_entries SET present = CAST('{}' AS jsonb)",
    "a present that is empty text": """UPDATE kept_entries SET present = CAST('""' AS jsonb)""",
    "a turn's listeners that are an empty object": setting_listeners("{}"),
    "a turn's listeners that are empty text": setting_listeners('""'),
}


@pytest.mark.parametrize(
    "ruin",
    [
        "DELETE FROM people",
        'UPDATE kept_entries SET speaker_id = CAST(\'{"kind": "person"}\' AS jsonb)',
        'UPDATE kept_entries SET speaker_id = CAST(\'{"people_id": "x", "kind": "person"}\' AS jsonb)',
        'UPDATE kept_entries SET speaker_id = CAST(\'{"people_id": 1, "kind": "dream"}\' AS jsonb)',
        "UPDATE kept_entries SET audience = CAST('[1]' AS jsonb)",
        "UPDATE kept_entries SET derived_from = CAST('{}' AS jsonb)",
        "UPDATE kept_entries SET derived_from = CAST('[1.5]' AS jsonb)",
        "UPDATE kept_entries SET derived_from = CAST('[999999]' AS jsonb)",
        """UPDATE kept_entries SET speaker_id
        = CAST('{"people_id": 99999999999999999999999, "kind": "person"}' AS jsonb)""",
        "UPDATE kept_entries SET derived_from = CAST('[99999999999999999999999]' AS jsonb)",
        "UPDATE kept_entries SET history_json = NULL WHERE ordinal = 1",
        "UPDATE kept_entries SET history_json = NULL WHERE ordinal = 2",
        *LISTENERS_RUINED_BY_NO_WRITE.values(),
        *PARTY_LISTS_THAT_ARE_NO_LIST.values(),
        setting_listeners('[{"people_id": 1, "kind": "dream"}]'),
        setting_listeners('[{"people_id": 999999, "kind": "person"}]'),
        "UPDATE answered_turns SET turn = '[\"held\"]'",
        "UPDATE agent_turns SET turns = '[\"held\"]'",
    ],
    ids=[
        "a person no row holds",
        "a party without an id",
        "a party id that is no number",
        "a party of no kind",
        "a party that is no object",
        "a derived_from that is an object",
        "a derived_from of no id",
        "a derived_from of a person no row holds",
        "a party id beyond bigint",
        "a derived_from id beyond bigint",
        "a hole in his history",
        "a row above his history",
        *LISTENERS_RUINED_BY_NO_WRITE,
        *PARTY_LISTS_THAT_ARE_NO_LIST,
        "a turn's listener of no kind",
        "a turn's listener of a person no row holds",
        "an answered turn that is no turn",
        "his kept turns that are no turns",
    ],
)
async def test_rows_no_write_left_load_as_a_defect_of_that_agent_that_names_no_account(histories, database, ruin):
    mine = await histories.take_over(AGENT)
    entries = [replace(each, stamp=STAMPED, derived_from=(ADA.principal,)) for each in (an_act(), a_sentence())]
    await histories.write(AGENT, mine, appended(0, said(1, "a"), *entries, told=[a_turn(1)]), some_turns())
    run_sql(database, ruin)

    with pytest.raises(AgentRowsDefectError) as defect:
        await histories.load(AGENT)

    assert str(defect.value) == STORE_DEFECT_CODE
    assert defect.value.__cause__ is None


@pytest.mark.parametrize(
    "ruin",
    [
        """UPDATE kept_entries SET origin = CAST('{"kind": "person"}' AS jsonb) WHERE ordinal = 0""",
        """UPDATE kept_entries SET origin = CAST('{"people_id": 99999999999999999999999}' AS jsonb)
        WHERE ordinal = 0""",
        """UPDATE kept_entries SET origin = CAST('{"people_id": 1e5000}' AS jsonb) WHERE ordinal = 0""",
        setting_listeners('[{"people_id": 1e5000, "kind": "person"}]'),
        *LISTENERS_RUINED_BY_NO_WRITE.values(),
        *PARTY_LISTS_THAT_ARE_NO_LIST.values(),
    ],
    ids=[
        "an origin without an id",
        "an origin id beyond bigint",
        "an origin id too long to decode",
        "a turn's listener id too long to decode",
        *LISTENERS_RUINED_BY_NO_WRITE,
        *PARTY_LISTS_THAT_ARE_NO_LIST,
    ],
)
async def test_a_write_whose_cut_meets_a_column_no_write_made_stops_that_agent_alone_and_changes_nothing(
    histories, database, ruin
):
    mine = await histories.take_over(AGENT)
    stamped = [replace(said(seq, "a"), stamp=STAMPED) for seq in range(1, 4)]
    await histories.write(AGENT, mine, appended(0, *stamped, told=[a_turn(1)]), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false")
    run_sql(database, ruin)
    # As text, which reads an id too long to decode too.
    listeners_printed = sql_cast(column("listeners"), Text)
    held = (
        kept_record(database, "ordinal", "history_json"),
        kept_people(database, "id"),
        answered_turn_rows(database, "ordinal", listeners_printed),
    )

    letting_go = delta_that_lets_go(2)
    kept_turns = KeptTurns(unanswered=2)

    with pytest.raises(AgentRowsDefectError) as defect:
        await histories.write(AGENT, mine, letting_go, kept_turns)

    assert str(defect.value) == STORE_DEFECT_CODE
    assert held == (
        kept_record(database, "ordinal", "history_json"),
        kept_people(database, "id"),
        answered_turn_rows(database, "ordinal", listeners_printed),
    )


ROW_COLUMNS = ("ordinal", "kind", "app", "place_kind", "place_id", "generation", "own", "speaker")


async def test_every_entry_is_kept_with_its_ordinal_its_kind_the_room_it_was_taken_in_and_who_said_or_did_it(
    histories, database
):
    mine = await histories.take_over(AGENT)
    own_line = replace(said(1, "mine"), own=True)
    view = ViewSeen(APP, TABLE, a_view(2), LATER, generation="morning")
    call = an_act(app="https://target.test/mcp", room=Room(APP, TABLE, "evening"))
    entries = (own_line, said(2, "yours", name="Bo"), view, call, a_sentence(generation="morning"), a_skill_read())

    await histories.write(AGENT, mine, appended(5, *entries), NO_TURNS_KEPT)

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

    await histories.write(AGENT, mine, appended(0, an_act(app="https://target.test/mcp")), NO_TURNS_KEPT)

    assert kept_record(database, *ROW_COLUMNS) == [(0, "act", "https://target.test/mcp", None, None, None, True, None)]


async def test_the_record_holds_the_entry_as_json_with_a_call_s_arguments_and_result(histories, database):
    mine = await histories.take_over(AGENT)
    call = an_act(arguments={"card": "jack"}, room=Room(APP, TABLE, "morning"))

    await histories.write(AGENT, mine, appended(0, call), NO_TURNS_KEPT)

    ((stored,),) = kept_record(database, "entry")
    assert stored == json.loads(json.dumps(stored_entry(call)))
    assert stored["arguments"] == {"card": "jack"}
    assert stored["outcome"]["text"] == "posted"


async def test_what_the_cut_drops_from_his_history_stays_in_the_record_and_so_does_what_entered_and_left_between_writes(
    histories, database
):
    mine = await histories.take_over(AGENT)
    view = ViewSeen(APP, TABLE, a_view(3), LATER)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), view), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, appended(2, said(2, "b"), said(3, "c"), left_out=3), NO_TURNS_KEPT)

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
    delta = HistoryDelta(0, (), 5, kept_first=2, kept=(said(1, "a"), said(2, "b")))

    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [2, 3]
    assert await histories.load(AGENT) == KeptHistory(4, (), 0, ())


async def test_writing_an_entry_again_at_its_ordinal_changes_nothing_and_the_held_row_keeps_its_first_form(
    histories, database
):
    mine = await histories.take_over(AGENT)
    first = said(1, "as first written")
    await histories.write(AGENT, mine, appended(0, first), NO_TURNS_KEPT)
    again = replace(first, text="as a later release writes it", name="Ada")

    await histories.write(AGENT, mine, appended(0, again), NO_TURNS_KEPT)
    await histories.write(AGENT, mine, appended(0, first), NO_TURNS_KEPT)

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
    await histories.write(AGENT, mine, appended(0, said(1, "held")), NO_TURNS_KEPT)
    delta = HistoryDelta(0, (), 0, kept_first=0, kept=(reused, said(2, "new")))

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

    await histories.write(AGENT, mine, appended(0, line), NO_TURNS_KEPT)

    ((stored, speaker, place_id),) = kept_record(database, "entry", "speaker", "place_id")
    assert (stored["text"], speaker, place_id) == ("a\ufffdb \ufffd", "Ada\ufffd", "r\ufffd")


async def test_a_call_s_arguments_are_kept_with_a_replacement_for_what_jsonb_refuses_in_a_list_a_value_or_a_key(
    histories, database
):
    mine = await histories.take_over(AGENT)
    call = an_act(arguments={"k\x00ey": ["a\x00b", {"inner": "\ud800", "count": 2}]})

    await histories.write(AGENT, mine, appended(0, call), NO_TURNS_KEPT)

    ((stored,),) = kept_record(database, "entry")
    assert stored["arguments"] == {"k\ufffdey": ["a\ufffdb", {"inner": "\ufffd", "count": 2}]}


async def test_a_delta_with_more_entries_than_one_statement_takes_is_kept_whole(histories, database):
    count = record_columns.RECORD_ROWS_PER_STATEMENT + 1
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, appended(0, *(said(seq, "a") for seq in range(count))), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == list(range(count))


async def test_a_write_the_generation_refuses_keeps_nothing(histories, database):
    stale = await histories.take_over(AGENT)
    await histories.take_over(AGENT)
    delta = appended(0, said(1, "stale"))

    with pytest.raises(StaleGenerationError):
        await histories.write(AGENT, stale, delta, NO_TURNS_KEPT)

    assert kept_record(database, "ordinal") == []


async def test_kept_records_count_each_agents_entries_by_kind_with_their_first_and_last_time(histories):
    mine, others = await histories.take_over(AGENT), await histories.take_over(SECOND_AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), an_act(), said(2, "b")), NO_TURNS_KEPT)
    await histories.write(SECOND_AGENT, others, appended(0, a_sentence()), NO_TURNS_KEPT)

    kept = await histories.kept_records(AGENT)

    assert [(each.client_id, each.kind, each.entries) for each in kept] == [(AGENT, "act", 1), (AGENT, "line", 2)]
    assert (kept[0].first_at, kept[0].last_at) == (an_act().at, an_act().at)
    assert (kept[1].first_at, kept[1].last_at) == (LATER, LATER)
    assert [each.client_id for each in await histories.kept_records(None)] == [SECOND_AGENT, AGENT, AGENT]


def one_of_each_kind():
    return (
        said(1, "line"),
        ViewSeen(APP, TABLE, a_view(1), LATER),
        an_act(),
        a_sentence(),
        a_skill_read(),
        a_tools_load(),
    )


async def test_the_json_of_a_row_is_the_text_his_history_holds_and_loads_whatever_its_keys_numbers_and_characters(
    histories, database
):
    state = {"z": 1e20, "a": ["b\x00c", {"y": 1, "x": 2}], "n\x00": None}
    entries = (
        ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state=state), LATER),
        an_act(arguments=state),
        said(1, "ä\x00 \ud800 ♠"),
    )
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, appended(0, *entries), NO_TURNS_KEPT)

    assert (await histories.load(AGENT)).entries == entries


async def test_the_json_of_a_row_names_no_account_though_the_entry_carried_a_stamp_and_a_request(histories, database):
    mine = await histories.take_over(AGENT)
    call = replace(an_act(), stamp=STAMPED, derived_from=(ADA.principal,))

    await histories.write(AGENT, mine, appended(0, call), NO_TURNS_KEPT)

    ((stored, entry),) = kept_record(database, "history_json", "entry")
    assert ADA.principal.sub not in str(stored)
    assert ADA.principal.sub not in json.dumps(entry)
    assert json.loads(str(stored)) == entry


@BOTH_SETTINGS
async def test_taking_an_entry_after_a_takeover_keeps_its_row_unless_it_is_a_skill_a_load_or_nothing_is_kept(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)

    await histories.write(AGENT, mine, appended(0, *one_of_each_kind()), NO_TURNS_KEPT)

    assert kept_record(database, "kind", "kept", HISTORY_JSON_IS_NULL) == [
        ("line", keeping_record, False),
        ("view", keeping_record, False),
        ("act", keeping_record, False),
        ("speech", keeping_record, False),
        ("skill", False, False),
        ("load", False, False),
    ]


def delta_that_lets_go(left_out: int) -> HistoryDelta:
    return HistoryDelta(0, (), left_out)


@BOTH_SETTINGS
async def test_the_cut_deletes_the_rows_nothing_keeps_and_a_skill_and_a_load_and_the_others_lose_their_json(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (said(1, "a"), said(2, "b"), a_skill_read(), a_tools_load(), said(3, "c"), said(4, "d"))
    await histories.write(AGENT, mine, appended(0, *entries), NO_TURNS_KEPT)

    await histories.write(AGENT, mine, delta_that_lets_go(5), NO_TURNS_KEPT)

    left = [0, 1, 4, 5] if keeping_record else [5]
    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == [(ordinal, ordinal < 5) for ordinal in left]


async def test_a_cut_deletes_the_history_entries_rows_a_release_before_wrote_below_his_history(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b"), said(3, "c")), NO_TURNS_KEPT)
    for ordinal in range(3):
        run_sql(
            database,
            "INSERT INTO history_entries VALUES (:client_id, :ordinal, now(), '{}')",
            {"client_id": AGENT, "ordinal": ordinal},
        )

    await histories.write(AGENT, mine, delta_that_lets_go(2), NO_TURNS_KEPT)

    assert kept_history(database, "ordinal") == [(2,)]


async def test_what_the_cut_leaves_a_row_that_holds_no_json_is_no_concern_of_it(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET history_json = NULL, kept = false")

    await histories.write(AGENT, mine, delta_that_lets_go(2), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [0, 1]


@BOTH_SETTINGS
async def test_an_entry_that_entered_and_left_between_two_writes_leaves_a_row_only_when_the_record_is_kept(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (said(1, "a"), said(2, "b"), said(3, "c"))

    await histories.write(AGENT, mine, appended(0, *entries, left_out=2), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", HISTORY_JSON_IS_NULL) == (
        [(0, True), (1, True), (2, False)] if keeping_record else [(2, False)]
    )


@BOTH_SETTINGS
async def test_a_delta_written_again_after_a_lost_acknowledgement_leaves_the_rows_and_people_of_the_first_write(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    entries = (replace(said(1, "a"), stamp=STAMPED), said(2, "b"))
    delta = appended(0, *entries)
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    people = kept_people(database, "id")

    await histories.write(AGENT, mine, replace(delta, left_out=1), NO_TURNS_KEPT)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == ([0, 1] if keeping_record else [1])
    assert kept_people(database, "id") == (people if keeping_record else [])


@BOTH_SETTINGS
async def test_a_delta_written_again_after_its_writers_own_cut_leaves_the_cut_as_it_stands(
    histories, database, keeping_record
):
    mine = await histories.take_over(AGENT)
    delta = appended(0, said(1, "a"), a_skill_read(), said(3, "c"), told=[a_turn(1), a_turn(3, minutes=1)])
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    await histories.write(AGENT, mine, delta_that_lets_go(2), NO_TURNS_KEPT)
    cut = kept_record(database, "ordinal", "history_json")

    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", "history_json") == cut
    assert await histories.load(AGENT) == KeptHistory(2, (said(3, "c"),), 1, (a_turn(3, minutes=1),))


async def test_a_cut_frees_the_people_only_the_rows_it_deleted_named_and_keeps_those_a_row_left_names(
    histories, database
):
    only_him = replace(said(1, "a"), stamp=Stamp(HIM, (HIM,), (HIM,), HIM))
    both = replace(said(2, "b"), stamp=Stamp(ADA, (HIM, ADA), (HIM, ADA), None))
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, only_him, both, said(3, "c")), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false")

    await histories.write(AGENT, mine, delta_that_lets_go(1), NO_TURNS_KEPT)

    assert set(people_by_subject(database).values()) == named_by_rows(database)
    assert set(people_by_subject(database)) == {HIM.principal.sub, ADA.principal.sub}


async def test_a_cut_keeps_a_person_a_decision_with_no_ordinal_names_and_frees_the_others(histories, database):
    mine = await histories.take_over(AGENT)
    decision = replace(a_hold_decision(), stamp=Stamp(ADA, None, None, None))
    entries = (
        replace(said(1, "a"), stamp=Stamp(ADA, (HIM,), None, None)),
        replace(said(2, "b"), stamp=Stamp(HIM, None, None, None)),
    )
    delta = replace(appended(0, *entries), untold_first=0, untold=(decision,))
    await histories.write(AGENT, mine, delta, NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false WHERE ordinal IS NOT NULL")

    await histories.write(AGENT, mine, delta_that_lets_go(2), NO_TURNS_KEPT)

    assert set(people_by_subject(database)) == {ADA.principal.sub}
    assert named_by_rows(database) == set(people_by_subject(database).values())


async def test_an_answered_turn_loads_with_its_listeners_and_stores_them_by_people_id_and_no_account_in_its_json(
    histories, database
):
    mine = await histories.take_over(AGENT)
    told = [a_turn(1, listeners=(ADA, HIM)), a_turn(2, listeners=()), a_turn(3), a_turn(4, listeners=(ADA,))]

    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=told), NO_TURNS_KEPT)

    assert (await histories.load(AGENT)).told == tuple(told)
    stored = answered_turn_rows(database, "listeners", "turn")
    assert [listeners for listeners, _ in stored] == [
        named_by_id(database, (ADA, HIM)),
        [],
        None,
        named_by_id(database, (ADA,)),
    ]
    assert not any(account in str(turn) for _, turn in stored for account in people_by_subject(database))


async def test_a_turn_written_before_listeners_were_kept_loads_with_none(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, appended(0, said(1, "a"), told=[a_turn(1)]), NO_TURNS_KEPT)
    older = {key: value for key, value in stored_turn(a_turn(1)).items() if key != "listeners"}
    run_sql(database, "UPDATE answered_turns SET turn = :turn, listeners = NULL", {"turn": json.dumps(older)})

    assert (await histories.load(AGENT)).told == (a_turn(1),)


@pytest.mark.parametrize(
    ("left_out", "remaining"),
    [(1, {ADA.principal.sub}), (2, set())],
    ids=["a turn that stays names her", "every turn that named her is cut too"],
)
async def test_a_cut_frees_the_listeners_only_the_turns_it_deleted_named_and_keeps_those_a_remaining_turn_names(
    histories, database, left_out, remaining
):
    mine = await histories.take_over(AGENT)
    told = [a_turn(1, listeners=(ADA, BO)), a_turn(2, minutes=1, listeners=(ADA,))]
    await histories.write(AGENT, mine, appended(0, said(1, "a"), said(2, "b"), told=told), NO_TURNS_KEPT)
    run_sql(database, "UPDATE kept_entries SET kept = false")

    await histories.write(AGENT, mine, delta_that_lets_go(left_out), NO_TURNS_KEPT)

    assert set(people_by_subject(database)) == remaining
    assert named_by_rows(database) == set(people_by_subject(database).values())


async def test_a_line_keep_that_names_a_person_a_cut_frees_ends_with_the_person_kept(histories, database):
    mine = await histories.take_over(AGENT)
    await histories.write(
        AGENT, mine, appended(0, replace(said(1, "a"), stamp=Stamp(ADA, None, None, None)), said(2, "b")), NO_TURNS_KEPT
    )
    run_sql(database, "UPDATE kept_entries SET kept = false")
    ada = people_by_subject(database)[ADA.principal.sub]
    keep = [
        text("SELECT client_id FROM agent_owner WHERE client_id = :agent FOR SHARE").bindparams(agent=AGENT),
        text(
            "INSERT INTO kept_entries (client_id, at, kind, app, own, entry, speaker_id) VALUES (:agent, now(),"
            " 'line', :app, false, '{}', CAST(:speaker AS jsonb))"
        ).bindparams(agent=AGENT, app=APP, speaker=json.dumps({"people_id": ada, "kind": "person"})),
    ]

    with uncommitted(database, keep) as commit:
        cutting = asyncio.create_task(histories.write(AGENT, mine, delta_that_lets_go(1), NO_TURNS_KEPT))
        async with asyncio.timeout(LIMIT_SECONDS):
            await until_a_statement_waits(database)
        commit()
        await cutting

    assert people_by_subject(database) == {ADA.principal.sub: ada}
    assert named_by_rows(database) == {ada}


async def written_by_a_runner_without_a_memory(other_histories, *entries) -> int:
    generation = await other_histories.take_over(AGENT)
    await other_histories.write(AGENT, generation, appended(0, *entries), NO_TURNS_KEPT)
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

    await histories.write(AGENT, mine, delta_that_lets_go(2), NO_TURNS_KEPT)

    assert kept_record(database, "ordinal", "kept", HISTORY_JSON_IS_NULL) == [
        (0, True, True),
        (1, True, True),
        (2, True, False),
    ]
