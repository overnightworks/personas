"""The ``memory`` commands: what each agent keeps, listed per visit without its content, and erased by agent or all."""

from __future__ import annotations

import asyncio
import csv
import io
import secrets
from dataclasses import replace
from datetime import datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from agents.member import PlaceEntry, PlaceRef, PlaceView

from personas.config import CONFIG_ENVIRONMENT_VARIABLE
from personas.entries import (
    NO_TURNS_KEPT,
    HistoryDelta,
    KeptHistory,
    KeptLine,
    Lines,
    Stamp,
    TurnTold,
    ViewSeen,
    Visit,
    WindowRead,
)
from personas.failures import STORE_DEFECT_CODE, STORE_UNREACHABLE_CODE, StaleGenerationError
from personas.history_store import PostgresHistoryStore
from personas.main import CONFIGURATION_ERROR_EXIT_CODE, STORE_ERROR_EXIT_CODE, main
from personas.memory import PostgresLineStore
from tests.support.configfiles import configured_for
from tests.support.fakes import WALL_START
from tests.support.history import TABLE, a_sentence, an_act
from tests.support.memory_search import a_read_in
from tests.support.postgres import kept_history, kept_lines, kept_people, kept_record, run_sql
from tests.support.standings import AGENT, APP, SECOND_AGENT, party

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from tests.support.configfiles import Files

pytestmark = [pytest.mark.usefixtures("restored_logging"), pytest.mark.integration]

OTHER_APP = "https://other.test/mcp"
REMOVED_AGENT = "agent-gone"
CLOSED_PORT = 1
FIRST_VISIT = Visit(APP, PlaceRef(kind="call", id="room-1"), "generation-1")
SECOND_VISIT = Visit(APP, PlaceRef(kind="call", id="room-1"), "generation-2")
OTHER_VISIT = Visit(OTHER_APP, PlaceRef(kind="call", id="room-9"), "generation-1")
LIST = ("memory", "list")
ERASE_ALL = ("memory", "erase", "--all")
ERASE_AGENT = ("memory", "erase", "--agent", AGENT)
SCHEMA_BEHIND = "UPDATE alembic_version SET version_num = '0001'"


class Spoken:
    """The made-up lines of a scenario; their text and their speakers' names must reach no output."""

    def __init__(self) -> None:
        self.held: list[str] = []

    def lines(self, first_seq: int, count: int) -> tuple[PlaceEntry, ...]:
        entries = []
        for seq in range(first_seq, first_seq + count):
            name, text = f"speaker-{secrets.token_hex(8)}", f"text-{secrets.token_hex(8)}"
            self.held += [name, text]
            entries.append(PlaceEntry(seq=seq, kind="message", name=name, text=text, own=False))
        return tuple(entries)

    def history(self, count: int, hours_after_start: float) -> tuple[KeptLine, ...]:
        """Lines as a history holds them, first read an hour apart from the given hour on."""
        lines = self.lines(1, count)
        return tuple(
            KeptLine(
                FIRST_VISIT,
                each.seq,
                WALL_START + timedelta(hours=hours_after_start + index),
                each.name,
                each.kind,
                each.text,
                own=False,
                spoken=False,
                cut=False,
                act=False,
            )
            for index, each in enumerate(lines)
        )


def kept_by_the_store(target: DatabaseTarget, *reads: WindowRead) -> None:
    async def keep_each() -> None:
        store = PostgresLineStore(target)
        try:
            for read in reads:
                await store.keep(read)
        finally:
            await store.close()

    asyncio.run(keep_each())


def three_visits_of_two_agents(target: DatabaseTarget, spoken: Spoken) -> None:
    """The first visit is read twice, an hour apart, with a new line the second time."""
    first_lines = spoken.lines(1, 2)
    kept_by_the_store(
        target,
        a_read_in(FIRST_VISIT, *first_lines),
        a_read_in(FIRST_VISIT, *first_lines, *spoken.lines(3, 1), hours_after_start=1),
        a_read_in(SECOND_VISIT, *spoken.lines(1, 1), hours_after_start=2),
        a_read_in(OTHER_VISIT, *spoken.lines(1, 2), client_id=SECOND_AGENT, hours_after_start=3),
    )


def a_turn_through(through: int, hours_after_start: float) -> TurnTold:
    occasion = Lines(FIRST_VISIT.generation, frozenset({through}), missed=False)
    at = WALL_START + timedelta(hours=hours_after_start)
    return TurnTold(at, APP, FIRST_VISIT.place, occasion, aloud=False, through=through)


def a_history_delta(entries: tuple[KeptLine, ...], turns: tuple[TurnTold, ...] = ()) -> HistoryDelta:
    """The delta of a first write that also hands the store its entries to keep in the record."""
    return HistoryDelta(0, entries, 0, turns, left_out=0, kept_first=0, kept=entries)


def histories_kept(target: DatabaseTarget, *histories: tuple[str, HistoryDelta], keeping_record: bool = True) -> None:
    async def append_each() -> None:
        store = PostgresHistoryStore(target, keeping_record=keeping_record)
        try:
            for client_id, delta in histories:
                await store.write(client_id, await store.take_over(client_id), delta, NO_TURNS_KEPT)
        finally:
            await store.close()

    asyncio.run(append_each())


def history_loaded(target: DatabaseTarget, client_id: str) -> KeptHistory:
    async def load() -> KeptHistory:
        store = PostgresHistoryStore(target, keeping_record=True)
        try:
            return await store.load(client_id)
        finally:
            await store.close()

    return asyncio.run(load())


def histories_of_two_agents(target: DatabaseTarget, spoken: Spoken) -> None:
    """Three entries and two answered turns of the agent, one entry of the other."""
    turns = (a_turn_through(1, 0.5), a_turn_through(3, 2.5))
    histories_kept(
        target,
        (AGENT, a_history_delta(spoken.history(3, 0), turns)),
        (SECOND_AGENT, a_history_delta(spoken.history(1, 5))),
    )


def written_under(target: DatabaseTarget, client_id: str, generation: int, delta: HistoryDelta) -> bool:
    """Whether the store took the delta under ``generation``, or refused it as stale."""

    async def append() -> bool:
        store = PostgresHistoryStore(target, keeping_record=True)
        try:
            await store.write(client_id, generation, delta, NO_TURNS_KEPT)
        except StaleGenerationError:
            return False
        finally:
            await store.close()
        return True

    return asyncio.run(append())


def taken_over(target: DatabaseTarget, client_id: str) -> int:
    async def take_over() -> int:
        store = PostgresHistoryStore(target, keeping_record=True)
        try:
            return await store.take_over(client_id)
        finally:
            await store.close()

    return asyncio.run(take_over())


def printed_tables(output: str) -> tuple[list[list[str]], list[list[str]], list[list[str]]]:
    """The three tab-separated tables a list printed, the visits, the histories and the record, each below its header
    and apart from the next by a blank line."""
    records = list(csv.reader(io.StringIO(output), dialect="excel-tab"))
    gaps = [index for index, record in enumerate(records) if not record]
    visits, histories, record = (
        records[start + 1 : end] for start, end in zip((-1, *gaps), (*gaps, len(records)), strict=True)
    )
    return visits[1:], histories[1:], record[1:]


def listed_record(output: str) -> set[tuple[str, str, int, datetime, datetime]]:
    """The record a list printed: agent, kind, entries kept, first and last entry time."""
    return {
        (agent, kind, int(count), datetime.fromisoformat(first), datetime.fromisoformat(last))
        for agent, kind, count, first, last in printed_tables(output)[2]
    }


def listed_histories(output: str) -> set[tuple[str, int, int, datetime, datetime]]:
    """The histories a list printed: agent, entries, answered turns, first and last entry time."""
    return {
        (agent, int(entries), int(turns), datetime.fromisoformat(first), datetime.fromisoformat(last))
        for agent, entries, turns, first, last in printed_tables(output)[1]
    }


def listed(output: str) -> set[tuple[str, str, str, str, str, int, datetime, datetime]]:
    """The visits a list printed, read as tab-separated records below the header."""
    rows = set()
    for record in printed_tables(output)[0]:
        agent, app, kind, place_id, generation, count, first, last = record
        rows.add(
            (
                agent,
                app,
                kind,
                place_id,
                generation,
                int(count),
                datetime.fromisoformat(first),
                datetime.fromisoformat(last),
            )
        )
    return rows


def a_row(agent: str, visit: Visit, count: int, first_hours: float, last_hours: float):
    return (
        agent,
        visit.app,
        visit.place.kind,
        visit.place.id,
        visit.generation,
        count,
        WALL_START + timedelta(hours=first_hours),
        WALL_START + timedelta(hours=last_hours),
    )


def agents_kept(target: DatabaseTarget) -> list[object]:
    return [row[0] for row in kept_lines(target, "client_id")]


def no_content_in(shown: str, spoken: Spoken, files: Files) -> None:
    for held in (*spoken.held, files.password):
        assert held not in shown


@pytest.mark.postgres
def test_the_list_shows_one_row_per_visit_with_its_count_and_first_and_last_time_and_no_content(
    files, database, monkeypatch, capsys, caplog
):
    spoken = Spoken()
    three_visits_of_two_agents(database, spoken)
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    output = capsys.readouterr()
    assert listed(output.out) == {
        a_row(AGENT, FIRST_VISIT, 3, 0, 1),
        a_row(AGENT, SECOND_VISIT, 1, 2, 2),
        a_row(SECOND_AGENT, OTHER_VISIT, 2, 3, 3),
    }
    no_content_in(output.out + output.err + caplog.text, spoken, files)


@pytest.mark.postgres
def test_the_list_for_one_agent_shows_only_that_agents_visits(files, database, monkeypatch, capsys):
    three_visits_of_two_agents(database, Spoken())
    configured_for(files, database, monkeypatch)

    main(arguments=[*LIST, "--agent", SECOND_AGENT])

    assert listed(capsys.readouterr().out) == {a_row(SECOND_AGENT, OTHER_VISIT, 2, 3, 3)}


@pytest.mark.postgres
def test_the_list_shows_a_visit_whose_place_id_holds_a_tab_and_a_line_break_as_one_record(
    files, database, monkeypatch, capsys
):
    visit = Visit(APP, PlaceRef(kind="call", id="room\t1\nforged"), "generation-1")
    kept_by_the_store(database, a_read_in(visit, *Spoken().lines(1, 1)))
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    assert listed(capsys.readouterr().out) == {a_row(AGENT, visit, 1, 0, 0)}


@pytest.mark.postgres
def test_the_list_of_an_empty_memory_shows_no_visit(files, database, monkeypatch, capsys):
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    assert listed(capsys.readouterr().out) == set()


@pytest.mark.postgres
def test_erasing_one_agent_removes_its_entries_keeps_the_others_and_prints_the_number(
    files, database, monkeypatch, capsys, caplog
):
    """LOG-5."""
    spoken = Spoken()
    three_visits_of_two_agents(database, spoken)
    configured_for(files, database, monkeypatch)

    main(arguments=["memory", "erase", "--agent", AGENT])

    output = capsys.readouterr()
    assert output.out == "0 history entries, 4 kept entries and 0 answered turns erased\n"
    assert agents_kept(database) == [SECOND_AGENT, SECOND_AGENT]
    no_content_in(output.out + output.err + caplog.text, spoken, files)


@pytest.mark.postgres
def test_erasing_an_agent_whose_history_a_runner_without_a_memory_took_removes_its_rows_and_people_and_counts_them(
    files, database, monkeypatch, capsys
):
    stamped = replace(Spoken().history(1, 0)[0], stamp=Stamp(party(secrets.token_hex(8)), None, None, None))
    histories_kept(database, (AGENT, a_history_delta((stamped,))), keeping_record=False)
    configured_for(files, database, monkeypatch)

    main(arguments=list(ERASE_AGENT))

    assert capsys.readouterr().out == "1 history entry, 1 kept entry and 0 answered turns erased\n"
    assert (kept_record(database, "ordinal"), kept_people(database, "id")) == ([], [])


@pytest.mark.postgres
def test_erasing_all_removes_every_entry_and_a_later_write_through_the_store_is_kept(
    files, database, monkeypatch, capsys
):
    spoken = Spoken()
    three_visits_of_two_agents(database, spoken)
    configured_for(files, database, monkeypatch)

    main(arguments=list(ERASE_ALL))

    assert capsys.readouterr().out == "0 history entries, 6 kept entries and 0 answered turns erased\n"
    assert agents_kept(database) == []
    kept_by_the_store(database, a_read_in(FIRST_VISIT, *spoken.lines(1, 1), hours_after_start=4))
    assert agents_kept(database) == [AGENT]


@pytest.mark.postgres
def test_erasing_an_agent_that_keeps_nothing_prints_zero_also_when_the_configuration_does_not_name_it(
    files, database, monkeypatch, capsys
):
    three_visits_of_two_agents(database, Spoken())
    configured_for(files, database, monkeypatch)

    main(arguments=["memory", "erase", "--agent", REMOVED_AGENT])

    assert capsys.readouterr().out == "0 history entries, 0 kept entries and 0 answered turns erased\n"
    assert len(agents_kept(database)) == 6


@pytest.mark.postgres
def test_erasing_one_history_entry_one_kept_entry_and_one_answered_turn_prints_each_count_in_the_singular(
    files, database, monkeypatch, capsys
):
    spoken = Spoken()
    one_turn = (a_turn_through(1, 0.5),)
    histories_kept(database, (AGENT, a_history_delta(spoken.history(1, 0), one_turn)))
    configured_for(files, database, monkeypatch)

    main(arguments=list(ERASE_AGENT))

    assert capsys.readouterr().out == "1 history entry, 1 kept entry and 1 answered turn erased\n"


@pytest.mark.postgres
@pytest.mark.parametrize(
    "arguments",
    [
        ["memory"],
        ["memory", "erase"],
        ["memory", "erase", "--agent", AGENT, "--all"],
        ["memory", "erase", "--all", "--everything"],
        ["memory", "list", "everything"],
        ["memory", "forget"],
        ["memory", "erase", "--agent", AGENT, "--agent", SECOND_AGENT],
        ["memory", "list", "--agent", AGENT, "--agent", SECOND_AGENT],
        ["memory", "erase", "--al"],
    ],
    ids=[
        "memory-alone",
        "no-selector",
        "both-selectors",
        "unknown-option",
        "unknown-argument",
        "unknown-command",
        "repeated-agent",
        "repeated-agent-in-list",
        "abbreviated-option",
    ],
)
def test_a_memory_command_used_wrongly_is_refused_with_its_usage_and_every_line_remains(
    files, database, monkeypatch, capsys, arguments
):
    three_visits_of_two_agents(database, Spoken())
    configured_for(files, database, monkeypatch)

    with pytest.raises(SystemExit) as refused:
        main(arguments=arguments)

    assert refused.value.code == CONFIGURATION_ERROR_EXIT_CODE
    assert "usage: personas memory" in capsys.readouterr().err
    assert len(agents_kept(database)) == 6


@pytest.mark.postgres
def test_a_memory_command_needs_the_database_table_alone_since_every_agent_keeps_a_history(
    files, database, monkeypatch, capsys
):
    histories_of_two_agents(database, Spoken())
    files.use_database(database)
    monkeypatch.setenv(CONFIG_ENVIRONMENT_VARIABLE, str(files.write()[CONFIG_ENVIRONMENT_VARIABLE]))

    main(arguments=list(ERASE_ALL))

    assert capsys.readouterr().out == "4 history entries, 4 kept entries and 2 answered turns erased\n"


@pytest.mark.parametrize("arguments", [LIST, ERASE_ALL], ids=["list", "erase"])
def test_a_memory_command_against_a_store_that_cannot_be_reached_stops_with_its_code_and_no_traceback(
    files, monkeypatch, capsys, arguments
):
    files.text += files.memory_table()
    files.set_database(host='"127.0.0.1"', port=str(CLOSED_PORT))
    monkeypatch.setenv(CONFIG_ENVIRONMENT_VARIABLE, str(files.write()[CONFIG_ENVIRONMENT_VARIABLE]))

    with pytest.raises(SystemExit) as stopped:
        main(arguments=list(arguments))

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    assert capsys.readouterr().err == f"personas: memory: {STORE_UNREACHABLE_CODE}\n"


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("arguments", "broken_table"),
    [(LIST, "kept_entries"), (ERASE_AGENT, "history_entries"), (ERASE_AGENT, "answered_turns")],
    ids=["list", "erase", "erase failing past the entries"],
)
def test_a_memory_command_met_by_a_database_error_stops_with_its_code_and_deletes_nothing(
    files, database, monkeypatch, capsys, caplog, arguments, broken_table
):
    spoken = Spoken()
    three_visits_of_two_agents(database, spoken)
    run_sql(database, f"ALTER TABLE {broken_table} RENAME COLUMN client_id TO renamed")
    configured_for(files, database, monkeypatch)

    with pytest.raises(SystemExit) as stopped:
        main(arguments=list(arguments))

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    output = capsys.readouterr()
    assert output.err == f"personas: memory: {STORE_DEFECT_CODE}\n"
    run_sql(database, f"ALTER TABLE {broken_table} RENAME COLUMN renamed TO client_id")
    assert len(agents_kept(database)) == 6
    no_content_in(output.out + output.err + caplog.text, spoken, files)


@pytest.mark.postgres
@pytest.mark.parametrize("arguments", [LIST, ERASE_ALL], ids=["list", "erase"])
def test_a_memory_command_on_a_schema_not_at_its_head_refuses_naming_the_migration_and_deletes_nothing(
    files, database, monkeypatch, capsys, arguments
):
    three_visits_of_two_agents(database, Spoken())
    run_sql(database, SCHEMA_BEHIND)
    configured_for(files, database, monkeypatch)

    with pytest.raises(SystemExit) as stopped:
        main(arguments=list(arguments))

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    error = capsys.readouterr().err
    assert error.startswith("personas: memory:")
    assert "personas migrate" in error
    assert len(agents_kept(database)) == 6


@pytest.mark.postgres
def test_a_window_still_open_keeps_nothing_it_held_before_its_agent_was_erased(files, database, monkeypatch, capsys):
    spoken = Spoken()
    in_the_call = a_read_in(FIRST_VISIT, *spoken.lines(1, 2))
    kept_by_the_store(database, in_the_call)
    configured_for(files, database, monkeypatch)
    main(arguments=["memory", "erase", "--agent", AGENT])

    kept_by_the_store(database, in_the_call)

    assert agents_kept(database) == []
    assert capsys.readouterr().out == "0 history entries, 2 kept entries and 0 answered turns erased\n"


@pytest.mark.postgres
def test_the_list_shows_one_row_per_agents_history_with_its_counts_and_first_and_last_entry_and_no_content(
    files, database, monkeypatch, capsys, caplog
):
    spoken = Spoken()
    histories_of_two_agents(database, spoken)
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    output = capsys.readouterr()
    assert listed_histories(output.out) == {
        (AGENT, 3, 2, WALL_START, WALL_START + timedelta(hours=2)),
        (SECOND_AGENT, 1, 0, WALL_START + timedelta(hours=5), WALL_START + timedelta(hours=5)),
    }
    assert listed(output.out) == {
        a_row(AGENT, FIRST_VISIT, 3, 0, 2),
        a_row(SECOND_AGENT, FIRST_VISIT, 1, 5, 5),
    }
    assert listed_record(output.out) == {
        (AGENT, "line", 3, WALL_START, WALL_START + timedelta(hours=2)),
        (SECOND_AGENT, "line", 1, WALL_START + timedelta(hours=5), WALL_START + timedelta(hours=5)),
    }
    no_content_in(output.out + output.err + caplog.text, spoken, files)


@pytest.mark.postgres
def test_the_list_counts_the_rows_that_hold_a_history_entry_whatever_the_history_entries_table_holds(
    files, database, monkeypatch, capsys
):
    spoken = Spoken()
    histories_of_two_agents(database, spoken)
    run_sql(database, "DELETE FROM history_entries")
    run_sql(
        database,
        "UPDATE kept_entries SET history_json = NULL WHERE ordinal = 1 AND client_id = :agent",
        {"agent": AGENT},
    )
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    assert listed_histories(capsys.readouterr().out) == {
        (AGENT, 2, 2, WALL_START, WALL_START + timedelta(hours=2)),
        (SECOND_AGENT, 1, 0, WALL_START + timedelta(hours=5), WALL_START + timedelta(hours=5)),
    }


@pytest.mark.postgres
def test_the_list_shows_one_row_per_agent_and_kind_of_the_record_with_its_count_and_first_and_last_time_and_no_content(
    files, database, monkeypatch, capsys, caplog
):
    marker = secrets.token_hex(8)
    view = ViewSeen(APP, TABLE, PlaceView(revision=1, awaits_you=True, state={"hand": marker}), WALL_START)
    act = an_act(arguments={"text": marker}, at=WALL_START + timedelta(hours=1))
    later_act = an_act(arguments={"text": marker}, at=WALL_START + timedelta(hours=3))
    sentence = a_sentence(text=marker, at=WALL_START + timedelta(hours=2))
    entries = (view, act, sentence, later_act)
    histories_kept(database, (AGENT, HistoryDelta(0, entries, 0, (), left_out=4, kept_first=0, kept=entries)))
    configured_for(files, database, monkeypatch)

    main(arguments=list(LIST))

    output = capsys.readouterr()
    assert listed_record(output.out) == {
        (AGENT, "act", 2, WALL_START + timedelta(hours=1), WALL_START + timedelta(hours=3)),
        (AGENT, "speech", 1, WALL_START + timedelta(hours=2), WALL_START + timedelta(hours=2)),
        (AGENT, "view", 1, WALL_START, WALL_START),
    }
    assert marker not in output.out + output.err + caplog.text


@pytest.mark.postgres
def test_the_list_of_the_record_for_one_agent_shows_only_that_agents_kinds(files, database, monkeypatch, capsys):
    histories_of_two_agents(database, Spoken())
    configured_for(files, database, monkeypatch)

    main(arguments=[*LIST, "--agent", SECOND_AGENT])

    hour = WALL_START + timedelta(hours=5)
    assert listed_record(capsys.readouterr().out) == {(SECOND_AGENT, "line", 1, hour, hour)}


@pytest.mark.postgres
def test_the_list_for_one_agent_shows_only_that_agents_history(files, database, monkeypatch, capsys):
    histories_of_two_agents(database, Spoken())
    configured_for(files, database, monkeypatch)

    main(arguments=[*LIST, "--agent", SECOND_AGENT])

    hour = WALL_START + timedelta(hours=5)
    assert listed_histories(capsys.readouterr().out) == {(SECOND_AGENT, 1, 0, hour, hour)}


@pytest.mark.postgres
@pytest.mark.parametrize(
    "of_history_entries",
    [
        "DELETE FROM history_entries WHERE client_id = :agent",
        "INSERT INTO history_entries VALUES (:agent, 99, now(), '{}')",
    ],
    ids=["holding none of them", "holding one more, as an earlier release wrote it"],
)
def test_erasing_counts_the_entries_his_history_held_from_the_record_whatever_history_entries_holds(
    files, database, monkeypatch, capsys, of_history_entries
):
    entries = Spoken().history(3, 0)
    histories_kept(database, (AGENT, HistoryDelta(0, entries, 0, (), left_out=1, kept_first=0, kept=entries)))
    run_sql(database, of_history_entries, {"agent": AGENT})
    configured_for(files, database, monkeypatch)

    main(arguments=list(ERASE_AGENT))

    assert capsys.readouterr().out == "2 history entries, 3 kept entries and 0 answered turns erased\n"
    assert kept_history(database, "ordinal") == []


@pytest.mark.postgres
def test_erasing_one_agent_removes_his_entries_and_answered_turns_and_keeps_the_others(
    files, database, monkeypatch, capsys
):
    spoken = Spoken()
    three_visits_of_two_agents(database, spoken)
    histories_of_two_agents(database, spoken)
    others_before = history_loaded(database, SECOND_AGENT)
    configured_for(files, database, monkeypatch)

    main(arguments=["memory", "erase", "--agent", AGENT])

    assert capsys.readouterr().out == "3 history entries, 7 kept entries and 2 answered turns erased\n"
    assert history_loaded(database, AGENT) == KeptHistory(0, (), 0, ())
    assert history_loaded(database, SECOND_AGENT) == others_before


@pytest.mark.postgres
def test_erasing_all_removes_every_history_and_the_next_owner_writes_a_new_one(files, database, monkeypatch, capsys):
    spoken = Spoken()
    histories_of_two_agents(database, spoken)
    configured_for(files, database, monkeypatch)

    main(arguments=list(ERASE_ALL))

    assert capsys.readouterr().out == "4 history entries, 4 kept entries and 2 answered turns erased\n"
    assert history_loaded(database, SECOND_AGENT) == KeptHistory(0, (), 0, ())
    again = spoken.history(1, 6)
    histories_kept(database, (AGENT, HistoryDelta(0, again, 0, (), left_out=0, kept_first=0, kept=again)))
    assert history_loaded(database, AGENT) == KeptHistory(0, again, 0, ())


@pytest.mark.postgres
@pytest.mark.parametrize("arguments", [ERASE_AGENT, ERASE_ALL], ids=["agent", "all"])
def test_an_erase_refuses_every_later_write_of_the_owner_who_held_the_agent_before_it(
    files, database, monkeypatch, capsys, arguments
):
    spoken = Spoken()
    owner = taken_over(database, AGENT)
    configured_for(files, database, monkeypatch)

    main(arguments=list(arguments))

    capsys.readouterr()
    assert not written_under(database, AGENT, owner, HistoryDelta(0, spoken.history(1, 0), 0, (), left_out=0))
    assert history_loaded(database, AGENT) == KeptHistory(0, (), 0, ())
