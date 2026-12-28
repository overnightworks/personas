"""The ``migrate`` command: it brings the schema to its head and leaves one a newer release migrated as it is."""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import TYPE_CHECKING, Final

import pytest
from agents.member import PlaceRef
from sqlalchemy import text as sql_text
from sqlalchemy.exc import IntegrityError

import personas
from personas import database as database_module
from personas.config import CONFIG_ENVIRONMENT_VARIABLE
from personas.entries import KeptLine, Visit
from personas.failures import (
    STORE_DEFECT_CODE,
    STORE_UNREACHABLE_CODE,
    MigrationRefusedError,
    ReleaseBelowFloorError,
)
from personas.history_store import PostgresHistoryStore
from personas.main import (
    CONFIGURATION_ERROR_EXIT_CODE,
    MEMORY_COMMAND,
    MIGRATE_COMMAND,
    STORE_ERROR_EXIT_CODE,
    command_line,
    main,
)
from personas.stored import entry_from_stored, stored_entry
from tests.support.pods import ENTRY_POINT_CALL
from tests.support.postgres import (
    LINES_FIRST_READ_AT,
    PARTY_COLUMNS,
    a_line_of_the_lines_table,
    an_owner_row,
    answered_turn_rows,
    at_an_unknown_revision,
    kept_history,
    kept_lines,
    kept_marks,
    kept_people,
    kept_record,
    legacy_lines,
    migrated_to,
    release_floor_of,
    revision_of,
    run_sql,
    tables_of,
    uncommitted,
    until_a_statement_waits,
)

pytestmark = pytest.mark.integration

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from tests.support.configfiles import Files

CLOSED_PORT = 1


def legacy_rows(target: DatabaseTarget, kind: str, ordinals: tuple[int | None, ...], *, own: bool) -> None:
    """Rows of ``kind`` with an empty entry in a database at a revision older than the current one, one per ordinal."""
    for ordinal in ordinals:
        run_sql(
            target,
            "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry)"
            " VALUES ('a', :ordinal, now(), :kind, 'b', :own, '{}')",
            {"ordinal": ordinal, "kind": kind, "own": own},
        )


def migrate(files: Files, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CONFIG_ENVIRONMENT_VARIABLE, str(files.write()[CONFIG_ENVIRONMENT_VARIABLE]))
    main(arguments=[MIGRATE_COMMAND])


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_an_empty_database_creates_the_schema_and_migrating_again_changes_nothing(
    files, unmigrated_database, monkeypatch
):
    target = unmigrated_database
    files.use_database(target)
    migrate(files, monkeypatch)
    after_the_first = (tables_of(target), revision_of(target), release_floor_of(target))

    migrate(files, monkeypatch)

    after_the_second = (tables_of(target), revision_of(target), release_floor_of(target))

    tables, revision, _ = after_the_first
    assert {"alembic_version", "kept_entries"} <= set(tables)
    assert not {"lines", "history_entries"} & set(tables)
    assert revision is not None
    assert after_the_second == after_the_first


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("revision", "insert", "marks"),
    [
        ("0001", "INSERT INTO lines VALUES ('a','b','c','d','e',1,now(),'f','g','h',false,true)", ("spoken", "cut")),
        ("0002", "INSERT INTO lines VALUES ('a','b','c','d','e',1,now(),'f','g','h',false,true,true)", ("cut", "act")),
    ],
    ids=["the first revision, as not cut", "the second revision, as no act"],
)
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_an_early_revision_carries_its_lines_into_the_record_with_the_marks_it_lacked(
    files, unmigrated_database, monkeypatch, revision, insert, marks
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, revision)
    run_sql(target, insert)

    migrate(files, monkeypatch)

    assert kept_lines(target, "client_id", *marks) == [("a", True, False)]


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_the_sixth_revision_keeps_its_rows_with_no_stamp_and_adds_empty_people_and_marks(
    files, unmigrated_database, monkeypatch
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0006")
    run_sql(target, "INSERT INTO lines VALUES ('a','b','c','d','e',1,now(),'f','g','h',false,true,true,false)")
    run_sql(
        target,
        "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry)"
        " VALUES ('a', 1, now(), 'line', 'b', false, '{}')",
    )

    migrate(files, monkeypatch)

    assert kept_record(target, "ordinal", *PARTY_COLUMNS) == [
        (1, None, None, None, None),
        (None, None, None, None, None),
    ]
    assert (kept_people(target, "id"), kept_marks(target, "client_id")) == ([], [])


VISIT: Final = Visit("app", PlaceRef(kind="call", id="room"), "visit")
A_STAMP: Final = {
    "speaker_id": {"people_id": 7, "kind": "person"},
    "audience": [{"people_id": 8, "kind": "person"}],
    "present": [{"people_id": 9, "kind": "person"}, {"people_id": 7, "kind": "person"}],
    "origin": {"people_id": 10, "kind": "agent"},
}
LINES_THE_RECORD_LACKS: Final = [
    # seq, speaker, text, own, spoken, cut, act, stamp
    (1, "Ada", "hello", False, True, False, False, {}),
    (2, "Mozart", "my own", True, True, False, False, {}),
    (3, "Ada", "cut off", False, True, True, False, {}),
    (4, "Ada", "took a card", False, False, False, True, {}),
    (5, "Ada", "stamped", False, False, False, False, A_STAMP),
    (6, "Ada", "with a replacement \ufffd", False, False, False, False, {}),
]
HELD_SEQ: Final = 7
HISTORY_CLIENT_ID: Final = "agent-x"
LINE_COLUMNS: Final = (
    *("client_id", "app", "place_kind", "place_id", "generation", "seq", "first_read_at", "speaker", "kind", "text"),
    *("own", "spoken", "cut", "act"),
    *PARTY_COLUMNS,
)


@pytest.mark.postgres
@pytest.mark.parametrize(
    "revision", ["0007", "0011", "0013"], ids=["before the copy", "after the copy", "before the drop"]
)
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_with_lines_copies_each_line_the_record_lacks_and_none_it_holds_and_drops_the_table(
    files, unmigrated_database, monkeypatch, revision
):
    """A line said in a pause or past a restart, or written by a release before the copy after it ran, stays
    findable: each copy is the line the table held, in its place and with its four stamps, and the table is gone."""
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, revision)
    for seq, speaker, text, own, spoken, cut, act, stamp in LINES_THE_RECORD_LACKS:
        a_line_of_the_lines_table(
            target, seq=seq, speaker=speaker, text=text, own=own, spoken=spoken, cut=cut, act=act, **stamp
        )
    a_line_of_the_lines_table(target, seq=HELD_SEQ, text="held")
    run_sql(
        target,
        "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, place_kind, place_id, generation, own, entry)"
        " VALUES ('agent', 3, now(), 'line', 'app', 'call', 'room', 'visit', false, CAST(:entry AS jsonb))",
        {"entry": json.dumps({"seq": HELD_SEQ})},
    )

    held_by_the_table = legacy_lines(target, *LINE_COLUMNS)

    migrate(files, monkeypatch)

    copies = [row[:-1] for row in kept_lines(target, *LINE_COLUMNS, "ordinal") if row[-1] is None]
    assert copies == [row for row in held_by_the_table if row[5] != HELD_SEQ]
    copied = sorted(
        (row for row in kept_record(target, "ordinal", "entry", "own", "speaker") if row[0] is None),
        key=lambda row: row[1]["seq"],
    )
    stored = [entry for _, entry, _, _ in copied]
    assert [(own, speaker) for _, _, own, speaker in copied] == [
        (own, None if own else speaker) for _, speaker, _, own, *_ in LINES_THE_RECORD_LACKS
    ]
    assert [entry_from_stored(entry) for entry in stored] == [
        KeptLine(VISIT, seq, LINES_FIRST_READ_AT, speaker, "message", text, own, spoken, cut, act)
        for seq, speaker, text, own, spoken, cut, act, _ in LINES_THE_RECORD_LACKS
    ]
    assert "lines" not in tables_of(target)


@pytest.mark.postgres
@pytest.mark.parametrize("microsecond", [0, 500000], ids=["whole second", "fraction"])
@pytest.mark.usefixtures("restored_logging")
def test_a_copied_line_holds_its_first_read_as_the_record_writes_a_time(
    files, unmigrated_database, monkeypatch, microsecond
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0007")
    first_read_at = LINES_FIRST_READ_AT.replace(microsecond=microsecond)
    a_line_of_the_lines_table(target, first_read_at=first_read_at)

    migrate(files, monkeypatch)

    [(stored,)] = kept_record(target, "entry")
    written = stored_entry(KeptLine(VISIT, 1, first_read_at, "Ada", "message", "text", False, False, False, False))
    assert stored["first_read_at"] == written["first_read_at"]


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_the_eighth_revision_keeps_its_rows_with_no_key_and_refuses_a_second_decision_at_one(
    files, unmigrated_database, monkeypatch
):
    """The key is of the decisions no turn is told alone: rows of the revision before, told or not, carry none."""
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0008")
    legacy_rows(target, "line", (1, None, None), own=False)

    migrate(files, monkeypatch)

    assert (
        kept_record(target, "ordinal", "owner_generation", "untold_seq") == [(1, None, None)] + [(None, None, None)] * 2
    )
    decision = (
        "INSERT INTO kept_entries (client_id, at, kind, app, own, entry, owner_generation, untold_seq)"
        " VALUES ('a', now(), 'turn_state', 'b', true, '{}', 3, :seq)"
    )
    run_sql(target, decision, {"seq": 0})
    run_sql(target, decision, {"seq": 1})
    with pytest.raises(IntegrityError):
        run_sql(target, decision, {"seq": 1})


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_the_ninth_revision_keeps_its_rows_with_the_people_of_their_request_unknown(
    files, unmigrated_database, monkeypatch
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0009")
    legacy_rows(target, "call", (1, None), own=True)

    migrate(files, monkeypatch)

    assert kept_record(target, "ordinal", "derived_from") == [(1, None), (None, None)]


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_the_twelfth_revision_keeps_its_rows_as_kept_with_no_history_json(
    files, unmigrated_database, monkeypatch
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0012")
    legacy_rows(target, "call", (1, None), own=True)

    migrate(files, monkeypatch)

    assert kept_record(target, "ordinal", "kept", "history_json") == [(1, True, None), (None, True, None)]


def a_row_of_his_history(
    target: DatabaseTarget, ordinal: int, kind: str, entry: dict[str, object], *, derived_from: str | None = None
) -> None:
    """The entry of his history, in the table that holds it and in the record's row that holds its JSON."""
    stored = json.dumps({"entry": kind, **entry})
    run_sql(
        target,
        "INSERT INTO history_entries VALUES (:client, :ordinal, now(), :stored)",
        {"client": HISTORY_CLIENT_ID, "ordinal": ordinal, "stored": stored},
    )
    run_sql(
        target,
        "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry, history_json, derived_from)"
        " VALUES (:client, :ordinal, now(), :kind, 'app', true, '{}', :stored, CAST(:derived_from AS jsonb))",
        {"client": HISTORY_CLIENT_ID, "ordinal": ordinal, "kind": kind, "stored": stored, "derived_from": derived_from},
    )


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_the_thirteenth_revision_unknowns_the_sets_of_the_sentences_the_earlier_rule_wrote(
    files, unmigrated_database, monkeypatch
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0013")
    a_row_of_his_history(target, 0, "speech", {"text": "earlier rule"}, derived_from="[1, 2]")
    a_row_of_his_history(target, 1, "speech", {"derived_persons": [], "text": "this rule"}, derived_from="[1]")
    a_row_of_his_history(target, 2, "act", {"text": "a call"}, derived_from="[1]")
    a_row_of_his_history(target, 3, "speech", {"text": "earlier rule, unknown"})

    migrate(files, monkeypatch)

    assert kept_record(target, "ordinal", "derived_from") == [(0, None), (1, [1]), (2, [1]), (3, None)]


LONE_HISTORY_ENTRY: Final = "INSERT INTO history_entries VALUES (:client, 5, now(), '{}')"
ANOTHER_AGENTS_HISTORY_ENTRY: Final = LONE_HISTORY_ENTRY.replace(":client", "'agent-y'")
LONE_RECORD_ROW: Final = (
    "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry, history_json)"
    " VALUES (:client, 5, now(), 'speech', 'app', true, '{}', '{}')"
)
LONE_ROWS: Final = {
    "a history entry without its row": ("0013", LONE_HISTORY_ENTRY, "1 entries without a row, 0 rows without an entry"),
    "a row without its history entry": (
        "0013",
        LONE_RECORD_ROW,
        "0 entries without a row, 1 rows without an entry",
    ),
    "a history entry without its row, beside one with it and another agent's row at its ordinal": (
        "0016",
        "WITH another_agents_row AS (" + LONE_RECORD_ROW.replace(":client", "'agent-y'") + ") " + LONE_HISTORY_ENTRY,
        f"without one: agent {HISTORY_CLIENT_ID}: 1.",
    ),
    "a row left after the emptying, one the record has too, beside another agent's": (
        "0017",
        ANOTHER_AGENTS_HISTORY_ENTRY,
        f"rows in it: agent {HISTORY_CLIENT_ID}: 1; agent agent-y: 1.",
    ),
}


@pytest.mark.postgres
@pytest.mark.parametrize(("revision", "lone_row", "counts"), LONE_ROWS.values(), ids=LONE_ROWS.keys())
@pytest.mark.usefixtures("restored_logging")
def test_migrating_over_history_rows_a_migration_refuses_stops_with_the_store_code_and_changes_nothing(
    files, unmigrated_database, monkeypatch, capsys, revision, lone_row, counts
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, revision)
    a_row_of_his_history(target, 0, "speech", {"text": "secret words"})
    run_sql(target, lone_row, {"client": HISTORY_CLIENT_ID})

    def held() -> tuple[object, ...]:
        rows = kept_history(target, "client_id", "ordinal", "entry")
        return (tables_of(target), revision_of(target), release_floor_of(target), rows)

    before = held()

    with pytest.raises(SystemExit) as stopped:
        migrate(files, monkeypatch)

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    error = capsys.readouterr().err
    assert HISTORY_CLIENT_ID in error
    assert counts in error
    assert "secret words" not in error
    assert held() == before


@pytest.mark.postgres
@pytest.mark.parametrize(
    "let_go", [False, True], ids=["his history holds the row", "his history let the row go and the record keeps it"]
)
@pytest.mark.usefixtures("restored_logging")
def test_migrating_to_the_emptying_revision_empties_history_entries_and_leaves_the_record_and_the_people(
    files, unmigrated_database, monkeypatch, let_go
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0016")
    a_row_of_his_history(target, 0, "speech", {"text": "words"})
    if let_go:
        run_sql(target, "UPDATE kept_entries SET history_json = NULL")
    a_person(target, HISTORY_CLIENT_ID, "named by nothing")

    def left() -> tuple[object, ...]:
        return (kept_record(target, "ordinal", "entry", "history_json"), kept_people(target, "sub"))

    before = left()

    migrated_to(target, "0017")

    assert kept_history(target, "ordinal") == []
    assert left() == before


@pytest.mark.postgres
@pytest.mark.anyio
@pytest.mark.usefixtures("restored_logging")
async def test_migrating_to_the_emptying_revision_waits_for_an_open_write_and_empties_the_table_after_it(
    files, unmigrated_database, monkeypatch
):
    """The write is one of a release that still adds to the table: it holds the owner row while it does."""
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0016")
    an_owner_row(target, HISTORY_CLIENT_ID)
    write = [
        sql_text("SELECT generation FROM agent_owner WHERE client_id = :client FOR UPDATE"),
        sql_text(LONE_HISTORY_ENTRY),
        sql_text(LONE_RECORD_ROW),
    ]

    with uncommitted(target, [statement.bindparams(client=HISTORY_CLIENT_ID) for statement in write]) as commit:
        migrating = asyncio.create_task(asyncio.to_thread(migrated_to, target, "0017"))
        await until_a_statement_waits(target)
        commit()
        await migrating

    assert kept_history(target, "ordinal") == []


@pytest.mark.postgres
@pytest.mark.anyio
async def test_migrating_to_the_dropping_revision_waits_for_an_open_write_and_refuses_the_row_it_commits(
    unmigrated_database,
):
    target = unmigrated_database
    migrated_to(target, "0017")
    write = sql_text(LONE_HISTORY_ENTRY).bindparams(client=HISTORY_CLIENT_ID)

    with uncommitted(target, [write]) as commit:
        migrating = asyncio.create_task(asyncio.to_thread(database_module.migrate, target))
        await until_a_statement_waits(target)
        commit()
        with pytest.raises(MigrationRefusedError):
            await migrating

    assert kept_history(target, "client_id", "ordinal") == [(HISTORY_CLIENT_ID, 5)]


ROWS_BEFORE_THE_DROP: Final = {
    "from before the emptying, with a row in the table": ("0016", (LONE_HISTORY_ENTRY, LONE_RECORD_ROW)),
    "from after the emptying": ("0017", (LONE_RECORD_ROW,)),
}


@pytest.mark.postgres
@pytest.mark.parametrize(("revision", "writes"), ROWS_BEFORE_THE_DROP.values(), ids=ROWS_BEFORE_THE_DROP.keys())
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_with_a_record_leaves_neither_old_table_and_keeps_every_row_it_holds(
    files, unmigrated_database, monkeypatch, revision, writes
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, revision)
    for write in writes:
        run_sql(target, write, {"client": HISTORY_CLIENT_ID})
    person = a_person(target, "a", "named by a turn")
    run_sql(target, *naming("listeners", person))

    def left() -> tuple[object, ...]:
        return (
            kept_record(target, "client_id", "ordinal", "entry", "history_json"),
            kept_people(target, "client_id", "sub"),
            answered_turn_rows(target, "client_id", "ordinal", "turn", "listeners"),
        )

    before = left()

    migrate(files, monkeypatch)

    assert not {"lines", "history_entries"} & set(tables_of(target))
    assert left() == before


NAMING_ROW: Final = (
    "INSERT INTO kept_entries (client_id, ordinal, at, kind, app, own, entry, speaker_id, audience, present, origin,"
    " derived_from) VALUES ('a', :ordinal, now(), :kind, 'app', false, '{}', CAST(:speaker_id AS jsonb),"
    " CAST(:audience AS jsonb), CAST(:present AS jsonb), CAST(:origin AS jsonb), CAST(:derived_from AS jsonb))"
)
NAMING_TURN: Final = (
    "INSERT INTO answered_turns (client_id, ordinal, through, turn, listeners)"
    " VALUES ('a', 0, 1, '{}', CAST(:listeners AS jsonb))"
)


def naming(column: str, person: int) -> tuple[str, dict[str, object]]:
    """The statement that names the person in ``column``, and its parameters."""
    party = {"people_id": person, "kind": "person"}
    named = {"speaker_id": party, "origin": party, "audience": [party], "present": [party], "derived_from": [person]}
    if column == "listeners":
        return NAMING_TURN, {"listeners": json.dumps([party])}
    ordinal, kind = (None, "turn_state") if column == "a decision" else (1, "line")
    held = "origin" if column == "a decision" else column
    columns = {each: json.dumps(value) if each == held else None for each, value in named.items()}
    return NAMING_ROW, {"ordinal": ordinal, "kind": kind} | columns


def a_person(target: DatabaseTarget, client_id: str, subject: str) -> int:
    run_sql(
        target,
        "INSERT INTO people (client_id, iss, sub) VALUES (:client_id, 'issuer', :sub)",
        {"client_id": client_id, "sub": subject},
    )
    return int(str(dict(kept_people(target, "sub", "id"))[subject]))


@pytest.mark.postgres
@pytest.mark.parametrize(
    "column",
    ["speaker_id", "audience", "present", "origin", "derived_from", "a decision", "listeners"],
)
@pytest.mark.usefixtures("restored_logging")
def test_migrating_to_the_freeing_revision_deletes_each_person_nothing_names_and_keeps_every_named_one(
    files, unmigrated_database, monkeypatch, column
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0015")
    run_sql(target, "INSERT INTO agent_owner (client_id, generation) VALUES ('a', 1), ('c', 1)")
    named = a_person(target, "a", "named")
    a_person(target, "a", "unnamed")
    a_person(target, "c", "of an agent with no row")
    run_sql(target, *naming(column, named))

    migrate(files, monkeypatch)

    assert kept_people(target, "sub") == [("named",)]


def as_a_release_at(head: str, directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """From here on the migration scripts are those of a release whose head is ``head``."""
    scripts = directory / "migrations"
    shutil.copytree(database_module.MIGRATIONS_DIRECTORY, scripts)
    for script in (scripts / "versions").glob("[0-9]*.py"):
        if script.name[: len(head)] > head:
            script.unlink()
    monkeypatch.setattr(database_module, "MIGRATIONS_DIRECTORY", scripts)


def taken_over_by_the_store(target: DatabaseTarget) -> None:
    async def take_over() -> None:
        store = PostgresHistoryStore(target, keeping_record=False)
        try:
            await store.take_over("a")
        finally:
            await store.close()

    asyncio.run(take_over())


@pytest.mark.postgres
@pytest.mark.parametrize(
    ("head", "starting"),
    [("0016", pytest.raises(ReleaseBelowFloorError)), ("0017", nullcontext())],
    ids=["a release that names the table is refused", "the release that emptied it starts"],
)
@pytest.mark.usefixtures("restored_logging")
def test_the_database_without_history_entries_admits_no_release_that_names_it(
    files, unmigrated_database, monkeypatch, tmp_path, head, starting
):
    target = unmigrated_database
    files.use_database(target)
    migrate(files, monkeypatch)
    as_a_release_at(head, tmp_path, monkeypatch)

    with starting:
        taken_over_by_the_store(target)


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_over_a_row_with_history_json_and_no_ordinal_stops_with_the_store_code_and_changes_nothing(
    files, unmigrated_database, monkeypatch, capsys
):
    target = unmigrated_database
    files.use_database(target)
    migrated_to(target, "0015")
    a_person(target, "a", "unnamed")
    run_sql(
        target,
        "INSERT INTO kept_entries (client_id, at, kind, app, own, entry, history_json)"
        " VALUES ('a', now(), 'speech', 'app', true, '{}', '{}')",
    )
    before = (revision_of(target), release_floor_of(target), kept_people(target, "sub"))

    with pytest.raises(SystemExit) as stopped:
        migrate(files, monkeypatch)

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert STORE_DEFECT_CODE in capsys.readouterr().err
    after = (revision_of(target), release_floor_of(target), kept_people(target, "sub"))
    assert after == before


@pytest.mark.postgres
@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_database_at_a_revision_it_does_not_know_changes_nothing_and_stops_with_no_error(
    files, database, monkeypatch
):
    files.use_database(database)
    newer = at_an_unknown_revision(database)

    migrate(files, monkeypatch)

    assert revision_of(database) == newer


@pytest.mark.postgres
def test_the_console_script_prints_nothing_when_it_migrates_an_empty_or_a_migrated_database(files, unmigrated_database):
    """LOG-5."""
    files.use_database(unmigrated_database)
    environment = {
        **os.environ,
        CONFIG_ENVIRONMENT_VARIABLE: str(files.write()[CONFIG_ENVIRONMENT_VARIABLE]),
        "PYTHONPATH": str(Path(personas.__file__).parent.parent),
    }

    first, second = (
        subprocess.run(
            [sys.executable, "-c", ENTRY_POINT_CALL, MIGRATE_COMMAND],
            env=environment,
            capture_output=True,
            text=True,
            check=False,
        )
        for _ in range(2)
    )

    assert [(each.returncode, each.stdout, each.stderr) for each in (first, second)] == [(0, "", "")] * 2


@pytest.mark.usefixtures("restored_logging")
def test_migrating_a_store_that_cannot_be_reached_stops_with_its_code_and_no_traceback(files, monkeypatch, capsys):
    files.set_database(host='"127.0.0.1"', port=str(CLOSED_PORT))

    with pytest.raises(SystemExit) as stopped:
        migrate(files, monkeypatch)

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    error = capsys.readouterr().err
    assert error.startswith("personas: memory:")
    assert STORE_UNREACHABLE_CODE in error


def test_an_unknown_command_of_the_console_script_stops_before_the_configuration_is_read(monkeypatch, capsys):
    monkeypatch.delenv(CONFIG_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(sys, "argv", ["personas", "serve"])

    with pytest.raises(SystemExit) as stopped:
        command_line()

    assert stopped.value.code == CONFIGURATION_ERROR_EXIT_CODE
    assert "invalid choice: 'serve'" in capsys.readouterr().err


def test_the_help_of_the_console_script_names_each_command_on_one_line_and_exits_zero(monkeypatch, capsys):
    monkeypatch.delenv(CONFIG_ENVIRONMENT_VARIABLE, raising=False)
    monkeypatch.setattr(sys, "argv", ["personas", "--help"])

    with pytest.raises(SystemExit) as stopped:
        command_line()

    assert stopped.value.code == 0
    lines = [each.split() for each in capsys.readouterr().out.splitlines()]
    for command in (MIGRATE_COMMAND, MEMORY_COMMAND):
        described = [words for words in lines if words[:1] == [command]]
        assert len(described) == 1
        assert len(described[0]) > 1
