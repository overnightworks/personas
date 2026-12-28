"""The release floor: one row names the oldest revision a release may run against, and a store refuses a database whose
floor its release lacks."""

from __future__ import annotations

from functools import partial

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy.exc import IntegrityError

from personas.database import alembic_config
from personas.history_store import PostgresHistoryStore
from personas.main import STORE_ERROR_EXIT_CODE, main
from tests.support.configfiles import configured_for
from tests.support.postgres import (
    at_an_unknown_revision,
    migrated_to,
    release_floor_of,
    revision_of,
    run_sql,
    tables_of,
    with_a_release_floor,
)
from tests.support.stores import store_over

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]


COMMANDS = {
    "the runner": ((), False),
    "migrate at its head": (("migrate",), False),
    "migrate at a revision it does not know": (("migrate",), True),
    "memory list": (("memory", "list"), False),
    "memory erase": (("memory", "erase", "--all"), False),
}


@pytest.mark.parametrize("only_row", [True, False], ids=["the same key", "the other key"])
def test_the_release_floor_admits_no_second_row(database, only_row):
    with pytest.raises(IntegrityError):
        run_sql(
            database,
            "INSERT INTO release_floor (only_row, revision) VALUES (:only_row, 'second')",
            {"only_row": only_row},
        )

    assert release_floor_of(database)


def test_migrating_a_database_to_the_floors_own_revision_makes_that_revision_the_floor(unmigrated_database):
    migrated_to(unmigrated_database, "0011")

    assert release_floor_of(unmigrated_database) == revision_of(unmigrated_database)


def test_a_database_migrated_to_the_revision_that_drops_the_lines_table_has_the_revision_before_it_as_its_floor(
    unmigrated_database,
):
    migrated_to(unmigrated_database, "0014")

    before_it = ScriptDirectory.from_config(alembic_config()).get_revision("0014").down_revision
    assert release_floor_of(unmigrated_database) == before_it
    assert "lines" not in tables_of(unmigrated_database)


@pytest.mark.parametrize("floor", ["0001", None], ids=["the first", "the migrated head"])
async def test_a_store_on_a_database_whose_floor_its_release_has_works(database, floor):
    with_a_release_floor(database, floor or revision_of(database))
    async with store_over(database, partial(PostgresHistoryStore, keeping_record=False)) as store:
        generation = await store.take_over("agent")

    assert generation


@pytest.mark.parametrize(("arguments", "unknown_revision"), COMMANDS.values(), ids=COMMANDS.keys())
@pytest.mark.usefixtures("restored_logging")
def test_the_runner_and_each_command_that_reads_the_store_stop_with_its_code_naming_both_revisions(
    files, database, monkeypatch, capsys, arguments, unknown_revision
):
    head = str(revision_of(database))
    floor = with_a_release_floor(database)
    if unknown_revision:
        at_an_unknown_revision(database)
    configured_for(files, database, monkeypatch)

    with pytest.raises(SystemExit) as stopped:
        main(arguments=arguments)

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    error = capsys.readouterr().err
    assert error.startswith("personas: memory:")
    assert floor in error
    assert head in error
    assert database.password.get_secret_value() not in error
