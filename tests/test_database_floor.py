"""The release floor: one row names the oldest revision a release may run against, and a store refuses a database whose
floor its release lacks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from sqlalchemy.exc import IntegrityError

from personas.config import CONFIG_ENVIRONMENT_VARIABLE
from personas.failures import ReleaseBelowFloorError
from personas.history_store import PostgresHistoryStore
from personas.main import STORE_ERROR_EXIT_CODE, main
from tests.support.postgres import (
    migrated_to,
    release_floor_of,
    revision_of,
    run_sql,
    with_a_release_floor,
)

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from tests.support.configfiles import Files

RUNNER: tuple[str, ...] = ()
COMMANDS = {
    "the runner": RUNNER,
    "memory list": ("memory", "list"),
    "memory erase": ("memory", "erase", "--all"),
}


def configured_for(files: Files, target: DatabaseTarget, monkeypatch: pytest.MonkeyPatch) -> None:
    files.text += files.memory_table()
    files.use_database(target)
    monkeypatch.setenv(CONFIG_ENVIRONMENT_VARIABLE, str(files.write()[CONFIG_ENVIRONMENT_VARIABLE]))


@pytest.mark.parametrize("only_row", ["true", "false"], ids=["the same key", "the other key"])
def test_the_release_floor_admits_no_second_row(database, only_row):
    with pytest.raises(IntegrityError):
        run_sql(database, f"INSERT INTO release_floor (only_row, revision) VALUES ({only_row}, 'second')")

    assert release_floor_of(database)


def test_migrating_a_database_to_the_floors_own_revision_makes_that_revision_the_floor(unmigrated_database):
    migrated_to(unmigrated_database, "0011")

    assert release_floor_of(unmigrated_database) == revision_of(unmigrated_database)


async def test_a_store_on_a_database_whose_floor_its_release_lacks_refuses_its_first_statement(database):
    floor = with_a_release_floor(database)
    store = PostgresHistoryStore(database)

    try:
        with pytest.raises(ReleaseBelowFloorError) as below:
            await store.take_over("agent")
    finally:
        await store.close()

    message = str(below.value)
    assert floor in message
    assert str(revision_of(database)) in message
    assert database.password.reveal() not in message


@pytest.mark.parametrize("floor", ["0001", "0010", None], ids=["the first", "one before", "the migrated head"])
async def test_a_store_on_a_database_whose_floor_its_release_has_works(database, floor):
    with_a_release_floor(database, floor or revision_of(database))
    store = PostgresHistoryStore(database)

    try:
        generation = await store.take_over("agent")
    finally:
        await store.close()

    assert generation


@pytest.mark.parametrize("arguments", COMMANDS.values(), ids=COMMANDS.keys())
def test_the_runner_and_each_command_that_reads_the_store_stop_with_its_code_naming_both_revisions(
    files, database, monkeypatch, capsys, restored_logging, arguments
):
    floor = with_a_release_floor(database)
    configured_for(files, database, monkeypatch)

    with pytest.raises(SystemExit) as stopped:
        main(arguments=arguments)

    assert stopped.value.code == STORE_ERROR_EXIT_CODE
    assert stopped.value.__cause__ is None
    error = capsys.readouterr().err
    assert error.startswith("personas: memory:")
    assert floor in error
    assert str(revision_of(database)) in error
