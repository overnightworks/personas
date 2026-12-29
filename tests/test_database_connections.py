"""The connections a process holds against the database: how many at most, the options they open with, and how long
a dark one keeps a write."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, NoReturn

import pytest
from sqlalchemy import text

from personas.config import load_config
from personas.database import connected
from personas.entries import NO_TURNS_KEPT
from personas.failures import STORE_TIMEOUT_CODE, StoreUnavailableError
from personas.main import main, real_boundaries
from personas.memory import PostgresLineStore
from personas.readiness import FileReadyMarker
from tests.support.configfiles import configured_for
from tests.support.hopin import LIMIT_SECONDS
from tests.support.memory_search import a_read_in, a_visit
from tests.support.postgres import Forwarder, engine_of, server_url, table_locked, waiting_statements
from tests.support.standings import AGENT, GENERATION, SECOND_AGENT, line
from tests.support.stores import store_over

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from personas.entries import WindowRead
    from personas.ownership import Owned
    from tests.support.configfiles import Files

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

POOL_WITH_OVERFLOW = 15
WRITES_BEYOND_THE_POOL = 5
HOLD_SECONDS = 1.0
DARK_WRITE_SECONDS = 1.0
CANCEL_WAIT_AT_LEAST_SECONDS = 4.0
"""The driver gives a connection up after waiting about five seconds for a cancelled statement's answer."""
CANCEL_WAIT_AT_MOST_SECONDS = 11.0
"""About ten seconds, the most the reference gives the cancel wait, with a second's margin."""
DARK_LIMIT_SECONDS = 30.0
LOCK_CONNECTIONS = 1
QUICK_OWNERSHIP = (
    "[ownership]\ncontend_seconds = 0.2\nheartbeat_timeout_seconds = 5.0\ncancel_margin_seconds = 0.5\n"
    "grace_seconds = 6.0\nstop_seconds = 10.0\n"
)
RUNNER_CONNECTIONS = """
SELECT count(*) FROM pg_stat_activity
WHERE datname = :name AND backend_type = 'client backend'
AND pid NOT IN (SELECT pid FROM pg_locks WHERE locktype = 'relation' AND mode = 'AccessExclusiveLock' AND granted)
"""
"""Every connection to the database but the one that holds the test's table locks."""


def a_read(seq: int) -> WindowRead:
    return a_read_in(a_visit(GENERATION), line(seq, f"Line {seq}"))


async def until_waiting(target: DatabaseTarget, count: int) -> None:
    async with asyncio.timeout(LIMIT_SECONDS):
        while await asyncio.to_thread(waiting_statements, target) < count:
            continue


async def test_the_database_pool_holds_at_most_five_connections_with_an_overflow_of_ten(database):
    """CONFIG-38."""
    async with store_over(replace(database, write_seconds=math.inf), PostgresLineStore) as store:
        await store.keep(a_read(1))
        writes: set[asyncio.Task[None]] = set()
        try:
            with table_locked(database, "kept_entries"):
                writes = {
                    asyncio.create_task(store.keep(a_read(seq)))
                    for seq in range(2, 2 + POOL_WITH_OVERFLOW + WRITES_BEYOND_THE_POOL)
                }
                await until_waiting(database, POOL_WITH_OVERFLOW)
                _, pending = await asyncio.wait(writes, timeout=HOLD_SECONDS)
                held = await asyncio.to_thread(waiting_statements, database)
            async with asyncio.timeout(LIMIT_SECONDS):
                await asyncio.gather(*writes)
        finally:
            for write in writes:
                write.cancel()

    assert held == POOL_WITH_OVERFLOW
    assert pending == writes


def runner_connections(target: DatabaseTarget) -> int:
    engine = engine_of(str(server_url().database))
    try:
        with engine.connect() as connection:
            return connection.execute(text(RUNNER_CONNECTIONS), {"name": target.dbname}).scalar_one()
    finally:
        engine.dispose()


async def test_a_runner_with_a_memory_holds_at_most_the_lock_connection_and_one_pool(files: Files, database):
    """CONFIG-38: the histories and the lines both write more than the pool holds, under the lock the runner holds."""
    files.text += files.memory_table() + QUICK_OWNERSHIP
    files.use_database(database)
    loaded = load_config(files.write())
    config = replace(loaded, database=replace(loaded.database, write_seconds=math.inf))
    taken: asyncio.Future[Owned] = asyncio.get_running_loop().create_future()

    async def keep_taken(owned: Owned) -> NoReturn:
        taken.set_result(owned)
        await asyncio.Event().wait()
        raise AssertionError("an event nobody sets was set")

    writes: list[asyncio.Task[None]] = []
    async with real_boundaries(config, FileReadyMarker(config.ready_file)) as boundaries:
        assert boundaries.memory is not None
        serving = asyncio.create_task(boundaries.ownership.serve([AGENT], keep_taken, lambda: None))
        try:
            async with asyncio.timeout(LIMIT_SECONDS):
                owned = await taken
            with table_locked(database, "agent_turns"), table_locked(database, "kept_entries"):
                for seq in range(1, 1 + POOL_WITH_OVERFLOW + WRITES_BEYOND_THE_POOL):
                    read = a_read_in(a_visit(GENERATION), line(seq, f"Line {seq}"), client_id=SECOND_AGENT)
                    writes.append(asyncio.create_task(boundaries.memory.store.keep(read)))
                    writes.append(asyncio.create_task(owned.write(None, NO_TURNS_KEPT)))
                await until_waiting(database, POOL_WITH_OVERFLOW)
                await asyncio.wait(writes, timeout=HOLD_SECONDS)
                held = await asyncio.to_thread(runner_connections, database)
            async with asyncio.timeout(LIMIT_SECONDS):
                await asyncio.gather(*writes)
        finally:
            for task in [serving, *writes]:
                task.cancel()
            await asyncio.wait([serving, *writes])

    assert held == LOCK_CONNECTIONS + POOL_WITH_OVERFLOW


@pytest.mark.parametrize(
    ("environment_options", "jit", "extra_float_digits"),
    [(None, "off", "1"), ("-c extra_float_digits=2", "off", "2"), ("-c jit=on", "on", "1")],
    ids=["nothing-in-the-environment", "beside-the-operators-PGOPTIONS", "the-operators-PGOPTIONS-turns-it-on"],
)
async def test_a_stores_connection_does_not_compile_queries_unless_the_operators_pgoptions_say_so(
    database, monkeypatch, environment_options, jit, extra_float_digits
):
    monkeypatch.delenv("PGOPTIONS", raising=False)
    if environment_options is not None:
        monkeypatch.setenv("PGOPTIONS", environment_options)

    async with connected(database) as runners, runners.bounded_transaction() as connection:
        shown_jit = (await connection.execute(text("SHOW jit"))).scalar_one()
        digits = (await connection.execute(text("SHOW extra_float_digits"))).scalar_one()

    assert (shown_jit, digits) == (jit, extra_float_digits)


@pytest.mark.usefixtures("restored_logging")
@pytest.mark.parametrize(
    "command", [("memory", "list"), ("memory", "erase", "--all"), ("migrate",)], ids=["list", "erase-all", "migrate"]
)
async def test_a_command_holds_one_connection(files: Files, database, monkeypatch, command):
    """CONFIG-38."""
    forwarder = Forwarder(database)
    async with forwarder.serving() as through_the_forwarder:
        configured_for(files, through_the_forwarder, monkeypatch)
        async with asyncio.timeout(LIMIT_SECONDS):
            await asyncio.to_thread(main, arguments=command)

    assert forwarder.accepted == 1


async def test_a_write_whose_connection_goes_dark_is_given_up_only_after_the_drivers_cancel_wait(database):
    """CONFIG-25."""
    forwarder = Forwarder(replace(database, write_seconds=DARK_WRITE_SECONDS))
    async with (
        forwarder.serving() as through_the_forwarder,
        store_over(through_the_forwarder, PostgresLineStore) as store,
    ):
        await store.keep(a_read(1))
        in_the_dark = a_read(2)
        forwarder.go_dark()
        started = time.monotonic()
        async with asyncio.timeout(DARK_LIMIT_SECONDS):
            with pytest.raises(StoreUnavailableError) as given_up:
                await store.keep(in_the_dark)
        elapsed = time.monotonic() - started

    assert given_up.value.code == STORE_TIMEOUT_CODE
    assert (
        DARK_WRITE_SECONDS + CANCEL_WAIT_AT_LEAST_SECONDS <= elapsed < DARK_WRITE_SECONDS + CANCEL_WAIT_AT_MOST_SECONDS
    )
