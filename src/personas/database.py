"""The connection to personas' Postgres: how the driver reaches the database, the one engine and pool every store of a
process shares, and the migration that is the only code that changes the schema."""

from __future__ import annotations

import asyncio
import math
import os
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

from alembic import command
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from psycopg.conninfo import conninfo_to_dict, make_conninfo
from psycopg.errors import DeadlockDetected, SerializationFailure
from sqlalchemy import URL, Connection, create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from personas.failures import (
    STORE_CONFLICT_CODE,
    STORE_DEFECT_CODE,
    STORE_TIMEOUT_CODE,
    STORE_UNREACHABLE_CODE,
    MigrationRefusedError,
    ReleaseBelowFloorError,
    SchemaNotAtHeadError,
    StoreDefectError,
    StoreUnavailableError,
    task_is_being_cancelled,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator

    from psycopg.abc import ConnDict

    from personas.config import DatabaseTarget

MIGRATIONS_DIRECTORY: Final = Path(__file__).parent / "migrations"
# Serialises concurrent `personas migrate` runs; any constant shared by all of them does.
MIGRATION_LOCK_KEY: Final = 5_201_907_364
REFUSAL_ATTRIBUTE: Final = "refusal"
"""The key of the migrations' configuration under which a migration finds the error that refuses a database."""
POSTGRES_DRIVER: Final = "postgresql+psycopg"
MINIMUM_CONNECT_SECONDS: Final = 2
"""The least connect timeout the driver honours; it raises a smaller one to this and truncates a
fraction, so the bound is rounded up."""
ENGINE_URL: Final = URL.create(POSTGRES_DRIVER)
"""Names the driver alone: everything about the database reaches it as connect arguments."""


def conninfo(target: DatabaseTarget, *, connect_seconds: float) -> str:
    """How the driver reaches the target; an infinite ``connect_seconds`` is no connect timeout. It holds the
    password."""
    return make_conninfo(
        host=target.host,
        port=target.port,
        dbname=target.dbname,
        user=target.user,
        password=target.password.get_secret_value(),
        connect_timeout=None
        if math.isinf(connect_seconds)
        else max(MINIMUM_CONNECT_SECONDS, math.ceil(connect_seconds)),
    )


def _connect_arguments(target: DatabaseTarget) -> ConnDict:
    """What an engine hands the driver: a connect is bounded as long as a write, and Postgres compiles no query."""
    arguments = conninfo_to_dict(conninfo(target, connect_seconds=target.write_seconds))
    # The planner's cost guess for a lookup lies far above jit_above_cost, so Postgres would compile for longer than it
    # reads. libpq reads PGOPTIONS only for a connection that names no options; what it sets comes last and so wins.
    arguments["options"] = " ".join(filter(None, ("-c jit=off", os.environ.get("PGOPTIONS"))))
    return arguments


def alembic_config() -> AlembicConfig:
    """The migrations' configuration; a migration that refuses what the database holds raises the class it finds under
    ``REFUSAL_ATTRIBUTE``, so that no migration imports this package."""
    config = AlembicConfig()
    config.set_main_option("script_location", str(MIGRATIONS_DIRECTORY))
    config.attributes[REFUSAL_ATTRIBUTE] = MigrationRefusedError
    return config


def _head() -> str | None:
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


def _newer_than_this_release(revision: str | None) -> bool:
    """Whether a newer release made the revision, the database's or its release floor: it is none of this release's
    scripts.

    Releases that run side by side change the schema only by adding to it, so the older one still works on a database
    at a newer revision; a newer release floor is the newer release saying the older one must not run on it.
    """
    known = {each.revision for each in ScriptDirectory.from_config(alembic_config()).walk_revisions()}
    return revision is not None and revision not in known


def _not_at_head(current: str | None) -> SchemaNotAtHeadError:
    return SchemaNotAtHeadError(
        f"memory: the database is at revision {current or 'none'} but personas needs {_head()}; run personas migrate"
    )


def _below_floor(floor: str) -> ReleaseBelowFloorError:
    return ReleaseBelowFloorError(
        f"memory: the database's release floor is revision {floor} but this release's head is {_head()}; run a"
        " release that has it"
    )


@contextmanager
def _as_store_failure() -> Generator[None]:
    """A database error leaves as a code alone: a conflict or an outage is the store's, any other is a defect."""
    try:
        yield
    except (OperationalError, InterfaceError) as error:
        conflict = isinstance(error.orig, (DeadlockDetected, SerializationFailure))
        raise StoreUnavailableError(STORE_CONFLICT_CODE if conflict else STORE_UNREACHABLE_CODE) from None
    except SQLAlchemyError:
        raise StoreDefectError(STORE_DEFECT_CODE) from None


def _require_release_floor(connection: Connection) -> None:
    floor = connection.execute(text("SELECT revision FROM release_floor")).scalar_one()
    if _newer_than_this_release(floor):
        raise _below_floor(floor)


def migrate(target: DatabaseTarget) -> None:
    """Brings the database to head; concurrent runs wait for one another on a Postgres advisory lock. A database that a
    newer release migrated is left as it is. It raises ``ReleaseBelowFloorError`` when the database's release floor is a
    revision this release lacks, and ``MigrationRefusedError`` when a migration cannot be made on what the database
    holds, which then stays as it was.

    It is synchronous and bounded by the driver's connect timeout alone.
    """
    engine = create_engine(
        ENGINE_URL,
        hide_parameters=True,
        connect_args=_connect_arguments(target),
    )
    try:
        with _as_store_failure(), engine.connect() as connection:
            connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": MIGRATION_LOCK_KEY})
            connection.commit()
            try:
                current = MigrationContext.configure(connection).get_current_revision()
                # The read began a transaction, which would swallow the upgrade's own and be rolled back below.
                connection.rollback()
                if not _newer_than_this_release(current):
                    config = alembic_config()
                    config.attributes["connection"] = connection
                    command.upgrade(config, "head")
                _require_release_floor(connection)
            finally:
                connection.rollback()
                connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": MIGRATION_LOCK_KEY})
                connection.commit()
    finally:
        engine.dispose()


class Database:
    """The database the configuration names, reached through one engine and its pool, which every store of a process
    shares. It holds no connection until the first statement, which checks the schema is at its head and the
    database's release floor is one of this release's revisions; a database that fails either check ends the runner. A
    pooled connection is not checked before its use: a stale one fails its statement, and the pool takes another for
    the next. ``engine_factory`` makes the engine; a test hands it a driver of its own.
    """

    def __init__(
        self, target: DatabaseTarget, engine_factory: Callable[..., AsyncEngine] = create_async_engine
    ) -> None:
        self._write_bound = None if math.isinf(target.write_seconds) else target.write_seconds
        self._engine: AsyncEngine = engine_factory(
            ENGINE_URL,
            hide_parameters=True,
            connect_args=_connect_arguments(target),
        )
        self._schema_checked = False

    @asynccontextmanager
    async def bounded_transaction(self, *, repeatable_read: bool = False) -> AsyncGenerator[AsyncConnection]:
        """A transaction on a schema at its head, whose failure leaves as ``StoreUnavailableError`` or
        ``StoreDefectError``. With ``repeatable_read`` all its statements read one snapshot, which a transaction that
        only reads never fails to serialize at.

        ``write_seconds`` bounds taking a connection, connecting and the statement against a store that answers. A
        connection that goes dark in the middle of the statement is given up only after the driver's own cancel
        wait, about ten seconds beyond the bound.
        """
        try:
            async with asyncio.timeout(self._write_bound):
                with _as_store_failure():
                    engine = self._engine
                    if repeatable_read:
                        engine = engine.execution_options(isolation_level="REPEATABLE READ")
                    async with engine.begin() as connection:
                        await self._require_head(connection)
                        yield connection
        except TimeoutError:
            raise StoreUnavailableError(STORE_TIMEOUT_CODE) from None
        except StoreUnavailableError:
            # The driver answers a cancellation with its own cancel request and raises a break of the connection
            # during that wait instead of the cancellation; the time bound has taken back its own request by now.
            # A defect is no break of the connection: it leaves as itself, so that the turn records it.
            if task_is_being_cancelled():
                raise asyncio.CancelledError from None
            raise

    async def require_head(self) -> None:
        """Raises ``SchemaNotAtHeadError`` when the schema is behind this release's head, its subclass
        ``ReleaseBelowFloorError`` when the release floor is a revision this release lacks, or
        ``StoreUnavailableError`` or ``StoreDefectError`` with a code when it cannot tell now."""
        async with self.bounded_transaction():
            # Opening the transaction checks the schema; the check is the whole work.
            pass

    async def _require_head(self, connection: AsyncConnection) -> None:
        if self._schema_checked:
            return
        current = await connection.run_sync(lambda each: MigrationContext.configure(each).get_current_revision())
        if current != _head() and not _newer_than_this_release(current):
            raise _not_at_head(current)
        await connection.run_sync(_require_release_floor)
        self._schema_checked = True

    async def close(self) -> None:
        await self._engine.dispose()


@asynccontextmanager
async def connected(
    target: DatabaseTarget, engine_factory: Callable[..., AsyncEngine] = create_async_engine
) -> AsyncGenerator[Database]:
    """The target's ``Database``, closed at the end; everything that uses it must have ended by then."""
    database = Database(target, engine_factory)
    try:
        yield database
    finally:
        await database.close()


class PostgresStore:
    """A store in the ``database`` it is given, which it neither builds nor closes."""

    def __init__(self, database: Database) -> None:
        self._database = database
