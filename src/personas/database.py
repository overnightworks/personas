"""The connection to personas' Postgres: the base every store stands on, and the migration that is the only code that
changes the schema."""

from __future__ import annotations

import asyncio
import math
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final

from alembic import command
from alembic.config import Config as AlembicConfig
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from psycopg.errors import DeadlockDetected, SerializationFailure
from sqlalchemy import URL, create_engine, text
from sqlalchemy.exc import InterfaceError, OperationalError, SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, create_async_engine

from personas.failures import (
    STORE_CONFLICT_CODE,
    STORE_DEFECT_CODE,
    STORE_TIMEOUT_CODE,
    STORE_UNREACHABLE_CODE,
    SchemaNotAtHeadError,
    StoreDefectError,
    StoreUnavailableError,
    task_is_being_cancelled,
)

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator

    from personas.config import DatabaseTarget

MIGRATIONS_DIRECTORY: Final = Path(__file__).parent / "migrations"
# Serialises concurrent `personas migrate` runs; any constant shared by all of them does.
MIGRATION_LOCK_KEY: Final = 5_201_907_364
POSTGRES_DRIVER: Final = "postgresql+psycopg"
MINIMUM_CONNECT_SECONDS: Final = 2
"""The least connect timeout the driver honours; it raises a smaller one to this and truncates a
fraction, so the bound is rounded up."""


def _url(target: DatabaseTarget) -> URL:
    return URL.create(
        POSTGRES_DRIVER,
        username=target.user,
        password=target.password.reveal(),
        host=target.host,
        port=target.port,
        database=target.dbname,
    )


def _write_bound(target: DatabaseTarget) -> float | None:
    """The seconds one write may take; an infinite ``write_seconds`` is no bound."""
    return None if math.isinf(target.write_seconds) else target.write_seconds


def _connect_arguments(target: DatabaseTarget) -> dict[str, int]:
    bound = _write_bound(target)
    return {} if bound is None else {"connect_timeout": max(MINIMUM_CONNECT_SECONDS, math.ceil(bound))}


def _alembic_config() -> AlembicConfig:
    config = AlembicConfig()
    config.set_main_option("script_location", str(MIGRATIONS_DIRECTORY))
    return config


def _head() -> str | None:
    return ScriptDirectory.from_config(_alembic_config()).get_current_head()


def _newer_than_this_release(current: str | None) -> bool:
    """Whether a newer release migrated the database: its revision is none of this release's scripts.

    Releases that run side by side change the schema only by adding to it, so the older one still works on it.
    """
    known = {each.revision for each in ScriptDirectory.from_config(_alembic_config()).walk_revisions()}
    return current is not None and current not in known


def _not_at_head(current: str | None) -> SchemaNotAtHeadError:
    return SchemaNotAtHeadError(
        f"memory: the database is at revision {current or 'none'} but personas needs {_head()}; run personas migrate"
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


def migrate(target: DatabaseTarget) -> None:
    """Brings the database to head; concurrent runs wait for one another on a Postgres advisory lock. A database that a
    newer release migrated is left as it is.

    It is synchronous and bounded by the driver's connect timeout alone.
    """
    engine = create_engine(_url(target), hide_parameters=True, connect_args=_connect_arguments(target))
    try:
        with _as_store_failure(), engine.connect() as connection:
            connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": MIGRATION_LOCK_KEY})
            connection.commit()
            try:
                current = MigrationContext.configure(connection).get_current_revision()
                # The read began a transaction, which would swallow the upgrade's own and be rolled back below.
                connection.rollback()
                if not _newer_than_this_release(current):
                    config = _alembic_config()
                    config.attributes["connection"] = connection
                    command.upgrade(config, "head")
            finally:
                connection.rollback()
                connection.execute(text("SELECT pg_advisory_unlock(:key)"), {"key": MIGRATION_LOCK_KEY})
                connection.commit()
    finally:
        engine.dispose()


class PostgresStore:
    """A store in the database the configuration names, with no connection until its first statement, which checks
    the schema is at its head; a schema that is not ends the runner. A pooled connection is not checked before its use:
    a stale one fails its statement, and the pool takes another for the next. ``engine_factory`` makes the engine; a
    test hands it a driver of its own.
    """

    def __init__(
        self, target: DatabaseTarget, engine_factory: Callable[..., AsyncEngine] = create_async_engine
    ) -> None:
        self._write_bound = _write_bound(target)
        self._engine: AsyncEngine = engine_factory(
            _url(target), hide_parameters=True, connect_args=_connect_arguments(target)
        )
        self._schema_checked = False

    @asynccontextmanager
    async def _bounded_transaction(self) -> AsyncGenerator[AsyncConnection]:
        """A transaction on a schema at its head, whose failure leaves as ``StoreUnavailableError`` or
        ``StoreDefectError``.

        ``write_seconds`` bounds taking a connection, connecting and the statement against a store that answers. A
        connection that goes dark in the middle of the statement is given up only after the driver's own cancel
        wait, about ten seconds beyond the bound.
        """
        try:
            async with asyncio.timeout(self._write_bound):
                with _as_store_failure():
                    async with self._engine.begin() as connection:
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
        """Raises ``SchemaNotAtHeadError`` when the schema is behind this release's head, or
        ``StoreUnavailableError`` or ``StoreDefectError`` with a code when it cannot tell now."""
        async with self._bounded_transaction():
            # Opening the transaction checks the schema; the check is the whole work.
            pass

    async def _require_head(self, connection: AsyncConnection) -> None:
        if self._schema_checked:
            return
        current = await connection.run_sync(lambda each: MigrationContext.configure(each).get_current_revision())
        if current != _head() and not _newer_than_this_release(current):
            raise _not_at_head(current)
        self._schema_checked = True

    async def close(self) -> None:
        await self._engine.dispose()
