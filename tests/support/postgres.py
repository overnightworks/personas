"""The tests' Postgres: one migrated template database per session and one database per test copied from it."""

from __future__ import annotations

import asyncio
import json
import os
import secrets
import string
from contextlib import asynccontextmanager, contextmanager
from dataclasses import replace
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest
from alembic import command
from pydantic import SecretStr
from sqlalchemy import column, create_engine, select, table, text, update
from sqlalchemy.engine import make_url

from personas.config import DatabaseTarget
from personas.database import alembic_config, migrate
from personas.entries import NO_TURNS_KEPT, KeptTurns
from personas.people import STAMP_COLUMNS as PEOPLE_READ_COLUMNS
from personas.people import people_listed, people_named
from personas.stored import turns_from_stored
from tests.support.standings import AGENT
from tests.support.waiting import until

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping

    from agents.member import Party
    from sqlalchemy import ColumnElement, Connection, Engine, FromClause, Select
    from sqlalchemy.engine import URL
    from sqlalchemy.sql.base import Executable

URL_ENVIRONMENT_VARIABLE = "PERSONAS_TEST_POSTGRES_URL"
WRAPPER = "scripts/test_postgres.sh"
DATABASE_NAME_BYTES = 8
LOOPBACK = "127.0.0.1"
FORWARD_CHUNK_BYTES = 65536
STATEMENT_WAIT_LIMIT_SECONDS = 10
"""A statement reaches its lock within moments; a longer wait means the lock is missing."""
PARTY_COLUMNS = ("speaker_id", "audience", "present", "origin")
"""The four columns of a kept row that name its parties."""
PEOPLE_COLUMNS = tuple(each.name for each in PEOPLE_READ_COLUMNS)
"""The columns of a kept row that name people, in the order ``people_named`` takes them."""
LINES_FIRST_READ_AT = datetime(2026, 11, 2, 10, 0, 0, 500000, tzinfo=UTC)


def server_url() -> URL:
    """The throwaway server's URL; the wrapper and CI's service provide it."""
    url = os.environ.get(URL_ENVIRONMENT_VARIABLE)
    if not url:
        pytest.fail(f"{URL_ENVIRONMENT_VARIABLE} names no Postgres; run the tests through {WRAPPER}")
    return make_url(url)


def engine_of(database: str) -> Engine:
    """A synchronous engine on one database of the server, for the tests' own plain SQL."""
    return create_engine(server_url().set(database=database), isolation_level="AUTOCOMMIT")


def target_of(database: str) -> DatabaseTarget:
    """What the runner's configuration holds for this database, the server's password included."""
    url = server_url()
    assert url.host is not None
    assert url.port is not None
    assert url.username is not None
    assert url.password is not None
    return DatabaseTarget(url.host, url.port, database, url.username, SecretStr(str(url.password)))


@contextmanager
def created_database(template: str | None = None) -> Iterator[str]:
    """The name of a new database, a copy of ``template`` when one is named; it is dropped afterwards."""
    name = f"personas_{secrets.token_hex(DATABASE_NAME_BYTES)}"
    server = engine_of(server_url().database or "postgres")
    with server.connect() as connection:
        connection.execute(text(f'CREATE DATABASE "{name}"' + ("" if template is None else f' TEMPLATE "{template}"')))
    try:
        yield name
    finally:
        with server.connect() as connection:
            connection.execute(text(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)'))
        server.dispose()


def migrated_to(target: DatabaseTarget, revision: str) -> None:
    """Brings the target's database up to one revision, as a deployment that has not yet taken the newer ones."""
    config = alembic_config()
    # Not autocommit: a migration runs in the transaction the command gives it, and one may need that.
    engine = create_engine(server_url().set(database=target.dbname))
    try:
        with engine.connect() as connection:
            config.attributes["connection"] = connection
            command.upgrade(config, revision)
    finally:
        engine.dispose()


@contextmanager
def migrated_template() -> Iterator[str]:
    """A database migrated once through the command's own code, which ``created_database`` copies for each test."""
    with created_database() as name:
        migrate(target_of(name))
        yield name


type Selected = str | ColumnElement[object]
"""A column of a table by its name, or an expression over the table's columns."""


def _statement_of(statement: str | Executable) -> Executable:
    return text(statement) if isinstance(statement, str) else statement


def _selected(columns: Iterable[Selected], source: FromClause, *order: str) -> Select[tuple[object, ...]]:
    """The ``columns`` of ``source`` in the order of the named columns."""
    chosen = [column(each) if isinstance(each, str) else each for each in columns]
    return select(*chosen).select_from(source).order_by(*map(column, order))


def _rows_of(target: DatabaseTarget, query: Executable) -> list[tuple[object, ...]]:
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            return [tuple(row) for row in connection.execute(query)]
    finally:
        engine.dispose()


_RECORDED_LINES = (
    "SELECT client_id, app, place_kind, place_id, generation, (entry->>'seq')::numeric AS seq, at AS first_read_at,"
    " entry->>'name' AS speaker, entry->>'kind' AS kind, entry->>'text' AS text, own, (entry->>'spoken')::boolean AS"
    " spoken, (entry->>'cut')::boolean AS cut, (entry->>'act')::boolean AS act, speaker_id, audience, present, origin,"
    " ordinal FROM kept_entries WHERE kind = 'line'"
)


def kept_lines(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The lines of the record, told or not, under the names of a line's own fields and ``ordinal``, read with plain
    SQL in the order of agent and ``seq``."""
    return _rows_of(target, _selected(columns, text(_RECORDED_LINES).columns().subquery("lines"), "client_id", "seq"))


def legacy_lines(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The rows of the lines table, which exists below revision 0014, in the order of agent and ``seq``."""
    return _rows_of(target, _selected(columns, table("lines"), "client_id", "seq"))


def a_line_of_the_lines_table(
    target: DatabaseTarget,
    *,
    client_id: str = "agent",
    seq: int = 1,
    first_read_at: datetime = LINES_FIRST_READ_AT,
    speaker: str = "Ada",
    text: str = "text",
    own: bool = False,
    spoken: bool = False,
    cut: bool = False,
    act: bool = False,
    speaker_id: object = None,
    audience: object = None,
    present: object = None,
    origin: object = None,
) -> None:
    """Writes a row of the lines table as a release before the fold did, in the place ``app``, ``call``, ``room``
    and the visit ``visit``; each stamp is its JSON value, or none."""
    stamps = {
        name: None if value is None else json.dumps(value)
        for name, value in zip(
            ("speaker_id", "audience", "present", "origin"), (speaker_id, audience, present, origin), strict=True
        )
    }
    run_sql(
        target,
        "INSERT INTO lines VALUES (:client_id, 'app', 'call', 'room', 'visit', :seq, :first_read_at, :speaker,"
        " 'message', :text, :own, :spoken, :cut, :act, CAST(:speaker_id AS jsonb), CAST(:audience AS jsonb),"
        " CAST(:present AS jsonb), CAST(:origin AS jsonb))",
        {
            "client_id": client_id,
            "seq": seq,
            "first_read_at": first_read_at,
            "speaker": speaker,
            "text": text,
            "own": own,
            "spoken": spoken,
            "cut": cut,
            "act": act,
        }
        | stamps,
    )


HISTORY_JSON_IS_NULL = column("history_json").is_(None)


def an_owner_row(target: DatabaseTarget, client_id: str = AGENT) -> None:
    """The agent's owner row, as his first takeover writes it."""
    run_sql(target, "INSERT INTO agent_owner (client_id, generation) VALUES (:client_id, 1)", {"client_id": client_id})


def kept_record(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The rows of the record, read with plain SQL in the order of agent and ordinal, rows without one last."""
    return _rows_of(target, _selected(columns, table("kept_entries"), "client_id", "ordinal"))


def ordinals_his_history_holds(target: DatabaseTarget) -> list[int]:
    """The ordinals of the record's rows that hold ``history_json``."""
    return [ordinal for ordinal, no_json in kept_record(target, "ordinal", HISTORY_JSON_IS_NULL) if not no_json]


def kept_history(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The rows of ``history_entries``, read with plain SQL in the order of agent and ordinal."""
    return _rows_of(target, _selected(columns, table("history_entries"), "client_id", "ordinal"))


def kept_people(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The rows of the people table, read with plain SQL in the order of agent and id."""
    return _rows_of(target, _selected(columns, table("people"), "client_id", "id"))


def people_by_subject(target: DatabaseTarget, client_id: str | None = None) -> dict[str, int]:
    """The id of each account's people row, by its subject, of one agent or of all of them."""
    rows = kept_people(target, "client_id", "sub", "id")
    return {str(sub): int(str(person)) for owner, sub, person in rows if client_id in (None, owner)}


def named_by_rows(target: DatabaseTarget) -> set[int]:
    """The people ids the rows of the record name, in their party columns and ``derived_from``, and the answered turns
    name as their listeners."""
    named = set[int]().union(*(people_named(*row) for row in kept_record(target, *PEOPLE_COLUMNS)))
    return named.union(*(people_listed(listeners) for (listeners,) in answered_turn_rows(target, "listeners")))


def named_by_id(target: DatabaseTarget, circle: Iterable[Party]) -> list[dict[str, object]]:
    """The party records the store keeps for ``circle``: each one's people id and kind."""
    ids = people_by_subject(target)
    return [{"people_id": ids[each.principal.sub], "kind": each.kind.value} for each in circle]


def answered_turn_rows(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The answered turns, read with plain SQL in the order of agent and ordinal."""
    return _rows_of(target, _selected(columns, table("answered_turns"), "client_id", "ordinal"))


def kept_marks(target: DatabaseTarget, *columns: Selected) -> list[tuple[object, ...]]:
    """The rows of the read-through marks, read with plain SQL in the order of agent and place."""
    return _rows_of(target, _selected(columns, table("read_marks"), "client_id", "place_id"))


def revision_of(target: DatabaseTarget) -> str | None:
    """The migration revision the database holds."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            return connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one_or_none()
    finally:
        engine.dispose()


def run_sql(
    target: DatabaseTarget, statement: str | Executable, parameters: Mapping[str, object] | None = None
) -> None:
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            connection.execute(_statement_of(statement), parameters)
    finally:
        engine.dispose()


def _an_unknown_revision() -> str:
    return "".join(secrets.choice(string.ascii_lowercase) for _ in range(12))


def at_an_unknown_revision(target: DatabaseTarget) -> str:
    """Sets the database to a revision the migration scripts do not know and returns it."""
    unknown = _an_unknown_revision()
    run_sql(target, update(table("alembic_version", column("version_num"))).values(version_num=unknown))
    return unknown


def release_floor_of(target: DatabaseTarget) -> str:
    """The revision the database's release floor holds."""
    (floor,) = _rows_of(target, _selected(["revision"], table("release_floor")))[0]
    return str(floor)


def with_a_release_floor(target: DatabaseTarget, floor: str | None = None) -> str:
    """Sets the release floor to ``floor``, a revision the migration scripts do not know when none is named, and
    returns it."""
    raised = floor or _an_unknown_revision()
    run_sql(target, update(table("release_floor", column("revision"))).values(revision=raised))
    return raised


def waiting_statements(target: DatabaseTarget) -> int:
    """How many statements of this database wait for a lock right now."""
    engine = engine_of(target.dbname)
    try:
        return _waiting_statements_through(engine, target.dbname)
    finally:
        engine.dispose()


def _waiting_statements_through(engine: Engine, database: str) -> int:
    with engine.connect() as connection:
        return connection.execute(
            text("SELECT count(*) FROM pg_stat_activity WHERE datname = :name AND wait_event_type = 'Lock'"),
            {"name": database},
        ).scalar_one()


@contextmanager
def table_locked(target: DatabaseTarget, table: str) -> Iterator[None]:
    """Another session holds the table, so that a write to it waits."""
    engine = create_engine(server_url().set(database=target.dbname))
    with engine.connect() as connection:
        connection.execute(text(f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE"))
        try:
            yield
        finally:
            connection.rollback()
    engine.dispose()


@contextmanager
def uncommitted_session(target: DatabaseTarget, statements: Iterable[str | Executable]) -> Iterator[Connection]:
    """Another session has run ``statements`` without committing them; leaving rolls back what was not committed."""
    engine = create_engine(server_url().set(database=target.dbname))
    with engine.connect() as connection:
        for statement in statements:
            connection.execute(_statement_of(statement))
        try:
            yield connection
        finally:
            connection.rollback()
    engine.dispose()


@contextmanager
def uncommitted(target: DatabaseTarget, statements: Iterable[str | Executable]) -> Iterator[Callable[[], None]]:
    """Another session has run ``statements`` without committing them; calling what this yields commits them, and
    leaving rolls back what was not committed."""
    with uncommitted_session(target, statements) as connection:
        yield connection.commit


@contextmanager
def uncommitted_behind_a_lock(
    target: DatabaseTarget, table: str, statements: Iterable[str | Executable]
) -> Iterator[Callable[[], None]]:
    """Another session holds ``table`` and has run ``statements`` without committing them; calling what this yields
    commits them and lets go of the table, and leaving rolls back what was not committed."""
    with uncommitted(target, [f"LOCK TABLE {table} IN ACCESS EXCLUSIVE MODE", *statements]) as commit:
        yield commit


async def until_a_statement_waits(target: DatabaseTarget, count: int = 1) -> None:
    """Returns once ``count`` statements of this database wait for a lock; one engine asks on every pass, and the
    wait fails within ``STATEMENT_WAIT_LIMIT_SECONDS``."""
    engine = engine_of(target.dbname)

    async def enough_wait() -> bool:
        return await asyncio.to_thread(_waiting_statements_through, engine, target.dbname) >= count

    try:
        await until(
            enough_wait, f"{count} statement(s) of {target.dbname} wait for a lock", STATEMENT_WAIT_LIMIT_SECONDS
        )
    finally:
        engine.dispose()


class Forwarder:
    """A TCP forwarder in front of the server whose open connections can go dark: their bytes are then dropped."""

    def __init__(self, target: DatabaseTarget) -> None:
        self._target = target
        self._dark: set[asyncio.StreamWriter] = set()
        self._open: set[asyncio.StreamWriter] = set()
        self.dropped = asyncio.Event()
        self.accepted = 0
        """How many connections clients have opened through it."""

    @asynccontextmanager
    async def serving(self) -> AsyncIterator[DatabaseTarget]:
        """The target as seen through the forwarder; every connection is closed at the end."""
        server = await asyncio.start_server(self._forward, LOOPBACK, 0)
        port = server.sockets[0].getsockname()[1]
        try:
            yield replace(self._target, host=LOOPBACK, port=port)
        finally:
            server.close()
            for writer in self._open:
                writer.transport.abort()
            await server.wait_closed()

    def go_dark(self) -> None:
        """Every connection open now stops answering, in both directions; new ones are forwarded."""
        self._dark |= self._open

    def reset_dark(self) -> None:
        """Every dark connection is reset, as a peer that is gone answers a later packet."""
        for writer in self._dark:
            writer.transport.abort()

    async def _forward(self, client_reader: asyncio.StreamReader, client_writer: asyncio.StreamWriter) -> None:
        self.accepted += 1
        server_reader, server_writer = await asyncio.open_connection(self._target.host, self._target.port)
        self._open |= {client_writer, server_writer}
        await asyncio.gather(
            self._pipe(client_reader, server_writer),
            self._pipe(server_reader, client_writer),
            return_exceptions=True,
        )

    async def _pipe(self, source: asyncio.StreamReader, sink: asyncio.StreamWriter) -> None:
        try:
            while data := await source.read(FORWARD_CHUNK_BYTES):
                if sink in self._dark:
                    self.dropped.set()
                    continue
                sink.write(data)
                await sink.drain()
        finally:
            sink.transport.abort()
            self._open.discard(sink)


def tables_of(target: DatabaseTarget) -> list[str]:
    """The names of the tables in the database's public schema."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            result = connection.execute(
                text("SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' ORDER BY 1")
            )
            return [row[0] for row in result]
    finally:
        engine.dispose()


def lock_holders(target: DatabaseTarget) -> list[int]:
    """The backend of each session holding an advisory lock of the two-integer form in the target's database.

    A session appears as often as it holds a lock; those of other databases on the server are not seen."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            return [
                pid
                for (pid,) in connection.execute(
                    text(
                        "SELECT pid FROM pg_locks WHERE locktype = 'advisory' AND objsubid = 2 AND granted "
                        "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
                    )
                )
            ]
    finally:
        engine.dispose()


def terminate_backend(target: DatabaseTarget, pid: int) -> None:
    """Ends the session of this backend, as an operator or a failover does."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            connection.execute(text("SELECT pg_terminate_backend(:pid)"), {"pid": pid})
    finally:
        engine.dispose()


def answered_turns_kept(target: DatabaseTarget, client_id: str) -> int:
    """How many answered turns of the agent the history's store holds."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            return connection.execute(
                text("SELECT count(*) FROM answered_turns WHERE client_id = :client_id"), {"client_id": client_id}
            ).scalar_one()
    finally:
        engine.dispose()


def turns_kept(target: DatabaseTarget, client_id: str) -> KeptTurns:
    """The agent's turns as the store holds them; no turns when it holds none of his."""
    engine = engine_of(target.dbname)
    try:
        with engine.connect() as connection:
            stored = connection.execute(
                text("SELECT turns FROM agent_turns WHERE client_id = :client_id"), {"client_id": client_id}
            ).scalar_one_or_none()
    finally:
        engine.dispose()
    return NO_TURNS_KEPT if stored is None else turns_from_stored(json.loads(stored))
