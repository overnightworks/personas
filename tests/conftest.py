from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import secrets
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING

import httpx2
import pytest
from agents.agent_file import load_agent
from agents.backend.fake_gateway import completion
from agents.backend.gateway import GatewayBackend
from agents.turn import Principal
from logline.testing import LogStream, configured
from pydantic import SecretStr

from personas.app_session import open_app_session
from personas.config import MemoryTarget, Voice, load_config
from personas.loop import AgentLoop, Boundaries
from personas.main import ALEMBIC_LOGGER, SweepingBoundaries, configure_logging, run_with_sweep
from personas.model_gate import ModelGate
from personas.readiness import FileReadyMarker
from personas.remembering import Recollection
from personas.reporting import MCP_CLIENT_LOGGER, log_state_change
from personas.tokens import AgentTokens, HttpTokenSource
from personas.tool_lists import KeptLists
from tests.support.configfiles import MAX_TOOL_CALLS, PERSONA_MAX_DURATION_SECONDS, Files
from tests.support.fakes import (
    FakeClock,
    FakeReadyMarker,
    FakeSession,
    FakeTokens,
    Reports,
    ScriptedChance,
    app_target,
    credentials,
    grant,
    memory_target,
    unstored_mind,
)
from tests.support.gateway import Gateway, RoundBackend
from tests.support.hopin import PLAY_TOOL, FakeApp
from tests.support.hopin_places import ISSUER
from tests.support.openers import SessionCloses
from tests.support.ownership import AllAgentsOwned, KeptHistories, SchemaAtHead
from tests.support.realm import TOKEN_ENDPOINT, FakeRealm
from tests.support.songmaker import CALLS, ToolsOnlyApp
from tests.support.songmaker import SCOPE as TOOLS_ONLY_SCOPE
from tests.support.standings import AGENT_SUBJECT
from tests.support.voice import HeldSleeps, PassingSleeps

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Callable, Iterable, Iterator
    from pathlib import Path

    from agents.mcp_client import GrantedToken
    from agents.member import MemberStanding
    from agents.member_outcomes import CallFailure
    from agents.tools import HandTool

    from personas.app_session import SessionOpener
    from personas.config import DatabaseTarget
    from personas.decision import Refusal
    from personas.history_store import PostgresHistoryStore
    from personas.memory import PostgresLineStore
    from personas.ownership import Ownership
    from personas.remembering import LineStore
    from personas.reporting import StateChange
    from personas.sweep import SweptStore
    from tests.support.histories_in_postgres import HistoriesInPostgres
    from tests.support.line_store import ObservedStore

pytest_plugins = ["tests.support.app_session"]

SCENARIO_LIMIT_SECONDS = 10


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


class Scenario:
    """The loop of one agent in one app over scripted boundaries."""

    def __init__(self, tokens: FakeTokens, session: FakeSession, clock: FakeClock, reports: Reports) -> None:
        self.tokens = tokens
        self.session = session
        self.clock = clock
        self.reports = reports
        self.ready = FakeReadyMarker()
        boundaries = Boundaries(tokens, session.open, clock, reports, self.ready, ScriptedChance())
        agent = credentials()
        self.loop = AgentLoop(
            agent,
            app_target(),
            boundaries,
            unstored_mind(),
            AgentTokens(tokens, agent, clock),
            (app_target(),),
            KeptLists(),
        )

    async def play(self) -> None:
        """Runs the loop until the script is spent, which is when a boundary blocks, then stops it."""
        task = asyncio.create_task(self.loop.run())
        spent = [asyncio.create_task(event.wait()) for event in (self.tokens.idle, self.session.idle)]
        try:
            await asyncio.wait([task, *spent], timeout=SCENARIO_LIMIT_SECONDS, return_when=asyncio.FIRST_COMPLETED)
            if task.done():
                task.result()
            assert spent[0].done() or spent[1].done(), "the scenario did not reach the end of its script"
        finally:
            for each in (task, *spent):
                each.cancel()


@pytest.fixture
def scenario() -> Callable[..., Scenario]:
    def build(
        reads: list[MemberStanding | Exception],
        *,
        tokens: list[GrantedToken | CallFailure] | None = None,
        accepts: list[Refusal | CallFailure | None] | None = None,
        seconds_per_read: float = 0.0,
        seconds_per_accept: float = 0.0,
        graceful_ends: int = 0,
    ) -> Scenario:
        clock = FakeClock()
        granted = FakeTokens(clock, list(tokens) if tokens is not None else [grant() for _ in range(5)])
        session = FakeSession(
            clock, list(reads), list(accepts or []), seconds_per_read, seconds_per_accept, graceful_ends
        )
        return Scenario(granted, session, clock, Reports())

    return build


SCOPE = "mcp-app"


class Harness:
    """The real runner (loop, token adapter, SDK session) against a fake realm and an app on a loopback socket."""

    def __init__(self, files: Files, app: FakeApp, app_url: str) -> None:
        files.text = files.valid_text(app_url, SCOPE)
        self.config = load_config(files.write())
        self.files = files
        self.ready_file = files.ready_path
        self.app_url = app_url
        self.on_report: Callable[[StateChange], None] = lambda change: None
        self.app = app
        self.app_principal = Principal(iss=ISSUER, sub=AGENT_SUBJECT)
        self.agent = self.config.agents[0]
        self.gateway = Gateway(completion("done"))
        self.realm = FakeRealm(self.app, self.agent, AGENT_SUBJECT, SCOPE)
        self.clock = FakeClock()
        self.chance = ScriptedChance()
        self.reports = Reports()
        self.reports.attach_to(logging.getLogger())
        self.token_client = httpx2.AsyncClient(transport=self.realm.transport())
        self.task: asyncio.Task[object] | None = None
        self.tools_only_apps: list[ToolsOnlyApp] = []
        self.other_apps: list[FakeApp] = []
        self.memory: Recollection | None = None
        self.swept: SweptStore | None = None
        self.histories = KeptHistories()
        self.ownership: Callable[[KeptHistories], Ownership] = AllAgentsOwned
        """How the runner owns its agents, over ``histories``, when a scenario chooses."""
        self.handed: list[tuple[HandTool, ...]] = []
        """The tools each turn's backend was handed, in the order handed."""
        self.backends: list[RoundBackend] = []
        """The backend of each turn, in the order opened."""
        self.sleeps: HeldSleeps | None = None
        """The held sleeps of the clock, from the first spoken scenario that needs the wait for his own line gated."""
        self.open_session: SessionOpener | None = None
        """How the runner opens its app sessions, when a scenario chooses; else the real session at the app."""
        self.backend_defect: Exception | None = None
        """The defect each turn's backend raises in place of the error that ended its turn, when a scenario chooses."""

    @property
    def real_session(self) -> SessionOpener:
        """The real session at an app, its streams bounded by the clock of this harness."""
        return partial(open_app_session, stream_timeout=lambda seconds: self.clock.timeout(seconds))

    def remember_in(self, store: LineStore, memory: MemoryTarget | None = None) -> None:
        """Gives the runner a memory: the store its loops keep and read lines through, and the table that names it.

        The table keeps every line unless the test names one, so that a runner on the fake clock never sweeps.
        """
        target = memory or MemoryTarget(keep_days=math.inf)
        self.memory = Recollection.of(store, target)
        self.swept = store
        self.config = replace(self.config, memory=target)

    def add_tools_only_app(self, app: ToolsOnlyApp, url: str, scope: str = TOOLS_ONLY_SCOPE) -> None:
        """Binds the tools of an app that listens to nothing and lets the agent's tokens for its scope into it."""
        self.files.text += (
            f'[[apps]]\nmcp_url = "{url}"\nscope = "{scope}"\nlistens = false\nmax_tool_calls = {CALLS}\n'
        )
        self.config = load_config(self.files.write())
        self.realm.add_app(scope, app)
        self.tools_only_apps.append(app)

    def add_listening_app(self, app: FakeApp, url: str, scope: str) -> None:
        """Binds the line tool of one more app the agents listen to, and lets their tokens for its scope into it.

        It reloads the configuration, so it comes before the other changes of a scenario.
        """
        self.files.text += f'[[apps]]\nmcp_url = "{url}"\nscope = "{scope}"\nmax_tool_calls = {MAX_TOOL_CALLS}\n'
        self.config = load_config(self.files.write())
        self.realm.add_app(scope, app)
        self.other_apps.append(app)

    def give_voice(self, max_duration_seconds: int = PERSONA_MAX_DURATION_SECONDS) -> None:
        """Turns every agent's voice on and gives the persona this longest duration.

        The wait for a sentence's end is bounded by that duration, which the fake clock would pass before the loop took
        the app's line, so the clock's sleeps are held from here on unless a test already holds them.
        """
        self.sleeps = self.sleeps or HeldSleeps(self)
        self.files.persona_path.write_text(self.files.persona_text(max_duration_seconds), encoding="utf-8")
        persona = load_agent(self.files.persona_path, [])
        self.config = replace(
            self.config, agents=tuple(replace(each, persona=persona, voice=Voice(())) for each in self.config.agents)
        )

    def give_quiet(self, seconds: float) -> PassingSleeps:
        """Gives every agent a moment of his own after a quiet around this number; the clock's sleeps end from here on
        when the test passes time. It comes before a voice is given."""
        passing = PassingSleeps(self)
        self.config = replace(
            self.config, agents=tuple(replace(each, quiet_seconds=seconds) for each in self.config.agents)
        )
        return passing

    def bound_listening_calls_to(self, seconds: float) -> None:
        """Gives every app the agents listen to this call time; the amounts of a scenario are its own."""
        self.config = replace(
            self.config,
            apps=tuple(replace(each, call_seconds=seconds) if each.listens else each for each in self.config.apps),
        )

    def bound_tools_only_calls_to(self, seconds: float) -> None:
        """Gives every tools-only app this call time; the amounts of a scenario are its own."""
        self.config = replace(
            self.config,
            apps=tuple(replace(each, call_seconds=seconds) if not each.listens else each for each in self.config.apps),
        )

    def add_app(self) -> None:
        """A second app of the same agents; it answers at the same address as the first."""
        self.config = replace(self.config, apps=(*self.config.apps, *self.config.apps))

    def add_agent(self, client_id: str, subject: str, name: str | None = None) -> None:
        """A second agent with the first one's persona, its own client and its own subject in the app.

        Its token names it ``name``, or the first agent's name.
        """
        second = replace(self.config.agents[0], client_id=client_id, client_secret=SecretStr(secrets.token_hex(16)))
        self.config = replace(self.config, agents=(*self.config.agents, second))
        self.realm.add_client(second, subject, name)

    def _report(self, change: StateChange) -> None:
        self.reports(change)
        log_state_change(change)
        self.on_report(change)

    def start(self) -> None:
        boundaries = SweepingBoundaries(
            tokens=HttpTokenSource(TOKEN_ENDPOINT, self.token_client),
            open_session=self.open_session or self.real_session,
            clock=self.clock,
            report=self._report,
            ready=FileReadyMarker(self.ready_file),
            chance=self.chance,
            gate=ModelGate(self._backend),
            memory=self.memory,
            ownership=self.ownership(self.histories),
            swept=self.swept,
            schema=SchemaAtHead(),
        )
        self.task = asyncio.create_task(run_with_sweep(self.config, boundaries))

    def _backend(self, tools: Iterable[HandTool]) -> RoundBackend:
        assert self.config.gateway is not None
        handed = tuple(tools)
        self.handed.append(handed)
        backend = RoundBackend(
            GatewayBackend(self.config.gateway, tools=handed, transport=self.gateway), defect=self.backend_defect
        )
        self.backends.append(backend)
        return backend

    def secrets_and_content(self) -> list[str]:
        return [
            *(agent.client_secret.get_secret_value() for agent in self.config.agents),
            self.files.gateway_key,
            self.files.password,
            self.files.persona_prompt,
            *(held for agent in self.config.agents if agent.figure for held in (agent.figure.url, agent.figure.sha256)),
            *(name for agent in self.config.agents if agent.voice for name in agent.voice.names),
            *self.realm.issued,
            *self.app.kept_out_of_logs(),
            *(held for each in [*self.tools_only_apps, *self.other_apps] for held in each.kept_out_of_logs()),
        ]


@pytest.fixture
async def songmaker(runner: Harness) -> AsyncIterator[ToolsOnlyApp]:
    """An app that listens to nothing and binds the song tools, served and bound into the runner's configuration."""
    app = ToolsOnlyApp()
    async with app.serving() as url:
        runner.add_tools_only_app(app, url)
        yield app


@pytest.fixture
def restored_logging() -> Iterator[None]:
    """The logging state the entry point configures, put back at the test's end."""
    alembic = logging.getLogger(ALEMBIC_LOGGER)
    level = alembic.level
    mcp_client = logging.getLogger(MCP_CLIENT_LOGGER)
    filters = list(mcp_client.filters)
    try:
        with configured("personas"):
            yield
    finally:
        alembic.setLevel(level)
        mcp_client.filters[:] = filters


@pytest.fixture
def announces_tools() -> bool:
    """Whether the runner's app offers tools per member and tells its listeners when the offer changes; a module
    overrides it."""
    return False


@pytest.fixture
def undeclared_arguments() -> frozenset[str]:
    """The arguments no tool of the runner's app declares, as an app that predates them; a test parametrizes it."""
    return frozenset()


@pytest.fixture
def entry_log(restored_logging: None, monkeypatch: pytest.MonkeyPatch) -> LogStream:
    """The lines the entry point's logging writes during the test at DEBUG, as logline's reader queries them."""
    monkeypatch.setenv("LOG_LEVEL", "debug")
    logs = LogStream()
    with contextlib.redirect_stdout(logs):
        configure_logging()
    return logs


@pytest.fixture
async def runner(
    entry_log: LogStream,
    files: Files,
    announces_tools: bool,
    undeclared_arguments: frozenset[str],
) -> AsyncIterator[Harness]:
    """The runner's world; at the end of the test no log line holds a secret, a token or the content of a tool.

    The lines of uvicorn's loggers are the fakes' servers', which a shutdown under a held request fills with tracebacks.
    """
    app = FakeApp(announces_tools=announces_tools, undeclared_arguments=undeclared_arguments)
    async with app.serving() as app_url:
        harness = Harness(files, app, app_url)
        yield harness
        logged = "\n".join(json.dumps(line) for line in entry_log.all() if not line["logger"].startswith("uvicorn"))
        if harness.task is not None:
            harness.task.cancel()
            await asyncio.gather(harness.task, return_exceptions=True)
    await harness.token_client.aclose()
    assert harness.reports.is_empty or "agent_id" in logged
    for held in harness.secrets_and_content():
        assert held not in logged


@pytest.fixture
def files(tmp_path: Path) -> Files:
    return Files(tmp_path)


@pytest.fixture(scope="session")
def postgres_template() -> Iterator[str]:
    """The name of the migrated template database; the first test that asks creates it.

    The support module imports the database library, which the tests of the loop never load.
    """
    from tests.support.postgres import migrated_template

    with migrated_template() as name:
        yield name


@pytest.fixture
async def postgres_histories(database: DatabaseTarget) -> AsyncIterator[HistoriesInPostgres]:
    """The histories a runner test holds, which every write also reaches in the database."""
    from personas.history_store import PostgresHistoryStore
    from tests.support.histories_in_postgres import HistoriesInPostgres
    from tests.support.stores import store_over

    async with store_over(database, partial(PostgresHistoryStore, keeping_record=True)) as postgres:
        yield HistoriesInPostgres(postgres=postgres)


@pytest.fixture
async def store(database: DatabaseTarget) -> AsyncIterator[ObservedStore]:
    """The store of the lines, of this test's database."""
    from tests.support.line_store import ObservedStore
    from tests.support.stores import store_over

    async with store_over(database, ObservedStore) as kept:
        yield kept


@pytest.fixture
def serves_parties() -> bool:
    """Whether the app of ``recording_runner`` serves the parties of a line."""
    return False


@pytest.fixture
def recording_runner(
    runner: Harness, postgres_histories: HistoriesInPostgres, store: PostgresLineStore, serves_parties: bool
) -> Harness:
    """The runner with his histories in Postgres and the record kept in the database, over an app that serves parties
    when ``serves_parties`` says so."""
    runner.histories = postgres_histories
    runner.app.serves_parties = serves_parties
    runner.remember_in(store, memory_target())
    return runner


@pytest.fixture
def keeping_record() -> bool:
    """Whether the runner of ``histories`` keeps the record beyond his history, as it does with a ``[memory]``."""
    return True


@pytest.fixture
async def histories(database: DatabaseTarget, keeping_record: bool) -> AsyncIterator[PostgresHistoryStore]:
    """The store of the histories and the record, of this test's database."""
    from personas.history_store import PostgresHistoryStore
    from tests.support.stores import store_over

    async with store_over(database, partial(PostgresHistoryStore, keeping_record=keeping_record)) as store:
        yield store


@pytest.fixture
async def other_histories(database: DatabaseTarget, keeping_record: bool) -> AsyncIterator[PostgresHistoryStore]:
    """A second runner's store of this test's database, whose setting of ``[memory]`` is the other one: a rollout, or
    a configuration that changed, has the two meet in one database."""
    from personas.history_store import PostgresHistoryStore
    from tests.support.stores import store_over

    async with store_over(database, partial(PostgresHistoryStore, keeping_record=not keeping_record)) as store:
        yield store


@pytest.fixture
def database(postgres_template: str) -> Iterator[DatabaseTarget]:
    """A migrated database of this test's own."""
    from tests.support.postgres import created_database, target_of

    with created_database(postgres_template) as name:
        yield target_of(name)


@pytest.fixture
def unmigrated_database() -> Iterator[DatabaseTarget]:
    from tests.support.postgres import created_database, target_of

    with created_database() as name:
        yield target_of(name)


@pytest.fixture
def closes(runner) -> SessionCloses:
    """The sessions the runner closes, counted per app."""
    closes = SessionCloses()
    runner.open_session = closes.opener(inner=runner.real_session)
    return closes


@pytest.fixture
async def other(runner, announces_tools):
    """A second app the agent listens to."""
    app = FakeApp(line_tool=PLAY_TOOL, announces_tools=announces_tools)
    async with app.serving() as url:
        runner.add_listening_app(app, url, "mcp-other")
        yield app


@pytest.fixture(
    params=[
        pytest.param(("one", "one"), id="plain text"),
        pytest.param(('ä♠"\n', r"ä♠\"\n"), id="two-, three- and escaped characters"),
        pytest.param(("\x85\u2028\u2029", r"\u0085\u2028\u2029"), id="the characters a line reader splits at"),
    ]
)
def text_and_its_told_json(request):
    """A text, and that text as the JSON a turn is told it in, between its quotes."""
    return request.param
