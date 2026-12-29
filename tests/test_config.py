"""The configuration file, read through the entry point: a bad value stops the start and names itself."""

from __future__ import annotations

import json
import secrets

import pytest

from personas.config import (
    CONFIG_ENVIRONMENT_VARIABLE,
    DEFAULT_BUDGET_PAUSE_CAP_SECONDS,
    DEFAULT_CALL_SECONDS,
    DEFAULT_HISTORY_BYTES,
    DEFAULT_HISTORY_KEEP_BYTES,
    ConfigError,
    Voice,
    load_config,
)
from tests.support.configfiles import MAX_TOOL_CALLS, PERSONA_NAME, fails_at_start
from tests.support.realm import API_GROUP

pytestmark = [pytest.mark.usefixtures("restored_logging"), pytest.mark.integration]

MORE_VOICES_THAN_ANY_LIST_HOLDS = [f"voice-{index}" for index in range(100)]
APP_TABLE = f'[[apps]]\nmcp_url = "https://hopin.test/mcp"\nscope = "mcp-hopin"\nmax_tool_calls = {MAX_TOOL_CALLS}\n'


TOOLS_ONLY_TABLE = (
    '[[apps]]\nmcp_url = "https://songmaker.test/mcp"\nscope = "mcp-songmaker"\nlistens = false\nmax_tool_calls = 5\n'
)


def _with_ready_file(text: str, value: str | None) -> str:
    """The valid text with its ready_file line removed (None) or set to a value."""
    others = [line for line in text.splitlines(keepends=True) if not line.startswith("ready_file")]
    return "".join(others if value is None else [f'ready_file = "{value}"\n', *others])


def test_a_valid_file_gives_every_agent_its_secret_and_every_app_its_scope(files):
    """CONFIG-8, CONFIG-14."""
    config = load_config(files.write())

    assert config.token_endpoint.startswith("https://realm.test/")
    assert config.ready_file == files.ready_path
    assert [(app.mcp_url, app.scope) for app in config.apps] == [("https://hopin.test/mcp", "mcp-hopin")]
    assert [(agent.client_id, agent.client_secret.get_secret_value()) for agent in config.agents] == [
        ("agent-mozart", files.secret)
    ]


def test_the_repr_of_the_loaded_configuration_shows_no_client_secret_and_no_database_password(files):
    shown = repr(load_config(files.write()))

    assert [held for held in (files.secret, files.password) if held in shown] == []


def test_an_environment_without_the_variable_stops_the_start(monkeypatch, capsys):
    """CONFIG-1."""
    error = fails_at_start({}, monkeypatch, capsys)

    assert CONFIG_ENVIRONMENT_VARIABLE in error


def test_a_file_that_cannot_be_read_stops_the_start_and_names_its_path(files, monkeypatch, capsys):
    """CONFIG-1."""
    missing = files.config_path.parent / "nowhere.toml"

    error = fails_at_start({CONFIG_ENVIRONMENT_VARIABLE: str(missing)}, monkeypatch, capsys)

    assert str(missing) in error


@pytest.mark.parametrize(
    ("break_it", "named"),
    [
        (lambda text: text.replace("token_endpoint", "token_url"), "token_endpoint"),
        (lambda text: text.replace("https://realm.test/protocol/openid-connect/token", "realm"), "token_endpoint"),
        (lambda text: text.replace('mcp_url = "https://hopin.test/mcp"', 'mcp_url = "ftp://x"'), "apps.0.mcp_url"),
        (
            lambda text: text.replace('mcp_url = "https://hopin.test/mcp"', 'mcp_url = "http://[::]/mcp"'),
            "apps.0.mcp_url",
        ),
        (lambda text: text.replace('scope = "mcp-hopin"', 'scope = ""'), "apps.0.scope"),
        (lambda text: text.replace('scope = "mcp-hopin"\n', ""), "apps.0.scope"),
        (lambda text: text.replace('client_id = "agent-mozart"', 'client_id = ""'), "agents.0.client_id"),
        (lambda text: text.replace('client_id = "agent-mozart"\n', ""), "agents.0.client_id"),
        (lambda text: text.replace("secret_file", "secret"), "agents.0.secret_file"),
        (lambda text: text.replace(APP_TABLE, ""), "apps"),
        (lambda text: text.split("[[agents]]")[0], "agents"),
        (lambda text: "apps = []\n" + text.replace(APP_TABLE, ""), "apps"),
        (lambda text: "agents = []\n" + text.split("[[agents]]")[0], "agents"),
        (lambda text: text + "unknown = 1\n", "unknown"),
        (lambda text: text + "max_turns = 50\nturn_period_seconds = 3600\n", "max_turns"),
        (lambda text: text + "max_turns = 50\nturn_period_seconds = 3600\n", "turn_period_seconds"),
        (lambda text: text + APP_TABLE, "apps"),
        (lambda text: text + "[[agents]]" + text.split("[[agents]]")[1], "agents"),
        (
            lambda text: (
                text.replace('"agent-mozart"', '"agent-43985"')
                + "[[agents]]"
                + text.split("[[agents]]")[1].replace('"agent-mozart"', '"agent-56563"')
            ),
            "agents",
        ),
        (lambda text: text.replace("[[agents]]", "[[agents"), "TOML"),
        (lambda text: _with_ready_file(text, None), "ready_file"),
        (lambda text: _with_ready_file(text, ""), "ready_file"),
        (lambda text: _with_ready_file(text, "ready"), "ready_file"),
    ],
    ids=[
        "token endpoint missing",
        "token endpoint not a URL",
        "app URL not http",
        "app URL host without a letter or a digit",
        "app scope empty",
        "app scope missing",
        "client id empty",
        "client id missing",
        "secret file missing",
        "no apps",
        "no agents",
        "empty list of apps",
        "empty list of agents",
        "unknown field",
        "max_turns set",
        "turn_period_seconds set",
        "app URL listed twice",
        "client id listed twice",
        "client ids whose lock keys collide",
        "not TOML",
        "ready file missing",
        "ready file empty",
        "ready file relative",
    ],
)
def test_a_missing_or_malformed_field_stops_the_start_and_names_it(files, monkeypatch, capsys, break_it, named):
    """CONFIG-1, CONFIG-2, CONFIG-3, CONFIG-7, CONFIG-8, CONFIG-13, CONFIG-14."""
    files.text = break_it(files.text)

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert named in error
    assert files.secret not in error


@pytest.mark.parametrize(
    "arrange",
    [
        lambda files: files.secret_path.unlink(),
        lambda files: files.secret_path.write_text("  \n", encoding="utf-8"),
        lambda files: files.secret_path.write_bytes(b"\xff\xfe"),
        lambda files: setattr(files, "text", files.text.replace(str(files.secret_path), "mozart.secret")),
    ],
    ids=["missing", "empty", "not text", "relative path"],
)
def test_a_secret_file_that_is_unusable_stops_the_start_and_names_the_field(files, monkeypatch, capsys, arrange):
    """CONFIG-14."""
    arrange(files)

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0.secret_file" in error


def test_a_secret_written_into_the_file_is_refused_without_being_echoed(files, monkeypatch, capsys):
    """CONFIG-1."""
    files.text += f'client_secret = "{files.secret}"\n'

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "client_secret" in error
    assert files.secret not in error


def test_a_valid_file_gives_the_agent_its_persona_the_app_its_tools_and_the_runner_its_gateway(files):
    """CONFIG-9, CONFIG-15, CONFIG-21."""
    config = load_config(files.write())

    [agent], [app] = config.agents, config.apps
    assert agent.persona is not None
    assert (agent.persona.name, agent.persona.prompt) == (PERSONA_NAME, files.persona_prompt)
    assert app.max_tool_calls == MAX_TOOL_CALLS
    assert config.gateway is not None
    assert (config.gateway.api_group, config.gateway.gateway.key_file) == (API_GROUP, files.key_path)


def figure_table(url: str | None = None, sha256: str | None = None, extra: str = "") -> str:
    url = f"https://figures.test/{secrets.token_hex(6)}.glb" if url is None else url
    sha256 = secrets.token_hex(32) if sha256 is None else sha256
    return f'[agents.figure]\nurl = "{url}"\nsha256 = "{sha256}"\n{extra}'


def test_an_agent_entry_may_name_the_figure_he_brings_and_none_otherwise(files):
    """CONFIG-18."""
    assert load_config(files.write()).agents[0].figure is None
    url, digest = f"https://figures.test/{secrets.token_hex(6)}.glb", secrets.token_hex(32)
    files.text += figure_table(url, digest)

    [agent] = load_config(files.write()).agents

    assert agent.figure is not None
    assert (agent.figure.url, agent.figure.sha256) == (url, digest)
    assert url not in repr(agent)
    assert digest not in repr(agent)


def room_table() -> str:
    return figure_table().replace("[agents.figure]", "[agents.room]")


def test_an_agent_entry_may_name_the_room_he_brings_beside_his_figure(files):
    """CONFIG-39."""
    files.text += figure_table() + room_table()

    [agent] = load_config(files.write()).agents

    assert agent.room is not None
    assert agent.room.url not in repr(agent)


def test_a_room_without_a_figure_stops_the_start_and_names_the_field(files, monkeypatch, capsys):
    """CONFIG-39."""
    files.text += room_table()

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "room: needs a figure" in error


@pytest.mark.parametrize(
    ("table", "named"),
    [
        (figure_table(url="http://figures.test/figure.glb"), "agents.0.figure.url"),
        (figure_table(url="https://figures.test/figure.glb?size=big"), "agents.0.figure.url"),
        (figure_table(url="/figure.glb"), "agents.0.figure.url"),
        (figure_table(sha256="ab" * 31), "agents.0.figure.sha256"),
        (figure_table(sha256="AB" * 32), "agents.0.figure.sha256"),
        (figure_table(extra='size = "big"\n'), "agents.0.figure.size"),
        ('[agents.figure]\nurl = "https://figures.test/figure.glb"\n', "agents.0.figure.sha256"),
    ],
    ids=["not https", "query", "not absolute", "digest short", "digest uppercase", "unknown key", "digest missing"],
)
def test_a_malformed_figure_stops_the_start_and_names_the_field(files, monkeypatch, capsys, table, named):
    """CONFIG-18."""
    files.text += table

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert named in error
    assert "figures.test" not in error


def test_an_agent_entry_may_name_his_video_look_without_a_figure_or_persona_file(files):
    """CONFIG-42."""
    assert load_config(files.write()).agents[0].video_look is None
    name = f"Look.v2-{secrets.token_hex(6)}"
    files.text += f'video_look = "{name}"\n'

    agent = load_config(files.write()).agents[0]

    assert agent.video_look == name
    assert name not in repr(agent)


@pytest.mark.parametrize(
    "value",
    ['""', '"two words"', '"' + "a" * 65 + '"', '"caf\u00e9"', "7"],
    ids=["empty", "space", "too long", "not ascii", "not a string"],
)
def test_a_malformed_video_look_stops_the_start_and_names_the_field(files, monkeypatch, capsys, value):
    """CONFIG-42."""
    files.text += f"video_look = {value}\n"

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0.video_look" in error


def test_an_agent_entry_turns_his_voice_on_with_a_table_and_may_name_an_ordered_list_of_voices(files):
    """CONFIG-19."""
    assert load_config(files.write()).agents[0].voice is None
    files.text += "[agents.voice]\n"
    assert load_config(files.write()).agents[0].voice == Voice(())
    files.text += 'names = ["Rachel_V2.en-GB", "de_DE-thorsten-medium"]\n'

    assert load_config(files.write()).agents[0].voice == Voice(("Rachel_V2.en-GB", "de_DE-thorsten-medium"))


@pytest.mark.parametrize(
    ("table", "named"),
    [
        ('[agents.voice]\nnames = [""]\n', "agents.0.voice.names.0"),
        ('[agents.voice]\nnames = ["two words"]\n', "agents.0.voice.names.0"),
        ('[agents.voice]\nnames = ["a/b"]\n', "agents.0.voice.names.0"),
        (f'[agents.voice]\nnames = ["{"a" * 65}"]\n', "agents.0.voice.names.0"),
        ("[agents.voice]\nnames = [7]\n", "agents.0.voice.names.0"),
        ('[agents.voice]\nnames = "ryan"\n', "agents.0.voice.names"),
        ("[agents.voice]\nnames = []\n", "agents.0.voice.names"),
        ('[agents.voice]\nnames = ["ryan", "ryan"]\n', "agents.0.voice.names"),
        (f"[agents.voice]\nnames = {json.dumps(MORE_VOICES_THAN_ANY_LIST_HOLDS)}\n", "agents.0.voice.names"),
        ('[agents.voice]\nname = "ryan"\n', "agents.0.voice.name"),
        ('[agents.voice]\nspeed = "fast"\n', "agents.0.voice.speed"),
        ('voice = "ryan"\n', "agents.0.voice"),
    ],
    ids=[
        "empty name",
        "space",
        "slash",
        "too long",
        "not a string",
        "not a list",
        "empty list",
        "duplicate",
        "more than the most",
        "the single name",
        "unknown key",
        "not a table",
    ],
)
def test_a_malformed_voice_is_refused_naming_only_its_field_and_not_its_value(files, table, named):
    """CONFIG-19."""
    files.text += table

    path = files.write()

    with pytest.raises(ConfigError) as refused:
        load_config(path)

    problems = str(refused.value).split("; ")
    assert [problem.split(": ", 1)[0] for problem in problems] == [named]
    for value in ("two words", "a/b", "ryan", "fast", "voice-0"):
        assert value not in str(refused.value)


@pytest.mark.parametrize(
    ("break_it", "named"),
    [
        (lambda text: text.replace('mcp_url = "https://hopin.test/mcp"', 'mcp_url = "ftp://x"'), "apps.0.mcp_url"),
        (lambda text: text.replace('client_id = "agent-mozart"', 'client_id = ""'), "agents.0.client_id"),
    ],
    ids=["an app entry", "an agent entry"],
)
def test_a_malformed_entry_of_a_list_is_refused_naming_only_its_own_field(files, break_it, named):
    files.text = break_it(files.text)

    path = files.write()

    with pytest.raises(ConfigError) as refused:
        load_config(path)

    assert [problem.split(": ", 1)[0] for problem in str(refused.value).split("; ")] == [named]


@pytest.mark.parametrize("table", ["", "[agents.voice]\n"], ids=["without the table", "with the table"])
def test_a_persona_file_with_a_voice_section_stops_the_start_and_names_the_field_but_not_its_content(
    files, monkeypatch, capsys, table
):
    """CONFIG-20."""
    files.persona_path.write_text(files.persona_text(voice_window_bytes=8192), encoding="utf-8")
    files.text += table

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0.persona_file" in error
    assert "voice" in error
    assert "8192" not in error
    assert files.persona_prompt not in error


def test_a_configuration_without_tools_in_any_app_needs_no_gateway_and_no_persona(files):
    """CONFIG-21."""
    files.text = files.valid_text(binds_tools=False)

    config = load_config(files.write())

    assert config.gateway is None
    assert [app.max_tool_calls for app in config.apps] == [None]
    assert [agent.persona for agent in config.agents] == [None]


@pytest.mark.parametrize(
    ("break_it", "named"),
    [
        (lambda text: text.replace("max_tool_calls", 'tools = ["say"]\nmax_tool_calls'), "apps.0.tools"),
        (
            lambda text: text.replace(f"max_tool_calls = {MAX_TOOL_CALLS}", "max_tool_calls = 0"),
            "apps.0.max_tool_calls",
        ),
        (lambda text: text.replace("[gateway]\n", "[gatewa]\n"), "gatewa"),
        (lambda text: text.split("[gateway]")[0] + "[[apps]]" + text.split("[[apps]]")[1], "gateway"),
        (lambda text: text.replace("[gateway]\n", '[gateway]\nbackend = "litellm"\n'), "gateway.backend"),
        (lambda text: text.replace("origin = ", "origins = "), "gateway.gateway"),
        (lambda text: text.replace("persona_file", "persona"), "persona"),
        (lambda text: "\n".join(line for line in text.splitlines() if "persona_file" not in line), "persona_file"),
    ],
    ids=[
        "a tools key",
        "no call allowed",
        "unknown gateway key",
        "tools without a gateway",
        "a retired gateway backend key",
        "gateway origin missing",
        "persona file misnamed",
        "tools without a persona file",
    ],
)
def test_a_tools_key_is_refused_and_a_call_bound_needs_the_gateway_and_a_persona_to_run_with(
    files, monkeypatch, capsys, break_it, named
):
    """CONFIG-9, CONFIG-12, CONFIG-20, CONFIG-21."""
    files.text = break_it(files.text)

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert named in error
    assert files.secret not in error
    assert files.gateway_key not in error


@pytest.mark.parametrize(
    "arrange",
    [
        lambda files: files.persona_path.unlink(),
        lambda files: files.persona_path.write_text("no front matter\n", encoding="utf-8"),
        lambda files: files.persona_path.write_text(files.persona_text().replace("name: mozart", "name: bach")),
        lambda files: files.persona_path.write_text(
            files.persona_text().replace("---\n" + files.persona_prompt, "---\n")
        ),
        lambda files: files.persona_path.write_text(files.persona_text().replace("[admin, user]", "[user]")),
        lambda files: files.persona_path.write_text(files.persona_text().replace("[admin, user]", "[admin]")),
        lambda files: files.persona_path.write_text(
            files.persona_text()
            .replace("model: text/", "model: image/")
            .replace("---\n" + files.persona_prompt, "picture:\n  size: 64x64\n---\n" + files.persona_prompt)
        ),
        lambda files: files.persona_path.write_text(
            files.persona_text().replace("---\n" + files.persona_prompt, "tools: [say]\n---\n")
        ),
        lambda files: files.persona_path.write_text(
            files.persona_text().replace("maxDurationSeconds: 30", "maxDurationSeconds: 30\nmaxToolCalls: 3")
        ),
        lambda files: setattr(files, "text", files.text.replace(str(files.persona_path), "mozart.md")),
    ],
    ids=[
        "missing",
        "no front matter",
        "name not the file's",
        "no prompt",
        "roles invalid",
        "no user role",
        "picture agent",
        "undeclared tool",
        "call bound without tools",
        "relative path",
    ],
)
def test_a_persona_file_that_is_unusable_stops_the_start_and_names_the_field(files, monkeypatch, capsys, arrange):
    """CONFIG-15."""
    arrange(files)

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0.persona_file" in error
    assert files.persona_prompt not in error


def test_a_tools_only_app_has_its_call_bound_and_the_default_call_bound_unless_set(files):
    """CONFIG-10, CONFIG-11."""
    files.text += TOOLS_ONLY_TABLE
    files.text += TOOLS_ONLY_TABLE.replace("songmaker", "other") + "call_seconds = 4.5\n"

    hopin, songmaker, other = load_config(files.write()).apps

    assert (hopin.listens, songmaker.listens, other.listens) == (True, False, False)
    assert songmaker.max_tool_calls == 5
    assert (songmaker.call_seconds, other.call_seconds) == (DEFAULT_CALL_SECONDS, 4.5)


@pytest.mark.parametrize(
    ("break_it", "named", "reason"),
    [
        (
            lambda text: text + TOOLS_ONLY_TABLE.replace("max_tool_calls = 5\n", ""),
            "apps.1",
            "listens = false needs max_tool_calls",
        ),
        (
            lambda text: text.replace('scope = "mcp-hopin"\n', 'scope = "mcp-hopin"\nlistens = false\n'),
            "apps",
            "no app listens",
        ),
        (lambda text: text + TOOLS_ONLY_TABLE + "call_seconds = 0\n", "apps.1.call_seconds", "greater than 0"),
    ],
    ids=[
        "a tools-only app without a call bound",
        "no listening app",
        "no call time",
    ],
)
def test_a_tools_only_app_without_a_call_bound_and_a_file_without_a_listening_app_are_refused(
    files, monkeypatch, capsys, break_it, named, reason
):
    """CONFIG-10, CONFIG-12."""
    files.text = break_it(files.text)

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert named in error
    assert reason in error


def test_a_listening_app_may_set_the_call_time_a_turn_of_another_app_has_for_each_request_to_it(files):
    """CONFIG-11."""
    files.text += APP_TABLE.replace("hopin", "other") + "call_seconds = 4.5\n"

    hopin, other = load_config(files.write()).apps

    assert (hopin.call_seconds, other.call_seconds) == (DEFAULT_CALL_SECONDS, 4.5)


def test_the_history_is_bounded_and_a_step_keeps_less_unless_the_file_says_otherwise(files):
    """CONFIG-4, CONFIG-5."""
    config = load_config(files.write())

    assert (config.history_bytes, config.history_keep_bytes) == (DEFAULT_HISTORY_BYTES, DEFAULT_HISTORY_KEEP_BYTES)
    assert config.history_keep_bytes <= config.history_bytes


@pytest.mark.parametrize(
    ("bound", "kept"), [(2048, 1024), (1024, 1024)], ids=["a step keeps less", "a step keeps all it may hold"]
)
def test_the_file_sets_the_history_bound_and_what_a_step_keeps(files, bound, kept):
    """CONFIG-4, CONFIG-5."""
    files.text = f"history_bytes = {bound}\nhistory_keep_bytes = {kept}\n{files.text}"

    config = load_config(files.write())

    assert (config.history_bytes, config.history_keep_bytes) == (bound, kept)


def test_a_step_that_keeps_more_than_the_history_may_hold_stops_the_start_and_names_the_field(
    files, monkeypatch, capsys
):
    """CONFIG-5."""
    files.text = f"history_bytes = 1024\nhistory_keep_bytes = 1025\n{files.text}"

    assert "history_keep_bytes" in fails_at_start(files.write(), monkeypatch, capsys)


@pytest.mark.parametrize("field", ["history_bytes", "history_keep_bytes"])
@pytest.mark.parametrize("written", ["0", "-1", "1.5", '"1024"', "true"])
def test_a_history_bound_that_is_no_positive_integer_stops_the_start_and_names_the_field(
    files, monkeypatch, capsys, field, written
):
    """CONFIG-4, CONFIG-5."""
    files.text = f"{field} = {written}\n{files.text}"

    assert field in fails_at_start(files.write(), monkeypatch, capsys)


@pytest.mark.parametrize(
    ("written", "seconds"),
    [(None, DEFAULT_BUDGET_PAUSE_CAP_SECONDS), ("60.5", 60.5), ("1", 1.0)],
    ids=["absent", "set", "at the backoff base"],
)
def test_the_pause_for_a_spent_budget_is_capped_by_the_default_unless_the_file_sets_its_cap(files, written, seconds):
    """CONFIG-6."""
    if written is not None:
        files.text = f"budget_pause_cap_seconds = {written}\n{files.text}"

    assert load_config(files.write()).budget_pause_cap_seconds == seconds


@pytest.mark.parametrize("written", ["0", "0.5", "-1", '"60"', "true", "inf", "nan"])
def test_a_pause_cap_below_the_backoff_base_or_no_number_stops_the_start_and_names_the_field(
    files, monkeypatch, capsys, written
):
    """CONFIG-6."""
    files.text = f"budget_pause_cap_seconds = {written}\n{files.text}"

    assert "budget_pause_cap_seconds" in fails_at_start(files.write(), monkeypatch, capsys)


def test_an_agent_entry_with_a_model_runs_on_it_and_one_without_keeps_the_persona_files(files):
    """CONFIG-16."""
    file_model = load_config(files.write()).agents[0].persona.model
    files.text += 'model = "text/sonnet-low"\n'

    assert load_config(files.write()).agents[0].persona.model == "text/sonnet-low"
    assert file_model != "text/sonnet-low"


def test_an_agent_entry_with_a_hold_model_gives_it_to_the_agent_and_one_without_gives_none(files):
    """CONFIG-17."""
    assert load_config(files.write()).agents[0].hold_model is None
    files.text += 'hold_model = "text/sonnet-low"\n'

    assert load_config(files.write()).agents[0].hold_model == "text/sonnet-low"


@pytest.mark.parametrize("field", ["model", "hold_model"])
@pytest.mark.parametrize(
    "name", ["image/painter", "sonnet", "text/", 7], ids=["image", "no kind", "no model", "number"]
)
def test_a_model_that_is_no_text_model_stops_the_start_and_names_the_field(files, monkeypatch, capsys, field, name):
    """CONFIG-16, CONFIG-17."""
    files.text += f"{field} = {name!r}\n".replace("'", '"')

    assert f"agents.0.{field}" in fails_at_start(files.write(), monkeypatch, capsys)


@pytest.mark.parametrize("field", ["model", "hold_model"])
def test_a_model_without_a_persona_file_stops_the_start_and_names_the_field(files, monkeypatch, capsys, field):
    """CONFIG-16, CONFIG-17."""
    files.text = files.valid_text(binds_tools=False) + f'{field} = "text/sonnet-low"\n'

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0" in error
    assert f" {field}: " in error


def test_an_agent_entry_with_quiet_seconds_gives_it_to_the_agent_and_one_without_gives_none(files):
    """CONFIG-40."""
    assert load_config(files.write()).agents[0].quiet_seconds is None
    files.text += "quiet_seconds = 45\n"

    assert load_config(files.write()).agents[0].quiet_seconds == 45


@pytest.mark.parametrize(
    "value", ["0", "-45", '"45"', "inf", "nan"], ids=["zero", "negative", "text", "infinite", "not a number"]
)
def test_quiet_seconds_that_are_no_finite_number_above_zero_stop_the_start_and_name_the_field(
    files, monkeypatch, capsys, value
):
    """CONFIG-40."""
    files.text += f"quiet_seconds = {value}\n"

    assert "agents.0.quiet_seconds" in fails_at_start(files.write(), monkeypatch, capsys)


def test_quiet_seconds_without_a_persona_file_stop_the_start_and_name_the_field(files, monkeypatch, capsys):
    """CONFIG-40."""
    files.text = files.valid_text(binds_tools=False) + "quiet_seconds = 45\n"

    error = fails_at_start(files.write(), monkeypatch, capsys)

    assert "agents.0" in error
    assert " quiet_seconds: " in error
