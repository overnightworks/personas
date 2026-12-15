"""An optional argument an app's tool does not declare is left out of the call and logged once per session."""

from __future__ import annotations

import secrets
from http import HTTPStatus

import pytest
from agents.member import (
    ACCEPT_INVITATION_TOOL,
    SET_TURN_STATE_TOOL,
    SPEAK_TOOL,
    FigureRef,
    HttpsFileRef,
    SetTurnStateArguments,
)
from agents.member_outcomes import StatusFailure

from personas.decision import Accept, accept_arguments
from personas.secret import Secret
from tests.support.app_session import opened, served
from tests.support.entry_logs import configure_logging_into
from tests.support.hopin import LIST_TOOLS, FakeApp
from tests.support.logs import fields_of
from tests.support.standings import AGENT_SUBJECT as SUBJECT

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

AGENT_ID = "agent-one"


@pytest.fixture(autouse=True)
def logging_captured(restored_logging, caplog):
    configure_logging_into(caplog)


def left_out_events(caplog):
    return [fields_of(record) for record in caplog.get_records("call") if record.message == "argument.left_out"]


@pytest.fixture
async def app_that_predates_the_optional_arguments():
    fake = FakeApp(undeclared_arguments=frozenset({"looks", "voices", "style", "interrupted", "thinking"}))
    async with served(fake):
        yield fake


async def test_optional_arguments_an_app_does_not_declare_are_left_out_and_each_is_logged_once_per_session(
    app_that_predates_the_optional_arguments, place, caplog
):
    """LOG-39, LOG-48."""
    app = app_that_predates_the_optional_arguments
    bearer = Secret(secrets.token_urlsafe(24))
    app.let_in(bearer.reveal(), SUBJECT)
    figure = FigureRef(url="https://figures.test/figure.glb", sha256=secrets.token_hex(32))
    accept = accept_arguments(Accept(place, "inv-3", 2, figure, ("amy",)))

    async with opened(app, bearer) as session:
        assert await session.accept(accept) is None
        assert await session.accept(accept) is None
        await session.speak(place, "hello", style="calm")
        await session.speak(place, "again", interrupted="hold-1")
        await session.speak(place, "once more", interrupted="hold-2")
        await session.set_turn_state(SetTurnStateArguments(place=place, thinking=True))

    assert [sent for _, sent in app.accepted_on_the_wire] == [
        {"place": {"kind": "call", "id": "room-7"}, "invitation": "inv-3", "epoch": 2}
    ] * 2
    assert app.speak_styles == [None] * 3
    assert app.speaks_naming_holds == [("hello", None), ("again", None), ("once more", None)]
    assert [(left["tool"], left["argument"]) for left in left_out_events(caplog)] == [
        (ACCEPT_INVITATION_TOOL, "looks"),
        (ACCEPT_INVITATION_TOOL, "voices"),
        (SPEAK_TOOL, "style"),
        (SPEAK_TOOL, "interrupted"),
        (SET_TURN_STATE_TOOL, "thinking"),
    ]
    assert {(left["agent_id"], left["app_id"]) for left in left_out_events(caplog)} == {(AGENT_ID, "127.0.0.1")}


async def test_an_app_that_declares_no_room_for_a_look_gets_the_accept_with_his_figure_alone(place):
    """CONFIG-39, LOG-48."""
    fake = FakeApp(undeclared_arguments=frozenset({"looks[].room"}))
    bearer = Secret(secrets.token_urlsafe(24))
    fake.let_in(bearer.reveal(), SUBJECT)
    figure = FigureRef(url="https://figures.test/figure.glb", sha256=secrets.token_hex(32))
    room = HttpsFileRef(url="https://figures.test/room.glb", sha256=secrets.token_hex(32))

    async with served(fake), opened(fake, bearer) as session:
        assert await session.accept(accept_arguments(Accept(place, "inv-3", 2, figure, room=room))) is None

    [(_, sent)] = fake.accepted_on_the_wire
    assert sent["looks"] == [{"kind": "figure", "url": figure.url, "sha256": figure.sha256}]


async def test_an_accept_that_carries_a_look_fails_with_the_failure_of_the_tool_list_it_asked_for_first(place):
    """LOG-49."""
    fake = FakeApp(refuse_with=HTTPStatus.SERVICE_UNAVAILABLE, refused_method=LIST_TOOLS)
    bearer = Secret(secrets.token_urlsafe(24))
    fake.let_in(bearer.reveal(), SUBJECT)
    figure = FigureRef(url="https://figures.test/figure.glb", sha256=secrets.token_hex(32))

    async with served(fake), opened(fake, bearer) as session:
        with pytest.raises(StatusFailure) as failed:
            await session.accept(accept_arguments(Accept(place, "inv-3", 2, figure)))

    assert failed.value.method == LIST_TOOLS
    assert fake.accepted_on_the_wire == []
