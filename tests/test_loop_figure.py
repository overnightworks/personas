"""The whole runner, the looks: an agent brings the video look and the figure his entry names to every accept."""

from __future__ import annotations

import secrets
from dataclasses import replace

import pytest
from agents.member import FigureRef

from personas.config import load_config
from personas.reporting import Event
from tests.support.history import TABLE
from tests.support.hopin import look_of
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import BACH_AGENT, BACH_SUBJECT, invited

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


def a_figure() -> FigureRef:
    return FigureRef(url=f"https://figures.test/{secrets.token_hex(6)}.glb", sha256=secrets.token_hex(32))


def brings(runner, figure: FigureRef) -> None:
    """The first agent's entry names this figure; the configuration is read again from the file."""
    runner.files.text += f'[agents.figure]\nurl = "{figure.url}"\nsha256 = "{figure.sha256}"\n'
    runner.config = load_config(runner.files.write())


def the_look_sent(app, subject: str = SUBJECT) -> list[dict] | None:
    """The accept's looks; the accept never carries a `figure` argument."""
    [wire] = [arguments for sender, arguments in app.accepted_on_the_wire if sender == subject]
    assert "figure" not in wire
    return wire.get("looks")


async def test_an_agent_with_a_figure_brings_it_to_a_call(runner):
    figure = a_figure()
    brings(runner, figure)
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.JOINED)

    assert the_look_sent(runner.app) == look_of(figure)


async def test_the_same_agent_brings_his_figure_to_a_table_of_a_second_app(runner, other):
    figure = a_figure()
    brings(runner, figure)
    other.stand(SUBJECT, invited(TABLE.id, "inv-4", kind=TABLE.kind, serves_view=True))
    runner.start()
    await runner.reports.until(Event.JOINED)

    assert the_look_sent(other) == look_of(figure)


async def test_an_agent_with_a_room_brings_it_in_the_look_of_his_figure(runner):
    """CONFIG-39."""
    figure = a_figure()
    brings(runner, figure)
    runner.files.text += f'[agents.room]\nurl = "https://figures.test/room.glb"\nsha256 = "{secrets.token_hex(32)}"\n'
    runner.config = load_config(runner.files.write())
    [agent] = runner.config.agents[:1]
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.JOINED)

    [(_, arguments)] = runner.app.accepted_on_the_wire
    assert agent.room is not None
    assert arguments["looks"] == [
        {
            "kind": "figure",
            "url": figure.url,
            "sha256": figure.sha256,
            "room": {"url": agent.room.url, "sha256": agent.room.sha256},
        }
    ]


async def test_an_agent_with_his_own_gesture_clips_brings_them_in_the_look_of_his_figure(runner):
    """CONFIG-41."""
    figure = a_figure()
    clip = a_figure()
    brings(runner, figure)
    runner.files.text += f'[agents.figure.gestures.wave]\nurl = "{clip.url}"\nsha256 = "{clip.sha256}"\n'
    runner.config = load_config(runner.files.write())
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.JOINED)

    [look] = the_look_sent(runner.app) or []
    assert look["gestures"] == {"wave": {"url": clip.url, "sha256": clip.sha256}}


@pytest.mark.parametrize("has_figure", [True, False], ids=["ahead of his figure", "as his only look"])
async def test_an_agent_with_a_video_look_brings_it_to_a_call(runner, has_figure):
    """CONFIG-42."""
    name = f"Look_{secrets.token_hex(6)}"
    runner.files.text += f'video_look = "{name}"\n'
    runner.config = load_config(runner.files.write())
    figure = a_figure()
    if has_figure:
        brings(runner, figure)
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.JOINED)

    assert the_look_sent(runner.app) == [{"kind": "video", "name": name}, *(look_of(figure) if has_figure else [])]


async def test_an_agent_without_a_figure_sends_no_look(runner):
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.start()
    await runner.reports.until(Event.JOINED)

    [(_, arguments)] = runner.app.accepted_on_the_wire
    assert "figure" not in arguments
    assert "looks" not in arguments


async def test_two_agents_each_bring_their_own_figure_or_none(runner):
    figure = a_figure()
    brings(runner, figure)
    runner.add_agent(BACH_AGENT, BACH_SUBJECT)
    runner.config = replace(
        runner.config, agents=(runner.config.agents[0], replace(runner.config.agents[1], figure=None))
    )
    runner.app.stand(SUBJECT, invited("room-7", "inv-3"))
    runner.app.stand(BACH_SUBJECT, invited("room-7", "inv-4"))
    runner.start()
    await runner.reports.until(Event.JOINED, count=2)

    assert the_look_sent(runner.app) == look_of(figure)
    assert the_look_sent(runner.app, BACH_SUBJECT) is None
