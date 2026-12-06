"""The whole runner, the keep period: the entries of his history older than the period are told to no turn and no
write keeps them, for a pod that runs past the period and for a history loaded past it, and only with a finite period
of a memory."""

from __future__ import annotations

import math
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest

from personas.config import MemoryTarget
from personas.entries import KeptHistory
from tests.support.app_driving import said_and_taken, waits
from tests.support.call import PLACE_ID, restarted_in_the_call
from tests.support.history import at_table, histories, said
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active
from tests.support.store import ScriptedStore

if TYPE_CHECKING:
    from datetime import datetime

    from personas.entries import KeptLine

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

KEEP_SECONDS = 10.0
A_PERIOD = MemoryTarget(keep_days=KEEP_SECONDS / 86_400)
FIRST_ORDINAL = 4


def line_at(seq: int, text: str, when: datetime) -> KeptLine:
    return replace(said(seq, text), first_read_at=when)


def aged(runner, seq: int, text: str) -> KeptLine:
    """A line first read twice the period before the runner's clock."""
    return line_at(seq, text, runner.clock.wall() - timedelta(seconds=2 * KEEP_SECONDS))


def fresh(runner, seq: int, text: str) -> KeptLine:
    """A line first read well within the period before the runner's clock."""
    return line_at(seq, text, runner.clock.wall() - timedelta(seconds=1))


def taken_over_with(runner, *lines: KeptLine) -> str:
    """His history as the store holds it when this pod takes him over, its first line at ``FIRST_ORDINAL``."""
    client_id = runner.config.agents[0].client_id
    runner.histories.kept[client_id] = KeptHistory(FIRST_ORDINAL, lines, 0, ())
    return client_id


def remembering_for_a_period(runner) -> None:
    """A memory that keeps lines for the period; the runner runs no sweep, which a store of its own would have."""
    runner.remember_in(ScriptedStore(), A_PERIOD)
    runner.swept = None


async def first_view_turn(runner) -> tuple[list[str], bool]:
    """The texts of the lines the first view turn is told, and whether its history says an older entry left."""
    runner.app.stand(SUBJECT, active(PLACE_ID), at_table())
    waits(runner.app, 1)
    await runner.gateway.until_turns(1, why="view")
    (history,) = histories(runner)
    return [each["text"] for each in history["entries"] if each["entry"] == "line"], history["older_dropped"]


async def test_a_pod_that_runs_past_the_period_tells_the_next_turn_no_line_older_than_the_period(runner):
    """CONFIG-34, TURNS-150."""
    remembering_for_a_period(runner)
    await restarted_in_the_call(runner)
    await said_and_taken(runner.app, PLACE_ID, "before the period")
    runner.clock.time += 2 * KEEP_SECONDS
    await said_and_taken(runner.app, PLACE_ID, "within the period")

    assert await first_view_turn(runner) == (["within the period"], True)


async def test_a_history_loaded_past_the_period_tells_no_aged_line_and_its_first_write_keeps_none_in_the_record(runner):
    """CONFIG-34, TURNS-150."""
    remembering_for_a_period(runner)
    client_id = taken_over_with(
        runner,
        aged(runner, 1, "aged"),
        aged(runner, 2, "also aged"),
        fresh(runner, 3, "within"),
        fresh(runner, 4, "too"),
    )
    await restarted_in_the_call(runner)
    told = await first_view_turn(runner)
    await runner.histories.until_written(lambda: runner.histories.kept[client_id].first > FIRST_ORDINAL)

    assert told == (["within", "too"], True)
    assert [(ordinal, each.text) for ordinal, each in runner.histories.recorded()[:2]] == [
        (FIRST_ORDINAL + 2, "within"),
        (FIRST_ORDINAL + 3, "too"),
    ]
    assert runner.histories.kept[client_id].first == FIRST_ORDINAL + 2


async def test_a_history_whose_every_entry_aged_is_empty_and_the_agent_goes_on_with_it(runner):
    remembering_for_a_period(runner)
    client_id = taken_over_with(runner, aged(runner, 1, "aged"), aged(runner, 2, "also aged"))
    await restarted_in_the_call(runner)

    told = await first_view_turn(runner)
    await runner.histories.until_written(lambda: runner.histories.kept[client_id].first == FIRST_ORDINAL + 2)

    assert told == ([], True)
    assert [each.text for each in runner.histories.kept[client_id].entries if hasattr(each, "text")] == []


@pytest.mark.parametrize(
    "memory",
    [pytest.param(MemoryTarget(keep_days=math.inf), id="keep_days is inf"), pytest.param(None, id="no memory is set")],
)
async def test_a_history_is_cut_by_no_age_without_a_finite_period_of_a_memory(runner, memory):
    """CONFIG-33, CONFIG-34."""
    if memory is not None:
        runner.remember_in(ScriptedStore(), memory)
    taken_over_with(runner, aged(runner, 1, "aged"), fresh(runner, 2, "within"))
    await restarted_in_the_call(runner)

    told, _ = await first_view_turn(runner)
    assert told == ["aged", "within"]
