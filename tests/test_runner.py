"""The runner over several loops: what a loop that ends cancelled means, and what stays as it is."""

from __future__ import annotations

import asyncio
from functools import partial
from typing import TYPE_CHECKING, NoReturn

import pytest

from personas.failures import leaves_of
from personas.ownership import taken_over
from personas.task_record import UnrequestedCancellationError
from tests.support.call import PLACE_ID
from tests.support.openers import opener_cancelled_once
from tests.support.ownership import AllAgentsOwned
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import SECOND_AGENT, active
from tests.support.voice import ended_by

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from personas.ownership import ServeAgent

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

SECOND_SUBJECT = "ada-subject"


async def test_a_loop_cancelled_by_nobody_ends_the_runner_loud_and_adds_no_other_leaf(runner):
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT)
    runner.open_session = opener_cancelled_once(inner=runner.real_session)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    runner.app.stand(SECOND_SUBJECT, active(PLACE_ID))

    runner.start()
    ended = await ended_by(runner.task)

    assert isinstance(ended, ExceptionGroup)
    (leaf,) = leaves_of(ended)
    assert isinstance(leaf, UnrequestedCancellationError)
    assert isinstance(leaf.__cause__, asyncio.CancelledError)


async def test_a_runner_cancelled_with_several_loops_running_ends_cancelled_and_adds_no_defect(runner):
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    runner.app.stand(SECOND_SUBJECT, active(PLACE_ID))
    runner.start()
    await runner.app.until_window_read(PLACE_ID, 1)
    await runner.app.until_standing_read(2)

    runner.task.cancel()

    assert isinstance(await ended_by(runner.task), asyncio.CancelledError)


class ServedAgain(AllAgentsOwned):
    """Serves its one agent, loses him once ``lost`` is set and serves him again, as a pod that got him back does."""

    def __init__(self, lost: asyncio.Event, histories) -> None:
        super().__init__(histories)
        self._lost = lost

    async def serve(
        self, client_ids: Sequence[str], serve_agent: ServeAgent, contending: Callable[[], None]
    ) -> NoReturn:
        contending()
        (client_id,) = client_ids
        first = asyncio.create_task(serve_agent(await taken_over(self.histories, client_id)))
        await self._lost.wait()
        first.cancel()
        await asyncio.wait({first})
        await serve_agent(await taken_over(self.histories, client_id))


async def test_an_agent_served_again_by_the_same_pod_asks_for_tokens_of_his_own_anew(runner):
    """TURNS-190."""
    lost = asyncio.Event()
    runner.ownership = partial(ServedAgain, lost)
    scope = runner.config.apps[0].scope
    runner.start()
    await runner.app.until_standing_read(1)
    (first,) = runner.realm.issued_for[scope]

    lost.set()
    await runner.app.until_standing_read(2)

    (_, second) = runner.realm.issued_for[scope]
    assert second != first
    assert second in runner.app.presented
