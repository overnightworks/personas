from __future__ import annotations

import anyio
import pytest
from agents.floor import HoldEnding

from personas.holds import HoldInbox, TurnHold
from personas.speech import Held, Telling
from tests.support.standings import GENERATION, NO_PLACE

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

HOLD_ID = "hold-1"


def _standing(hold_id: str) -> Held:
    return Held(hold_id, GENERATION, (), record_gone=False, place=NO_PLACE, telling=Telling.NOT_TOLD)


@pytest.mark.parametrize(
    "standing", [pytest.param(None, id="none stands"), pytest.param(_standing("hold-2"), id="a newer hold stands")]
)
def test_after_a_decision_the_inbox_has_the_hold_the_record_has_standing(standing):
    inbox = HoldInbox(_standing(HOLD_ID))

    inbox.decided(standing)

    assert inbox.hold == standing


async def test_no_round_is_told_a_hold_once_his_answer_is_on_its_way():
    inbox = HoldInbox(_standing(HOLD_ID))
    inbox.answering()

    assert await inbox.next_hold() is None
    assert inbox.undecided is not None


async def test_calls_answered_waits_while_one_of_two_calls_is_still_on_its_way():
    inbox = HoldInbox(_standing(HOLD_ID))
    answered = False

    async def wait_for_answers() -> None:
        nonlocal answered
        await inbox.calls_answered()
        answered = True

    with anyio.fail_after(1):
        async with anyio.create_task_group() as tasks:
            with inbox.sending():
                with inbox.sending():
                    pass
                tasks.start_soon(wait_for_answers)
                await anyio.wait_all_tasks_blocked()
                assert not answered
            await anyio.wait_all_tasks_blocked()
            assert answered


@pytest.mark.parametrize("ending", [HoldEnding.STOPPED, HoldEnding.ANSWERED], ids=["a stop", "an answer instead"])
async def test_a_decision_the_app_answered_without_taking_leaves_the_hold_to_be_said_dropped(ending):
    hold = TurnHold(_standing(HOLD_ID), None)

    await hold.on_its_way(ending, anyio.lowlevel.checkpoint())

    assert hold.dropped()
