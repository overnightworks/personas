from __future__ import annotations

import anyio
import pytest

from personas.holds import HoldInbox
from personas.speech import Held, HoldKey, Telling
from tests.support.standings import GENERATION, NO_PLACE

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

HOLD_ID = "hold-1"


def _standing(hold_id: str) -> Held:
    return Held(hold_id, GENERATION, (), record_gone=False, place=NO_PLACE, telling=Telling.NOT_TOLD)


@pytest.mark.parametrize(
    ("decided_id", "standing_id"),
    [pytest.param(HOLD_ID, None, id="the standing hold"), pytest.param("hold-0", HOLD_ID, id="an older hold")],
)
def test_only_a_decision_of_the_standing_hold_ends_it(decided_id, standing_id):
    inbox = HoldInbox(_standing(HOLD_ID))

    inbox.decided(HoldKey(GENERATION, decided_id))

    assert (None if inbox.hold is None else inbox.hold.id) == standing_id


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
