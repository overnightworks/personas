"""The whole runner, the spoken turn against the real store: what it keeps and the lookup it is handed."""

from __future__ import annotations

from dataclasses import replace

import pytest
from agents.backend.fake_gateway import completion
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL
from agents.tools import ToolEffect

from personas.failures import STORE_TIMEOUT_CODE
from personas.memory import PostgresLineStore
from personas.recall import RECALL_TOOL
from personas.reporting import Event
from tests.support.app_driving import settled
from tests.support.call import ADDRESSED, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.gateway import Gateway
from tests.support.hopin import SAY_TOOL
from tests.support.postgres import kept_lines, table_locked
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

ANSWER = "Here I am."
BOUND_SECONDS = 0.5


async def test_a_line_heard_in_a_voice_place_is_kept_once_with_the_sentence_he_spoke_in_answer(
    runner, postgres_histories, database
):
    runner.histories = postgres_histories
    store = PostgresLineStore(database)
    runner.remember_in(store)
    runner.give_voice()
    runner.gateway = Gateway(completion(ANSWER), completion("[silent]"))
    await restarted_in_the_call(runner)
    expected_lines = [
        (1, ADDRESSED, False, True),
        (2, ANSWER, True, True),
        (3, "Nothing for him in this one.", False, False),
    ]
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)
    say_in_the_call(runner, "Nothing for him in this one.")
    await runner.histories.until_written(lambda: len(kept_lines(database, "seq")) == len(expected_lines))
    await settled(runner.app)
    await store.close()

    assert kept_lines(database, "seq", "text", "own", "spoken") == expected_lines


async def test_a_write_cut_as_a_timeout_lets_the_turn_speak_and_is_logged_once(runner, database):
    bounded = replace(database, write_seconds=BOUND_SECONDS)
    store = PostgresLineStore(bounded)
    runner.remember_in(store)
    runner.give_voice()
    runner.gateway = Gateway(completion(ANSWER))
    runner.app.stand(SUBJECT, active(PLACE_ID))
    try:
        with table_locked(database, "kept_entries"):
            runner.start()
            await runner.app.until_window_read(PLACE_ID)
            say_in_the_call(runner, ADDRESSED, spoken=True)
            await runner.app.spoken_count(1)
    finally:
        await store.close()

    assert runner.app.spoken == [(SUBJECT, PLACE_ID, ANSWER)]
    assert runner.reports.reported().count((Event.STORE_FAILED, STORE_TIMEOUT_CODE)) == 1


async def test_a_spoken_turn_with_a_memory_is_handed_the_lookup_first_declared_read_only_before_the_apps_tools(
    runner, database
):
    store = PostgresLineStore(database)
    runner.remember_in(store)
    runner.give_voice()
    runner.gateway = Gateway(completion(ANSWER))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)
    await store.close()

    (handed,) = runner.handed
    assert runner.gateway.offered_tools(speaking=True) == [
        RECALL_TOOL,
        SAY_TOOL,
        CONTINUE_SPEAKING_TOOL,
        STOP_SPEAKING_TOOL,
    ]
    assert (handed[0].declaration.name, handed[0].declaration.effect) == (RECALL_TOOL, ToolEffect.READ_ONLY)
