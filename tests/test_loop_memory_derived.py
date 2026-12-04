"""The whole runner against a real Postgres: each row a model request yields names the people whose words or views the
request held, or is unknown, never a smaller set."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import STOP_SPEAKING_TOOL

from personas.recall import RECALL_TOOL
from tests.support.call import ADDRESSED, PERSON, PLACE_ID, restarted_in_the_call
from tests.support.fakes import memory_target
from tests.support.gateway import Gateway, say
from tests.support.postgres import kept_record, people_by_subject
from tests.support.standings import Subjects
from tests.support.voice import HOLD_ID, SAID, TWO_SENTENCES, a_voice_call, deciding

if TYPE_CHECKING:
    from personas.config import DatabaseTarget

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

ONE_HOUR_SECONDS = 3600.0


def derived_of(database: DatabaseTarget, kind: str) -> list[object]:
    """The ``derived_from`` of each row of the record of one kind, in the order kept."""
    return [derived for row_kind, derived in kept_record(database, "kind, derived_from") if row_kind == kind]


async def kept_rows(histories, database: DatabaseTarget, kind: str, count: int) -> list[object]:
    """The ``derived_from`` of the ``count`` rows of ``kind`` once they are in the record."""
    await histories.until_written(lambda: len(derived_of(database, kind)) >= count)
    return derived_of(database, kind)


async def test_a_call_made_after_a_stamped_line_is_kept_with_the_people_the_line_names(
    runner, postgres_histories, lines, database
):
    runner.histories = postgres_histories
    runner.app.serves_parties = True
    runner.remember_in(lines, memory_target())
    people = Subjects()
    runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(runner)

    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.stamps())
    await runner.reports.until_a_turn_completed()

    (derived,) = await kept_rows(postgres_histories, database, "act", 1)
    ids = people_by_subject(database)
    assert sorted(derived) == sorted(ids[each] for each in people.all())


async def test_a_call_made_after_a_line_that_names_no_party_is_kept_as_unknown_and_never_as_nobody(
    runner, postgres_histories, lines, database
):
    runner.histories = postgres_histories
    runner.remember_in(lines, memory_target())
    runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(runner)

    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await runner.reports.until_a_turn_completed()

    assert await kept_rows(postgres_histories, database, "act", 1) == [None]


async def test_each_sentence_of_a_spoken_turn_is_kept_with_the_people_its_request_held(
    runner, postgres_histories, lines, database
):
    runner.histories = postgres_histories
    runner.app.serves_parties = True
    runner.remember_in(lines, memory_target())
    people = Subjects()
    await a_voice_call(runner, completion(TWO_SENTENCES))

    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True, **people.stamps())

    first, second = await kept_rows(postgres_histories, database, "speech", 2)
    expected = sorted(people_by_subject(database)[each] for each in people.all())
    assert (sorted(first), sorted(second)) == (expected, expected)


async def test_a_lookup_is_kept_with_the_people_its_request_held(runner, postgres_histories, lines, database):
    runner.histories = postgres_histories
    runner.app.serves_parties = True
    runner.remember_in(lines, memory_target())
    people = Subjects()
    runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": secrets.token_hex(4)})), completion("done")
    )
    await restarted_in_the_call(runner)

    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.stamps())

    (derived,) = await kept_rows(postgres_histories, database, "lookup", 1)
    assert sorted(derived) == sorted(people_by_subject(database)[each] for each in people.all())


async def test_a_hold_decision_of_his_is_kept_as_unknown_when_the_talk_over_it_names_no_party(
    runner, postgres_histories, lines, database
):
    runner.histories = postgres_histories
    runner.remember_in(lines, memory_target())
    await a_voice_call(runner, deciding(STOP_SPEAKING_TOOL), completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept_rows(postgres_histories, database, "hold_decision", 1) == [None]


async def test_a_call_after_a_lookup_showed_a_line_with_no_party_is_unknown_and_the_lookup_before_it_is_not(
    runner, postgres_histories, lines, database
):
    runner.histories = postgres_histories
    runner.app.serves_parties = True
    runner.remember_in(lines, memory_target())
    earlier, now = Subjects(), Subjects()
    word = secrets.token_hex(4)
    runner.app.speak(PLACE_ID, PERSON, "Ada", f"Before you came {word}", **earlier.stamps())
    runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": word})),
        tool_round(say(secrets.token_hex(4))),
        completion("done"),
    )
    await restarted_in_the_call(runner)
    runner.clock.time += ONE_HOUR_SECONDS

    runner.app.speak(PLACE_ID, PERSON, "Bo", ADDRESSED, **now.stamps())
    await runner.reports.until_a_turn_completed()

    ids = people_by_subject(database)
    (lookup,) = await kept_rows(postgres_histories, database, "lookup", 1)
    (act,) = await kept_rows(postgres_histories, database, "act", 1)
    assert sorted(lookup) == sorted(ids[each] for each in now.all())
    assert act is None
