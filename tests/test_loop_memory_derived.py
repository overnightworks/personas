"""The whole runner against a real Postgres: each row a model request yields names the people whose words or views the
request held, or is unknown, never a smaller set."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL, PartyKind

from personas.entries import ActDone, SkillRead, Stamp, ToolsLoaded
from personas.recall import RECALL_TOOL
from tests.support.call import ADDRESSED, PERSON, PLACE_ID, restarted_in_the_call
from tests.support.gateway import Gateway, loading, reading, say
from tests.support.history import url_of
from tests.support.postgres import kept_record, people_by_subject
from tests.support.skills import HOPIN, SONGMAKER, Shelf, a_skill_file, skilled
from tests.support.songmaker import a_song, songmaker_url
from tests.support.standings import AGENT, Subjects, party
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.voice import HOLD_ID, SAID, TWO_SENTENCES, a_voice_call, continuing, deciding, holding_sentence_ends

if TYPE_CHECKING:
    from collections.abc import Iterable

    from personas.config import DatabaseTarget
    from personas.entries import Entry

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

ONE_HOUR_SECONDS = 3600.0
SAID_ALOUD = "A sentence of his."


def derived_of(database: DatabaseTarget, kind: str, app: str | None = None) -> list[object]:
    """The ``derived_from`` of each row of the record of one kind (of one app, if named), in the order kept."""
    rows = kept_record(database, "kind", "app", "derived_from")
    return [derived for row_kind, row_app, derived in rows if row_kind == kind and app in (None, row_app)]


async def kept_rows(histories, database: DatabaseTarget, kind: str, count: int, app: str | None = None) -> list[object]:
    """The ``derived_from`` of the first ``count`` rows of ``kind`` once they are in the record; a turn that goes on
    keeping rows after them leaves these unchanged."""
    await histories.until_written(lambda: len(derived_of(database, kind, app)) >= count)
    return derived_of(database, kind, app)[:count]


async def history_entries[Told: (ActDone, SkillRead, ToolsLoaded)](histories, kind: type[Told], app: str) -> list[Told]:
    """The entries of ``kind`` of ``app`` in his history, as the store loads them, once one is there."""

    def of_the_kind(entries: Iterable[Entry]) -> list[Told]:
        return [each for each in entries if isinstance(each, kind) and each.app == app]

    await histories.until_written(lambda: bool(of_the_kind(histories.entries())))
    return of_the_kind((await histories.postgres.load(AGENT)).entries)


async def history_accounts[Told: (ActDone, SkillRead, ToolsLoaded)](
    histories, kind: type[Told], app: str
) -> list[list[str]]:
    """The subjects the ``derived_from`` of each entry of ``kind`` of ``app`` in his history names, sorted."""
    entries = await history_entries(histories, kind, app)
    return [sorted(account.sub for account in each.derived_from or ()) for each in entries]


def people_of(database: DatabaseTarget, subjects: Iterable[str]) -> list[int]:
    """The ids the accounts of these subjects have in the record, sorted."""
    ids = people_by_subject(database)
    return sorted(ids[each] for each in subjects)


def sorted_or_unknown(rows: list[object]) -> list[object]:
    """The people of each row in a fixed order, a row of unknown people as it is."""
    return [None if each is None else sorted(each) for each in rows]


@pytest.fixture
def serves_parties() -> bool:
    """Every test of this module reads the record of an app that serves parties."""
    return True


async def test_a_call_made_after_a_stamped_line_is_kept_with_the_people_the_line_names(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    recording_runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.said_over())
    await recording_runner.reports.until_a_turn_completed()

    (derived,) = await kept_rows(postgres_histories, database, "act", 1)
    ids = people_by_subject(database)
    assert sorted(derived) == sorted(ids[each] for each in people.all())


async def test_a_call_made_after_a_line_that_names_no_party_is_kept_as_unknown_and_never_as_nobody(
    recording_runner, postgres_histories, database
):
    recording_runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)
    await recording_runner.reports.until_a_turn_completed()

    assert await kept_rows(postgres_histories, database, "act", 1) == [None]


async def test_a_call_made_after_a_line_an_agent_spoke_is_kept_as_unknown_though_its_stamp_is_complete(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    agent = party(people.bo, PartyKind.AGENT)
    recording_runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(
        PLACE_ID,
        PERSON,
        "Bo",
        ADDRESSED,
        by=agent,
        audience=(agent, party(people.ada)),
        present=(agent, party(people.ada)),
    )
    await recording_runner.reports.until_a_turn_completed()

    assert await kept_rows(postgres_histories, database, "act", 1) == [None]


async def test_a_request_made_after_a_sentence_of_his_names_the_persons_of_its_stamp_and_of_its_own_request(
    recording_runner, postgres_histories, database
):
    people, seen_by_him = Subjects(), Subjects()
    him = party(SUBJECT, PartyKind.AGENT)
    recording_runner.app.present[PLACE_ID] = (party(people.ada), party(seen_by_him.ada), him)
    await a_voice_call(recording_runner, completion(SAID_ALOUD), deciding(STOP_SPEAKING_TOOL))
    holding_sentence_ends(recording_runner)
    recording_runner.app.partial_parties = people.said_over()
    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True, **people.said_over())
    await kept_rows(postgres_histories, database, "speech", 1)

    recording_runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    (decision,) = await kept_rows(postgres_histories, database, "hold_decision", 1)
    assert sorted(decision) == people_of(database, {*people.all(), seen_by_him.ada})


async def test_each_sentence_of_a_spoken_turn_is_kept_with_the_people_its_request_held(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    await a_voice_call(recording_runner, completion(TWO_SENTENCES))

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True, **people.said_over())

    first, second = await kept_rows(postgres_histories, database, "speech", 2)
    expected = sorted(people_by_subject(database)[each] for each in people.all())
    assert (sorted(first), sorted(second)) == (expected, expected)


async def test_a_lookup_is_kept_with_the_people_its_request_held(recording_runner, postgres_histories, database):
    people = Subjects()
    recording_runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": secrets.token_hex(4)})), completion("done")
    )
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.said_over())

    (derived,) = await kept_rows(postgres_histories, database, "lookup", 1)
    assert sorted(derived) == sorted(people_by_subject(database)[each] for each in people.all())


async def test_a_hold_decision_of_his_is_kept_as_unknown_when_the_talk_over_it_names_no_party(
    recording_runner, postgres_histories, database
):
    await a_voice_call(recording_runner, deciding(STOP_SPEAKING_TOOL), completion(TWO_SENTENCES))

    recording_runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept_rows(postgres_histories, database, "hold_decision", 1) == [None]


@pytest.mark.parametrize(
    "second_line_stamped",
    [
        pytest.param(True, id="every line shown names its people, so the call names them too"),
        pytest.param(False, id="one line shown names no party, so the call is unknown"),
    ],
)
async def test_a_call_after_a_lookup_is_kept_with_the_people_of_the_lines_it_showed_and_the_lookup_without_them(
    recording_runner, postgres_histories, database, store, second_line_stamped
):
    first, second, now = Subjects(), Subjects(), Subjects()
    word = secrets.token_hex(4)
    first_line, second_line = f"Before you came {word}", f"And then {word}"
    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", first_line, **first.said_over())
    recording_runner.app.speak(PLACE_ID, PERSON, "Cy", second_line, **second.said_over() if second_line_stamped else {})
    recording_runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": word})),
        tool_round(say(secrets.token_hex(4))),
        completion("done"),
    )
    await restarted_in_the_call(recording_runner)
    await store.until_kept(first_line)
    await store.until_kept(second_line)
    recording_runner.clock.time += ONE_HOUR_SECONDS

    recording_runner.app.speak(PLACE_ID, PERSON, "Bo", ADDRESSED, **now.said_over())
    await recording_runner.reports.until_a_turn_completed()

    (lookup,) = await kept_rows(postgres_histories, database, "lookup", 1)
    (act,) = await kept_rows(postgres_histories, database, "act", 1)
    everybody = people_of(database, {*first.all(), *second.all(), *now.all()}) if second_line_stamped else None
    assert sorted(lookup) == people_of(database, now.all())
    assert sorted_or_unknown([act]) == [everybody]


@pytest.mark.parametrize(
    "replies",
    [
        pytest.param(
            [tool_round(say(secrets.token_hex(4))), tool_round(say(secrets.token_hex(4))), completion("done")],
            id="a call of the app",
        ),
        pytest.param(
            [tool_round(a_song("model-song")), tool_round(say(secrets.token_hex(4))), completion("done")],
            id="a call of another app",
        ),
    ],
)
async def test_a_call_made_after_the_answer_of_a_relayed_call_is_unknown_and_the_relayed_call_is_not(
    songmaker, recording_runner, postgres_histories, database, replies
):
    skilled(recording_runner, songmaker)
    people = Subjects()
    recording_runner.gateway = Gateway(*replies)
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.said_over())
    await recording_runner.reports.until_a_turn_completed()

    rows = await kept_rows(postgres_histories, database, "act", 2)
    assert sorted_or_unknown(rows) == [people_of(database, people.all()), None]


async def test_a_sentence_spoken_after_the_answer_of_a_relayed_call_is_unknown_and_the_relayed_call_is_not(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    await a_voice_call(recording_runner, tool_round(say(secrets.token_hex(4))), completion(TWO_SENTENCES))

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True, **people.said_over())

    assert await kept_rows(postgres_histories, database, "speech", 2) == [None, None]
    assert sorted_or_unknown(derived_of(database, "act")) == [people_of(database, people.all())]


@pytest.mark.parametrize(
    ("call", "kind"),
    [
        pytest.param(reading(SONGMAKER), SkillRead, id="a skill read"),
        pytest.param(loading(SONGMAKER), ToolsLoaded, id="a load"),
    ],
)
async def test_a_skill_read_and_a_tool_load_are_kept_with_the_people_their_request_held(
    songmaker, recording_runner, postgres_histories, database, call, kind
):
    skilled(recording_runner, songmaker)
    people = Subjects()
    recording_runner.gateway = Gateway(tool_round(call), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.said_over())

    kept = await history_accounts(postgres_histories, kind, songmaker_url(recording_runner))
    assert kept == [sorted(people.all())]


@pytest.mark.parametrize(
    ("call", "kind"),
    [
        pytest.param(reading(SONGMAKER), SkillRead, id="a skill read"),
        pytest.param(loading(SONGMAKER), ToolsLoaded, id="a load"),
    ],
)
async def test_a_skill_read_and_a_tool_load_are_kept_in_the_history_with_him_and_the_circle_of_the_turns_place(
    songmaker, recording_runner, postgres_histories, database, call, kind
):
    """TURNS-151."""
    skilled(recording_runner, songmaker)
    people = Subjects()
    him = party(SUBJECT, PartyKind.AGENT)
    circle = [party(people.ada), party(people.bo), him]
    recording_runner.app.present[PLACE_ID] = tuple(circle)
    recording_runner.gateway = Gateway(tool_round(call), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)

    [kept] = await history_entries(postgres_histories, kind, songmaker_url(recording_runner))
    assert kept.stamp == Stamp(him, tuple(circle), tuple(circle), him)


async def test_a_turn_state_statement_and_the_skill_read_of_a_block_are_unknown_though_the_turn_call_names_people(
    recording_runner, postgres_histories, database
):
    recording_runner.app.shelf = Shelf({HOPIN: a_skill_file(HOPIN)})
    people = Subjects()
    recording_runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.said_over())
    await recording_runner.reports.until_a_turn_completed()

    states = await kept_rows(postgres_histories, database, "turn_state", 2)
    app = url_of(recording_runner, 0)

    blocks = await history_entries(postgres_histories, SkillRead, app)
    assert (sorted_or_unknown(derived_of(database, "act")), states) == (
        [people_of(database, people.all())],
        [None, None],
    )
    assert [each.derived_from for each in blocks] == [None]


@pytest.mark.parametrize(
    ("reply", "decisions", "sentences"),
    [
        pytest.param(deciding(CONTINUE_SPEAKING_TOOL), 1, 0, id="go on"),
        pytest.param(deciding(STOP_SPEAKING_TOOL), 1, 0, id="stop"),
        pytest.param(continuing({"line": "One moment."}), 1, 1, id="a short line first"),
        pytest.param(completion("I hear you."), 0, 1, id="an answer instead"),
    ],
)
async def test_a_hold_decision_and_the_sentence_of_it_are_kept_with_the_people_who_talked_over_him(
    recording_runner, postgres_histories, database, reply, decisions, sentences
):
    people = Subjects()
    await a_voice_call(recording_runner, reply, completion(TWO_SENTENCES))
    recording_runner.app.partial_parties = people.said_over()

    recording_runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    sentence_rows = await kept_rows(postgres_histories, database, "speech", sentences)
    decision_rows = await kept_rows(postgres_histories, database, "hold_decision", decisions)
    expected = [people_of(database, people.all())]
    assert sorted_or_unknown(decision_rows) == expected * decisions
    assert sorted_or_unknown(sentence_rows) == expected * sentences


async def test_a_hold_decision_of_the_round_beside_his_turn_is_kept_with_the_people_of_the_line_and_the_talk_over(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    await a_voice_call(recording_runner, deciding(STOP_SPEAKING_TOOL))
    resumed = recording_runner.gateway.pause_request(1, "Still ", "thinking.")
    recording_runner.app.partial_parties = people.said_over()
    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True, **people.said_over())
    await recording_runner.gateway.until_requested(1)

    recording_runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    (decision,) = await kept_rows(postgres_histories, database, "hold_decision", 1)
    resumed.release()
    assert sorted(decision) == people_of(database, people.all())
