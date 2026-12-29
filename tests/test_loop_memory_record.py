"""The whole runner against a real Postgres: a turn finds by their words the entries his history's cut left in the
record."""

from __future__ import annotations

import secrets
from datetime import timedelta
from functools import partial
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import STOP_SPEAKING_TOOL, PartyKind

from personas.entries import HoldDecisionSent, LookupMade, Visit
from personas.failures import STORE_UNREACHABLE_CODE, StoreUnavailableError
from personas.history_store import PostgresHistoryStore
from personas.recall import RECALL_TOOL
from personas.remembering import Recollection
from personas.reporting import Event
from tests.support.app_driving import settled, shows, waits
from tests.support.call import ADDRESSED, CALL_PLACE, PERSON, PLACE_ID, a_turn, restarted_in_the_call, say_in_the_call
from tests.support.fakes import WALL_START, memory_target
from tests.support.gateway import Gateway, say
from tests.support.history import TABLE, bounded_history, serving, url_of
from tests.support.memory_search import a_read_in
from tests.support.postgres import (
    PARTY_COLUMNS,
    answered_turn_rows,
    kept_lines,
    kept_record,
    named_by_id,
    people_by_subject,
)
from tests.support.skills import skilled
from tests.support.songmaker import a_song
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import Subjects, line, party
from tests.support.stores import store_over
from tests.support.told import read_result
from tests.support.voice import HOLD_ID, SAID, TWO_SENTENCES, a_voice_call, continuing, deciding

if TYPE_CHECKING:
    from personas.entries import WindowRead
    from personas.memory import PostgresLineStore
    from personas.recall import EntrySearch, Hit

pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

ONE_HOUR_SECONDS = 3600.0


async def test_a_turn_finds_by_their_words_a_view_revision_and_a_call_the_cut_dropped_from_his_history(
    recording_runner, postgres_histories
):
    """TURNS-39, TURNS-40."""
    recording_runner.config = bounded_history(recording_runner.config, 1)
    call_word = secrets.token_hex(4)
    recording_runner.app.stand(SUBJECT, serving())
    view_word = waits(recording_runner.app, 1)["hand"]
    recalling = [tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": word}) for word in (view_word, call_word)]
    recording_runner.gateway = Gateway(
        tool_round(say(call_word, TABLE.id)), completion("done"), tool_round(*recalling), completion("done")
    )
    recording_runner.start()
    await recording_runner.gateway.until_turns(1, why="view")
    await recording_runner.reports.until_a_turn_completed()
    await shows(recording_runner.app, 2, {"hand": secrets.token_hex(4)}, awaits_you=True)
    await recording_runner.gateway.until_requested(4)

    by_view_word, by_call_word = (read_result(each)["entries"] for each in recording_runner.gateway.tool_results(4))
    (view,) = by_view_word
    (call,) = (each for each in by_call_word if each["entry"] == "act")
    assert (view["entry"], view["app"], view["revision"], view["state"]) == (
        "view",
        url_of(recording_runner, 0),
        1,
        {"hand": view_word},
    )
    assert (call["tool"], call["arguments"]["text"]) == ("say", call_word)


async def test_a_line_said_before_his_read_began_is_kept_without_an_ordinal_and_his_next_turn_finds_it_by_its_words(
    recording_runner, postgres_histories, database, store
):
    """TURNS-39, TURNS-88."""
    word = secrets.token_hex(4)
    say_in_the_call(recording_runner, f"Before you came {word}")
    recording_runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": word})), completion("done")
    )
    await restarted_in_the_call(recording_runner)
    await store.until_kept(f"Before you came {word}")
    recording_runner.clock.time += ONE_HOUR_SECONDS

    await a_turn(recording_runner, 1)
    await recording_runner.gateway.until_requested(2)

    (result,) = recording_runner.gateway.tool_results(2)
    assert [each["text"] for each in read_result(str(result))["entries"]] == [f"Before you came {word}"]
    assert [(ordinal, "Before you came" in text) for text, ordinal in kept_lines(database, "text", "ordinal")] == [
        (None, True),
        (0, False),
    ]


async def test_a_turn_finds_a_persons_lines_of_a_day_by_person_and_day_where_the_questions_words_find_none(
    recording_runner, store
):
    """TURNS-39, TURNS-215, TURNS-216."""
    yesterday = WALL_START - timedelta(days=1)
    asked_day = yesterday.date().isoformat()
    lines = [
        (WALL_START - timedelta(days=2), line(1, "Older from Anna", name="Anna Schmidt")),
        (yesterday, line(2, "The train was late", name="Anna Schmidt")),
        (yesterday, line(3, "Mine was on time", name="Bo")),
        (yesterday, line(4, "I walked", name="Johanna")),
    ]
    visit = Visit(url_of(recording_runner, 0), CALL_PLACE, "earlier")
    for read_at, said in lines:
        await store.keep(a_read_in(visit, said, client_id=recording_runner.agent.client_id, start=read_at))
    by_words = tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": "what did Anna say yesterday"})
    by_person = tool_call(
        secrets.token_hex(4), RECALL_TOOL, {"text": "", "person": "anna", "since": asked_day, "until": asked_day}
    )
    recording_runner.gateway = Gateway(tool_round(by_words, by_person), completion("done"))
    await restarted_in_the_call(recording_runner)

    await a_turn(recording_runner, 1)
    await recording_runner.gateway.until_requested(2)

    none_by_words, found = (read_result(each)["entries"] for each in recording_runner.gateway.tool_results(2))
    assert none_by_words == []
    assert [(each["name"], each["text"]) for each in found] == [("Anna Schmidt", "The train was late")]


async def test_a_lookup_is_kept_with_the_ids_of_the_record_rows_its_result_showed(
    recording_runner, postgres_histories, database, store
):
    """TURNS-136."""
    word = secrets.token_hex(4)
    say_in_the_call(recording_runner, f"Before you came {word}")
    recording_runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": word})), completion("done")
    )
    await restarted_in_the_call(recording_runner)
    await store.until_kept(f"Before you came {word}")
    recording_runner.clock.time += ONE_HOUR_SECONDS
    await a_turn(recording_runner, 1)
    await postgres_histories.until_written(
        lambda: any(isinstance(each, LookupMade) for _, each in postgres_histories.untold())
    )

    rows = kept_record(database, "id", "kind", "entry")
    (line_id,) = [row_id for row_id, kind, entry in rows if kind == "line" and word in entry["text"]]
    (lookup,) = [entry for _, kind, entry in rows if kind == "lookup"]
    assert (lookup["text"], lookup["hits"], lookup["refusal"]) == (word, [line_id], None)


async def test_a_hold_decision_of_his_is_kept_in_the_record_with_no_ordinal_and_the_apps_answer(
    recording_runner, postgres_histories, database
):
    """TURNS-133."""
    await a_voice_call(recording_runner, deciding(STOP_SPEAKING_TOOL), completion(TWO_SENTENCES))
    recording_runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await postgres_histories.until_written(
        lambda: any(isinstance(each, HoldDecisionSent) for _, each in postgres_histories.untold())
    )

    ((ordinal, own, decision),) = [
        (ordinal, own, entry)
        for kind, ordinal, own, entry in kept_record(database, "kind", "ordinal", "own", "entry")
        if kind == "hold_decision"
    ]
    assert (ordinal, own) == (None, True)
    assert (decision["hold_id"], decision["ending"], decision["outcome"]) == (HOLD_ID, "stopped", "decided")


async def a_call_of_his_app(runner) -> None:
    runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"))
    await restarted_in_the_call(runner)
    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)


async def a_sentence_the_sender_sends(runner) -> None:
    await a_voice_call(runner, completion(TWO_SENTENCES))
    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, spoken=True)


async def a_stop_of_his(runner) -> None:
    await a_voice_call(runner, deciding(STOP_SPEAKING_TOOL), completion(TWO_SENTENCES))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)


async def a_line_before_going_on(runner) -> None:
    await a_voice_call(runner, continuing({"line": "One moment."}), completion(TWO_SENTENCES))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)


async def an_answer_instead_of_the_hold(runner) -> None:
    await a_voice_call(runner, completion("I hear you."), completion(TWO_SENTENCES))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)


async def a_stop_the_runner_makes(runner) -> None:
    await a_voice_call(runner, completion("[silent]"))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)


async def a_turn_stated(runner) -> None:
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    await a_turn(runner, 1)


async def a_lookup_he_makes(runner) -> None:
    runner.gateway = Gateway(
        tool_round(tool_call(secrets.token_hex(4), RECALL_TOOL, {"text": "fox"})), completion("done")
    )
    await restarted_in_the_call(runner)
    runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)


OWN_ACTS = pytest.mark.parametrize(
    ("arrange", "kinds"),
    [
        pytest.param(a_call_of_his_app, ("act",), id="a call to his own app"),
        pytest.param(a_sentence_the_sender_sends, ("speech",), id="a sentence the sender sends"),
        pytest.param(a_stop_of_his, ("hold_decision",), id="his stop of a hold"),
        pytest.param(a_line_before_going_on, ("hold_decision", "speech"), id="a line said before going on"),
        pytest.param(an_answer_instead_of_the_hold, ("speech",), id="an answer instead of the hold"),
        pytest.param(a_stop_the_runner_makes, ("hold_decision",), id="the stop the runner makes"),
        pytest.param(a_turn_stated, ("turn_state",), id="a turn state"),
        pytest.param(a_lookup_he_makes, ("lookup",), id="a lookup"),
    ],
)


def his_circle(people: Subjects):
    """What the window serves as present: Ada, Bo and him, whom the realm grants as the agent account."""
    return (party(people.ada), party(people.bo), party(SUBJECT, PartyKind.AGENT))


async def kept_stamps(histories, database, kind: str) -> list[tuple[object, ...]]:
    """The stamp columns of each row of ``kind``, once one is in the record."""
    await histories.until_written(lambda: any(row[0] == kind for row in kept_record(database, "kind")))
    return [row[1:] for row in kept_record(database, "kind", *PARTY_COLUMNS) if row[0] == kind]


@OWN_ACTS
@pytest.mark.parametrize("serves_parties", [True])
@pytest.mark.parametrize("window_serves_circle", [True, False], ids=["a circle served", "no circle served"])
async def test_every_act_of_his_is_kept_with_him_as_speaker_and_origin_and_the_circle_the_place_served_if_any(
    recording_runner, postgres_histories, database, arrange, kinds, window_serves_circle
):
    """TURNS-151, TURNS-152, TURNS-209."""
    circle = his_circle(Subjects())
    if window_serves_circle:
        recording_runner.app.present[PLACE_ID] = circle

    await arrange(recording_runner)

    for kind in kinds:
        stamps = await kept_stamps(postgres_histories, database, kind)
        (him,) = named_by_id(database, circle[-1:])
        served = named_by_id(database, circle) if window_serves_circle else None
        assert stamps
        assert all(stamp == (him, served, served, him) for stamp in stamps)


@pytest.mark.parametrize("serves_parties", [True])
async def test_a_call_to_another_app_is_kept_with_him_and_the_circle_of_the_place_it_was_made_in(
    songmaker, recording_runner, postgres_histories, database
):
    """TURNS-151."""
    skilled(recording_runner, songmaker)
    circle = his_circle(Subjects())
    recording_runner.app.present[PLACE_ID] = circle
    recording_runner.gateway = Gateway(tool_round(a_song("model-song")), completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED)

    stamps = await kept_stamps(postgres_histories, database, "act")
    (him,), everyone = named_by_id(database, circle[-1:]), named_by_id(database, circle)
    assert stamps == [(him, everyone, everyone, him)]


@pytest.mark.parametrize("serves_parties", [True])
@pytest.mark.parametrize("window_serves_circle", [True, False], ids=["a circle served", "no circle served"])
async def test_an_answered_turn_is_kept_with_the_circle_the_place_served_without_him_and_no_account_in_its_json(
    recording_runner, postgres_histories, database, window_serves_circle
):
    circle = his_circle(Subjects())
    if window_serves_circle:
        recording_runner.app.present[PLACE_ID] = circle
    recording_runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(recording_runner)

    await a_turn(recording_runner, 1)
    await recording_runner.reports.until_a_turn_completed()
    await postgres_histories.until_written(lambda: bool(answered_turn_rows(database, "ordinal")))

    ((listeners, stored),) = answered_turn_rows(database, "listeners", "turn")
    assert listeners == (named_by_id(database, circle[:-1]) if window_serves_circle else None)
    assert not any(account in str(stored) for account in (SUBJECT, *people_by_subject(database)))


async def said_in_the_call_and_taken(app, **stamps) -> None:
    """A stamped line said in the call, read by the loop and kept."""
    reads = app.window_reads(PLACE_ID)
    app.speak(PLACE_ID, PERSON, "Ada", "Hello", **stamps)
    await app.until_window_read(PLACE_ID, reads + 1)
    await settled(app)


@pytest.mark.parametrize("serves_parties", [True], ids=["parties served"])
async def test_as_an_agent_account_every_kept_line_names_who_spoke_received_and_was_present_by_people_id(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    await restarted_in_the_call(recording_runner)

    await said_in_the_call_and_taken(recording_runner.app, **people.stamps())

    ids = people_by_subject(database)
    ada, bo, cy = (ids[each] for each in people.all())
    person, agent = (lambda who: {"people_id": who, "kind": "person"}), {"people_id": bo, "kind": "agent"}
    assert kept_lines(database, *PARTY_COLUMNS) == [
        (person(ada), [person(ada), person(bo)], [person(ada), person(bo), person(cy)], agent)
    ]


async def test_as_a_caller_the_app_serves_no_party_its_lines_carry_null_columns_and_no_account_it_named_is_kept(
    recording_runner, postgres_histories, database
):
    await restarted_in_the_call(recording_runner)

    await said_in_the_call_and_taken(recording_runner.app, **Subjects().stamps())
    await kept_stamps(postgres_histories, database, "turn_state")

    assert kept_lines(database, *PARTY_COLUMNS) == [(None, None, None, None)]
    assert set(people_by_subject(database)) == {SUBJECT}


@pytest.mark.parametrize("serves_parties", [True], ids=["parties served"])
async def test_a_view_row_is_present_where_the_window_was_united_with_those_the_view_reached(
    recording_runner, postgres_histories, database
):
    people = Subjects()
    recording_runner.app.stand(SUBJECT, serving())
    recording_runner.app.present[TABLE.id] = (party(people.ada), party(people.cy))
    recording_runner.gateway = Gateway(completion("done"))
    recording_runner.start()
    recording_runner.app.show_view(
        TABLE.id, 1, waits(recording_runner.app, 1), audience=(party(people.ada), party(people.bo))
    )
    await recording_runner.gateway.until_turns(1, why="view")
    await recording_runner.reports.until_a_turn_completed()

    ids = people_by_subject(database)
    ((audience, present),) = [
        (each[1], each[2]) for each in kept_record(database, "kind", "audience", "present") if each[0] == "view"
    ]
    assert [each["people_id"] for each in audience] == [ids[people.ada], ids[people.bo]]
    assert [each["people_id"] for each in present] == [ids[people.ada], ids[people.cy], ids[people.bo]]


@pytest.mark.parametrize("serves_parties", [False, True], ids=["no party served", "parties served"])
async def test_the_model_is_told_the_line_as_it_is_told_without_any_party_and_no_account(recording_runner):
    recording_runner.gateway = Gateway(completion("done"))
    people = Subjects()
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **people.stamps())
    await recording_runner.gateway.until_requested(1)

    (opening,) = recording_runner.gateway.turns()
    (told,) = opening.told_own("line")
    assert {key: told[key] for key in ("name", "kind", "text", "own", "spoken", "seq")} == {
        "name": "Ada",
        "kind": "message",
        "text": ADDRESSED,
        "own": False,
        "spoken": False,
        "seq": 1,
    }
    assert set(told) == {"entry", "app", "place", "at", "name", "kind", "text", "own", "spoken", "seq"}
    assert not any(each in repr(opening.messages) for each in people.all())


@pytest.mark.parametrize("serves_parties", [True], ids=["parties served"])
@pytest.mark.parametrize(
    ("unsound", "ended"),
    [
        (False, lambda reports: reports.until_a_turn_completed()),
        (True, lambda reports: reports.until(Event.SUSPENDED)),
    ],
    ids=["sound parties: the turn completes", "parties that break the rules: the client refuses with a code"],
)
async def test_no_account_reaches_a_log_line_in_a_stamped_run_of_a_turn_and_a_keep(
    recording_runner, entry_log, unsound, ended
):
    recording_runner.app.serves_unsound_parties = unsound
    people = Subjects()
    stamps = people.stamps() | ({"audience": (party(people.bo),)} if unsound else {})
    recording_runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(recording_runner)

    recording_runner.app.speak(PLACE_ID, PERSON, "Ada", ADDRESSED, **stamps)
    await ended(recording_runner.reports)

    logged = entry_log.text()
    assert not any(each in logged for each in people.all())


@pytest.mark.parametrize("serves_parties", [True])
async def test_no_account_of_the_circle_reaches_a_prompt_or_a_log_line_through_the_acts_of_his(
    recording_runner, entry_log
):
    people = Subjects()
    circle = his_circle(people)
    recording_runner.app.present[PLACE_ID] = circle
    recording_runner.gateway = Gateway(tool_round(say(secrets.token_hex(4))), completion("done"), completion("again"))
    await restarted_in_the_call(recording_runner)

    await a_turn(recording_runner, 1)
    await recording_runner.reports.until_a_turn_completed()
    await a_turn(recording_runner, 3)

    prompts = " ".join(repr(each.messages) for each in recording_runner.gateway.turns())
    logged = entry_log.text()
    assert not any(each in prompts for each in (*people.all(), SUBJECT))
    assert not any(each in logged for each in people.all())


async def test_each_statement_a_turn_stated_is_kept_once_as_a_turn_state_and_listed_by_its_kind(
    recording_runner, postgres_histories, database
):
    """TURNS-109."""
    recording_runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(recording_runner)

    await a_turn(recording_runner, 1)
    await recording_runner.reports.until_a_turn_completed()
    await postgres_histories.until_written(
        lambda: len([row for row in kept_record(database, "kind") if row == ("turn_state",)]) >= 2
    )

    rows = sorted(kept_record(database, "kind", "untold_seq", "ordinal"))
    assert [(kind, seq, ordinal) for kind, seq, ordinal in rows if kind == "turn_state"] == [
        ("turn_state", 0, None),
        ("turn_state", 1, None),
    ]
    async with store_over(database, partial(PostgresHistoryStore, keeping_record=True)) as store:
        kept = await store.kept_records(None)
    assert [(each.kind, each.entries) for each in kept if each.kind == "turn_state"] == [("turn_state", 2)]


class FailingFirstKeep:
    """The store of the lines, which fails its first keep as an outage does, then keeps as the real one does."""

    def __init__(self, store: PostgresLineStore) -> None:
        self._store = store
        self.failed = False

    async def keep(self, read: WindowRead) -> None:
        if not self.failed:
            self.failed = True
            raise StoreUnavailableError(STORE_UNREACHABLE_CODE)
        await self._store.keep(read)

    async def search(self, search: EntrySearch) -> tuple[Hit, ...]:
        return await self._store.search(search)


async def test_a_keep_that_fails_once_leaves_each_untold_line_once_in_the_memory_listing(
    recording_runner, postgres_histories, store
):
    """Each line is kept once."""
    recording_runner.memory = Recollection.of(FailingFirstKeep(store), memory_target())
    postgres_histories.may_write.clear()
    await restarted_in_the_call(recording_runner)

    await said_in_the_call_and_taken(recording_runner.app, **Subjects().stamps())
    await said_in_the_call_and_taken(recording_runner.app, **Subjects().stamps())
    postgres_histories.may_write.set()
    await postgres_histories.until_written(lambda: len(postgres_histories.entries()) == 2)

    (visit,) = await store.kept_visits(None)
    assert visit.lines == 2
