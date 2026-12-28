"""The sweep through the real runner against a real Postgres, its wait on the fake clock."""

from __future__ import annotations

import asyncio
import json
import secrets
import traceback
from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest
from agents.member_outcomes import leaves_of
from sqlalchemy import text

from personas.config import (
    MemoryTarget,
)
from personas.entries import (
    NO_TURNS_KEPT,
    HistoryDelta,
    KeptHistory,
    SaidAloud,
    Stamp,
    TurnTold,
    Waiting,
    WindowRead,
)
from personas.failures import STORE_TIMEOUT_CODE, STORE_UNREACHABLE_CODE, StoreDefectError, StoreUnavailableError
from personas.memory import PostgresLineStore
from personas.present import aged_out, present_of, told
from personas.recall import swept_before
from personas.reporting import Event
from personas.sweep import Swept
from tests.support.call import ADDRESSED, ANSWER, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import SweepClock
from tests.support.gateway import Gateway, says
from tests.support.history import LATER, TABLE, a_sentence, a_skill_read
from tests.support.memory_search import a_read_in, a_visit
from tests.support.postgres import (
    HISTORY_JSON_IS_NULL,
    PEOPLE_COLUMNS,
    an_owner_row,
    answered_turn_rows,
    kept_lines,
    kept_people,
    kept_record,
    named_by_rows,
    ordinals_his_history_holds,
    people_by_subject,
    run_sql,
    table_locked,
    uncommitted,
    until_a_statement_waits,
)
from tests.support.standings import AGENT, APP, SECOND_AGENT, line, party
from tests.support.stores import store_over
from tests.support.voice import ended_by

if TYPE_CHECKING:
    from personas.database import Database
    from personas.history_store import PostgresHistoryStore


pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

KEEP_DAYS = 30.0
SWEEP_MINUTES = 7.0
SWEEP_SECONDS = 420.0
BOUND_SECONDS = 0.5
OLD_DAYS = 40
YOUNG_DAYS = 1
LATER_DAYS = 31
RENAME_ENTRY_TIME = "ALTER TABLE kept_entries RENAME COLUMN at TO renamed"
HOLD_HIS_OWNER_ROW = text("SELECT client_id FROM agent_owner WHERE client_id = :agent FOR UPDATE")


class UnreachableUntilMended(PostgresLineStore):
    """The real store, whose sweeps meet an outage until it is mended."""

    def __init__(self, database: Database) -> None:
        super().__init__(database)
        self.mended = False

    async def erase_before(self, first_read_before) -> Swept:
        if not self.mended:
            raise StoreUnavailableError(STORE_UNREACHABLE_CODE)
        return await super().erase_before(first_read_before)


def read_of(text: str, *, days_ago: float, now, client_id: str = AGENT, speaker: str = "Ada") -> WindowRead:
    """One line of its own visit, first read this many days before ``now``."""
    visit = a_visit(f"visit-{secrets.token_hex(4)}")
    return a_read_in(visit, line(1, text, name=speaker), client_id=client_id, start=now - timedelta(days=days_ago))


def sweeping(runner, store: PostgresLineStore, **memory) -> SweepClock:
    """The runner remembers in ``store`` and sweeps every ``SWEEP_MINUTES`` on a clock that waits for its gate."""
    runner.clock = SweepClock(SWEEP_SECONDS)
    runner.remember_in(store, MemoryTarget(keep_days=KEEP_DAYS, sweep_minutes=SWEEP_MINUTES, **memory))
    return runner.clock


async def test_the_first_sweep_removes_the_line_first_read_longer_ago_than_the_keep_period_and_keeps_the_younger(
    runner, store, database
):
    """CONFIG-34."""
    now = runner.clock.wall()
    an_owner_row(database)
    await store.keep(read_of("Older", days_ago=OLD_DAYS, now=now))
    await store.keep(read_of("Younger", days_ago=YOUNG_DAYS, now=now))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert kept_lines(database, "text") == [("Younger",)]
    assert runner.reports.entries_removed() == [1]


async def test_a_line_that_ages_past_the_period_while_the_runner_runs_is_removed_at_the_next_sweep_and_not_before(
    runner, store, database
):
    """CONFIG-34, CONFIG-35."""
    an_owner_row(database)
    await store.keep(read_of("Ages", days_ago=0, now=runner.clock.wall()))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)
    clock.time += LATER_DAYS * 24 * 3600
    before_the_next_sweep = kept_lines(database, "text")
    clock.open_gate()
    await runner.reports.until(Event.SWEPT)

    assert before_the_next_sweep == [("Ages",)]
    assert kept_lines(database, "text") == []


async def test_a_line_a_sweep_removed_is_not_kept_again_from_a_window_still_open(runner, store, database):
    now = runner.clock.wall()
    an_owner_row(database)
    swept = read_of("Still held", days_ago=OLD_DAYS, now=now)
    await store.keep(swept)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)
    swept_away = kept_lines(database, "text")

    await store.keep(replace(swept, read_at=now))

    assert swept_away == []
    assert kept_lines(database, "text") == []


async def test_a_store_that_cannot_be_reached_at_a_sweep_is_reported_once_costs_no_answer_and_is_swept_when_back(
    runner, database
):
    async with store_over(database, UnreachableUntilMended) as store:
        an_owner_row(database)
        await store.keep(read_of("Older", days_ago=OLD_DAYS, now=runner.clock.wall()))
        clock = sweeping(runner, store)
        runner.gateway = Gateway(*says(PLACE_ID, ANSWER))
        await restarted_in_the_call(runner)
        await clock.until_waiting(1)
        clock.open_gate()
        await clock.until_waiting(2)
        say_in_the_call(runner, ADDRESSED)
        await runner.app.said_count(1)
        store.mended = True
        clock.open_gate()
        await runner.reports.until(Event.SWEPT)

        assert runner.app.said == [(runner.app_principal.sub, PLACE_ID, ANSWER)]
        assert runner.reports.of_the_sweep() == [
            (Event.STORE_FAILED, STORE_UNREACHABLE_CODE),
            (Event.STORE_RESUMED, None),
            (Event.SWEPT, None),
        ]
        assert "Older" not in [row[0] for row in kept_lines(database, "text")]


async def test_a_database_error_at_a_sweep_that_is_no_outage_ends_the_runner_with_a_code_and_no_secret(
    runner, store, database
):
    sweeping(runner, store)
    run_sql(database, RENAME_ENTRY_TIME)
    runner.start()

    ended = await ended_by(runner.task)

    assert [type(leaf) for leaf in leaves_of(ended)] == [StoreDefectError]
    assert database.password.get_secret_value() not in "".join(traceback.format_exception(ended))


async def test_a_sweep_slower_than_the_write_bound_is_cut_as_a_timeout_logged_and_every_line_stays(runner, database):
    bounded = replace(database, write_seconds=BOUND_SECONDS)
    async with store_over(bounded, PostgresLineStore) as store:
        await store.keep(read_of("Older", days_ago=OLD_DAYS, now=runner.clock.wall()))
        clock = sweeping(runner, store)
        with table_locked(database, "kept_entries"):
            runner.start()
            await clock.until_waiting(1)

    assert runner.reports.of_the_sweep() == [(Event.STORE_FAILED, STORE_TIMEOUT_CODE)]
    assert kept_lines(database, "text") == [("Older",)]


async def test_no_line_text_speaker_or_password_reaches_a_log_line_of_a_sweep(runner, store, database, entry_log):
    text, speaker = f"text-{secrets.token_hex(8)}", f"speaker-{secrets.token_hex(8)}"
    an_owner_row(database)
    await store.keep(read_of(text, days_ago=OLD_DAYS, now=runner.clock.wall(), speaker=speaker))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    logged = entry_log.text()
    assert entry_log.events("memory.swept")
    for held in (text, speaker, database.password.get_secret_value()):
        assert held not in logged


def an_answered_turn(through: int) -> TurnTold:
    return TurnTold(LATER, APP, TABLE, Waiting(1), aloud=False, through=through)


def a_sentence_by(subject: str, at) -> SaidAloud:
    """A sentence whose row names only the party of this subject, as its speaker."""
    return replace(a_sentence(at=at), stamp=Stamp(party(subject), None, None, None))


async def recorded_days_ago(
    histories: PostgresHistoryStore,
    now,
    *days_ago: float,
    left_out: int = 0,
    told_through: tuple[int, ...] = (),
) -> int:
    """The record takes one sentence per age, each as old as given, and his history the answered turns that ended at
    these ordinals, while it drops the first ``left_out`` entries; returns the generation that wrote them."""
    entries = tuple(a_sentence(text=f"sentence {age}", at=now - timedelta(days=age)) for age in days_ago)
    told = tuple(an_answered_turn(through) for through in told_through)
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, told, left_out, kept_first=0, kept=entries)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)
    return generation


def ordinals_of_the_record(database) -> list[int]:
    return [ordinal for ordinal, *_ in kept_record(database, "ordinal")]


def messages_told_after(present, now):
    """The messages the next turn tells from ``present`` once the entries older than the period left it."""
    aged = aged_out(present, swept_before(now, KEEP_DAYS))
    return told("Mozart", aged, an_answered_turn(4), {}).messages


def texts_of(kept: KeptHistory) -> list[str]:
    return [entry.text for entry in kept.entries if isinstance(entry, SaidAloud)]


LEAVING_COLUMNS_NO_WRITE_MADE = (
    "present = CAST('{}' AS jsonb)",
    """present = CAST('""' AS jsonb)""",
    """[{"kind": "person"}]""",
)
"""What spoils the aged row that goes with the age rule, the aged row his history lets go of, and the aged turn's
listeners."""

LEAVING_IDS_TOO_LONG_TO_DECODE = (
    """present = CAST('[{"people_id": 1e5000}]' AS jsonb)""",
    "derived_from = CAST('[1e5000]' AS jsonb)",
    """[{"people_id": 1e5000, "kind": "person"}]""",
)
"""As ``LEAVING_COLUMNS_NO_WRITE_MADE``, with ids of more digits than Python decodes into an integer."""


@pytest.mark.parametrize(
    ("column", "value", "leaving"),
    [
        ("present", '[{"people_id": 1.5, "kind": "person"}]', LEAVING_COLUMNS_NO_WRITE_MADE),
        ("derived_from", "[99999999999999999999999]", LEAVING_COLUMNS_NO_WRITE_MADE),
        ("derived_from", "[1e5000]", LEAVING_IDS_TOO_LONG_TO_DECODE),
    ],
    ids=[
        "a staying row holds an id with a fraction",
        "a staying row holds an id beyond bigint",
        "every spoilt row and turn holds an id too long to decode",
    ],
)
async def test_an_aged_row_and_turn_leave_whatever_their_columns_hold_and_only_the_people_left_unnamed_are_freed(
    runner, store, histories, database, column, value, leaving
):
    """CONFIG-34, LOG-21."""
    now = runner.clock.wall()
    old, young = now - timedelta(days=OLD_DAYS), now - timedelta(days=YOUNG_DAYS)
    on_a_row, on_a_cut_row, on_a_turn, staying, others, unswept = (secrets.token_hex(8) for _ in range(6))
    entries = (a_sentence_by(on_a_row, old), a_sentence_by(on_a_cut_row, old), a_sentence_by(staying, young))
    turn = replace(an_answered_turn(2), listeners=(party(on_a_turn),))
    mine = await histories.take_over(AGENT)
    await histories.write(AGENT, mine, HistoryDelta(0, (turn,), 0, kept_first=0, kept=entries), NO_TURNS_KEPT)
    theirs = await histories.take_over(SECOND_AGENT)
    sound = (a_sentence_by(others, old), a_sentence_by(staying, young))
    await histories.write(SECOND_AGENT, theirs, HistoryDelta(0, (), 0, kept_first=0, kept=sound), NO_TURNS_KEPT)
    untouched = "agent-untouched"
    run_sql(
        database,
        "INSERT INTO people (client_id, iss, sub) VALUES (:client_id, 'iss', :sub)",
        {"client_id": untouched, "sub": unswept},
    )
    spoil = "UPDATE kept_entries SET {} WHERE client_id = :client_id AND ordinal = :ordinal"
    aged_out_row, cut_row, listeners = leaving
    for ordinal, spoilt in enumerate((aged_out_row, f"{cut_row}, kept = false")):
        run_sql(database, text(spoil.format(spoilt)), {"client_id": AGENT, "ordinal": ordinal})
    run_sql(database, "UPDATE answered_turns SET listeners = CAST(:listeners AS jsonb)", {"listeners": listeners})
    run_sql(
        database,
        text(spoil.format(f"{column} = CAST(:value AS jsonb)")),
        {"client_id": AGENT, "ordinal": 2, "value": value},
    )
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert kept_record(database, "client_id", "ordinal") == [(SECOND_AGENT, 1), (AGENT, 2)]
    assert answered_turn_rows(database, "ordinal") == []
    assert kept_people(database, "client_id", "sub") == [
        (SECOND_AGENT, staying),
        (AGENT, staying),
        (untouched, unswept),
    ]
    assert [
        (change.entries, change.history, change.turns, change.unreadable)
        for change in runner.reports.changes_of(Event.SWEPT)
    ] == [(2, 3, 1, 3)]


async def test_the_sweep_removes_a_record_row_older_than_the_keep_period_his_history_no_longer_holds_and_counts_it(
    runner, store, histories, database
):
    """CONFIG-34, LOG-21."""
    await recorded_days_ago(histories, runner.clock.wall(), OLD_DAYS, OLD_DAYS, YOUNG_DAYS, left_out=1)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [2]
    assert runner.reports.entries_removed() == [2]


async def test_the_sweep_removes_a_row_just_past_the_period_with_an_empty_history_and_keeps_one_at_the_period(
    runner, store, histories, database
):
    await recorded_days_ago(histories, runner.clock.wall(), KEEP_DAYS, KEEP_DAYS + 1 / 24 / 3600, left_out=2)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [0]


async def test_the_sweep_removes_an_old_record_row_that_has_no_ordinal_and_keeps_a_young_one(
    runner, store, histories, database
):
    now = runner.clock.wall()
    await recorded_days_ago(histories, now)
    for days_ago in (OLD_DAYS, YOUNG_DAYS):
        run_sql(
            database,
            "INSERT INTO kept_entries (client_id, at, kind, app, own, entry)"
            " VALUES (:client_id, :at, 'act', :app, true, '{}')",
            {"client_id": AGENT, "at": now - timedelta(days=days_ago), "app": APP},
        )
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert len(kept_record(database, "ordinal")) == 1
    assert runner.reports.entries_removed() == [1]


async def test_the_sweep_cuts_his_history_before_the_first_entry_inside_the_period_with_its_turns_and_counts_each_store(
    runner, store, histories, database
):
    """CONFIG-34, TURNS-150, LOG-21."""
    await recorded_days_ago(
        histories, runner.clock.wall(), OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(1, 2, 4)
    )
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    kept = await histories.load(AGENT)
    assert (kept.first, texts_of(kept), kept.first_told, [each.through for each in kept.told]) == (
        2,
        [f"sentence {YOUNG_DAYS}"] * 2,
        2,
        [4],
    )
    assert ordinals_of_the_record(database) == [2, 3]
    assert (
        runner.reports.entries_removed(),
        runner.reports.history_removed(),
        runner.reports.turns_removed(),
    ) == ([2], [2], [2])


async def test_a_pod_that_loads_a_history_swept_inside_an_answered_message_tells_what_the_uninterrupted_pod_tells(
    runner, store, histories
):
    """TURNS-15, TURNS-150."""
    now = runner.clock.wall()
    await recorded_days_ago(histories, now, OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(1, 3))
    uninterrupted = present_of(await histories.load(AGENT))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    restarted = present_of(await histories.load(AGENT))

    assert messages_told_after(restarted, now) == messages_told_after(uninterrupted, now)


async def test_the_age_cut_cuts_his_history_before_the_first_entry_inside_the_period_and_counts_what_left(
    runner, store, histories, database
):
    """CONFIG-34, LOG-21."""
    await recorded_days_ago(histories, runner.clock.wall(), OLD_DAYS, OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert ordinals_his_history_holds(database) == [3, 4]
    assert (await histories.load(AGENT)).first == 3
    assert runner.reports.history_removed() == [3]


async def test_a_sweep_cuts_the_aged_entries_a_runner_without_a_record_took_and_stops_before_the_one_inside_the_period(
    runner, store, histories, other_histories, database
):
    """CONFIG-34, TURNS-150."""
    now = runner.clock.wall()
    await recorded_days_ago(other_histories, now, OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(1, 3))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert ordinals_his_history_holds(database) == [2, 3]
    assert runner.reports.history_removed() == [2]
    assert kept_record(database, "ordinal", "kept", HISTORY_JSON_IS_NULL) == [(2, False, False), (3, False, False)]
    await histories.take_over(AGENT)
    assert kept_record(database, "ordinal", "kept", HISTORY_JSON_IS_NULL) == [(2, True, False), (3, True, False)]


async def test_a_sweep_after_a_takeover_with_a_record_cuts_the_entries_of_the_message_and_keeps_their_rows(
    runner, store, histories, other_histories, database
):
    """CONFIG-34, TURNS-150."""
    now = runner.clock.wall()
    await recorded_days_ago(other_histories, now, OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(1, 3))
    await histories.take_over(AGENT)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert kept_record(database, "ordinal", "kept", HISTORY_JSON_IS_NULL) == [(2, True, True), (3, True, False)]


async def test_a_sweep_that_ages_a_skill_read_and_a_sentence_out_leaves_the_record_only_what_is_inside_the_period(
    runner, store, histories, database
):
    """CONFIG-34."""
    now = runner.clock.wall()
    old, young = now - timedelta(days=OLD_DAYS), now - timedelta(days=YOUNG_DAYS)
    entries = (a_sentence(text="aged", at=old), a_skill_read(at=old), a_sentence(at=young))
    generation = await histories.take_over(AGENT)
    await histories.write(AGENT, generation, HistoryDelta(0, (), 0, kept_first=0, kept=entries), NO_TURNS_KEPT)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert kept_record(database, "ordinal", "kind", HISTORY_JSON_IS_NULL) == [(2, "speech", False)]


async def test_a_skill_read_inside_the_period_stays_when_no_answered_turn_ends_with_the_aged_entry_before_it(
    runner, store, histories
):
    """CONFIG-34, TURNS-150."""
    now = runner.clock.wall()
    young = now - timedelta(days=YOUNG_DAYS)
    entries = (a_sentence(text="aged", at=now - timedelta(days=OLD_DAYS)), a_skill_read(at=young), a_sentence(at=young))
    generation = await histories.take_over(AGENT)
    await histories.write(AGENT, generation, HistoryDelta(0, (), 0, kept_first=0, kept=entries), NO_TURNS_KEPT)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    kept = await histories.load(AGENT)
    assert (kept.first, kept.entries) == (1, entries[1:])


@pytest.mark.parametrize(
    ("days_ago", "told_through"),
    [
        ((OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS), (2, 4)),
        ((OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS), (1, 3)),
        ((OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS), ()),
        ((OLD_DAYS, YOUNG_DAYS), (2,)),
    ],
    ids=[
        "the cut falls on the end of an answered message",
        "the cut falls inside an answered message",
        "the cut falls inside the message in flight",
        "the cut takes every entry, one of them inside the period, which the record holds",
    ],
)
async def test_a_history_swept_and_loaded_tells_the_messages_the_pod_that_aged_it_out_tells(
    runner, store, histories, days_ago, told_through
):
    """CONFIG-34, TURNS-15, TURNS-150."""
    now = runner.clock.wall()
    await recorded_days_ago(histories, now, *days_ago, told_through=told_through)
    aged = aged_out(present_of(await histories.load(AGENT)), swept_before(now, KEEP_DAYS))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    swept = await histories.load(AGENT)

    current = an_answered_turn(len(days_ago))
    assert (swept.entries, told("Mozart", present_of(swept), current, {}).messages) == (
        aged.history.entries,
        told("Mozart", aged, current, {}).messages,
    )


async def test_an_older_entry_behind_one_inside_the_period_leaves_no_hole_and_stays_until_its_prefix_ages(
    runner, store, histories, database
):
    await recorded_days_ago(histories, runner.clock.wall(), OLD_DAYS, YOUNG_DAYS, OLD_DAYS, YOUNG_DAYS)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    kept = await histories.load(AGENT)
    assert (kept.first, texts_of(kept)) == (1, [f"sentence {days}" for days in (YOUNG_DAYS, OLD_DAYS, YOUNG_DAYS)])
    assert ordinals_of_the_record(database) == [1, 2, 3]


@pytest.mark.parametrize(
    ("days_ago", "first_after_the_sweep", "record_after_the_write"),
    [((OLD_DAYS, OLD_DAYS), 0, [0]), ((OLD_DAYS, YOUNG_DAYS), 2, [1, 2])],
    ids=[
        "no record row left: resumes at 0 (the named gap)",
        "a record row inside the period: resumes after it",
    ],
)
async def test_a_history_whose_every_entry_aged_is_swept_empty_and_its_loaded_pod_takes_the_next_entry_at_its_first(
    runner, store, histories, database, days_ago, first_after_the_sweep, record_after_the_write
):
    now = runner.clock.wall()
    generation = await recorded_days_ago(histories, now, *days_ago, told_through=(2,))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)
    swept_empty = await histories.load(AGENT)

    entry = a_sentence(text="afterwards", at=now)
    delta = HistoryDelta(
        swept_empty.first_told,
        (),
        swept_empty.first,
        kept_first=swept_empty.first,
        kept=(entry,),
    )
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    assert (swept_empty.first, swept_empty.entries, swept_empty.told) == (first_after_the_sweep, (), ())
    resumed = await histories.load(AGENT)
    assert (ordinals_of_the_record(database), resumed.first, texts_of(resumed)) == (
        record_after_the_write,
        first_after_the_sweep,
        ["afterwards"],
    )


@pytest.mark.parametrize(
    ("owner_left_out", "first_after", "texts_after"),
    [(0, 2, [f"sentence {YOUNG_DAYS}", "afterwards"]), (3, 3, ["afterwards"])],
    ids=[
        "his mind cut less than the sweep: the sweep's cut stands",
        "his mind cut more: his write closes the difference",
    ],
)
async def test_the_owners_next_write_after_a_sweep_resurrects_no_entry_and_loses_none(
    runner, store, histories, database, owner_left_out, first_after, texts_after
):
    now = runner.clock.wall()
    generation = await recorded_days_ago(histories, now, OLD_DAYS, OLD_DAYS, YOUNG_DAYS)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    entry = a_sentence(text="afterwards", at=now)
    delta = HistoryDelta(0, (), owner_left_out, kept_first=3, kept=(entry,))
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    kept = await histories.load(AGENT)
    assert (kept.first, texts_of(kept)) == (first_after, texts_after)
    assert ordinals_of_the_record(database) == [2, 3]


async def test_an_owner_write_cutting_at_a_message_boundary_during_a_sweep_leaves_the_whole_in_period_message(
    runner, store, histories, database
):
    """TURNS-15, TURNS-150."""
    now = runner.clock.wall()
    generation = await recorded_days_ago(
        histories, now, OLD_DAYS, OLD_DAYS, 35, YOUNG_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(3, 5, 6)
    )
    entry = a_sentence(text="afterwards", at=now)
    owner_write = HistoryDelta(3, (), 3, kept_first=6, kept=(entry,))

    with table_locked(database, "agent_turns"):
        writing = asyncio.create_task(histories.write(AGENT, generation, owner_write, NO_TURNS_KEPT))
        await until_a_statement_waits(database)
        the_sweep = asyncio.create_task(store.erase_before(swept_before(now, KEEP_DAYS)))
        await until_a_statement_waits(database, 2)
    await asyncio.gather(writing, the_sweep)

    kept = await histories.load(AGENT)
    assert (kept.first, texts_of(kept)) == (3, [f"sentence {YOUNG_DAYS}"] * 3 + ["afterwards"])


async def test_a_second_sweep_of_a_history_already_cut_deletes_and_reports_nothing(runner, store, histories, database):
    await recorded_days_ago(histories, runner.clock.wall(), OLD_DAYS, YOUNG_DAYS, told_through=(1,))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)
    clock.open_gate()
    await clock.until_waiting(2)

    kept = await histories.load(AGENT)
    assert (kept.first, runner.reports.history_removed()) == (1, [1])


@pytest.mark.parametrize("text", ["a\x00b", "a\ud800b"], ids=["U+0000", "a lone surrogate"])
async def test_the_age_cut_reads_the_kind_of_an_entry_from_its_record_row_so_what_jsonb_refuses_stops_no_sweep(
    runner, store, histories, database, text
):
    now = runner.clock.wall()
    entries = (
        a_sentence(text="aged", at=now - timedelta(days=OLD_DAYS)),
        a_sentence(text=text, at=now - timedelta(days=YOUNG_DAYS)),
    )
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, (an_answered_turn(1),), 0, kept_first=0, kept=entries)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    await store.erase_before(swept_before(now, KEEP_DAYS))

    assert ordinals_his_history_holds(database) == [1]
    assert (await histories.load(AGENT)).entries == entries[1:]


@pytest.mark.parametrize("with_a_skill_read", [False, True], ids=["without a skill read", "with a skill read"])
async def test_a_delta_written_again_after_a_sweep_cut_into_it_leaves_the_sweeps_cut_and_brings_back_no_turn_it_ended(
    runner, store, histories, database, with_a_skill_read
):
    now = runner.clock.wall()
    old, young = now - timedelta(days=OLD_DAYS), now - timedelta(days=YOUNG_DAYS)
    stamped = replace(a_sentence(text="aged", at=old), stamp=Stamp(party("ada"), None, None, None), derived_from=())
    entries = (stamped, *([a_skill_read(at=old)] if with_a_skill_read else []), a_sentence(text="aged too", at=old))
    entries += (a_sentence(text="young", at=young),)
    ends = len(entries) - 1
    listened_to = replace(an_answered_turn(ends), listeners=(party("bo"),))
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, (listened_to,), 0, kept_first=0, kept=entries)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)
    await store.erase_before(swept_before(now, KEEP_DAYS))
    swept = kept_record(database, "ordinal", "history_json", *PEOPLE_COLUMNS)

    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    assert ordinals_his_history_holds(database) == [ends]
    assert kept_record(database, "ordinal", "history_json", *PEOPLE_COLUMNS) == swept
    assert await histories.load(AGENT) == KeptHistory(ends, entries[ends:], 0, ())
    assert people_by_subject(database) == {}


def next_messages(present):
    """The messages the turn after ``present``'s entries tells."""
    return told("Mozart", present, an_answered_turn(present.history.taken), {}).messages


@pytest.mark.parametrize(
    ("days_ago", "written_first"),
    [((OLD_DAYS, OLD_DAYS, YOUNG_DAYS), 1), ((OLD_DAYS, YOUNG_DAYS), 2)],
    ids=["the delta began inside the aged message", "the delta held only the turn that ended it"],
)
async def test_a_pod_that_loads_after_a_retry_past_a_sweep_tells_what_the_writer_tells_after_its_next_admission(
    runner, store, histories, days_ago, written_first
):
    """TURNS-15, TURNS-150."""
    now = runner.clock.wall()
    entries = tuple(a_sentence(text=f"sentence {at}", at=now - timedelta(days=age)) for at, age in enumerate(days_ago))
    turn = an_answered_turn(len(entries) - 1)
    first, rest = entries[:written_first], entries[written_first:]
    generation = await histories.take_over(AGENT)
    await histories.write(AGENT, generation, HistoryDelta(0, (), 0, kept_first=0, kept=first), NO_TURNS_KEPT)
    held_back = HistoryDelta(0, (turn,), 0, kept_first=written_first, kept=rest)
    await histories.write(AGENT, generation, held_back, NO_TURNS_KEPT)
    writer = present_of(KeptHistory(0, entries, 0, (turn,)))
    await store.erase_before(swept_before(now, KEEP_DAYS))

    await histories.write(AGENT, generation, held_back, NO_TURNS_KEPT)

    taker = present_of(await histories.load(AGENT))
    assert next_messages(taker) == next_messages(aged_out(writer, swept_before(now, KEEP_DAYS)))


async def test_the_sweep_frees_the_people_only_the_rows_it_deleted_named_and_keeps_those_a_row_or_a_turn_left_names(
    runner, store, histories, database
):
    now = runner.clock.wall()
    old, young = now - timedelta(days=OLD_DAYS), now - timedelta(days=YOUNG_DAYS)
    of_the_row_alone, of_a_row_left, of_a_turn_left, of_a_turn_cut = (
        party(name) for name in ("row-alone", "row-left", "turn-left", "turn-cut")
    )
    entries = (
        replace(
            a_sentence(text="aged", at=old),
            stamp=Stamp(of_the_row_alone, (of_a_row_left, of_a_turn_left, of_a_turn_cut), None, None),
        ),
        a_sentence(text="aged too", at=old),
        replace(a_sentence(text="young", at=young), stamp=Stamp(of_a_row_left, None, None, None)),
    )
    turns = (
        replace(an_answered_turn(2), listeners=(of_a_turn_cut,)),
        replace(an_answered_turn(3), listeners=(of_a_turn_left,)),
    )
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, turns, 0, kept_first=0, kept=entries)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    await store.erase_before(swept_before(now, KEEP_DAYS))

    assert set(people_by_subject(database)) == {of_a_row_left.principal.sub, of_a_turn_left.principal.sub}
    assert named_by_rows(database) == set(people_by_subject(database).values())


STAYER = party("stayer")
"""The person the one column under test of a staying row or turn names."""


@pytest.mark.parametrize(
    ("stamp", "derived_from", "listeners"),
    [
        (Stamp(STAYER, None, None, None), None, None),
        (Stamp(None, (STAYER,), None, None), None, None),
        (Stamp(None, None, (STAYER,), None), None, None),
        (Stamp(None, None, None, STAYER), None, None),
        (Stamp(None, None, None, None), (STAYER.principal,), None),
        (Stamp(None, None, None, None), None, (STAYER,)),
    ],
    ids=["speaker_id", "audience", "present", "origin", "derived_from", "listeners"],
)
async def test_the_sweep_keeps_a_person_one_column_alone_of_a_row_or_turn_left_names(
    runner, store, histories, database, stamp, derived_from, listeners
):
    now = runner.clock.wall()
    old, young = now - timedelta(days=OLD_DAYS), now - timedelta(days=YOUNG_DAYS)
    entries = (
        a_sentence_by("gone", old),
        replace(a_sentence(at=young), stamp=stamp, derived_from=derived_from),
    )
    turns = (an_answered_turn(1), replace(an_answered_turn(2), listeners=listeners))
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, turns, 0, kept_first=0, kept=entries)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    await store.erase_before(swept_before(now, KEEP_DAYS))

    assert set(people_by_subject(database)) == {STAYER.principal.sub}


def of_agent(rows, client_id: str):
    """The rows of one agent, of rows that start with their agent."""
    return [row for row in rows if row[0] == client_id]


async def test_a_sweep_deletes_and_frees_nothing_of_an_agent_it_did_not_lock(runner, store, histories, database):
    now = runner.clock.wall()
    await recorded_days_ago(histories, now, OLD_DAYS, YOUNG_DAYS)
    stamped = replace(
        a_sentence(text="aged", at=now - timedelta(days=OLD_DAYS)), stamp=Stamp(party("ada"), None, None, None)
    )
    # His aged entry is behind a first entry inside the period, so the sweep finds nothing of his to cut or delete.
    entries = (a_sentence(text="young", at=now - timedelta(days=YOUNG_DAYS)), stamped)
    theirs = await histories.take_over(SECOND_AGENT)
    delta = HistoryDelta(0, (), 0, kept_first=0, kept=entries)
    await histories.write(SECOND_AGENT, theirs, delta, NO_TURNS_KEPT)
    with uncommitted(database, [HOLD_HIS_OWNER_ROW.bindparams(agent=AGENT)]) as release:
        sweep = asyncio.create_task(store.erase_before(swept_before(now, KEEP_DAYS)))
        await until_a_statement_waits(database)
        await histories.write(SECOND_AGENT, theirs, HistoryDelta(0, (), 2), NO_TURNS_KEPT)
        rows = of_agent(kept_record(database, "client_id", "ordinal"), SECOND_AGENT)
        people = of_agent(kept_people(database, "client_id", "sub"), SECOND_AGENT)
        release()
        await sweep

    assert [ordinal for _, ordinal in rows] == [0, 1]
    assert of_agent(kept_record(database, "client_id", "ordinal"), SECOND_AGENT) == rows
    assert of_agent(kept_people(database, "client_id", "sub"), SECOND_AGENT) == people


async def test_a_sweep_frees_no_person_a_write_names_while_it_waits(runner, store, histories, database):
    now = runner.clock.wall()
    aged = replace(a_sentence(at=now - timedelta(days=OLD_DAYS)), stamp=Stamp(party("ada"), None, None, None))
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, (), 1, kept_first=0, kept=(aged,))
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)
    ada = people_by_subject(database)["ada"]
    keep = [
        text("SELECT client_id FROM agent_owner WHERE client_id = :agent FOR SHARE").bindparams(agent=AGENT),
        text(
            "INSERT INTO kept_entries (client_id, at, kind, app, own, entry, speaker_id) VALUES (:agent, :at,"
            " 'line', :app, false, '{}', CAST(:speaker AS jsonb))"
        ).bindparams(agent=AGENT, at=now, app=APP, speaker=json.dumps({"people_id": ada, "kind": "person"})),
    ]

    with uncommitted(database, keep) as commit:
        sweep = asyncio.create_task(store.erase_before(swept_before(now, KEEP_DAYS)))
        await until_a_statement_waits(database)
        commit()
        await sweep

    assert people_by_subject(database) == {"ada": ada}
    assert named_by_rows(database) == {ada}


async def test_a_sweep_whose_aged_rows_left_while_it_waited_counts_nothing_and_looks_for_nobody_to_free(
    runner, store, histories, database
):
    """CONFIG-34."""
    now = runner.clock.wall()
    await recorded_days_ago(histories, now, OLD_DAYS)
    another_sweep = [
        HOLD_HIS_OWNER_ROW.bindparams(agent=AGENT),
        text("DELETE FROM kept_entries WHERE client_id = :agent").bindparams(agent=AGENT),
    ]

    # A look through the people would wait for their table and end at the write bound.
    with table_locked(database, "people"), uncommitted(database, another_sweep) as commit:
        sweep = asyncio.create_task(store.erase_before(swept_before(now, KEEP_DAYS)))
        await until_a_statement_waits(database)
        commit()
        swept = await sweep

    assert swept == Swept(0, 0, 0)
