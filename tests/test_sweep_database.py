"""The sweep through the real runner against a real Postgres, its wait on the fake clock."""

from __future__ import annotations

import asyncio
import secrets
import traceback
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest
from agents.member import PlaceRef

from personas import history_store
from personas.config import (
    DEFAULT_BUDGET_PAUSE_CAP_SECONDS,
    DEFAULT_HISTORY_BYTES,
    DEFAULT_HISTORY_KEEP_BYTES,
    MemoryTarget,
)
from personas.entries import NO_TURNS_KEPT, HistoryDelta, KeptHistory, SaidAloud, TurnTold, Waiting, WindowRead
from personas.failures import (
    STORE_TIMEOUT_CODE,
    STORE_UNREACHABLE_CODE,
    StoreDefectError,
    StoreUnavailableError,
    leaves_of,
)
from personas.memory import PostgresLineStore
from personas.mind import Mind
from personas.present import aged_out, history_delta, present_of, told
from personas.recall import swept_before
from personas.reporting import Event
from tests.support.call import ADDRESSED, ANSWER, PLACE_ID, restarted_in_the_call, say_in_the_call
from tests.support.fakes import SweepClock
from tests.support.gateway import Gateway, says
from tests.support.history import APP, LATER, TABLE, a_sentence, a_skill_read
from tests.support.logs import formatted, lines_of
from tests.support.postgres import (
    a_line_of_the_lines_table,
    kept_lines,
    kept_record,
    legacy_lines,
    run_sql,
    table_locked,
    until_a_statement_waits,
)
from tests.support.standings import line, window_of
from tests.support.voice import ended_by

if TYPE_CHECKING:
    from personas.config import DatabaseTarget
    from personas.history_store import PostgresHistoryStore
    from personas.sweep import Swept


pytestmark = [pytest.mark.anyio, pytest.mark.postgres, pytest.mark.integration]

KEEP_DAYS = 30.0
SWEEP_MINUTES = 7.0
SWEEP_SECONDS = 420.0
BOUND_SECONDS = 0.5
OLD_DAYS = 40
YOUNG_DAYS = 1
LATER_DAYS = 31
RENAME_FIRST_READ_AT = "ALTER TABLE lines RENAME COLUMN first_read_at TO renamed"


class UnreachableUntilMended(PostgresLineStore):
    """The real store, whose sweeps meet an outage until it is mended."""

    def __init__(self, target: DatabaseTarget) -> None:
        super().__init__(target)
        self.mended = False

    async def erase_before(self, first_read_before) -> Swept:
        if not self.mended:
            raise StoreUnavailableError(STORE_UNREACHABLE_CODE)
        return await super().erase_before(first_read_before)


def read_of(text: str, *, days_ago: float, now, client_id: str = "agent-mozart", speaker: str = "Ada") -> WindowRead:
    """One line of its own visit, first read this many days before ``now``."""
    window = window_of(line(1, text, name=speaker), generation=f"visit-{secrets.token_hex(4)}")
    return WindowRead(
        client_id, "https://app.test/mcp", PlaceRef(kind="call", id="earlier"), window, now - timedelta(days=days_ago)
    )


def an_older_release_kept(database: DatabaseTarget, text: str, *, days_ago: float, now) -> None:
    a_line_of_the_lines_table(database, client_id=AGENT, text=text, first_read_at=now - timedelta(days=days_ago))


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
    await store.keep(read_of("Older", days_ago=OLD_DAYS, now=now))
    await store.keep(read_of("Younger", days_ago=YOUNG_DAYS, now=now))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert kept_lines(database, "text") == [("Younger",)]
    assert runner.reports.entries_removed() == [1]


async def test_the_first_sweep_still_empties_the_lines_table_an_older_release_wrote_past_the_keep_period(
    runner, store, database
):
    """CONFIG-34."""
    now = runner.clock.wall()
    an_older_release_kept(database, "Older", days_ago=OLD_DAYS, now=now)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert legacy_lines(database, "text") == []
    assert runner.reports.lines_removed() == [1]


async def test_a_line_that_ages_past_the_period_while_the_runner_runs_is_removed_at_the_next_sweep_and_not_before(
    runner, store, database
):
    """CONFIG-34, CONFIG-35."""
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
    store = UnreachableUntilMended(database)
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
    await store.close()


async def test_a_database_error_at_a_sweep_that_is_no_outage_ends_the_runner_with_a_code_and_no_secret(
    runner, store, database
):
    sweeping(runner, store)
    run_sql(database, RENAME_FIRST_READ_AT)
    runner.start()

    ended = await ended_by(runner.task)

    assert [type(leaf) for leaf in leaves_of(ended)] == [StoreDefectError]
    assert database.password.reveal() not in "".join(traceback.format_exception(ended))


async def test_a_sweep_slower_than_the_write_bound_is_cut_as_a_timeout_logged_and_every_line_stays(runner, database):
    bounded = replace(database, write_seconds=BOUND_SECONDS)
    store = PostgresLineStore(bounded)
    await store.keep(read_of("Older", days_ago=OLD_DAYS, now=runner.clock.wall()))
    clock = sweeping(runner, store)
    try:
        with table_locked(database, "lines"):
            runner.start()
            await clock.until_waiting(1)
    finally:
        await store.close()

    assert runner.reports.of_the_sweep() == [(Event.STORE_FAILED, STORE_TIMEOUT_CODE)]
    assert kept_lines(database, "text") == [("Older",)]


async def test_no_line_text_speaker_or_password_reaches_a_log_line_of_a_sweep(runner, store, database, caplog):
    text, speaker = f"text-{secrets.token_hex(8)}", f"speaker-{secrets.token_hex(8)}"
    await store.keep(read_of(text, days_ago=OLD_DAYS, now=runner.clock.wall(), speaker=speaker))
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    logged = formatted(caplog.get_records("call"))
    assert lines_of(caplog.get_records("call"), "memory.swept")
    for held in (text, speaker, database.password.reveal()):
        assert held not in logged


AGENT = "agent-mozart"


def an_answered_turn(through: int) -> TurnTold:
    return TurnTold(LATER, APP, TABLE, Waiting(1), aloud=False, through=through)


async def recorded_days_ago(
    histories: PostgresHistoryStore,
    now,
    *days_ago: float,
    left_out: int = 0,
    told_through: tuple[int, ...] = (),
    recorded: bool = True,
) -> int:
    """The record takes one sentence per age, each as old as given, unless ``recorded`` is false, and his history the
    answered turns that ended at these ordinals, while it drops the first ``left_out`` entries; returns the generation
    that wrote them."""
    entries = tuple(a_sentence(text=f"sentence {age}", at=now - timedelta(days=age)) for age in days_ago)
    told = tuple(an_answered_turn(through) for through in told_through)
    generation = await histories.take_over(AGENT)
    delta = HistoryDelta(0, entries, 0, told, left_out, kept_first=0, kept=entries if recorded else ())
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


async def test_the_sweep_removes_a_record_row_older_than_the_keep_period_his_history_no_longer_holds_and_counts_it(
    runner, store, histories, database
):
    """CONFIG-34, LOG-21."""
    await recorded_days_ago(histories, runner.clock.wall(), OLD_DAYS, OLD_DAYS, YOUNG_DAYS, left_out=1)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert [ordinal for ordinal, *_ in kept_record(database, "ordinal")] == [2]
    assert runner.reports.lines_removed() == [0]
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
            " VALUES (:client_id, :at, 'act', 'app', true, '{}')",
            {"client_id": AGENT, "at": now - timedelta(days=days_ago)},
        )
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert len(kept_record(database, "ordinal")) == 1
    assert runner.reports.entries_removed() == [1]


async def test_a_sweep_that_removes_lines_and_entries_counts_each(runner, store, histories, database):
    now = runner.clock.wall()
    await store.keep(read_of("Older", days_ago=OLD_DAYS, now=now))
    await recorded_days_ago(histories, now, OLD_DAYS, left_out=1)
    an_older_release_kept(database, "Older still", days_ago=OLD_DAYS, now=now)
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    assert (runner.reports.lines_removed(), runner.reports.entries_removed()) == ([1], [2])
    assert kept_lines(database, "text") == []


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
        runner.reports.lines_removed(),
        runner.reports.entries_removed(),
        runner.reports.history_removed(),
        runner.reports.turns_removed(),
    ) == ([0], [2], [2], [2])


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


async def test_a_history_written_without_a_record_keeps_the_entries_inside_the_period_of_an_aged_message_for_the_record(
    runner, store, histories, database
):
    """CONFIG-34, TURNS-150."""
    now = runner.clock.wall()
    generation = await recorded_days_ago(
        histories, now, OLD_DAYS, OLD_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(1, 3), recorded=False
    )
    clock = sweeping(runner, store)
    runner.start()
    await clock.until_waiting(1)

    loaded = await histories.load(AGENT)
    mind = Mind(
        DEFAULT_HISTORY_BYTES,
        DEFAULT_HISTORY_KEEP_BYTES,
        DEFAULT_BUDGET_PAUSE_CAP_SECONDS,
        present_of(loaded),
        keeping_record=True,
    )
    mind.aged_out(swept_before(now, KEEP_DAYS))
    kept_first, kept = mind.unrecorded()
    delta = history_delta(present_of(loaded), mind.present, kept_first, kept)
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    assert ordinals_of_the_record(database) == [2, 3]


async def test_a_skill_read_inside_the_period_stays_when_no_answered_turn_ends_with_the_aged_entry_before_it(
    runner, store, histories
):
    """CONFIG-34, TURNS-150."""
    now = runner.clock.wall()
    young = now - timedelta(days=YOUNG_DAYS)
    entries = (a_sentence(text="aged", at=now - timedelta(days=OLD_DAYS)), a_skill_read(at=young), a_sentence(at=young))
    generation = await histories.take_over(AGENT)
    await histories.write(AGENT, generation, HistoryDelta(0, entries, 0, (), 0), NO_TURNS_KEPT)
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
        swept_empty.first,
        (entry,),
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
    delta = HistoryDelta(3, (entry,), 0, (), owner_left_out, kept_first=3, kept=(entry,))
    await histories.write(AGENT, generation, delta, NO_TURNS_KEPT)

    kept = await histories.load(AGENT)
    assert (kept.first, texts_of(kept)) == (first_after, texts_after)
    assert ordinals_of_the_record(database) == [2, 3]


async def test_an_owner_write_cutting_at_a_message_boundary_during_a_sweep_leaves_the_whole_in_period_message(
    store, histories, database, monkeypatch
):
    """TURNS-15, TURNS-150."""
    now = datetime.now(UTC)
    generation = await recorded_days_ago(
        histories, now, OLD_DAYS, OLD_DAYS, 35, YOUNG_DAYS, YOUNG_DAYS, YOUNG_DAYS, told_through=(3, 5, 6)
    )
    entry = a_sentence(text="afterwards", at=now)
    owner_write = HistoryDelta(6, (entry,), 3, (), 3, kept_first=6, kept=(entry,))
    writing: list[asyncio.Task[None]] = []
    cut_rounded = history_store.cut_rounded

    async def with_the_owner_writing_first(connection, client_id, ordinal):
        """The owner writes once the sweep has read the agent's cut, as far as the sweep lets him."""
        if not writing:
            writing.append(asyncio.create_task(histories.write(AGENT, generation, owner_write, NO_TURNS_KEPT)))
            waiting = asyncio.create_task(until_a_statement_waits(database))
            await asyncio.wait({writing[0], waiting}, return_when=asyncio.FIRST_COMPLETED)
            waiting.cancel()
        return await cut_rounded(connection, client_id, ordinal)

    monkeypatch.setattr(history_store, "cut_rounded", with_the_owner_writing_first)

    await store.erase_before(swept_before(now, KEEP_DAYS))
    await writing[0]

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
