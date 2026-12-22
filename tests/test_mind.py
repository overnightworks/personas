"""One agent's history across his apps: what it holds after the lines he took in, within its bound."""

from __future__ import annotations

import json
import secrets
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
from agents.member import PartyKind, PlaceRef, PlaceView

from personas.decision import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_CAP_SECONDS,
    AppPlace,
    Joined,
    Paused,
    Restarted,
)
from personas.due import TurnState, kept_turns, resumed_turns
from personas.entries import (
    ActDone,
    Entry,
    KeptHistory,
    KeptLine,
    Lines,
    Occasion,
    Quiet,
    Reading,
    SaidAloud,
    SkillRead,
    Stamp,
    ToolsLoaded,
    TurnTold,
    Unanswered,
    ViewSeen,
    Visit,
    Waiting,
    entry_size,
)
from personas.mind import Mind
from personas.outcomes import TURN_CANCELLED_CODE
from personas.present import present_of, round_call_id, told
from personas.speech import Answered, HoldKey
from personas.stored import stored_turns, turns_from_stored
from tests.support.history import a_hold_decision, message_texts
from tests.support.standings import line, party

READ_AT = datetime(2026, 11, 11, 20, 0, tzinfo=UTC)
CALL = Visit("https://app.test/mcp", PlaceRef(kind="call", id="room-7"), "generation-1")
OTHER_CALL = Visit("https://other.test/mcp", PlaceRef(kind="call", id="room-8"), "generation-1")


NOW = 1000.0
BUDGET_PAUSE_CAP_SECONDS = 300.0
A_TURN = TurnTold(READ_AT, CALL.app, CALL.place, Waiting(1), aloud=False, through=0)


def said(visit: Visit, seq: int, text: str) -> KeptLine:
    return KeptLine(visit, seq, READ_AT, "Ada", "message", text, own=False, spoken=False, cut=False, act=False)


def test_a_mind_starts_with_an_empty_history_that_dropped_nothing():
    history = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS).history

    assert history.entries == ()
    assert history.older_dropped is False


def test_the_lines_of_every_visit_join_his_one_history_in_the_order_taken():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)

    mind.take((said(CALL, 1, "first"), said(CALL, 2, "second")))
    mind.take((said(OTHER_CALL, 1, "third"),))

    assert [(line.visit.app, line.text) for line in mind.history.entries] == [
        (CALL.app, "first"),
        (CALL.app, "second"),
        (OTHER_CALL.app, "third"),
    ]


def a_recording_mind(history_bytes: int = 1_000) -> Mind:
    kept = KeptHistory(0, (), 0, ())
    return Mind(history_bytes, history_bytes, BUDGET_PAUSE_CAP_SECONDS, present_of(kept), keeping_record=True)


def test_every_entry_taken_waits_to_be_recorded_in_order_even_after_the_bound_dropped_it_from_his_history():
    one, two, three = said(CALL, 1, "one"), said(CALL, 2, "two"), said(CALL, 3, "three")
    mind = a_recording_mind(history_bytes=entry_size(one))

    mind.take((one, two))
    mind.take((three,))

    assert mind.history.left_out == 2
    assert mind.unrecorded() == (0, (one, two, three))


def test_a_view_revision_he_holds_waits_to_be_recorded_once():
    table = PlaceRef(kind="table", id="table-1")
    view = ViewSeen(CALL.app, table, PlaceView(revision=1, awaits_you=True, state={}), READ_AT)
    mind = a_recording_mind()

    mind.take((view,))
    mind.take((replace(view, read_at=READ_AT.replace(minute=5)),))

    assert mind.unrecorded() == (0, (view,))


def test_recording_drops_exactly_the_entries_a_taken_write_held_and_keeps_those_taken_since():
    one, two, three = said(CALL, 1, "one"), said(CALL, 2, "two"), said(CALL, 3, "three")
    mind = a_recording_mind()
    mind.take((one, two))
    first, held = mind.unrecorded()
    mind.take((three,))

    mind.recorded(first + len(held))

    assert mind.unrecorded() == (2, (three,))


@pytest.mark.parametrize("keeping_record", [True, False], ids=["with a memory", "without a memory"])
def test_the_entries_taken_since_the_takeover_wait_to_be_recorded_in_every_runner_and_none_the_history_was_loaded_with(
    keeping_record,
):
    loaded = KeptHistory(4, (said(CALL, 1, "loaded"), said(CALL, 2, "also loaded")), 0, ())
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS, present_of(loaded), keeping_record=keeping_record)
    assert mind.unrecorded() == (6, ())

    mind.take((said(CALL, 3, "taken"),))

    assert mind.unrecorded() == (6, (said(CALL, 3, "taken"),))


@pytest.mark.parametrize(
    ("keeping_record", "waiting"), [(True, 1), (False, 0)], ids=["with a memory", "without a memory"]
)
def test_a_decision_no_turn_is_told_waits_to_be_recorded_only_when_the_runner_keeps_a_record(keeping_record, waiting):
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS, keeping_record=keeping_record)

    mind.decided(a_hold_decision())

    assert len(mind.untold()[1]) == waiting


ONE_DAY_ON = READ_AT + timedelta(days=1)


def fresh(seq: int) -> KeptLine:
    return replace(said(CALL, seq, f"fresh {seq}"), first_read_at=READ_AT + timedelta(days=2))


def test_the_age_cut_drops_the_aged_entries_from_his_history_and_from_what_waits_to_be_recorded_and_is_a_change():
    mind = a_recording_mind()
    mind.take((said(CALL, 1, "old"), said(CALL, 2, "older"), fresh(3)))
    changes = mind.changes()

    mind.aged_out(ONE_DAY_ON)

    assert (mind.history.left_out, mind.history.entries, mind.unrecorded()) == (2, (fresh(3),), (2, (fresh(3),)))
    assert mind.changes() == changes + 1


def test_the_age_cut_of_a_history_with_nothing_aged_is_no_change():
    mind = a_recording_mind()
    mind.take((fresh(1),))
    changes = mind.changes()

    mind.aged_out(ONE_DAY_ON)
    mind.aged_out(None)

    assert (mind.history.left_out, mind.changes()) == (0, changes)


def test_a_write_that_kept_entries_before_the_age_cut_moved_the_start_of_what_waits_leaves_what_waits_as_it_is():
    mind = a_recording_mind()
    mind.take((said(CALL, 1, "old"), said(CALL, 2, "older"), fresh(3)))
    first, held = mind.unrecorded()
    mind.aged_out(ONE_DAY_ON)

    mind.recorded(first + len(held) - 1)

    assert mind.unrecorded() == (2, (fresh(3),))


def test_the_age_cut_keeps_waiting_for_the_record_the_entries_inside_the_period_of_an_aged_message():
    mind = a_recording_mind()
    mind.take((said(CALL, 1, "old"), said(CALL, 2, "older"), fresh(3), fresh(4)))
    mind.answered(replace(A_TURN, through=3))

    mind.aged_out(ONE_DAY_ON)

    assert (mind.history.left_out, mind.unrecorded()) == (3, (2, (fresh(3), fresh(4))))


def test_a_history_read_earlier_does_not_change_when_more_lines_are_taken():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.take((said(CALL, 1, "first"),))
    before = mind.history

    mind.take((said(CALL, 2, "second"),))

    assert [line.text for line in before.entries] == ["first"]


def test_the_views_he_read_join_his_lines_in_the_order_read_and_a_revision_he_holds_adds_nothing():
    table = PlaceRef(kind="table", id="table-1")
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)

    mind.take(
        (said(CALL, 1, "first"), ViewSeen(CALL.app, table, PlaceView(revision=1, awaits_you=False, state={}), READ_AT))
    )
    mind.take((ViewSeen(CALL.app, table, PlaceView(revision=1, awaits_you=False, state={}), READ_AT),))
    mind.take(())

    assert [type(each) for each in mind.history.entries] == [KeptLine, ViewSeen]


@pytest.mark.parametrize(
    ("checkpoint", "generation"),
    [
        (Reading("generation-3", 5), "generation-3"),
        (Joined(), None),
        (Restarted(), None),
        (Paused(), None),
        (None, None),
    ],
    ids=["a read window", "a joined place", "a restarted place", "a paused place", "no checkpoint"],
)
def test_the_visit_of_an_entry_is_the_generation_of_the_places_last_read_and_none_without_one(checkpoint, generation):
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    at = AppPlace(CALL.app, CALL.place)
    mind.move_checkpoint(at, checkpoint)

    assert mind.generation_at(at) == generation


HIM = secrets.token_hex(8)
ADA = secrets.token_hex(8)
BO = secrets.token_hex(8)
THE_CALL = AppPlace(CALL.app, CALL.place)
HIS_PARTY = party(HIM, PartyKind.AGENT)
THE_CIRCLE = (party(ADA), party(BO), HIS_PARTY)


def after_a_read_of(mind: Mind, *, present=THE_CIRCLE, generation="generation-3") -> None:
    mind.known_as(HIS_PARTY.principal)
    mind.move_checkpoint(THE_CALL, Reading(generation, 5))
    mind.window_read(THE_CALL, generation, present)


def with_a_lost_window(mind: Mind) -> None:
    after_a_read_of(mind)
    mind.move_checkpoint(THE_CALL, None)


def with_a_new_visit_not_read_yet(mind: Mind) -> None:
    after_a_read_of(mind)
    mind.move_checkpoint(THE_CALL, Joined())


def with_a_new_visit_read_by_nobody(mind: Mind) -> None:
    after_a_read_of(mind)
    mind.move_checkpoint(THE_CALL, Reading("generation-4", 1))


def with_no_grant_yet(mind: Mind) -> None:
    mind.move_checkpoint(THE_CALL, Reading("generation-3", 5))
    mind.window_read(THE_CALL, "generation-3", THE_CIRCLE)


@pytest.mark.parametrize(
    ("arranged", "generation", "stamp"),
    [
        (after_a_read_of, "generation-3", Stamp(HIS_PARTY, THE_CIRCLE, THE_CIRCLE, HIS_PARTY)),
        (
            partial(after_a_read_of, present=None),
            "generation-3",
            Stamp(speaker=HIS_PARTY, origin=HIS_PARTY),
        ),
        (
            partial(after_a_read_of, present=(party(ADA), party(BO))),
            "generation-3",
            Stamp(HIS_PARTY, (party(ADA), party(BO)), (party(ADA), party(BO)), HIS_PARTY),
        ),
        (with_a_lost_window, None, Stamp(speaker=HIS_PARTY, origin=HIS_PARTY)),
        (with_a_new_visit_not_read_yet, None, Stamp(speaker=HIS_PARTY, origin=HIS_PARTY)),
        (with_a_new_visit_read_by_nobody, "generation-4", Stamp(speaker=HIS_PARTY, origin=HIS_PARTY)),
        (with_no_grant_yet, "generation-3", Stamp(None, THE_CIRCLE, THE_CIRCLE, None)),
    ],
    ids=[
        "a read window serves his circle",
        "a window that serves none leaves the circle unknown",
        "a circle served without him is recorded as served",
        "a lost window",
        "a joined place not read since",
        "a new visit nothing has read yet",
        "no grant yet",
    ],
)
def test_an_act_of_his_goes_out_in_the_visit_and_with_the_circle_of_the_places_latest_read(arranged, generation, stamp):
    """TURNS-151, TURNS-152."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    arranged(mind)

    assert mind.own_act(THE_CALL) == (generation, stamp)


def test_an_act_of_his_after_a_restart_names_no_circle_until_the_place_is_read_again():
    resumed = TurnState(checkpoints={THE_CALL: Reading("generation-3", 5)})
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS, resumed=resumed)
    mind.known_as(HIS_PARTY.principal)

    before = mind.own_act(THE_CALL)
    mind.window_read(THE_CALL, "generation-3", THE_CIRCLE)

    assert before == ("generation-3", Stamp(speaker=HIS_PARTY, origin=HIS_PARTY))
    assert mind.own_act(THE_CALL)[1].present == THE_CIRCLE


def test_each_place_of_his_serves_its_own_circle_and_an_act_at_one_names_only_its_people():
    cy, dee = party(secrets.token_hex(8)), party(secrets.token_hex(8))
    second_in_a = AppPlace(CALL.app, PlaceRef(kind="call", id="room-9"))
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.known_as(HIS_PARTY.principal)
    for at, circle in ((THE_CALL, THE_CIRCLE), (second_in_a, (cy, HIS_PARTY)), (CALL_AT_B, (dee, HIS_PARTY))):
        mind.move_checkpoint(at, Reading("generation-1", 1))
        mind.window_read(at, "generation-1", circle)

    stamps = [mind.own_act(at)[1] for at in (THE_CALL, second_in_a, CALL_AT_B)]

    assert [stamp.principals() for stamp in stamps] == [
        (HIS_PARTY.principal, party(ADA).principal, party(BO).principal),
        (HIS_PARTY.principal, cy.principal),
        (HIS_PARTY.principal, dee.principal),
    ]


def test_a_later_read_of_the_visit_replaces_the_circle_its_acts_name():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    after_a_read_of(mind)

    mind.window_read(THE_CALL, "generation-3", (party(ADA), HIS_PARTY))

    assert mind.own_act(THE_CALL)[1].present == (party(ADA), HIS_PARTY)


TABLE_AT_A = AppPlace(CALL.app, PlaceRef(kind="table", id="table-1"))
CALL_AT_B = AppPlace(OTHER_CALL.app, OTHER_CALL.place)


def _claimed(mind: Mind, app: str, now: float) -> tuple[AppPlace, Occasion] | None:
    claim = mind.claim(app, now)
    return None if claim is None else (claim[0], claim[1].occasion)


def test_one_turn_runs_at_a_time_and_the_next_goes_to_the_place_that_waited_longest_once_it_ended():
    """TURNS-6."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(CALL_AT_B, Waiting(1), NOW)
    mind.due(TABLE_AT_A, Waiting(2), NOW)

    assert mind.claim(TABLE_AT_A.app, NOW) is None
    assert _claimed(mind, CALL_AT_B.app, NOW) == (CALL_AT_B, Waiting(1))
    assert mind.claim(TABLE_AT_A.app, NOW) is None

    mind.release()

    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(2))


CALL_AT_A = AppPlace(CALL.app, CALL.place)
SAID = Lines("generation-1", frozenset({1}), missed=False)


def _mind_with_a_voice_at_a() -> Mind:
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.voice_at(CALL.app, voice=True)
    return mind


def test_a_written_turn_is_to_be_cut_once_a_spoken_place_is_due_and_not_before():
    mind = _mind_with_a_voice_at_a()
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))
    mind.due(CALL_AT_B, Waiting(1), NOW)
    assert not mind.cut_wanted().is_set()

    mind.due(CALL_AT_A, SAID, NOW)

    assert mind.cut_wanted().is_set()


def test_no_cut_is_wanted_where_no_voice_is_or_while_a_spoken_turn_runs():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    mind.claim(TABLE_AT_A.app, NOW)
    mind.due(CALL_AT_A, SAID, NOW)
    assert not mind.cut_wanted().is_set()
    spoken = _mind_with_a_voice_at_a()
    spoken.due(CALL_AT_A, SAID, NOW)
    spoken.claim(CALL.app, NOW)

    spoken.due(TABLE_AT_A, Waiting(1), NOW)
    spoken.due(CALL_AT_A, SAID, NOW)

    assert not spoken.cut_wanted().is_set()


def test_a_cut_written_turn_is_due_again_behind_the_spoken_place_and_is_not_cut_for_the_next_one():
    mind = _mind_with_a_voice_at_a()
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    mind.claim(TABLE_AT_A.app, NOW)
    mind.due(CALL_AT_A, SAID, NOW)

    mind.cut_for_spoken()
    mind.release()

    assert _claimed(mind, CALL.app, NOW) == (CALL_AT_A, SAID)
    mind.release()
    assert _claimed(mind, CALL.app, NOW) == (TABLE_AT_A, Waiting(1))
    mind.due(CALL_AT_A, SAID, NOW)
    assert not mind.cut_wanted().is_set()


CUT_IN_FLIGHT = Unanswered(TURN_CANCELLED_CODE)
CALLED_AGAIN = (CALL_AT_B, Waiting(1))
TABLE_WAITING = (TABLE_AT_A, Waiting(2))


@pytest.mark.parametrize(
    ("taken", "due_after"),
    [
        ((), [CALLED_AGAIN, TABLE_WAITING]),
        ((said(CALL, 1, "a line of someone else's"),), [CALLED_AGAIN, TABLE_WAITING]),
        ((ActDone(CALL.app, "say", {}, CUT_IN_FLIGHT, READ_AT),), [TABLE_WAITING]),
        ((SaidAloud(CALL.app, CALL.place, "Hello.", CUT_IN_FLIGHT, READ_AT),), [TABLE_WAITING]),
    ],
    ids=["before it spoke", "after others spoke", "after a call", "after a sentence"],
)
def test_a_turn_cut_before_it_spoke_leaves_its_place_due_first_and_any_other_cut_turn_leaves_none(
    taken: tuple[Entry, ...], due_after: list[tuple[AppPlace, Occasion]]
):
    """TURNS-38, TURNS-164."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(CALL_AT_B, Waiting(1), NOW)
    mind.due(TABLE_AT_A, Waiting(2), NOW)
    assert _claimed(mind, CALL_AT_B.app, NOW) == (CALL_AT_B, Waiting(1))
    mind.take(taken)

    mind.cut()
    mind.release()

    assert [(at, due.occasion) for at, due in mind.turn_state().turns.due.items()] == due_after


@pytest.mark.parametrize(
    ("released_before_it", "due_after"),
    [(False, []), (True, [(CALL_AT_A, SAID)])],
    ids=["a sentence of its own", "a sentence an earlier turn left"],
)
def test_a_turn_cut_with_a_sentence_on_its_way_is_due_again_only_when_the_sentence_is_not_its_own(
    released_before_it: bool, due_after: list[tuple[AppPlace, Occasion]]
):
    """TURNS-165."""
    mind = _mind_with_a_voice_at_a()
    if released_before_it:
        one_sentence_sent(mind, CALL_AT_A)
    mind.due(CALL_AT_A, SAID, NOW)
    assert _claimed(mind, CALL.app, NOW) == (CALL_AT_A, SAID)
    if not released_before_it:
        one_sentence_sent(mind, CALL_AT_A)

    mind.cut()
    mind.release()

    assert [(at, due.occasion) for at, due in mind.turn_state().turns.due.items()] == due_after


def test_a_turn_without_an_answer_is_due_again_once_the_running_turn_ends_and_a_newer_occasion_stays():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))

    mind.due(TABLE_AT_A, Waiting(2), NOW)
    mind.due_again(TABLE_AT_A, Waiting(1), NOW)
    mind.due_again(CALL_AT_B, Waiting(1), NOW)
    assert mind.claim(TABLE_AT_A.app, NOW) is None
    mind.release()

    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(2))
    mind.release()
    assert _claimed(mind, CALL_AT_B.app, NOW) == (CALL_AT_B, Waiting(1))


@pytest.mark.parametrize(
    ("failed_on_the_app_before", "due_after"),
    [(True, []), (False, [TABLE_AT_A])],
    ids=["after a failure on the app it is spent", "with none before it is still there"],
)
def test_a_turn_without_an_answer_neither_spends_nor_restores_the_once_of_a_failure_on_the_app(
    failed_on_the_app_before: bool, due_after: list[AppPlace]
):
    """TURNS-194, TURNS-195."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))
    if failed_on_the_app_before:
        mind.cut(failed=True)
        mind.release()
        assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))
    mind.due_again(TABLE_AT_A, Waiting(1), NOW)
    mind.release()
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))

    mind.cut(failed=True)
    mind.release()

    assert list(mind.turn_state().turns.due) == due_after


def test_the_wait_after_a_turn_without_an_answer_holds_every_claim_until_it_is_over_whatever_ends_the_turn():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    mind.due(CALL_AT_B, Waiting(1), NOW)
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))

    wait = mind.unanswered(budget_spent=False, now=NOW)
    mind.release()
    before_the_end = NOW + wait / 2

    assert mind.claim(CALL_AT_B.app, before_the_end) is None
    assert mind.pause_left(CALL_AT_B.app, before_the_end) == wait / 2
    assert _claimed(mind, CALL_AT_B.app, NOW + wait) == (CALL_AT_B, Waiting(1))


def test_the_wait_after_turns_without_an_answer_doubles_per_turn_in_a_row_and_starts_over_after_an_answer():
    """TURNS-37, TURNS-38."""
    mind = Mind(1_000, 1_000, BACKOFF_CAP_SECONDS * 4)

    waits = [mind.unanswered(budget_spent=False, now=NOW) for _ in range(2)]
    mind.answered(A_TURN)
    waits.append(mind.unanswered(budget_spent=True, now=NOW))

    assert waits == [BACKOFF_BASE_SECONDS, 2 * BACKOFF_BASE_SECONDS, BACKOFF_BASE_SECONDS]


def test_the_wait_after_a_spent_budget_reaches_its_cap_and_after_any_other_stop_the_backoff_cap():
    """TURNS-37."""
    cap = BACKOFF_CAP_SECONDS * 4
    mind = Mind(1_000, 1_000, budget_pause_cap_seconds=cap)

    other_stops = [mind.unanswered(budget_spent=False, now=NOW) for _ in range(10)]
    mind.answered(A_TURN)
    budget_stops = [mind.unanswered(budget_spent=True, now=NOW) for _ in range(10)]

    assert (max(other_stops), max(budget_stops)) == (BACKOFF_CAP_SECONDS, cap)


@pytest.mark.parametrize("ending", [Mind.wake, Mind.release], ids=["the end of a wait", "the end of a turn"])
def test_the_end_of_a_wait_or_a_turn_wakes_every_loop_of_the_agent(ending):
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    events = [mind.wake_event(), mind.wake_event()]

    ending(mind)

    assert [each.is_set() for each in events] == [True, True]


def test_a_place_dropped_while_no_turn_runs_wakes_every_loop_and_one_dropped_during_a_turn_wakes_none():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    events = [mind.wake_event(), mind.wake_event()]
    mind.due(CALL_AT_B, Lines("generation-1", frozenset({1}), missed=False), NOW)
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    assert mind.claim(CALL_AT_B.app, NOW) is not None

    mind.undue(lambda at: at == TABLE_AT_A)
    assert [each.is_set() for each in events] == [False, False]

    mind.release()
    for each in events:
        each.clear()
    mind.undue(lambda at: at == CALL_AT_B)
    assert [each.is_set() for each in events] == [False, False]

    mind.due(TABLE_AT_A, Waiting(2), NOW)
    mind.undue(lambda at: at == TABLE_AT_A)
    assert [each.is_set() for each in events] == [True, True]
    assert mind.claim(TABLE_AT_A.app, NOW) is None


@pytest.mark.parametrize("running", [False, True], ids=["no turn running", "a turn running"])
def test_an_app_that_parks_with_a_due_place_wakes_every_loop_only_while_no_turn_runs(running):
    """TURNS-162."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.due(CALL_AT_B, Waiting(1), NOW)
    if running:
        assert mind.claim(CALL_AT_B.app, NOW) is not None
    mind.due(CALL_AT_A, SAID, NOW)
    wake = mind.wake_event()

    mind.set_parked(CALL.app, parked=True)

    assert wake.is_set() is not running


def test_unparking_an_app_with_a_spoken_place_due_asks_the_running_written_turn_for_a_cut():
    """TURNS-162, TURNS-48."""
    mind = _mind_with_a_voice_at_a()
    mind.due(CALL_AT_B, Waiting(1), NOW)
    mind.claim(CALL_AT_B.app, NOW)
    mind.set_parked(CALL.app, parked=True)
    mind.due(CALL_AT_A, SAID, NOW)
    assert not mind.cut_wanted().is_set()

    mind.set_parked(CALL.app, parked=False)

    assert mind.cut_wanted().is_set()


def test_a_mind_holding_lines_views_and_due_places_shows_no_name_no_text_and_no_state_in_its_repr():
    marker = secrets.token_hex(8)
    table = PlaceRef(kind="table", id="table-1")
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.take(
        (
            KeptLine(CALL, 1, READ_AT, marker, "message", marker, own=False, spoken=False, cut=False, act=False),
            ViewSeen(CALL.app, table, PlaceView(revision=1, awaits_you=True, state={"hand": marker}), READ_AT),
        )
    )
    mind.due(CALL_AT_B, Lines(OTHER_CALL.generation, frozenset({1}), missed=False), NOW)

    assert marker not in repr(mind)


def test_he_holds_the_apps_where_he_has_an_active_place_other_than_the_one_asking_until_it_is_recorded_gone():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)

    mind.stand_at(CALL.app, holds=True)
    mind.stand_at(OTHER_CALL.app, holds=True)
    mind.stand_at(OTHER_CALL.app, holds=True)

    assert mind.held_apps(CALL.app) == {OTHER_CALL.app}
    assert mind.held_apps("https://third.test/mcp") == {CALL.app, OTHER_CALL.app}

    mind.stand_at(OTHER_CALL.app, holds=False)
    mind.stand_at("https://third.test/mcp", holds=False)

    assert mind.held_apps(CALL.app) == frozenset()


LINE_BYTES = entry_size(said(CALL, 1, "x"))


def a_lines_turn(mind: Mind, *seqs: int) -> TurnTold:
    return TurnTold(
        READ_AT,
        CALL.app,
        CALL.place,
        Lines(CALL.generation, frozenset(seqs), missed=False),
        aloud=False,
        through=mind.history.taken,
    )


def answer_turn_for(mind: Mind, first_seq: int) -> list[str]:
    """Takes one line, has the turn for it answered and returns the messages that turn was sent."""
    mind.take((said(CALL, first_seq, "x"),))
    turn = a_lines_turn(mind, first_seq)
    sent = message_texts(told("Mozart", mind.present, turn, {}).messages)
    mind.answered(turn)
    return list(sent)


def seqs_told(message: str) -> list[int]:
    return [each[1] for each in json.loads(message)["entries"]]


def test_passing_the_history_bound_changes_the_earlier_messages_once_and_later_turns_append_again():
    """TURNS-16."""
    mind = Mind(3 * LINE_BYTES, 2 * LINE_BYTES, BUDGET_PAUSE_CAP_SECONDS)
    for seq in (1, 2, 3):
        sent = answer_turn_for(mind, seq)
    third_as_sent = sent[-1]

    stepped = answer_turn_for(mind, 4)
    appended = answer_turn_for(mind, 5)

    assert [json.loads(stepped[0])["older_dropped"], stepped[1]] == [True, third_as_sent]
    assert [seqs_told(each) for each in stepped[1:]] == [[3], [4]]
    assert appended[:-1] == stepped
    assert seqs_told(appended[-1]) == [5]


def test_a_turn_in_flight_whose_message_left_in_a_step_is_not_told_and_every_entry_is_told_once():
    """TURNS-10."""
    mind = Mind(6 * LINE_BYTES, 3 * LINE_BYTES, BUDGET_PAUSE_CAP_SECONDS)
    mind.take((said(CALL, 1, "x"), said(CALL, 2, "x")))
    in_flight = a_lines_turn(mind, 2)
    mind.take(tuple(said(CALL, seq, "x") for seq in range(3, 9)))
    mind.answered(in_flight)
    mind.take((said(CALL, 9, "x"),))

    sent = message_texts(told("Mozart", mind.present, a_lines_turn(mind, 9), {}).messages)

    told_seqs = [seq for each in sent[1:] for seq in seqs_told(each)]
    assert told_seqs == [entry.seq for entry in mind.history.entries]


def test_a_turn_whose_message_a_step_cut_names_only_the_lines_it_still_tells():
    mind = Mind(6 * LINE_BYTES, 4 * LINE_BYTES, BUDGET_PAUSE_CAP_SECONDS)
    mind.take(tuple(said(CALL, seq, "x") for seq in range(1, 7)))
    in_flight = a_lines_turn(mind, *range(1, 7))
    mind.take(tuple(said(CALL, seq, "x") for seq in range(7, 10)))
    mind.answered(in_flight)

    sent = message_texts(told("Mozart", mind.present, a_lines_turn(mind, 9), {}).messages)

    message = sent[1]
    assert (json.loads(message)["woke"]["seqs"], seqs_told(message)) == ([6], [6])


def test_a_newest_message_past_the_kept_bytes_loses_its_oldest_entries_and_keeps_its_newest():
    """TURNS-16."""
    mind = Mind(4 * LINE_BYTES, 2 * LINE_BYTES, BUDGET_PAUSE_CAP_SECONDS)
    answer_turn_for(mind, 1)
    mind.take(tuple(said(CALL, seq, "x") for seq in range(2, 7)))

    sent = message_texts(told("Mozart", mind.present, a_lines_turn(mind, 6), {}).messages)

    assert [seqs_told(each) for each in sent[1:]] == [[5, 6]]
    assert json.loads(sent[0])["older_dropped"] is True


def test_the_newest_entry_stays_when_it_alone_is_past_the_kept_bytes():
    """TURNS-16."""
    mind = Mind(4 * LINE_BYTES, 1, BUDGET_PAUSE_CAP_SECONDS)
    mind.take(tuple(said(CALL, seq, "x") for seq in range(1, 6)))

    sent = message_texts(told("Mozart", mind.present, a_lines_turn(mind, 5), {}).messages)

    assert [seqs_told(each) for each in sent[1:]] == [[5]]


def one_sentence_sent(mind: Mind, at: AppPlace) -> None:
    """The sender at the place sent a sentence, which stays in flight."""
    mind.sentences_released(at, ("One.",), 100.0, 30.0, None, READ_AT, replacing=False)
    sentence, _ = mind.sentence_to_send(at, 0.0)
    assert sentence is not None


def test_a_change_of_the_speech_record_wakes_the_sender_of_its_place_only_and_not_the_minds_own_change():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    here, there = AppPlace(CALL.app, CALL.place), AppPlace(OTHER_CALL.app, OTHER_CALL.place)
    waiting_here, waiting_there = mind.speech_wake(here), mind.speech_wake(there)
    mind.changed().clear()

    mind.sentences_released(here, ("One.",), 100.0, 30.0, None, READ_AT, replacing=False)

    assert (waiting_here.is_set(), waiting_there.is_set(), mind.changed().is_set()) == (True, False, False)


def test_a_place_dropped_from_the_due_places_keeps_its_decided_hold():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    here = AppPlace(CALL.app, CALL.place)
    mind.hold_decided(here, HoldKey(CALL.generation, "hold-1"))
    mind.due(here, Waiting(1), NOW)

    mind.undue(lambda at: at == here)

    assert mind.hold_decided_key(here) == HoldKey(CALL.generation, "hold-1")


def test_a_place_that_leaves_the_standing_forgets_its_decided_hold_and_keeps_the_request_in_flight():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    here, there = AppPlace(CALL.app, CALL.place), AppPlace(OTHER_CALL.app, OTHER_CALL.place)
    for at in (here, there):
        one_sentence_sent(mind, at)
        mind.hold_decided(at, HoldKey(CALL.generation, "hold-1"))

    mind.left(lambda at: at == here)

    assert (mind.hold_decided_key(here), mind.hold_decided_key(there)) == (None, HoldKey(CALL.generation, "hold-1"))
    request, _ = mind.speech_answered(here, Answered.SPOKEN)
    assert request.sentence.text == "One."


def test_a_place_becomes_due_once_however_often_it_is_made_due_and_again_after_its_turn_claimed_it():
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    lines = Lines("generation-1", frozenset({1}), missed=False)

    first = mind.due(CALL_AT_B, lines, NOW)
    joined = mind.due(CALL_AT_B, Lines("generation-1", frozenset({2}), missed=False), NOW)
    held = mind.due_without_a_line(CALL_AT_B, "generation-1", NOW)
    assert (first, joined, held) == (True, False, False)

    assert _claimed(mind, CALL_AT_B.app, NOW) is not None
    mind.release()
    assert mind.due_without_a_line(CALL_AT_B, "generation-1", NOW) is True


def test_an_active_place_of_any_kind_in_another_app_is_named_as_held_elsewhere_and_a_parked_app_s_is_not():
    """TURNS-1"""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    table = PlaceRef(kind="table", id="table-1")
    mind.hold_places(OTHER_CALL.app, frozenset({table}))

    assert mind.active_place_elsewhere(CALL.app) == AppPlace(OTHER_CALL.app, table)
    assert mind.active_place_elsewhere(OTHER_CALL.app) is None

    mind.hold_places(OTHER_CALL.app, frozenset())

    assert mind.active_place_elsewhere(CALL.app) is None


def test_a_place_claimed_in_another_app_is_named_as_held_until_released_or_read_again():
    """TURNS-1"""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)

    mind.claim_places(OTHER_CALL.app, frozenset({OTHER_CALL.place}))
    assert mind.active_place_elsewhere(CALL.app) == AppPlace(OTHER_CALL.app, OTHER_CALL.place)

    mind.release_places(OTHER_CALL.app, frozenset({OTHER_CALL.place}))
    assert mind.active_place_elsewhere(CALL.app) is None

    mind.claim_places(OTHER_CALL.app, frozenset({OTHER_CALL.place}))
    mind.hold_places(OTHER_CALL.app, frozenset())
    assert mind.active_place_elsewhere(CALL.app) is None


@pytest.mark.parametrize(
    ("appending", "entry_type"),
    [
        (
            lambda mind: partial(
                mind.skill_read,
                AppPlace(CALL.app, CALL.place),
                CALL.app,
                "greeting",
                "skill://greeting/SKILL.md",
                "Greet people by name.",
                READ_AT,
                None,
            ),
            SkillRead,
        ),
        (
            lambda mind: partial(
                mind.tools_loaded, AppPlace(CALL.app, CALL.place), CALL.app, "greeting", ("say", "play"), READ_AT, None
            ),
            ToolsLoaded,
        ),
    ],
    ids=["a skill read", "a tools load"],
)
def test_a_round_after_a_cut_gets_a_call_id_no_kept_entry_holds(appending, entry_type):
    mind = Mind(600, 500, BUDGET_PAUSE_CAP_SECONDS)
    append = appending(mind)
    mind.take((said(CALL, 1, "a" * 250),))
    append()
    mind.take((said(CALL, 2, "b" * 250),))
    append()
    mind.take((said(CALL, 3, "c" * 250),))
    kept_before = len(mind.history.entries)
    append()

    ids = [entry.call_id for entry in mind.history.entries if isinstance(entry, entry_type)]

    assert mind.history.left_out > 0
    assert len(ids) == 2
    assert len(set(ids)) == len(ids)
    assert ids[-1] != round_call_id(kept_before)


def _mind_offered_a_moment_at_a() -> Mind:
    """A mind that has read its two call places, last heard someone at ``CALL_AT_A`` and whose wait has ended."""
    mind = Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS)
    mind.window_heard(OTHER_CALL, (), talking=True, now=NOW)
    mind.window_heard(CALL, (), talking=True, now=NOW + 1)
    mind.offer_moment(NOW + 61)
    return mind


def test_a_moment_that_was_offered_is_claimed_once_at_the_app_of_its_place():
    mind = _mind_offered_a_moment_at_a()

    assert mind.claim(CALL_AT_B.app, NOW + 61) is None
    assert _claimed(mind, CALL_AT_A.app, NOW + 62) == (CALL_AT_A, Quiet(61))
    assert mind.claim(CALL_AT_A.app, NOW + 62) is None


def test_a_line_taken_at_another_place_between_the_waits_end_and_the_claim_takes_the_moment_away():
    mind = _mind_offered_a_moment_at_a()

    mind.window_heard(OTHER_CALL, (line(1, "Anyone?"),), talking=True, now=NOW + 61)

    assert mind.claim(CALL_AT_A.app, NOW + 61) is None
    assert mind.claim(CALL_AT_B.app, NOW + 61) is None


def test_a_turn_claimed_at_another_place_between_the_waits_end_and_the_claim_takes_the_moment_away():
    mind = _mind_offered_a_moment_at_a()
    mind.due(CALL_AT_B, SAID, NOW + 61)
    assert _claimed(mind, CALL_AT_B.app, NOW + 61) == (CALL_AT_B, SAID)

    assert mind.claim(CALL_AT_A.app, NOW + 61) is None
    mind.release()

    assert mind.claim(CALL_AT_A.app, NOW + 61) is None


def test_the_wait_starts_anew_at_the_end_of_a_turn_and_when_the_last_talking_place_is_left():
    mind = _mind_offered_a_moment_at_a()
    anew = mind.wait_anew()
    anew.clear()
    assert _claimed(mind, CALL_AT_A.app, NOW + 61) == (CALL_AT_A, Quiet(60))
    assert not anew.is_set()

    mind.release()

    assert anew.is_set()
    anew.clear()
    mind.left(lambda at: at == CALL_AT_B)
    assert not anew.is_set()
    mind.left(lambda at: at == CALL_AT_A)
    assert anew.is_set()
    assert mind.thinning_quiet_so_far(NOW + 61) is None


def a_line_turn(mind: Mind, seq: int = 1) -> None:
    """A turn for a line is claimed at ``CALL_AT_A``."""
    mind.due(CALL_AT_A, Lines("generation-1", frozenset({seq}), missed=False), NOW)
    assert mind.claim(CALL.app, NOW) is not None


def a_holds_turn(mind: Mind) -> None:
    """A turn that only a hold made due is claimed at ``CALL_AT_A``."""
    assert mind.due_without_a_line(CALL_AT_A, "generation-1", NOW)
    assert mind.claim(CALL.app, NOW) is not None


def releases(mind: Mind, text: str) -> None:
    """The running turn releases a sentence at ``CALL_AT_A``, behind those not said yet."""
    mind.sentences_released(CALL_AT_A, (text,), NOW + 100, 100.0, None, READ_AT, replacing=False)


def sends(mind: Mind) -> None:
    sentence, _ = mind.sentence_to_send(CALL_AT_A, NOW)
    assert sentence is not None


def refused_as_taken(mind: Mind) -> None:
    """The running turn's sentence goes out and the app refuses it as taken."""
    releases(mind, "Mine.")
    sends(mind)
    mind.speech_answered(CALL_AT_A, Answered.TAKEN)


def test_sentences_of_two_turns_that_go_unheard_in_one_refusal_each_keep_the_audience_of_their_own_turn():
    """TURNS-208."""
    mind = _mind_with_a_voice_at_a()
    after_a_read_of(mind)

    def releases_heard_by(listener: str, *texts: str) -> None:
        mind.sentences_released(
            CALL_AT_A, texts, NOW + 100, 100.0, None, (party(listener),), READ_AT, replacing=False
        )

    a_line_turn(mind)
    releases_heard_by(ADA, "Sent.", "Of the first.")
    sends(mind)
    mind.release()
    a_line_turn(mind, 2)
    releases_heard_by(BO, "Of the second.")
    _, unheard = mind.speech_answered(CALL_AT_A, Answered.TAKEN)
    assert unheard is not None
    mind.unheard(CALL_AT_A, unheard, READ_AT)

    said_aloud = [each for each in mind.history.entries if isinstance(each, SaidAloud)]
    assert [(each.text, each.stamp.audience) for each in said_aloud] == [
        ("Of the first.", (party(ADA), HIS_PARTY)),
        ("Of the second.", (party(BO), HIS_PARTY)),
    ]


def a_holds_turn_while_the_answer_waits(mind: Mind) -> None:
    """The line turn's sentence is on its way when a hold makes the place due; the app then refuses it."""
    a_line_turn(mind)
    releases(mind, "The rest.")
    sends(mind)
    assert mind.due_without_a_line(CALL_AT_A, "generation-1", NOW + 1)
    mind.speech_answered(CALL_AT_A, Answered.TAKEN)


def a_holds_sentence_behind_the_refused_one(mind: Mind) -> None:
    a_line_turn(mind)
    releases(mind, "The rest.")
    sends(mind)
    mind.release()
    a_holds_turn(mind)
    releases(mind, "Of the hold.")
    mind.speech_answered(CALL_AT_A, Answered.TAKEN)


def a_refused_moment_while_the_lines_turn_is_owed(mind: Mind) -> None:
    mind.window_heard(CALL, (), talking=True, now=NOW)
    a_line_turn(mind)
    refused_as_taken(mind)
    mind.release()
    mind.offer_moment(NOW + 61)
    claim = mind.claim(CALL.app, NOW + 61)
    assert claim is not None
    assert isinstance(claim[1].occasion, Quiet)
    refused_as_taken(mind)


def a_holds_turn_alone_is_refused(mind: Mind) -> None:
    a_holds_turn(mind)
    refused_as_taken(mind)


def an_older_turn_is_refused_while_a_newer_one_runs(mind: Mind) -> None:
    a_line_turn(mind)
    releases(mind, "Old.")
    sends(mind)
    mind.release()
    a_line_turn(mind, 2)
    mind.speech_answered(CALL_AT_A, Answered.TAKEN)


def a_newer_turns_sentence_drops_with_an_older_refused_one(mind: Mind) -> None:
    a_line_turn(mind)
    releases(mind, "Old.")
    sends(mind)
    mind.release()
    a_line_turn(mind, 2)
    releases(mind, "New.")
    mind.speech_answered(CALL_AT_A, Answered.TAKEN)


@pytest.mark.parametrize(
    ("arranged", "owed"),
    [
        (a_holds_turn_while_the_answer_waits, True),
        (a_holds_sentence_behind_the_refused_one, True),
        (a_refused_moment_while_the_lines_turn_is_owed, True),
        (a_newer_turns_sentence_drops_with_an_older_refused_one, True),
        (a_holds_turn_alone_is_refused, False),
        (an_older_turn_is_refused_while_a_newer_one_runs, False),
    ],
    ids=[
        "a holds turn leaves it",
        "a sentence of a holds turn drops with it",
        "a moment leaves it",
        "a newer turns sentence drops with an older one",
        "a holds turn earns none",
        "a late refusal of an older turn",
    ],
)
def test_one_more_turn_is_owed_only_for_a_refused_sentence_of_the_newest_turn_for_a_line(arranged, owed: bool):
    """TURNS-198, TURNS-201, TURNS-202."""
    mind = _mind_with_a_voice_at_a()
    arranged(mind)
    mind.release()
    while mind.claim(CALL.app, NOW + 61) is not None:
        mind.release()

    assert mind.owed_once_free(CALL_AT_A) is owed
    assert mind.read_free(CALL_AT_A, "generation-1", NOW + 61) is owed
    assert not mind.owed_once_free(CALL_AT_A)


def test_a_refused_turn_that_fails_on_its_app_is_answered_once_for_its_line_and_owes_nothing_more():
    """TURNS-200, TURNS-201."""
    mind = _mind_with_a_voice_at_a()
    a_line_turn(mind)
    refused_as_taken(mind)
    mind.cut(failed=True)
    mind.release()

    assert not mind.read_free(CALL_AT_A, "generation-1", NOW)

    assert _claimed(mind, CALL.app, NOW) == (CALL_AT_A, SAID)
    mind.release()
    assert not mind.owed_once_free(CALL_AT_A)
    assert mind.claim(CALL.app, NOW) is None


def taken_over(mind: Mind) -> Mind:
    """The mind of a pod that takes him over from what the store keeps of ``mind``'s turns."""
    stored = stored_turns(kept_turns(mind.turn_state(), None))
    return Mind(1_000, 1_000, BUDGET_PAUSE_CAP_SECONDS, resumed=resumed_turns(turns_from_stored(stored), NOW, READ_AT))


@pytest.mark.parametrize(
    ("read_free_before", "due_after"),
    [(False, None), (True, (CALL_AT_A, Lines("generation-1", frozenset(), missed=False)))],
    ids=["before the place was read free it is lost", "after it was read free it is due"],
)
def test_what_is_owed_is_held_in_memory_alone(read_free_before: bool, due_after):
    """TURNS-205."""
    mind = _mind_with_a_voice_at_a()
    a_line_turn(mind)
    refused_as_taken(mind)
    mind.release()
    if read_free_before:
        assert mind.read_free(CALL_AT_A, "generation-1", NOW)

    after = taken_over(mind)

    assert not after.owed_once_free(CALL_AT_A)
    assert _claimed(after, CALL.app, NOW) == due_after


def test_a_written_turn_elsewhere_gives_way_once_the_place_falls_free():
    """TURNS-48."""
    mind = _mind_with_a_voice_at_a()
    a_line_turn(mind)
    refused_as_taken(mind)
    mind.release()
    mind.due(TABLE_AT_A, Waiting(1), NOW)
    assert _claimed(mind, TABLE_AT_A.app, NOW) == (TABLE_AT_A, Waiting(1))
    assert not mind.cut_wanted().is_set()

    mind.read_free(CALL_AT_A, "generation-1", NOW)

    assert mind.cut_wanted().is_set()
