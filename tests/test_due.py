"""Which place has a turn due, when the next turn starts, and what a pod that takes him over keeps of his turns."""

from __future__ import annotations

import secrets
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from functools import partial

import pytest
from agents.member import PartyKind, PlaceRef

from personas.decision import AppPlace, Joined, Restarted
from personas.due import (
    Claim,
    Due,
    Heard,
    Silence,
    Turns,
    TurnState,
    WaitReason,
    claimed,
    claimed_moment,
    cut_for_spoken,
    cut_unanswered,
    due_again,
    due_without_a_line,
    kept_turns,
    left_silence,
    left_standing,
    moment_offered,
    moment_place,
    owed_once_free,
    parked_at,
    pause_deadline,
    pause_left,
    paused_for,
    quiet_for,
    read_free,
    read_in_silence,
    released,
    resumed_silence,
    resumed_turns,
    sync_waiting_views,
    thinning_quiet_for,
    turn_began,
    turns_refused,
    view_in_silence,
    wait_length,
    waited,
    with_due,
    without_due,
    yields_to_spoken,
)
from personas.entries import History, KeptLine, Lines, Quiet, Reading, Stamp, Visit, Waiting
from tests.support.history import ONCE_DROPPED, TABLE, said
from tests.support.standings import APP, active, line, party, paused

CALL_AT_A = AppPlace("https://a.test/mcp", PlaceRef(kind="call", id="room-1"))
CALL_AT_B = AppPlace("https://b.test/mcp", PlaceRef(kind="call", id="room-2"))
TABLE_AT_A = AppPlace("https://a.test/mcp", PlaceRef(kind="table", id="table-1"))
NOW = 1000.0
RESUMED_AT = datetime(2026, 1, 1, tzinfo=UTC)


def _nothing_spoken(_at: AppPlace, _due: Due) -> bool:
    return False


def _spoken_at(*places: AppPlace):
    return lambda at, _due: at in places


def _due_in_order(*due: tuple[AppPlace, Lines | Waiting]) -> Turns:
    turns = Turns()
    for at, occasion in due:
        turns = with_due(turns, at, occasion, NOW)
    return turns


def _occasions(turns: Turns) -> dict[AppPlace, Lines | Waiting]:
    return {at: held.occasion for at, held in turns.due.items()}


def test_lines_due_at_a_place_in_one_generation_join_and_keep_the_place_where_it_was_in_the_order():
    turns = _due_in_order(
        (CALL_AT_A, Lines("g1", frozenset({1}), missed=False)), (CALL_AT_B, Lines("g1", frozenset({4}), missed=False))
    )

    turns = with_due(turns, CALL_AT_A, Lines("g1", frozenset({2, 3}), missed=True), NOW)

    assert _occasions(turns) == {
        CALL_AT_A: Lines("g1", frozenset({1, 2, 3}), missed=True),
        CALL_AT_B: Lines("g1", frozenset({4}), missed=False),
    }
    assert list(turns.due) == [CALL_AT_A, CALL_AT_B]


def test_lines_of_another_generation_and_a_newer_revision_replace_what_was_due_at_the_place_in_its_position():
    turns = _due_in_order(
        (CALL_AT_A, Lines("g1", frozenset({1}), missed=True)), (TABLE_AT_A, Waiting(1)), (CALL_AT_B, Waiting(5))
    )

    turns = with_due(turns, CALL_AT_A, Lines("g2", frozenset({1}), missed=False), NOW)
    turns = with_due(turns, TABLE_AT_A, Waiting(2), NOW)

    assert _occasions(turns) == {
        CALL_AT_A: Lines("g2", frozenset({1}), missed=False),
        TABLE_AT_A: Waiting(2),
        CALL_AT_B: Waiting(5),
    }
    assert list(turns.due) == [CALL_AT_A, TABLE_AT_A, CALL_AT_B]


def test_a_turn_without_an_answer_makes_its_place_due_again_with_what_it_was_for_at_the_back_of_the_order():
    turns = _due_in_order((CALL_AT_B, Waiting(1)))

    for occasion in (Waiting(2), Lines("g1", frozenset({3}), missed=True)):
        again = due_again(turns, CALL_AT_A, occasion, NOW, after_failure=False)

        assert _occasions(again) == {CALL_AT_B: Waiting(1), CALL_AT_A: occasion}
        assert list(again.due) == [CALL_AT_B, CALL_AT_A]


def test_a_place_that_became_due_meanwhile_keeps_its_newer_occasion_and_only_lines_of_its_generation_join_the_retry():
    turns = _due_in_order(
        (CALL_AT_A, Lines("g2", frozenset({5}), missed=False)),
        (TABLE_AT_A, Waiting(3)),
        (CALL_AT_B, Lines("g1", frozenset({7}), missed=False)),
    )

    turns = due_again(turns, CALL_AT_A, Lines("g1", frozenset({1}), missed=False), NOW, after_failure=False)
    turns = due_again(turns, TABLE_AT_A, Waiting(2), NOW, after_failure=False)
    turns = due_again(turns, CALL_AT_B, Lines("g1", frozenset({4}), missed=True), NOW, after_failure=False)

    assert _occasions(turns) == {
        CALL_AT_A: Lines("g2", frozenset({5}), missed=False),
        TABLE_AT_A: Waiting(3),
        CALL_AT_B: Lines("g1", frozenset({4, 7}), missed=True),
    }
    assert list(turns.due) == [CALL_AT_A, TABLE_AT_A, CALL_AT_B]


def test_lines_of_one_generation_join_in_the_trace_of_the_newer_lines_whichever_was_due_first():
    older, newer = "trace-of-the-older-lines", "trace-of-the-newer-lines"
    turns = _due_in_order((CALL_AT_A, Lines("g1", frozenset({1, 2}), missed=False, traceparent=older)))
    newer_lines = Lines("g1", frozenset({3}), missed=False, traceparent=newer, named=True)

    joined = with_due(turns, CALL_AT_A, newer_lines, NOW)
    retried = due_again(
        _due_in_order((CALL_AT_A, newer_lines)),
        CALL_AT_A,
        Lines("g1", frozenset({1, 2}), missed=False, traceparent=older),
        NOW,
        after_failure=False,
    )

    for after in (joined, retried):
        assert _occasions(after) == {CALL_AT_A: Lines("g1", frozenset({1, 2, 3}), missed=False, traceparent=newer)}
        assert _occasions(after)[CALL_AT_A].named is True


def _since(turns: Turns, at: AppPlace) -> float:
    return turns.due[at].since


def test_a_join_and_a_replacement_keep_the_earliest_moment_the_place_became_due():
    """LOG-27."""
    turns = with_due(Turns(), CALL_AT_A, Lines("g1", frozenset({1}), missed=False), NOW)
    turns = with_due(turns, TABLE_AT_A, Waiting(1), NOW + 1)

    joined = with_due(turns, CALL_AT_A, Lines("g1", frozenset({2}), missed=False), NOW + 5)
    replaced = with_due(turns, CALL_AT_A, Lines("g2", frozenset({1}), missed=False), NOW + 5)
    revised = with_due(turns, TABLE_AT_A, Waiting(2), NOW + 5)

    assert (_since(joined, CALL_AT_A), _since(replaced, CALL_AT_A), _since(revised, TABLE_AT_A)) == (NOW, NOW, NOW + 1)


def test_a_turn_due_again_waits_from_the_moment_given_and_a_place_due_meanwhile_keeps_its_own_moment():
    turns = with_due(Turns(), CALL_AT_B, Waiting(1), NOW)
    turns = with_due(turns, CALL_AT_A, Lines("g1", frozenset({2}), missed=False), NOW + 2)

    again = due_again(turns, TABLE_AT_A, Waiting(1), NOW + 30, after_failure=False)
    joined = due_again(again, CALL_AT_A, Lines("g1", frozenset({1}), missed=False), NOW + 30, after_failure=False)
    newer = due_again(again, CALL_AT_B, Waiting(0), NOW + 30, after_failure=False)

    assert (_since(again, TABLE_AT_A), _since(joined, CALL_AT_A), _since(newer, CALL_AT_B)) == (NOW + 30, NOW + 2, NOW)


def test_a_place_is_made_due_without_a_line_unless_it_is_due_already_when_the_turn_it_has_is_the_one():
    lines = Lines("g1", frozenset({4}), missed=False)
    turns = with_due(Turns(), CALL_AT_B, Waiting(1), NOW)

    held = due_without_a_line(turns, CALL_AT_A, "g1", NOW + 1)
    already = due_without_a_line(held, CALL_AT_B, "g1", NOW + 2)
    joined = with_due(held, CALL_AT_A, lines, NOW + 3)

    assert _occasions(held) == {CALL_AT_B: Waiting(1), CALL_AT_A: Lines("g1", frozenset(), missed=False)}
    assert already is held
    assert _occasions(joined)[CALL_AT_A] == Lines("g1", frozenset({4}), missed=False)
    assert list(joined.due) == [CALL_AT_B, CALL_AT_A]


def test_a_turn_no_line_made_due_that_ended_without_an_answer_is_not_due_again():
    """TURNS-167."""
    turns = with_due(Turns(), CALL_AT_B, Waiting(1), NOW)
    no_line = Lines("g1", frozenset(), missed=False)

    assert due_again(turns, CALL_AT_A, no_line, NOW + 5, after_failure=False) is turns


def test_a_later_turn_for_a_line_ends_what_an_earlier_one_is_owed():
    """TURNS-201."""
    owed = turns_refused(turn_began({}, CALL_AT_A, _lines(1), 1), CALL_AT_A, {1})

    later = turn_began(owed, CALL_AT_A, _lines(2), 2)

    assert (owed_once_free(owed, CALL_AT_A), owed_once_free(later, CALL_AT_A)) == (True, False)
    assert read_free(later, CALL_AT_A, "g1") == ({}, False)


def test_the_claimed_turn_says_since_when_it_was_due():
    turns = with_due(Turns(), CALL_AT_A, Waiting(1), NOW - 7)

    _, _, due = claimed(turns, CALL_AT_A.app, NOW, _nothing_spoken) or pytest.fail("the place is due")

    assert due.since == NOW - 7


def test_the_turn_goes_to_the_place_that_waited_longest_and_only_in_its_app():
    turns = _due_in_order((CALL_AT_B, Waiting(1)), (CALL_AT_A, Waiting(2)))

    assert claimed(turns, CALL_AT_A.app, NOW, _nothing_spoken) is None
    after, at, due = claimed(turns, CALL_AT_B.app, NOW, _nothing_spoken) or pytest.fail(
        "the oldest place is at its app"
    )
    assert (after.running, at, due.occasion) == (CALL_AT_B, CALL_AT_B, Waiting(1))
    assert _occasions(after) == {CALL_AT_A: Waiting(2)}


def test_no_turn_starts_while_one_runs_or_when_nothing_is_due():
    assert (
        claimed(
            replace(_due_in_order((CALL_AT_A, Waiting(1))), running=TABLE_AT_A), CALL_AT_A.app, NOW, _nothing_spoken
        )
        is None
    )
    assert claimed(Turns(), CALL_AT_A.app, NOW, _nothing_spoken) is None


@pytest.mark.parametrize(
    ("turns", "reason"),
    [
        (_due_in_order((CALL_AT_A, Waiting(1))), WaitReason.NONE),
        (_due_in_order((CALL_AT_B, Waiting(1)), (CALL_AT_A, Waiting(2))), WaitReason.OLDER_DUE),
        (replace(_due_in_order((CALL_AT_A, Waiting(1))), running=TABLE_AT_A), WaitReason.TURN_HERE),
        (replace(_due_in_order((CALL_AT_A, Waiting(1))), running=CALL_AT_B), WaitReason.TURN_ELSEWHERE),
        (paused_for(_due_in_order((CALL_AT_A, Waiting(1))), NOW, 4), WaitReason.PAUSED),
    ],
    ids=["nothing", "older-place", "turn-here", "turn-elsewhere", "pause"],
)
def test_a_due_place_names_what_stands_directly_in_front_of_it(turns, reason):
    assert waited(turns, NOW, _nothing_spoken).due[CALL_AT_A].waited_on is reason


def test_a_due_place_keeps_the_first_reason_through_a_join_and_names_none_before_its_wait_began():
    lines = Lines("g1", frozenset({1}), missed=False)
    held = waited(replace(_due_in_order((CALL_AT_A, lines)), running=TABLE_AT_A), NOW, _nothing_spoken)
    joined = with_due(released(held), CALL_AT_A, Lines("g1", frozenset({2}), missed=False), NOW + 1)
    after_the_pause = paused_for(with_due(Turns(), CALL_AT_A, Waiting(1), NOW + 4), NOW, 4)

    assert waited(joined, NOW + 1, _nothing_spoken).due[CALL_AT_A].waited_on is WaitReason.TURN_HERE
    assert waited(after_the_pause, NOW + 1, _nothing_spoken).due[CALL_AT_A].waited_on is WaitReason.NONE


def test_a_pause_holds_the_turn_of_the_oldest_place_until_its_end_and_a_release_leaves_it():
    turns = paused_for(_due_in_order((CALL_AT_A, Waiting(1))), NOW, 4)

    assert claimed(turns, CALL_AT_A.app, NOW + 3, _nothing_spoken) is None
    assert pause_left(turns, CALL_AT_A.app, NOW + 3, _nothing_spoken) == 1
    assert pause_left(released(turns), CALL_AT_A.app, NOW + 3, _nothing_spoken) == 1
    assert claimed(turns, CALL_AT_A.app, NOW + 4, _nothing_spoken) is not None
    assert pause_left(turns, CALL_AT_A.app, NOW + 4, _nothing_spoken) == 0


def test_a_pause_is_left_only_to_the_app_of_the_oldest_place_and_only_while_a_turn_waits_for_it():
    waiting = paused_for(_due_in_order((CALL_AT_B, Waiting(1))), NOW, 4)

    assert pause_left(waiting, CALL_AT_A.app, NOW, _nothing_spoken) == 0
    assert pause_left(replace(waiting, running=TABLE_AT_A), CALL_AT_B.app, NOW, _nothing_spoken) == 0
    assert pause_left(paused_for(Turns(), NOW, 4), CALL_AT_B.app, NOW, _nothing_spoken) == 0


def test_a_released_turn_leaves_what_is_due_and_lets_the_next_one_start():
    running = replace(_due_in_order((CALL_AT_A, Waiting(1))), running=TABLE_AT_A)

    after = released(running)

    assert after.running is None
    assert after.due == running.due
    assert claimed(after, CALL_AT_A.app, NOW, _nothing_spoken) is not None


@pytest.mark.parametrize(
    ("meanwhile", "occasion"),
    [
        (Lines("g1", frozenset({3}), missed=False), Lines("g1", frozenset({1, 2, 3}), missed=False)),
        (Lines("g2", frozenset({1}), missed=False), Lines("g2", frozenset({1}), missed=False)),
    ],
    ids=["same-generation", "new-generation"],
)
def test_a_turn_cut_before_it_spoke_is_due_first_joined_with_what_made_its_place_due_meanwhile(meanwhile, occasion):
    claim = Claim(CALL_AT_A, Due(Lines("g1", frozenset({1, 2}), missed=False), NOW - 7), mark=0, aloud=False)
    turns = replace(_due_in_order((CALL_AT_B, Waiting(1)), (CALL_AT_A, meanwhile)), running=TABLE_AT_A)

    after = cut_unanswered(turns, claim, History((), left_out=0, heard=0), sending=False, failed=False)

    assert list(after.due) == [CALL_AT_A, CALL_AT_B]
    assert (after.due[CALL_AT_A].occasion, after.due[CALL_AT_A].since) == (occasion, NOW - 7)


def _lines(*seqs):
    return Lines("g1", frozenset(seqs), missed=False)


def _failed_on_its_app(claim):
    """The turns once the claimed turn failed on its app before it spoke."""
    nothing = History((), left_out=0, heard=0)
    return cut_unanswered(Turns(running=claim.at), claim, nothing, sending=False, failed=True)


def test_a_place_due_again_for_a_failure_is_not_due_again_for_the_next_one_with_what_joined_it_meanwhile():
    """TURNS-195."""
    once = _failed_on_its_app(Claim(CALL_AT_A, Due(_lines(1), NOW), mark=0, aloud=False))
    joined = with_due(once, CALL_AT_A, _lines(2), NOW + 1)

    second = Claim(CALL_AT_A, joined.due[CALL_AT_A], mark=0, aloud=False)

    twice = _failed_on_its_app(second)
    with_a_later_line = cut_unanswered(
        with_due(Turns(running=CALL_AT_A), CALL_AT_A, _lines(3), NOW + 2),
        second,
        History((), left_out=0, heard=0),
        sending=False,
        failed=True,
    )

    assert joined.due[CALL_AT_A].occasion == _lines(1, 2)
    assert twice.due == {}
    assert with_a_later_line.due[CALL_AT_A].occasion == _lines(3)


def _after_a_model_failure(claim):
    return due_again(
        Turns(running=claim.at), claim.at, claim.due.occasion, NOW + 1, after_failure=claim.due.after_failure
    )


def _after_a_plain_cut(claim):
    nothing = History((), left_out=0, heard=0)
    return cut_unanswered(Turns(running=claim.at), claim, nothing, sending=False, failed=False)


def _after_a_cut_for_spoken(claim):
    return cut_for_spoken(Turns(running=claim.at), claim)


@pytest.mark.parametrize(
    "ended",
    [_after_a_model_failure, _after_a_plain_cut, _after_a_cut_for_spoken],
    ids=["a model failure", "a plain cut", "a cut for a spoken place"],
)
def test_a_failure_still_counts_after_a_turn_that_ended_another_way(ended):
    """TURNS-195."""
    once = _failed_on_its_app(Claim(CALL_AT_A, Due(_lines(1), NOW), mark=0, aloud=False))
    between = ended(Claim(CALL_AT_A, once.due[CALL_AT_A], mark=0, aloud=False))

    assert _failed_on_its_app(Claim(CALL_AT_A, between.due[CALL_AT_A], mark=0, aloud=False)).due == {}


@pytest.mark.parametrize(
    ("meanwhile", "after_failure"),
    [(Waiting(1), True), (Waiting(2), False)],
    ids=["the same view read again keeps the count", "a newer view counts anew"],
)
def test_a_turn_due_again_for_a_view_that_made_the_place_due_meanwhile_counts_its_failure_by_the_view(
    meanwhile, after_failure
):
    """TURNS-195."""
    turns = with_due(Turns(running=CALL_AT_A), CALL_AT_A, meanwhile, NOW)

    again = due_again(turns, CALL_AT_A, Waiting(1), NOW + 1, after_failure=True)

    assert again.due[CALL_AT_A].after_failure is after_failure


def test_a_pod_that_takes_him_over_does_not_know_of_the_first_failure():
    """TURNS-195."""
    once = _failed_on_its_app(Claim(CALL_AT_A, Due(_lines(1), NOW), mark=0, aloud=False))

    resumed = resumed_turns(kept_turns(TurnState(once, {}, unanswered=0), None), NOW, datetime.now(UTC)).turns

    assert _failed_on_its_app(Claim(CALL_AT_A, resumed.due[CALL_AT_A], mark=0, aloud=False)).due != {}


def test_a_turn_cut_after_the_bound_dropped_entries_since_its_claim_counts_as_spoken_and_is_not_due():
    claim = Claim(CALL_AT_A, Due(Waiting(1), NOW), mark=0, aloud=False)

    after = cut_unanswered(Turns(running=CALL_AT_A), claim, ONCE_DROPPED, sending=False, failed=False)

    assert after.due == {}


def test_a_parked_apps_due_places_stay_due_and_stand_in_front_of_no_place_until_the_app_is_read_again():
    """TURNS-162, LOG-53."""
    turns = _due_in_order((CALL_AT_A, Waiting(1)), (CALL_AT_B, Waiting(1)))

    parked = waited(parked_at(turns, CALL_AT_A.app, parked=True), NOW, _spoken_at())

    at_b = claimed(parked, CALL_AT_B.app, NOW, _spoken_at()) or pytest.fail("the other app's place is claimed")
    assert claimed(parked, CALL_AT_A.app, NOW, _spoken_at()) is None
    assert at_b[1] == CALL_AT_B
    assert [(at, due.waited_on) for at, due in parked.due.items()] == [
        (CALL_AT_A, WaitReason.NONE),
        (CALL_AT_B, WaitReason.NONE),
    ]
    unparked = parked_at(parked, CALL_AT_A.app, parked=False)
    assert unparked.due[CALL_AT_A].since == NOW
    assert _claim_in_order(unparked, _spoken_at()) == [CALL_AT_A, CALL_AT_B]


def test_a_parked_apps_spoken_place_cuts_no_written_turn_and_passes_over_no_parked_written_place():
    """TURNS-162, TURNS-48."""
    spoken = _spoken_at(CALL_AT_A)
    turns = parked_at(_due_in_order((CALL_AT_A, Waiting(1))), CALL_AT_A.app, parked=True)
    written = Claim(TABLE_AT_A, Due(Waiting(2), NOW), mark=0, aloud=False)
    behind_a_parked_place = parked_at(
        _due_in_order((CALL_AT_B, Waiting(1)), (CALL_AT_A, Waiting(1))), CALL_AT_B.app, parked=True
    )

    after = claimed(behind_a_parked_place, CALL_AT_A.app, NOW, spoken) or pytest.fail("the spoken place is claimed")

    assert not yields_to_spoken(turns, written, spoken)
    assert after[0].gave_way == frozenset()


_UNANSWERED = History((), left_out=0, heard=0)
_WRITTEN = Claim(TABLE_AT_A, Due(Waiting(2), NOW), mark=0, aloud=False)
_HOLD_ALONE = Claim(TABLE_AT_A, Due(Lines("g1", frozenset(), missed=False), NOW), mark=0, aloud=False)


@pytest.mark.parametrize(
    "step",
    [
        lambda turns: with_due(turns, TABLE_AT_A, Waiting(1), NOW),
        lambda turns: without_due(turns, lambda at: at == CALL_AT_A),
        lambda turns: waited(turns, NOW, _nothing_spoken),
        lambda turns: claimed(turns, CALL_AT_A.app, NOW, _nothing_spoken)[0],
        lambda turns: paused_for(turns, NOW, 4),
        released,
        lambda turns: cut_unanswered(turns, _WRITTEN, _UNANSWERED, sending=False, failed=False),
        lambda turns: cut_for_spoken(turns, _WRITTEN),
        lambda turns: cut_for_spoken(turns, _HOLD_ALONE),
        lambda turns: due_again(turns, CALL_AT_A, Waiting(1), NOW, after_failure=True),
    ],
    ids=[
        "a place becomes due",
        "a place leaves",
        "a wait is named",
        "a turn is claimed",
        "a pause starts",
        "a turn ends",
        "a turn is cut before its answer",
        "a turn is cut for a spoken place",
        "a hold's turn is cut for a spoken place",
        "a turn is due again after a failure",
    ],
)
def test_a_parked_app_stays_parked_until_its_app_is_read_again(step):
    """TURNS-162."""
    turns = parked_at(_due_in_order((CALL_AT_A, Waiting(1)), (CALL_AT_B, Waiting(1))), CALL_AT_B.app, parked=True)

    assert step(turns).parked == {CALL_AT_B.app}


def test_the_places_that_leave_are_no_longer_due_and_the_rest_keep_their_order():
    turns = _due_in_order((CALL_AT_A, Waiting(1)), (CALL_AT_B, Waiting(1)), (TABLE_AT_A, Waiting(1)))

    after = without_due(turns, lambda at: at.app == CALL_AT_A.app)

    assert list(after.due) == [CALL_AT_B]


def test_a_due_place_of_an_app_leaves_with_its_call_or_table_and_stays_while_it_is_active():
    standings = (active("room-1"), active("table-1", "table", serves_view=True), paused("room-9"))
    app = CALL_AT_A.app
    due = [CALL_AT_A, TABLE_AT_A, AppPlace(app, PlaceRef(kind="call", id="room-9")), CALL_AT_B]

    leaving = left_standing(app, standings)

    assert [leaving(at) for at in due] == [False, False, True, False]


def test_the_places_and_lines_a_turn_is_due_for_show_no_name_no_text_and_no_state_in_their_repr():
    marker = secrets.token_hex(8)
    taken = said(1, marker, name=marker)
    at = AppPlace(taken.visit.app, taken.visit.place)
    lines = Lines(taken.visit.generation, frozenset({taken.seq}), missed=False)
    turns = with_due(with_due(Turns(), at, lines, NOW), AppPlace(APP, TABLE), Waiting(revision=1), NOW)

    assert marker not in repr(at)
    assert marker not in repr(lines)
    assert marker not in repr(turns)


def test_turns_kept_and_resumed_keep_the_due_order_and_the_checkpoints_but_no_running_turn_and_only_the_pause_left():
    first, second, said_before = CALL_AT_A, CALL_AT_B, TABLE_AT_A
    lines = Lines("visit", frozenset({4}), missed=False)
    state = TurnState(
        Turns(first, {second: Due(lines, 1.0), first: Due(Waiting(3), 2.0)}, not_before=50.0),
        {first: Joined(), second: Reading("visit", 4), said_before: Restarted()},
        unanswered=3,
    )
    wall = datetime(2026, 11, 17, tzinfo=UTC)

    kept = kept_turns(state, pause_deadline(50.0, 20.0, wall))
    resumed = resumed_turns(kept, 100.0, wall + timedelta(seconds=10))

    assert resumed == TurnState(
        Turns(None, {second: Due(lines, 100.0), first: Due(Waiting(3), 100.0)}, not_before=120.0),
        {first: Joined(), second: Reading("visit", 4)},
        unanswered=3,
    )
    assert list(resumed.turns.due) == [second, first]
    assert pause_deadline(10.0, 20.0, wall) is None


def _claim_in_order(turns: Turns, spoken, now: float = NOW) -> list[AppPlace]:
    """The places in the order they are claimed one after the other, each turn run to its end."""
    order = []
    while turns.due:
        app = next(at.app for at in turns.due if claimed(turns, at.app, now, spoken))
        turns, at, _ = claimed(turns, app, now, spoken) or pytest.fail("a place is claimed")
        order.append(at)
        turns = released(turns)
    return order


def test_a_spoken_place_is_claimed_before_the_written_places_and_each_kind_in_the_order_it_became_due():
    turns = _due_in_order(
        (TABLE_AT_A, Waiting(1)),
        (CALL_AT_B, Lines("g1", frozenset({1}), missed=False)),
        (CALL_AT_A, Lines("g1", frozenset({2}), missed=False)),
    )

    assert list(turns.due) == [TABLE_AT_A, CALL_AT_B, CALL_AT_A]
    first = claimed(turns, CALL_AT_B.app, NOW, _spoken_at(CALL_AT_B, CALL_AT_A))
    assert first is not None
    assert first[1] == CALL_AT_B
    assert claimed(turns, TABLE_AT_A.app, NOW, _spoken_at(CALL_AT_B, CALL_AT_A)) is None


def test_a_written_place_passed_over_for_a_spoken_one_is_claimed_before_the_next_spoken_place():
    spoken = _spoken_at(CALL_AT_A, CALL_AT_B)
    turns = _due_in_order(
        (TABLE_AT_A, Waiting(1)),
        (CALL_AT_A, Lines("g1", frozenset({1}), missed=False)),
        (CALL_AT_B, Lines("g1", frozenset({2}), missed=False)),
    )

    assert _claim_in_order(turns, spoken) == [CALL_AT_A, TABLE_AT_A, CALL_AT_B]


def test_a_written_place_that_became_due_after_the_spoken_place_is_not_passed_over():
    spoken = _spoken_at(CALL_AT_A, CALL_AT_B)
    turns = _due_in_order(
        (CALL_AT_A, Lines("g1", frozenset({1}), missed=False)),
        (TABLE_AT_A, Waiting(1)),
        (CALL_AT_B, Lines("g1", frozenset({2}), missed=False)),
    )

    after, _, _ = claimed(turns, CALL_AT_A.app, NOW, spoken) or pytest.fail("the spoken place is first")

    assert after.gave_way == frozenset()
    assert _claim_in_order(turns, spoken) == [CALL_AT_A, CALL_AT_B, TABLE_AT_A]


def test_a_written_place_whose_turn_ran_to_its_end_gives_way_again_to_the_next_spoken_place():
    spoken = _spoken_at(CALL_AT_A)
    turns = _due_in_order((TABLE_AT_A, Waiting(1)), (CALL_AT_A, Lines("g1", frozenset({1}), missed=False)))
    turns, _, _ = claimed(turns, CALL_AT_A.app, NOW, spoken) or pytest.fail("the spoken place is first")
    turns, table, _ = claimed(released(turns), TABLE_AT_A.app, NOW, spoken) or pytest.fail("the table is next")
    assert turns.gave_way == {TABLE_AT_A}

    after = released(turns)

    assert after.gave_way == frozenset()
    assert table == TABLE_AT_A


def _running_the_table(spoken, *, due=()):
    turns = _due_in_order((TABLE_AT_A, Waiting(1)))
    turns, at, held = claimed(turns, TABLE_AT_A.app, NOW, spoken) or pytest.fail("the table is claimed")
    for place, occasion in due:
        turns = with_due(turns, place, occasion, NOW + 1)
    return turns, Claim(at, held, mark=0, aloud=False)


@pytest.mark.parametrize(
    ("spoken_due", "expected"),
    [
        ((CALL_AT_A, Lines("g1", frozenset({1}), missed=False)), True),
        ((CALL_AT_B, Lines("g1", frozenset({1}), missed=False)), True),
    ],
    ids=["at its app", "at another app"],
)
def test_a_running_written_turn_yields_to_a_spoken_place_that_became_due(spoken_due, expected):
    spoken = _spoken_at(CALL_AT_A, CALL_AT_B)
    turns, claim = _running_the_table(spoken, due=[spoken_due])

    assert yields_to_spoken(turns, claim, spoken) is expected


def test_a_running_written_turn_does_not_yield_when_only_written_places_are_due_or_none_is():
    turns, claim = _running_the_table(_nothing_spoken, due=[(CALL_AT_A, Lines("g1", frozenset({1}), missed=False))])

    assert not yields_to_spoken(turns, claim, _nothing_spoken)
    assert not yields_to_spoken(replace(turns, due={}), claim, _spoken_at(CALL_AT_A))


def test_a_spoken_running_turn_never_yields():
    spoken = _spoken_at(CALL_AT_A, CALL_AT_B)
    turns = _due_in_order((CALL_AT_A, Lines("g1", frozenset({1}), missed=False)))
    turns, at, held = claimed(turns, CALL_AT_A.app, NOW, spoken) or pytest.fail("claimed")
    turns = with_due(turns, CALL_AT_B, Lines("g1", frozenset({2}), missed=False), NOW)

    assert not yields_to_spoken(turns, Claim(at, held, mark=0, aloud=True), spoken)


@pytest.mark.parametrize("gave_way", ["passed over", "cut"])
def test_a_written_turn_that_gave_way_once_is_not_cut_again(gave_way):
    spoken = _spoken_at(CALL_AT_A)
    turns, claim = _running_the_table(spoken, due=[(CALL_AT_A, Lines("g1", frozenset({1}), missed=False))])
    turns = replace(turns, **{"gave_way": {TABLE_AT_A}} if gave_way == "passed over" else {"cut": {TABLE_AT_A}})

    assert not yields_to_spoken(turns, claim, spoken)


def test_a_turn_cut_for_a_spoken_place_is_due_again_first_with_what_arrived_joined_and_goes_after_the_spoken_place():
    spoken = _spoken_at(CALL_AT_A)
    meanwhile = Lines("g1", frozenset({3}), missed=False)
    claim = Claim(TABLE_AT_A, Due(Waiting(2), NOW - 7), mark=0, aloud=False)
    turns = replace(_due_in_order((CALL_AT_A, meanwhile)), running=TABLE_AT_A)

    after = cut_for_spoken(turns, claim)

    assert after.running is None
    assert list(after.due) == [TABLE_AT_A, CALL_AT_A]
    assert (after.due[TABLE_AT_A].occasion, after.due[TABLE_AT_A].since) == (Waiting(2), NOW - 7)
    assert _claim_in_order(after, spoken) == [CALL_AT_A, TABLE_AT_A]


def test_a_place_cut_for_lines_joins_the_lines_that_arrived_meanwhile():
    claim = Claim(CALL_AT_B, Due(Lines("g1", frozenset({1, 2}), missed=False), NOW - 7), mark=0, aloud=False)
    turns = replace(
        _due_in_order((CALL_AT_A, Waiting(1)), (CALL_AT_B, Lines("g1", frozenset({3}), missed=False))),
        running=CALL_AT_B,
    )

    after = cut_for_spoken(turns, claim)

    assert after.due[CALL_AT_B].occasion == Lines("g1", frozenset({1, 2, 3}), missed=False)


@pytest.mark.parametrize(
    "cut",
    [cut_for_spoken, partial(cut_unanswered, history=History((), left_out=0, heard=0), sending=False, failed=False)],
    ids=["for a spoken place", "before its answer"],
)
def test_a_place_no_line_made_due_is_not_due_again_after_its_turn_was_cut(cut):
    """TURNS-167."""
    claim = Claim(CALL_AT_B, Due(Lines("g1", frozenset(), missed=False), NOW), mark=0, aloud=False)

    after = cut(Turns(running=CALL_AT_B), claim)

    assert after.due == {}


def test_a_place_that_was_cut_and_whose_spoken_place_is_gone_runs_without_being_cut_again():
    spoken = _spoken_at(CALL_AT_A)
    claim = Claim(TABLE_AT_A, Due(Waiting(2), NOW), mark=0, aloud=False)
    turns = cut_for_spoken(replace(_due_in_order(), running=TABLE_AT_A), claim)
    turns = without_due(
        with_due(turns, CALL_AT_A, Lines("g1", frozenset({1}), missed=False), NOW), lambda at: at == CALL_AT_A
    )
    turns, at, held = claimed(turns, TABLE_AT_A.app, NOW, spoken) or pytest.fail("the table is claimed")
    turns = with_due(turns, CALL_AT_A, Lines("g1", frozenset({2}), missed=False), NOW)

    assert not yields_to_spoken(turns, Claim(at, held, mark=0, aloud=False), spoken)


LAST_DRAW = 1.0 - 2.0**-53
"""The largest unit a draw can give, which lies just below one."""


@pytest.mark.parametrize(
    ("quiet", "unit", "seconds"),
    [
        (0.0, 0.0, 22.5),
        (0.0, LAST_DRAW, 67.5),
        (30.0, 0.5, 45.0),
        (200.0, 0.0, 100.0),
        (200.0, LAST_DRAW, 300.0),
    ],
    ids=[
        "the lowest draw waits half the number",
        "the highest draw waits just under one and a half times the number",
        "a quiet below the number keeps the number",
        "a quiet above the number takes its place at the lowest draw",
        "a quiet above the number takes its place at the highest draw",
    ],
)
def test_a_wait_turns_around_his_number_or_the_longer_quiet_so_far(quiet, unit, seconds):
    assert wait_length(45.0, quiet, unit) == pytest.approx(seconds)


def test_the_waits_of_one_quiet_double_so_even_a_number_of_one_second_gives_no_storm():
    quiet, moments = 0.0, 0
    while quiet < 3600.0:
        quiet += wait_length(1.0, quiet, 0.5)
        moments += 1

    assert moments == 13


def _heard(*places: tuple[AppPlace, float], view: tuple[AppPlace, ...] = ()) -> Silence:
    return Silence({at: Heard(when, when, talking=at not in view) for at, when in places})


def _visit(at: AppPlace, generation: str = "g1") -> Visit:
    return Visit(at.app, at.place, generation)


def test_his_own_line_starts_the_wait_anew_and_does_not_move_when_he_last_heard_someone():
    """TURNS-171."""
    silence, _ = read_in_silence(Silence(), _visit(CALL_AT_A), (), NOW, talking=True)

    silence, anew = read_in_silence(silence, _visit(CALL_AT_A), (line(1, "mine", own=True),), NOW + 30, talking=True)

    assert anew
    assert (quiet_for(silence, NOW + 40), thinning_quiet_for(silence, NOW + 40)) == (40, 40)


@pytest.mark.parametrize(
    "marks",
    [{}, {"act": True}, {"continues": True, "spoken": True}],
    ids=["a line", "a call's line", "a line more of which follows"],
)
def test_a_line_not_his_own_starts_the_wait_anew_and_is_when_he_last_heard_someone(marks):
    """TURNS-169, TURNS-171."""
    silence, _ = read_in_silence(Silence(), _visit(CALL_AT_A), (), NOW, talking=True)

    silence, anew = read_in_silence(silence, _visit(CALL_AT_A), (line(1, "theirs", **marks),), NOW + 30, talking=True)

    assert anew
    assert quiet_for(silence, NOW + 40) == 10


def test_a_line_at_a_place_with_a_view_starts_the_wait_anew_and_is_when_he_last_heard_someone():
    """TURNS-169, TURNS-171."""
    silence, _ = read_in_silence(Silence(), _visit(CALL_AT_A), (), NOW, talking=True)
    silence, _ = read_in_silence(silence, _visit(TABLE_AT_A), (), NOW, talking=False)

    silence, anew = read_in_silence(silence, _visit(TABLE_AT_A), (line(1, "theirs"),), NOW + 30, talking=False)

    assert anew
    assert quiet_for(silence, NOW + 40) == 10


def test_the_first_read_of_a_place_starts_the_wait_anew_and_a_later_read_without_lines_does_not():
    """TURNS-171."""
    silence, first = read_in_silence(Silence(), _visit(CALL_AT_A), (), NOW, talking=True)

    silence, later = read_in_silence(silence, _visit(CALL_AT_A), (), NOW + 30, talking=True)

    assert (first, later) == (True, False)
    assert quiet_for(silence, NOW + 40) == 40


AN_AGENT = party("another-agent", PartyKind.AGENT)


def _kept(at: AppPlace, ago: float, *, own: bool = False, by_agent: bool = False) -> KeptLine:
    """A line of his history first read this long before the wall time of the takeover."""
    read_at = RESUMED_AT - timedelta(seconds=ago)
    stamp = Stamp(speaker=AN_AGENT) if by_agent else Stamp()
    return KeptLine(
        _visit(at), 1, read_at, "Ada", "message", "text", own=own, spoken=False, cut=False, act=False, stamp=stamp
    )


@pytest.mark.parametrize(
    ("kept", "new", "generation", "quiet", "thinning"),
    [
        ((_kept(CALL_AT_A, 90), _kept(CALL_AT_A, 30, by_agent=True), _kept(CALL_AT_A, 5, own=True)), (), "g1", 30, 90),
        ((_kept(CALL_AT_A, 90), _kept(CALL_AT_A, 30)), (), "g1", 30, 30),
        ((_kept(CALL_AT_A, 90),), (line(2, "theirs", by=AN_AGENT),), "g1", 0, 90),
        ((_kept(CALL_AT_A, 90),), (line(2, "theirs"),), "g1", 0, 0),
        ((_kept(CALL_AT_A, 90, by_agent=True),), (), "g1", 90, 0),
        ((_kept(CALL_AT_A, 90),), (), "g2", 0, 0),
        ((_kept(CALL_AT_B, 90),), (), "g1", 0, 0),
    ],
    ids=[
        "the newest line not his own, and the newest no agent is named for",
        "a later person's line moves both",
        "an agent's line that came meanwhile leaves the thinning quiet",
        "a person's line that came meanwhile ends both",
        "only agents' lines leave the thinning quiet to the first read",
        "a new stay counts from its first read",
        "another place's lines do not count",
    ],
)
def test_the_first_read_after_a_takeover_counts_on_from_the_stays_kept_lines(kept, new, generation, quiet, thinning):
    """TURNS-173, TURNS-183, TURNS-184, TURNS-185."""
    silence = resumed_silence(kept, NOW, RESUMED_AT)

    silence, _ = read_in_silence(silence, _visit(CALL_AT_A, generation), new, NOW, talking=True)

    assert (quiet_for(silence, NOW), thinning_quiet_for(silence, NOW)) == (quiet, thinning)


def test_a_place_left_before_its_first_read_is_read_as_new():
    """TURNS-185."""
    silence = resumed_silence((_kept(CALL_AT_A, 90),), NOW, RESUMED_AT)

    silence, _ = left_silence(silence, lambda at: at == CALL_AT_A)
    silence, _ = read_in_silence(silence, _visit(CALL_AT_A), (), NOW, talking=True)

    assert quiet_for(silence, NOW) == 0


@pytest.mark.parametrize(
    "silence",
    [Silence(), _heard((TABLE_AT_A, NOW), view=(TABLE_AT_A,))],
    ids=["no place", "only a place with a view"],
)
def test_no_quiet_counts_and_no_moment_may_start_while_he_holds_no_talking_place(silence):
    """TURNS-170, TURNS-177."""
    assert quiet_for(silence, NOW + 100) is None
    assert moment_place(Turns(), silence, frozenset(), NOW) is None


def test_a_moment_starts_at_the_talking_place_where_he_last_heard_someone():
    silence = _heard((CALL_AT_A, NOW - 30), (CALL_AT_B, NOW - 20), (TABLE_AT_A, NOW - 5), view=(TABLE_AT_A,))

    assert moment_place(Turns(), silence, frozenset(), NOW) == CALL_AT_B


def test_a_moment_passes_over_the_place_of_a_parked_app_which_still_counts_for_the_quiet():
    """TURNS-171, TURNS-177."""
    silence = _heard((CALL_AT_A, NOW - 30), (CALL_AT_B, NOW - 20))
    turns = parked_at(Turns(), CALL_AT_B.app, parked=True)

    assert moment_place(turns, silence, frozenset(), NOW) == CALL_AT_A
    assert quiet_for(silence, NOW) == 20


IN_THE_WAY = [
    pytest.param(Turns(running=CALL_AT_B), Silence(), frozenset(), id="a turn of his runs"),
    pytest.param(
        _due_in_order((CALL_AT_B, Lines("g1", frozenset({1}), missed=False))), Silence(), frozenset(), id="due"
    ),
    pytest.param(paused_for(Turns(), NOW, 1.0), Silence(), frozenset(), id="a pause holds his turns"),
    pytest.param(Turns(), Silence(), frozenset({CALL_AT_B}), id="a hold stands or a sentence of his is not said"),
    pytest.param(Turns(), Silence(waiting=frozenset({CALL_AT_B})), frozenset(), id="a view waits for him"),
]


@pytest.mark.parametrize(("turns", "silence", "unsaid"), IN_THE_WAY)
def test_no_moment_may_start_while_something_of_his_stands_in_its_way(turns, silence, unsaid):
    """TURNS-174, TURNS-175."""
    heard = replace(silence, heard=_heard((CALL_AT_A, NOW), (CALL_AT_B, NOW - 1)).heard)

    assert moment_place(turns, heard, unsaid, NOW) is None


@pytest.mark.parametrize(
    ("turns", "silence", "unsaid"),
    [
        pytest.param(
            _due_in_order((CALL_AT_B, Lines("g1", frozenset({1}), missed=False))), Silence(), frozenset(), id="due"
        ),
        pytest.param(Turns(), Silence(), frozenset({CALL_AT_B}), id="a hold or a sentence"),
        pytest.param(Turns(), Silence(waiting=frozenset({CALL_AT_B})), frozenset(), id="a waiting view"),
    ],
)
def test_what_waits_at_a_parked_app_stands_in_no_moments_way(turns, silence, unsaid):
    """TURNS-176."""
    heard = replace(silence, heard=_heard((CALL_AT_A, NOW), (CALL_AT_B, NOW - 1)).heard)

    assert moment_place(parked_at(turns, CALL_AT_B.app, parked=True), heard, unsaid, NOW) == CALL_AT_A


def test_a_hold_or_a_sentence_left_at_a_place_he_has_left_stands_in_no_moments_way():
    """TURNS-176."""
    silence, _ = left_silence(_heard((CALL_AT_A, NOW), (CALL_AT_B, NOW)), lambda at: at == CALL_AT_B)

    assert moment_place(Turns(), silence, frozenset({CALL_AT_B}), NOW) == CALL_AT_A


def test_a_place_he_left_takes_its_waiting_view_with_it():
    """TURNS-176."""
    silence = view_in_silence(_heard((CALL_AT_A, NOW), (TABLE_AT_A, NOW), view=(TABLE_AT_A,)), TABLE_AT_A, waits=True)

    silence = sync_waiting_views(silence, TABLE_AT_A.app, (active("room-1"),))

    assert moment_place(Turns(), silence, frozenset(), NOW) == CALL_AT_A


def test_a_moment_is_taken_at_its_apps_claim_with_the_whole_seconds_of_quiet_counted_then():
    """TURNS-179."""
    silence = moment_offered(_heard((CALL_AT_A, NOW)), Turns(), frozenset(), NOW + 40)

    claim = claimed_moment(Turns(), silence, frozenset(), CALL_AT_A.app, NOW + 52.9)

    assert claim == (Turns(running=CALL_AT_A), CALL_AT_A, Due(Quiet(52), NOW + 40))


@pytest.mark.parametrize(
    ("turns", "app"),
    [
        (Turns(), CALL_AT_B.app),
        (Turns(running=CALL_AT_B), CALL_AT_A.app),
        (parked_at(Turns(), CALL_AT_A.app, parked=True), CALL_AT_A.app),
    ],
    ids=["another app asks", "a turn has started since", "its app has parked since"],
)
def test_an_offered_moment_is_not_taken_once_it_may_not_start_at_that_app(turns, app):
    silence = moment_offered(_heard((CALL_AT_A, NOW)), Turns(), frozenset(), NOW)

    assert claimed_moment(turns, silence, frozenset(), app, NOW) is None


def test_a_wait_that_ended_while_no_moment_might_start_leaves_none_to_take():
    silence = moment_offered(_heard((CALL_AT_A, NOW)), Turns(running=CALL_AT_A), frozenset(), NOW)

    assert claimed_moment(Turns(), silence, frozenset(), CALL_AT_A.app, NOW) is None


A_MOMENT = Claim(CALL_AT_B, Due(Quiet(60), NOW), mark=0, aloud=False)
AFTER_A_MOMENT = [
    pytest.param(
        lambda turns: due_again(turns, CALL_AT_B, A_MOMENT.due.occasion, NOW + 1, after_failure=False),
        id="without an answer",
    ),
    pytest.param(
        partial(cut_unanswered, claim=A_MOMENT, history=History((), left_out=0, heard=0), sending=False, failed=False),
        id="cut",
    ),
    pytest.param(partial(cut_for_spoken, claim=A_MOMENT), id="cut for a spoken place"),
]


@pytest.mark.parametrize("ended", AFTER_A_MOMENT)
def test_a_moment_is_never_due_again(ended):
    """TURNS-181."""
    assert ended(Turns(running=CALL_AT_B)).due == {}


@pytest.mark.parametrize("ended", AFTER_A_MOMENT)
def test_lines_that_arrived_during_a_moment_stay_due_as_they_were(ended):
    lines = Lines("g1", frozenset({3}), missed=False)
    turns = with_due(Turns(running=CALL_AT_B), CALL_AT_B, lines, NOW + 0.5)

    assert _occasions(ended(turns)) == {CALL_AT_B: lines}
