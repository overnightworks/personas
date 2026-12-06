"""The age cut of the history: what leaves it when the keep period passes, and what it tells after."""

from __future__ import annotations

from dataclasses import replace
from datetime import timedelta
from typing import TYPE_CHECKING

import pytest

from personas.entries import KeptHistory, Lines, TurnTold
from personas.present import EMPTY_PRESENT, Present, aged_out, answered_into, present_of, taken_into, told
from tests.support.history import APP, LATER, MORNING, ROOMY_BYTES, said

if TYPE_CHECKING:
    from datetime import datetime

    from personas.entries import KeptLine

CUTOFF = LATER - timedelta(days=30)


def said_at(seq: int, when: datetime) -> KeptLine:
    return replace(said(seq, f"line {seq}"), first_read_at=when)


AGED = CUTOFF - timedelta(hours=1)
FRESH = CUTOFF + timedelta(hours=1)


def turn_through(through: int) -> TurnTold:
    lines = Lines(MORNING.generation, frozenset({1}), missed=False)
    return TurnTold(LATER, APP, MORNING.place, lines, aloud=False, through=through)


def present_of_times(times: list[datetime], *, answered_through: tuple[int, ...] = ()) -> Present:
    """A present holding one line at each time, in order, whose answered turns end at these ordinals."""
    present = taken_into(
        EMPTY_PRESENT, [said_at(seq, when) for seq, when in enumerate(times)], ROOMY_BYTES, ROOMY_BYTES
    )
    for through in answered_through:
        present = answered_into(present, turn_through(through))
    return present


def test_the_aged_prefix_leaves_rounded_up_to_the_end_of_the_message_that_holds_its_newest_entry():
    """TURNS-150."""
    present = present_of_times([AGED, AGED, FRESH, FRESH], answered_through=(1, 3, 4))

    cut = aged_out(present, CUTOFF)

    assert (cut.history.left_out, cut.history.entries, cut.told, cut.told_left_out) == (
        3,
        present.history.entries[3:],
        present.told[2:],
        2,
    )


def test_an_aged_entry_in_a_message_still_in_flight_leaves_alone_at_the_cutoff():
    present = present_of_times([AGED, AGED, FRESH], answered_through=(1,))

    cut = aged_out(present, CUTOFF)

    assert (cut.history.left_out, cut.history.entries, cut.told, cut.told_left_out) == (
        2,
        present.history.entries[2:],
        (),
        1,
    )


def test_every_entry_aged_leaves_an_empty_history_that_takes_the_next_entry_at_the_next_ordinal():
    present = present_of_times([AGED, AGED], answered_through=(2,))

    cut = aged_out(present, CUTOFF)
    after = taken_into(cut, [said_at(7, FRESH)], ROOMY_BYTES, ROOMY_BYTES)

    assert (cut.history.entries, cut.history.left_out, cut.told, cut.told_left_out) == ((), 2, (), 1)
    assert (after.history.left_out, after.history.entries) == (2, (said_at(7, FRESH),))


@pytest.mark.parametrize(
    "present",
    [
        pytest.param(
            present_of_times([FRESH, FRESH, AGED], answered_through=(2,)), id="an aged entry behind a fresh one"
        ),
        pytest.param(present_of_times([FRESH, FRESH], answered_through=(2,)), id="no entry aged"),
        pytest.param(EMPTY_PRESENT, id="an empty history"),
    ],
)
def test_an_age_cut_that_takes_no_prefix_leaves_the_present_as_it_is(present):
    assert aged_out(present, CUTOFF) is present


def test_no_cutoff_cuts_nothing_however_old_the_entries_are():
    present = present_of_times([AGED, AGED], answered_through=(1, 2))

    assert aged_out(present, None) is present


def test_a_turn_in_flight_across_the_cut_is_told_what_stays_of_its_span_and_one_that_ended_before_it_nothing():
    present = present_of_times([AGED, AGED, FRESH])
    cut = aged_out(present, CUTOFF)

    through_three = answered_into(cut, turn_through(3))
    through_two = answered_into(cut, turn_through(2))

    assert (len(through_three.told), through_three.answered) == (1, 1)
    assert (len(through_two.told), through_two.answered) == (0, 0)


def test_a_present_resumed_from_the_cut_history_tells_the_next_turn_the_same_messages_byte_for_byte():
    """TURNS-15, TURNS-150."""
    present = present_of_times([AGED, AGED, FRESH, FRESH], answered_through=(1, 3))
    cut = aged_out(present, CUTOFF)
    kept = KeptHistory(cut.history.left_out, cut.history.entries, cut.told_left_out, cut.told)
    next_turn = turn_through(4)

    assert told("Mozart", present_of(kept), next_turn, {}).messages == told("Mozart", cut, next_turn, {}).messages


def test_the_age_cut_keeps_the_count_of_the_lines_heard_and_counts_the_entries_that_left():
    present = present_of_times([AGED, FRESH])

    cut = aged_out(present, CUTOFF)

    assert (cut.history.heard, cut.history.left_out) == (present.history.heard, 1)
