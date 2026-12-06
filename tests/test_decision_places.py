"""Which places a standing holds, reads and keeps checkpoints for."""

from __future__ import annotations

import pytest
from agents.member import (
    PlaceRef,
    Standing,
    StandingState,
)

from personas.decision import (
    Joined,
    Memory,
    Paused,
    Restarted,
    active_view_places,
    active_window_places,
    sync_checkpoints,
    sync_turned_revisions,
    turn_invalid,
    view_turn_due,
)
from personas.entries import Reading
from tests.support.history import OTHER_TABLE, TABLE, a_view, accepts_here, serving
from tests.support.standings import GENERATION, PLACE, active, invited, paused


def test_only_the_active_places_that_are_a_call_or_serve_a_view_are_read_through_a_window():
    paused = Standing(place=PlaceRef(kind="call", id="room-8"), state=StandingState.PAUSED)
    other = Standing(place=PlaceRef(kind="table", id="table-1"), state=StandingState.ACTIVE)
    table = PlaceRef(kind="table", id="table-2")

    standings = (
        active("room-7"),
        paused,
        other,
        invited("room-9", "inv-3"),
        active("table-2", "table", serves_view=True),
    )

    assert active_window_places(standings) == (PLACE, table)


@pytest.mark.parametrize(
    ("standings", "invalid"),
    [
        ((active("room-7"),), False),
        ((active("room-8"),), True),
        ((), True),
        ((paused("room-7"), active("room-8")), True),
        ((invited("room-7", "inv-3"),), True),
        ((active("room-8"), active("room-7")), False),
    ],
    ids=["active", "gone", "no standing", "paused", "invited again", "active beside another place"],
)
def test_a_turn_is_invalid_once_its_place_is_not_active_in_the_standing(standings, invalid):
    assert turn_invalid(PLACE, standings) is invalid


A_TABLE = PlaceRef(kind="table", id="table-1")
OTHER_PLACE = PlaceRef(kind="call", id="room-8")


@pytest.mark.parametrize(
    ("checkpoints", "standings", "expected"),
    [
        ({}, (active("room-7"),), {PLACE: Restarted()}),
        ({PLACE: Reading(GENERATION, 4)}, (active("room-7"),), {PLACE: Reading(GENERATION, 4)}),
        ({PLACE: Joined()}, (active("room-7"),), {PLACE: Joined()}),
        ({PLACE: Paused()}, (active("room-7"),), {PLACE: Paused()}),
        ({}, (paused("room-7"),), {PLACE: Paused()}),
        ({PLACE: Reading(GENERATION, 4)}, (paused("room-7"),), {PLACE: Paused()}),
        ({PLACE: Joined()}, (paused("room-7"),), {PLACE: Paused()}),
        ({PLACE: Reading(GENERATION, 4)}, (invited("room-7", "inv-3"),), {}),
        ({PLACE: Joined()}, (invited("room-7", "inv-3"),), {}),
        ({PLACE: Reading(GENERATION, 4)}, (), {}),
        ({OTHER_PLACE: Reading(GENERATION, 2)}, (active("room-7"),), {PLACE: Restarted()}),
        ({}, (active("room-7", serves_view=True),), {PLACE: Restarted()}),
        ({}, (active("table-1", "table", serves_view=True),), {A_TABLE: Restarted()}),
        (
            {A_TABLE: Reading(GENERATION, 4)},
            (active("table-1", "table", serves_view=True),),
            {A_TABLE: Reading(GENERATION, 4)},
        ),
        ({A_TABLE: Joined()}, (active("table-1", "table", serves_view=True),), {A_TABLE: Joined()}),
        ({}, (paused("table-1", "table", serves_view=True),), {A_TABLE: Paused()}),
        ({A_TABLE: Reading(GENERATION, 4)}, (active("table-1", "table"),), {}),
        ({A_TABLE: Reading(GENERATION, 4)}, (invited("table-1", "inv-3", kind="table", serves_view=True),), {}),
    ],
    ids=[
        "an active place this process did not join starts as restarted",
        "an active place keeps its reading",
        "an active place keeps its join",
        "an active place keeps its pause",
        "a paused place with no entry is paused",
        "a paused place that was read is paused",
        "a paused place that was joined is paused",
        "a place invited again drops its reading",
        "a place invited again drops its join",
        "a place gone from the standing drops its entry",
        "an entry of a place gone is dropped beside a new one",
        "a call place that serves a view is read through its window",
        "an active place that serves a view starts as restarted",
        "an active place that serves a view keeps its reading",
        "an active place that serves a view keeps its join",
        "a paused place that serves a view is paused",
        "a place that stops serving a view drops its reading",
        "a place that serves a view and is invited again drops its reading",
    ],
)
def test_the_standing_decides_which_checkpoints_exist(checkpoints, standings, expected):
    assert sync_checkpoints(checkpoints, standings, ()) == expected


@pytest.mark.parametrize(
    ("kind", "place"), [("call", PLACE), ("table", A_TABLE)], ids=["a call place", "a table place"]
)
def test_a_place_that_serves_a_view_again_after_an_active_read_without_one_starts_as_restarted(kind, place):
    before = (Standing(place=place, state=StandingState.ACTIVE),)
    now = (Standing(place=place, state=StandingState.ACTIVE, serves_view=True),)

    assert sync_checkpoints({place: Reading(GENERATION, 4)}, now, before) == {place: Restarted()}


@pytest.mark.parametrize(
    ("place", "now", "before"),
    [
        (A_TABLE, (active("table-1", "table"),), (invited("table-1", "inv-3", kind="table"),)),
        (A_TABLE, (active("table-1", "table", serves_view=True),), (active("table-1", "table"),)),
        (
            PLACE,
            (active("room-7", serves_view=True),),
            (active("room-7"),),
        ),
    ],
    ids=[
        "an active place of another kind without a view",
        "a place of another kind that serves its view after an active read without one",
        "a call that serves its view after an active read without one",
    ],
)
def test_the_join_of_an_accepted_place_lasts_until_its_window_is_read_whatever_the_views_it_showed(place, now, before):
    assert sync_checkpoints({place: Joined()}, now, before) == {place: Joined()}


def test_a_join_ends_with_a_pause_of_a_place_of_another_kind_that_serves_no_view():
    assert sync_checkpoints({A_TABLE: Joined()}, (paused("table-1", "table"),), ()) == {}


def test_a_place_of_another_kind_that_serves_no_view_gets_no_checkpoint():
    table = Standing(place=PlaceRef(kind="table", id="table-1"), state=StandingState.ACTIVE)

    assert sync_checkpoints({}, (table,), ()) == {}


def test_a_call_place_that_serves_a_view_is_a_view_place_and_its_window_is_kept_and_read():
    standing = Standing(place=PLACE, state=StandingState.ACTIVE, serves_view=True)

    assert active_window_places((standing,)) == (PLACE,)
    assert sync_checkpoints({}, (standing,), ()) == {PLACE: Restarted()}
    assert active_view_places((standing,)) == (PLACE,)
    assert accepts_here((invited("room-7", "inv-3", serves_view=True),), Memory(), takes_turns=False) == ()


def test_only_the_active_places_that_serve_a_view_are_view_places_in_the_order_of_the_standing():
    standings = (
        serving(OTHER_TABLE),
        serving(TABLE, state=StandingState.PAUSED),
        active("room-7"),
        active("table-3", "table"),
        serving(PlaceRef(kind="table", id="table-4")),
        serving(state=StandingState.INVITED),
    )

    assert active_view_places(standings) == (OTHER_TABLE, PlaceRef(kind="table", id="table-4"))


def test_the_standing_decides_which_turned_revisions_are_kept():
    turned = {TABLE: 4, OTHER_TABLE: 1}

    assert sync_turned_revisions(turned, (serving(TABLE), serving(OTHER_TABLE, state=StandingState.PAUSED))) == {
        TABLE: 4
    }
    assert sync_turned_revisions(turned, ()) == {}


@pytest.mark.parametrize(
    ("turned_revision", "view", "due"),
    [
        (None, a_view(1), True),
        (None, a_view(1, awaits_you=False), False),
        (1, a_view(1), False),
        (1, a_view(2), True),
        (1, a_view(2, awaits_you=False), False),
    ],
    ids=[
        "a revision that waits gets its first turn",
        "a revision that does not wait gets none",
        "a revision a turn was started for gets no second turn",
        "a new revision that waits gets its turn",
        "a new revision that does not wait gets none",
    ],
)
def test_a_view_is_due_a_turn_while_it_waits_at_a_revision_no_turn_was_started_for(turned_revision, view, due):
    assert view_turn_due(turned_revision, view) is due
