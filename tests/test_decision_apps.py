"""Which apps a turn holds, counts as placed and speaks to."""

from __future__ import annotations

import pytest
from agents.member import (
    DECLINE_INVITATION_TOOL,
    SPEAK_TOOL,
    VoiceState,
)

from personas.decision import (
    RESERVED_TOOLS,
    Joined,
    Paused,
    Restarted,
    app_reached,
    call_within_bound,
    counts_placed,
    held_apps,
    holds_a_place,
    is_voice_app,
    offered_declarations,
    speaks_aloud,
    turn_call_bound,
)
from personas.entries import Lines, Quiet, Reading, Waiting
from tests.support.history import MORNING, a_declaration
from tests.support.standings import GENERATION, active, invited, paused


@pytest.mark.parametrize(
    ("standings", "holds"),
    [
        ((), False),
        ((paused("room-1"), invited("room-2", "invitation-1")), False),
        ((paused("room-1"), active("room-2")), True),
        ((active("table-1", "table", serves_view=True),), True),
    ],
    ids=["none", "paused and invited only", "an active call", "an active table"],
)
def test_he_holds_a_place_at_an_app_while_any_of_his_standings_there_is_active(standings, holds):
    assert holds_a_place(standings) is holds


@pytest.mark.parametrize(
    ("binds_tools", "standings", "placed"),
    [
        (True, (active("room-1"),), True),
        (False, (active("room-1"),), False),
        (True, (paused("room-1"),), False),
        (False, (), False),
    ],
    ids=["binds tools and holds a place", "binds no tools", "holds no place", "neither"],
)
def test_an_app_counts_as_placed_only_while_it_binds_tools_and_he_holds_a_place_there(binds_tools, standings, placed):
    assert counts_placed(binds_tools, standings) is placed


def test_the_apps_a_turn_holds_are_those_he_holds_a_place_at_other_than_its_own():
    placed = frozenset({"https://a.test/mcp", "https://b.test/mcp", "https://c.test/mcp"})

    assert held_apps("https://a.test/mcp", placed) == {"https://b.test/mcp", "https://c.test/mcp"}
    assert held_apps("https://d.test/mcp", placed) == placed
    assert held_apps("https://a.test/mcp", frozenset({"https://a.test/mcp"})) == frozenset()


@pytest.mark.parametrize(
    ("own", "listens", "holds_place", "reached"),
    [
        (True, True, False, True),
        (False, False, False, True),
        (False, True, True, True),
        (False, True, False, False),
    ],
    ids=[
        "the turn's own app",
        "a tools-only app",
        "a listening app he holds a place at",
        "a listening app he holds none at",
    ],
)
def test_a_call_reaches_the_turns_own_app_a_tools_only_app_and_a_listening_app_where_he_holds_a_place(
    own, listens, holds_place, reached
):
    """TURNS-18, TURNS-145."""
    assert app_reached(own=own, listens=listens, holds_place=holds_place) is reached


@pytest.mark.parametrize(
    ("listed", "taken", "kept", "left_out"),
    [
        (["a", "b"], [], ["a", "b"], 0),
        (["c", "a", "b"], [], ["c", "a", "b"], 0),
        (["a", "b", "c"], ["b"], ["a", "c"], 1),
        (["a", "b"], ["a", "b"], [], 2),
        ([], ["a"], [], 0),
        (
            ["a", *RESERVED_TOOLS],
            [],
            ["a"],
            0,
        ),
        (["a", SPEAK_TOOL], [SPEAK_TOOL], ["a"], 0),
        (["a", DECLINE_INVITATION_TOOL], [], ["a"], 0),
    ],
    ids=[
        "all",
        "listing order",
        "one held by an earlier app",
        "all held",
        "none listed",
        "reserved names",
        "reserved and held",
        "decline of an invitation",
    ],
)
def test_a_turn_declares_what_an_app_lists_but_the_reserved_names_and_those_an_earlier_app_holds(
    listed, taken, kept, left_out
):
    declared = {name: a_declaration(name) for name in listed}

    offered = offered_declarations(list(declared.values()), frozenset(taken))

    assert offered == (tuple(declared[name] for name in kept), left_out)


@pytest.mark.parametrize("has_voice", [True, False])
@pytest.mark.parametrize("declared_names", [[SPEAK_TOOL, "say"], ["say"]], ids=["declares speak", "declares none"])
def test_the_places_of_an_app_are_spoken_only_for_an_agent_with_a_voice_and_an_app_that_declares_speak(
    has_voice, declared_names
):
    declared = [a_declaration(name) for name in declared_names]

    assert is_voice_app(has_voice, declared) is (has_voice and SPEAK_TOOL in declared_names)


def test_a_turns_call_bound_is_the_sum_of_the_bounds_of_the_apps_whose_tools_it_holds_plus_the_call_it_may_hold_back():
    assert turn_call_bound([4, 5, 2]) == 12
    assert turn_call_bound([4]) == 5


def test_a_turn_that_holds_no_tool_has_no_call_bound():
    assert turn_call_bound([]) is None


@pytest.mark.parametrize(("made", "within"), [(0, True), (2, True), (3, False), (4, False)])
def test_an_app_takes_calls_until_its_own_bound_is_reached(made, within):
    assert call_within_bound(made, 3) is within


LINES = Lines(MORNING.generation, frozenset({1}), missed=False)


@pytest.mark.parametrize(
    ("voice_app", "occasion", "checkpoint", "aloud"),
    [
        pytest.param(True, LINES, None, True, id="lines at a voice app"),
        pytest.param(False, LINES, None, False, id="lines elsewhere"),
        pytest.param(True, Quiet(60), None, True, id="a moment at a voice app"),
        pytest.param(False, Quiet(60), None, False, id="a moment elsewhere"),
        pytest.param(
            True, Quiet(60), Reading(GENERATION, 1, VoiceState.UNAVAILABLE), False, id="a moment, voice unavailable"
        ),
        pytest.param(True, Waiting(3), None, False, id="a view revision at a voice app"),
        pytest.param(False, Waiting(3), None, False, id="a view revision elsewhere"),
        pytest.param(True, LINES, Reading(GENERATION, 1, VoiceState.AVAILABLE), True, id="a voice stated available"),
        pytest.param(True, LINES, Reading(GENERATION, 1), True, id="a voice stated nothing"),
        pytest.param(
            True, LINES, Reading(GENERATION, 1, VoiceState.UNAVAILABLE), False, id="a voice stated unavailable"
        ),
        pytest.param(False, LINES, Reading(GENERATION, 1, VoiceState.AVAILABLE), False, id="available, no voice app"),
        pytest.param(True, LINES, Restarted(), True, id="a place restarted states nothing"),
        pytest.param(True, LINES, Paused(), True, id="a place paused states nothing"),
        pytest.param(True, LINES, Joined(), True, id="a place just joined states nothing"),
    ],
)
def test_a_turn_for_lines_or_a_moment_at_a_voice_app_is_spoken_unless_the_last_window_states_his_voice_unavailable(
    voice_app, occasion, checkpoint, aloud
):
    assert speaks_aloud(voice_app, occasion, checkpoint) is aloud
