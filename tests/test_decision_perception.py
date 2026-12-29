"""What a read of a window shows of a place from its checkpoint."""

from __future__ import annotations

import pytest
from agents.member import (
    PlaceWindow,
    VoiceState,
)

from personas.decision import (
    Joined,
    Paused,
    Perception,
    Restarted,
    holds_name,
    perceive,
    sets_where_reading_starts,
    waking_line,
)
from personas.entries import Reading
from tests.support.standings import GENERATION, line, window_of

OTHER_GENERATION = "generation-2"


@pytest.mark.parametrize(
    ("checkpoint", "sets_start"),
    [(Restarted(), True), (Paused(), True), (Joined(), False), (Reading(GENERATION, 2), False)],
    ids=["restarted", "paused", "joined", "reading"],
)
def test_only_a_restarted_or_paused_checkpoint_waits_for_a_read_to_set_where_reading_starts(checkpoint, sets_start):
    assert sets_where_reading_starts(checkpoint) is sets_start


@pytest.mark.parametrize(
    "checkpoint",
    [Restarted(), Paused(), Joined(), Reading(GENERATION, 1), Reading(GENERATION, 1, VoiceState.UNAVAILABLE)],
    ids=["restarted", "paused", "joined", "reading", "reading that stated unavailable"],
)
@pytest.mark.parametrize("stated", [VoiceState.UNAVAILABLE, VoiceState.AVAILABLE, None])
def test_a_read_keeps_the_voice_state_its_window_states_even_when_it_takes_no_line(checkpoint, stated):
    window = PlaceWindow(generation=GENERATION, starts_at=1, entries=(line(1, "a"),), voice_state=stated)

    assert perceive(window, checkpoint).checkpoint.voice_state is stated


@pytest.mark.parametrize(
    ("checkpoint", "window", "expected"),
    [
        (Restarted(), window_of(line(1, "a"), line(2, "b"), line(3, "c")), (Reading(GENERATION, 3), [], False)),
        (Paused(), window_of(line(1, "a"), line(2, "b"), line(3, "c")), (Reading(GENERATION, 3), [], False)),
        (Restarted(), PlaceWindow(generation=GENERATION, starts_at=5, entries=()), (Reading(GENERATION, 4), [], False)),
        (Restarted(), window_of(line(4, "a"), line(5, "b")), (Reading(GENERATION, 5), [], False)),
        (Joined(), window_of(line(1, "a"), line(2, "b"), line(3, "c")), (Reading(GENERATION, 3), [1, 2, 3], False)),
        (Joined(), PlaceWindow(generation=GENERATION, starts_at=1, entries=()), (Reading(GENERATION, 0), [], False)),
        (Joined(), window_of(line(4, "a"), line(5, "b")), (Reading(GENERATION, 5), [4, 5], True)),
        (
            Reading(GENERATION, 2),
            window_of(line(1, "a"), line(2, "b"), line(3, "c")),
            (Reading(GENERATION, 3), [3], False),
        ),
        (
            Reading(GENERATION, 3),
            window_of(line(1, "a"), line(2, "b"), line(3, "c")),
            (Reading(GENERATION, 3), [], False),
        ),
        (Reading(GENERATION, 1), window_of(line(5, "a"), line(6, "b")), (Reading(GENERATION, 6), [5, 6], True)),
        (Reading(GENERATION, 4), window_of(line(5, "a"), line(6, "b")), (Reading(GENERATION, 6), [5, 6], False)),
        (
            Reading(OTHER_GENERATION, 3),
            window_of(line(1, "a"), line(2, "b"), line(3, "c")),
            (Reading(GENERATION, 3), [1, 2, 3], False),
        ),
        (Reading(OTHER_GENERATION, 3), window_of(line(4, "a"), line(5, "b")), (Reading(GENERATION, 5), [4, 5], True)),
    ],
    ids=[
        "restarted: reads to the highest line and takes none",
        "paused: reads to the highest line and takes none",
        "restarted on an empty window: reads to the line before the window",
        "restarted on a window that starts late: reads to its highest line",
        "joined: every line is new",
        "joined on an empty window: nothing is new",
        "joined on a window that starts after seq 1: lines were missed",
        "reading: the lines after the last one are new",
        "reading: nothing after the last one",
        "reading: the window moved past the last one",
        "reading: the window starts right after the last one",
        "another generation: reading starts over at seq 1",
        "another generation on a window that starts after seq 1: lines were missed",
    ],
)
def test_a_window_is_perceived_from_its_checkpoint(checkpoint, window, expected):
    reading, new, missed = expected
    perception = perceive(window, checkpoint)

    assert perception == Perception(reading, perception.new, missed)
    assert [each.seq for each in perception.new] == new


@pytest.mark.parametrize(
    ("taken", "serves_view", "expected"),
    [
        (({},), False, 1),
        (({"own": True},), False, None),
        (({"own": True}, {}), False, 2),
        ((), False, None),
        (({"act": True},), False, None),
        (({"act": True}, {}), False, 2),
        (({"own": True, "act": True},), False, None),
        (({}, {}, {"own": True}, {"act": True}), False, 2),
        (({},), True, None),
        (({"act": True},), True, None),
        (({"own": True}, {}, {"act": True}), True, None),
    ],
    ids=[
        "someone else's line",
        "his own line",
        "one of them someone else's",
        "no line",
        "an act line",
        "an act line beside a line said",
        "his own act line",
        "lines said, then his own and an act",
        "a line at a place with a view",
        "an act line at a place with a view",
        "lines of every kind at a place with a view",
    ],
)
def test_the_newest_line_that_is_neither_his_own_nor_an_act_wakes_him_unless_the_place_serves_a_view(
    taken, serves_view, expected
):
    lines = [line(seq, "Hello everyone", **marks) for seq, marks in enumerate(taken, 1)]

    waking = waking_line(lines, serves_view=serves_view)

    assert (None if waking is None else waking.seq) == expected


@pytest.mark.parametrize(
    ("name", "text", "held"),
    [
        ("Mozart", "mozart, what do you think?", True),
        ("Mozart", "I would ask Mozart's sister.", True),
        ("Ada Lovelace", "Ask Ada Lovelace about it.", True),
        ("Ada Lovelace", "Ask Ada, or the Lovelace girl.", False),
        ("Ada Lovelace", "Lovelace Ada, please.", False),
        ("Ada", "Adam, are you there?", False),
        ("Mozart", "Anyone there?", False),
        ("…", "Anyone there?", False),
    ],
    ids=[
        "the name in other case",
        "the name before an apostrophe",
        "a name of several words",
        "a name of several words apart",
        "a name of several words turned round",
        "the name inside a longer word",
        "no name",
        "a name with no word",
    ],
)
def test_a_line_holds_a_name_when_it_holds_its_words_in_order_as_whole_words(name, text, held):
    assert holds_name(text, name) is held
