"""What an answer to a call holds: the words and entries it tells, as parts with the stamps they carry."""

from __future__ import annotations

import json

import pytest
from agents.member import PartialSpeech
from agents.turn import MAX_EVENT_BYTES

from personas.entries import Stamp
from personas.present import Arrived, held_told, looked_up, words_over_him
from tests.support.history import LATER, a_view_seen, an_act, result_of_lookup, said
from tests.support.standings import party
from tests.support.told import read_entries


def test_what_people_said_over_him_is_answered_as_parts_with_their_stamps():
    anna, listener = party("anna"), party("listener")
    speech = PartialSpeech(name="Anna", text="wait", by=anna, audience=(anna, listener), present=(anna, listener))

    answer = words_over_him([speech])

    assert [(each.speech, each.stamp) for each in answer.parts] == [
        (speech, Stamp(anna, (anna, listener), (anna, listener)))
    ]
    assert "wait" in answer.content


def test_a_held_answer_holds_the_arrived_lines_it_tells_as_parts():
    line = said(2, "Spiel den Buben", name="Ada")

    answer = held_told(Arrived((an_act(at=LATER), line), older_dropped=False))

    assert line in answer.parts


@pytest.mark.parametrize(
    ("sizes", "told_numbers"),
    [
        pytest.param((1, 2, 3), (2, 3), id="drops-the-oldest-that-pass-the-bound"),
        pytest.param((MAX_EVENT_BYTES,), (), id="leaves-out-an-arrival-too-large-on-its-own"),
    ],
)
def test_a_held_answer_holds_as_parts_exactly_the_arrivals_its_content_tells(sizes, told_numbers):
    size = MAX_EVENT_BYTES // 3 + 1 if len(sizes) > 1 else MAX_EVENT_BYTES
    views = tuple(a_view_seen(each, size=size) for each in sizes)

    answer = held_told(Arrived(views, older_dropped=False))

    assert answer.parts == tuple(view for view in views if view.view.revision in told_numbers)
    told_numbers_read = read_entries(json.loads(answer.content)["arrived"]["entries"])
    assert [each["revision"] for each in told_numbers_read] == list(told_numbers)


def test_a_lookup_answer_holds_as_parts_the_hits_it_shows_and_not_all_that_were_found():
    found = [said(seq, "y" * 100) for seq in range(30, 0, -1)]

    answer = looked_up(result_of_lookup(found, 1000))

    shown = json.loads(answer.content)["entries"]
    assert 0 < len(shown) < 30
    assert answer.parts == tuple(found[: len(shown)])
