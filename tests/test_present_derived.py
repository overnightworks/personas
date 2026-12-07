"""Whose words and views a request held: the people its parts name, or unknown where a part's stamp is unknown for its
kind, never a smaller set."""

from __future__ import annotations

from dataclasses import replace

import pytest
from agents.member import PartialSpeech

from personas.entries import HeldPart, Stamp, held_part
from personas.present import derived_from
from tests.support.history import a_sentence, a_view_seen, an_act, said
from tests.support.standings import party

ANNA, BO, CY = party("anna"), party("bo"), party("cy")
SPOKEN = Stamp(ANNA, (ANNA, BO), (ANNA, BO, CY))
HIS_OWN = Stamp(CY, (ANNA, BO, CY), (ANNA, BO, CY), CY)


def a_line(stamp: Stamp):
    return replace(said(1, "hello"), stamp=stamp)


def a_view(stamp: Stamp):
    return replace(a_view_seen(1), stamp=stamp)


def held_speech(stamp: Stamp) -> HeldPart:
    return held_part(
        PartialSpeech(name="Anna", text="wait", by=stamp.speaker, audience=stamp.audience, present=stamp.present)
    )


@pytest.mark.parametrize(
    ("parts", "people"),
    [
        pytest.param((), (), id="a request that held no part names nobody"),
        pytest.param((a_line(SPOKEN),), (ANNA.principal, BO.principal, CY.principal), id="a line names all it names"),
        pytest.param(
            (a_view(Stamp(audience=(BO,), present=(BO, CY))),),
            (BO.principal, CY.principal),
            id="a view has no speaker and needs none",
        ),
        pytest.param(
            (held_speech(Stamp(ANNA, (ANNA,), (ANNA, CY))),),
            (ANNA.principal, CY.principal),
            id="what people said over him names who said it",
        ),
        pytest.param(
            (a_line(SPOKEN), a_view(Stamp(audience=(CY,), present=(CY, BO)))),
            (ANNA.principal, BO.principal, CY.principal),
            id="each account once, in the order named",
        ),
    ],
)
def test_a_request_is_derived_from_the_people_its_parts_name(parts, people):
    assert derived_from(parts) == people


@pytest.mark.parametrize(
    "unknown",
    [
        pytest.param(a_line(Stamp()), id="a line the app stamped with nothing"),
        pytest.param(a_line(replace(SPOKEN, speaker=None)), id="a line without its speaker"),
        pytest.param(a_line(replace(SPOKEN, audience=None)), id="a line without its audience"),
        pytest.param(a_line(replace(SPOKEN, present=None)), id="a line without who was present"),
        pytest.param(a_view(Stamp(audience=(BO,))), id="a view without who was present"),
        pytest.param(a_view(Stamp(present=(BO,))), id="a view without its audience"),
        pytest.param(
            held_part(PartialSpeech(name="Anna", text="wait")), id="what was said over him, named by no party"
        ),
        pytest.param(an_act(), id="a call of his with no stamp"),
        pytest.param(a_sentence(), id="a sentence of his with no stamp"),
        pytest.param(replace(an_act(), stamp=HIS_OWN), id="a call of his, whatever its stamp"),
        pytest.param(replace(a_sentence(), stamp=HIS_OWN), id="a sentence of his, whatever its stamp"),
    ],
)
def test_a_request_that_held_a_part_unknown_for_its_kind_is_derived_from_unknown_never_from_fewer_people(unknown):
    assert derived_from((a_line(SPOKEN), unknown)) is None
