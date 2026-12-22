from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest

from figures.humanoid_figure import build_figure
from figures.persona_wardrobes import LEONARDO, MOZART
from figures.room_glb import build_room
from tests.support.glb import Glb, read_glb
from write_figures import ROOMS, WARDROBES

if TYPE_CHECKING:
    from collections.abc import Callable

PERSONAS = {wardrobe.name: wardrobe for wardrobe in (MOZART, LEONARDO)}
WARDROBES_BY_PERSONA = {wardrobe.name: wardrobe for wardrobe in WARDROBES}
ROOMS_BY_PERSONA = {room.name: room for room in ROOMS}


@pytest.fixture(scope="session")
def figure_of() -> Callable[[str], Glb]:
    """Any persona's figure, each built once for the whole session."""
    return functools.cache(lambda name: read_glb(build_figure(WARDROBES_BY_PERSONA[name])))


@pytest.fixture(params=sorted(PERSONAS))
def figure(request: pytest.FixtureRequest, figure_of: Callable[[str], Glb]) -> Glb:
    return figure_of(request.param)


@pytest.fixture(scope="session", params=sorted(ROOMS_BY_PERSONA))
def room(request: pytest.FixtureRequest) -> Glb:
    return read_glb(build_room(ROOMS_BY_PERSONA[request.param]))
