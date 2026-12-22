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

PERSONAS = (MOZART.name, LEONARDO.name)
WARDROBES_BY_PERSONA = {wardrobe.name: wardrobe for wardrobe in WARDROBES}
ROOMS_BY_PERSONA = {room.name: room for room in ROOMS}


@pytest.fixture(scope="session")
def built_figure() -> Callable[[str], bytes]:
    """Any persona's figure file, each built once for the whole session."""
    return functools.cache(lambda name: build_figure(WARDROBES_BY_PERSONA[name]))


@pytest.fixture(scope="session")
def figure_bytes(built_figure: Callable[[str], bytes]) -> dict[str, bytes]:
    return {name: built_figure(name) for name in PERSONAS}


@pytest.fixture(params=sorted(PERSONAS))
def figure(request: pytest.FixtureRequest, figure_bytes: dict[str, bytes]) -> Glb:
    return read_glb(figure_bytes[request.param])


@pytest.fixture(scope="session", params=sorted(ROOMS_BY_PERSONA))
def room(request: pytest.FixtureRequest) -> Glb:
    return read_glb(build_room(ROOMS_BY_PERSONA[request.param]))
