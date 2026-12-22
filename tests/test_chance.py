"""The system's chance: the draw behind every wait."""

from __future__ import annotations

import pytest

from personas.chance import SystemChance

pytestmark = pytest.mark.integration

DRAWS = 1_000


def test_a_drawn_unit_is_at_least_zero_and_below_one_and_not_always_the_same():
    units = {SystemChance().unit() for _ in range(DRAWS)}

    assert all(0.0 <= unit < 1.0 for unit in units)
    assert len(units) > 1
