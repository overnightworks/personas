import pytest

from personas.failures import known


def test_known_hands_back_a_value_that_is_there() -> None:
    assert known(0, "a zero is a value") == 0


def test_known_raises_its_reason_for_a_value_that_is_missing() -> None:
    with pytest.raises(AssertionError, match="the order was broken"):
        known(None, "the order was broken")
