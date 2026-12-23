from __future__ import annotations

import secrets
from functools import partial

import pytest

from personas.held_tools import Calls, HoldBack, ToolLoads
from tests.support.history import a_marked_present
from tests.support.standings import party

pytestmark = pytest.mark.integration


def test_a_hold_repr_shows_neither_a_view_state_nor_a_line_nor_an_act_of_the_history():
    marker, present = a_marked_present()

    assert marker not in repr(HoldBack(present.history, None, None))


def test_a_hold_repr_shows_no_account_of_the_listeners_of_its_turn():
    _, present = a_marked_present()
    account = secrets.token_hex(8)

    assert account not in repr(HoldBack(present.history, None, (party(account),)))


def test_a_turns_loads_repr_shows_no_account_of_whom_a_load_is_kept_as_heard_by():
    _, present = a_marked_present()
    account = secrets.token_hex(8)
    enter = partial(lambda *_load: None, (party(account),))

    loads = ToolLoads({}, {}, set(), Calls(1), HoldBack(present.history, None, None), lambda _app: True, enter)

    assert account not in repr(loads) + repr(loads.load)
