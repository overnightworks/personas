"""How a failure of a turn makes the loop renew, suspend or back off."""

from __future__ import annotations

import itertools
import secrets

import pytest
from agents.member import (
    LISTEN_BOUND_SECONDS,
)
from agents.member_outcomes import StatusFailure, Unreachable, UnusableAnswer, jsonrpc_code
from mcp_types import INVALID_PARAMS

from personas.decision import (
    BACKOFF_BASE_SECONDS,
    BACKOFF_CAP_SECONDS,
    NO_TOKEN,
    RENEW_BEFORE_EXPIRY_SECONDS,
    Reaction,
    Suspend,
    Token,
    backoff_delay,
    budget_pause,
    decisive_failure,
    is_not_granted,
    reaction_to,
    renewal_due,
)
from personas.failures import TokenStatusFailure
from personas.secret import Secret


@pytest.mark.parametrize(
    ("seconds_left", "due"),
    [(RENEW_BEFORE_EXPIRY_SECONDS + 1, False), (RENEW_BEFORE_EXPIRY_SECONDS, True), (-5, True), (None, True)],
    ids=["outside_the_window", "at_the_window", "expired", "no_token_yet"],
)
def test_a_token_is_due_for_renewal_before_it_expires(seconds_left, due):
    now = 500.0
    token = NO_TOKEN if seconds_left is None else Token(Secret(secrets.token_hex(8)), expires_at=now + seconds_left)
    assert renewal_due(token, now) is due


def test_the_backoff_grows_never_beyond_its_cap_and_is_never_zero():
    delays = [backoff_delay(failures) for failures in [*range(1, 40), 1025, 10**6]]

    assert delays == sorted(delays)
    assert all(0 < delay <= BACKOFF_CAP_SECONDS for delay in delays)
    assert delays[-1] == BACKOFF_CAP_SECONDS


@pytest.mark.parametrize(
    ("refusals", "cap_seconds", "wait"),
    [
        (1, 300.0, BACKOFF_BASE_SECONDS),
        (2, 300.0, 2 * BACKOFF_BASE_SECONDS),
        (4, 300.0, 8 * BACKOFF_BASE_SECONDS),
        (9, 300.0, 256 * BACKOFF_BASE_SECONDS),
        (10, 300.0, 300.0),
        (10**6, 300.0, 300.0),
        (3, 2.5, 2.5),
        (1, BACKOFF_BASE_SECONDS, BACKOFF_BASE_SECONDS),
        (7, BACKOFF_BASE_SECONDS, BACKOFF_BASE_SECONDS),
    ],
    ids=["first", "second", "fourth", "last doubling", "capped", "far past the cap", "odd cap", "cap at base", "base"],
)
def test_the_pause_for_a_spent_budget_doubles_from_the_backoff_base_up_to_its_cap(refusals, cap_seconds, wait):
    assert budget_pause(refusals, cap_seconds) == wait


@pytest.mark.parametrize(
    ("failure", "already_renewed", "reaction"),
    [
        (TokenStatusFailure(401), False, Suspend("http_401")),
        (TokenStatusFailure(400), False, Suspend("http_400")),
        (TokenStatusFailure(503), False, Reaction.BACKOFF),
        (StatusFailure(401), False, Reaction.RENEW),
        (StatusFailure(401), True, Suspend("http_401")),
        (StatusFailure(403), False, Suspend("http_403")),
        (StatusFailure(400), True, Suspend("http_400")),
        (StatusFailure(500), False, Reaction.BACKOFF),
        (StatusFailure(502), True, Reaction.BACKOFF),
        (Unreachable("down"), False, Reaction.BACKOFF),
        (UnusableAnswer(jsonrpc_code(INVALID_PARAMS)), False, Suspend(jsonrpc_code(INVALID_PARAMS))),
        (UnusableAnswer("http_307"), True, Suspend("http_307")),
    ],
)
def test_each_failure_makes_the_loop_renew_suspend_or_back_off(failure, already_renewed, reaction):
    assert reaction_to(failure, already_renewed=already_renewed) == reaction


@pytest.mark.parametrize(
    ("failure", "not_granted"),
    [
        (TokenStatusFailure(400), True),
        (TokenStatusFailure(401), True),
        (TokenStatusFailure(403), True),
        (TokenStatusFailure(500), False),
        (StatusFailure(401), True),
        (StatusFailure(403), True),
        (StatusFailure(500), False),
        (UnusableAnswer("http_307"), False),
        (Unreachable("down"), False),
    ],
)
def test_only_a_realm_refusal_or_an_app_401_or_403_says_the_agent_is_not_granted(failure, not_granted):
    assert is_not_granted(failure) is not_granted


def test_a_json_rpc_code_is_logged_as_the_word_and_the_signed_number():
    assert jsonrpc_code(INVALID_PARAMS) == "jsonrpc_-32602"


def test_a_secret_shows_nothing_of_itself():
    value = secrets.token_hex(8)
    secret = Secret(value)

    assert value not in repr(secret) + str(secret) + repr(Token(secret, 1.0))


def test_a_token_is_renewed_before_a_stream_the_app_bounds_could_end_on_an_expired_one():
    assert RENEW_BEFORE_EXPIRY_SECONDS > LISTEN_BOUND_SECONDS


REFUSAL = UnusableAnswer(jsonrpc_code(INVALID_PARAMS))
RENEWABLE = StatusFailure(401)
SERVER_ERROR = StatusFailure(503)
NETWORK = Unreachable("down")
# Lower is decided first: a refusal, then a renewal, then a backoff, which a server error and the network share.
STRENGTH = {id(REFUSAL): 0, id(RENEWABLE): 1, id(SERVER_ERROR): 2, id(NETWORK): 2}
STRENGTH_AFTER_RENEWAL = {**STRENGTH, id(RENEWABLE): 0}
KINDS = [REFUSAL, RENEWABLE, SERVER_ERROR, NETWORK]
ORDERS = [order for size in (2, 3) for order in itertools.permutations(KINDS, size)]


@pytest.mark.parametrize("already_renewed", [False, True], ids=["first 401", "renewed 401"])
@pytest.mark.parametrize("order", ORDERS, ids=lambda order: "-".join(str(failure) for failure in order))
def test_the_failure_that_decides_is_the_refusal_before_the_renewal_before_the_backoff_and_else_the_first(
    order, already_renewed
):
    strength = STRENGTH_AFTER_RENEWAL if already_renewed else STRENGTH
    expected = min(order, key=lambda failure: strength[id(failure)])

    assert decisive_failure(order, already_renewed=already_renewed) is expected


@pytest.mark.parametrize(
    "leaves",
    [
        (ValueError("a defect"),),
        (Unreachable("down"), ValueError("a defect")),
        (ValueError("a defect"), StatusFailure(403)),
    ],
    ids=["only a defect", "failure then defect", "defect then refusal"],
)
def test_no_failure_decides_when_any_leaf_is_no_call_failure(leaves):
    assert decisive_failure(leaves, already_renewed=False) is None
