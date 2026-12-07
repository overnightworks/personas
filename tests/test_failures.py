import pytest
from agents.member_outcomes import StatusFailure, Unreachable, UnusableAnswer

from personas.failures import NETWORK_FAILURE_CODE, failure_code, failure_reason, known


def test_known_hands_back_a_value_that_is_there() -> None:
    assert known(0, "a zero is a value") == 0


def test_known_raises_its_reason_for_a_value_that_is_missing() -> None:
    with pytest.raises(AssertionError, match="the order was broken"):
        known(None, "the order was broken")


@pytest.mark.parametrize(
    ("failure", "code"),
    [
        (StatusFailure(503), "http_503"),
        (UnusableAnswer("invalid_answer"), "invalid_answer"),
        (Unreachable("cut"), NETWORK_FAILURE_CODE),
    ],
    ids=["a status", "an unusable answer", "the network"],
)
def test_a_failure_is_logged_with_its_status_its_answer_code_or_the_word_for_the_network(failure, code):
    assert failure_code(failure) == code


@pytest.mark.parametrize(
    ("failure", "reason"),
    [
        (StatusFailure(503), "no_answer"),
        (StatusFailure(400, "tools/list", "jsonrpc_-32602"), "invalid_params"),
        (StatusFailure(400, "tools/list", "jsonrpc_-32000"), "other_jsonrpc_error"),
        (StatusFailure(400, "tools/list", "text/html"), "html"),
        (StatusFailure(400, "tools/list", "application/x-secret-front"), "other_media_type"),
        (UnusableAnswer("invalid_answer"), "invalid_answer"),
        (UnusableAnswer("jsonrpc_-32601"), "method_not_found"),
        (UnusableAnswer("http_302"), "unexpected_status"),
        (Unreachable("cut"), NETWORK_FAILURE_CODE),
    ],
    ids=[
        "a status with no answer",
        "a standard jsonrpc error by name",
        "another jsonrpc error",
        "a known media type by name",
        "an unknown media type",
        "an unusable answer",
        "an unusable jsonrpc error",
        "a redirect",
        "the network",
    ],
)
def test_a_failure_logs_a_closed_reason_that_never_holds_a_value_the_app_chose(failure, reason):
    assert failure_reason(failure) == reason
