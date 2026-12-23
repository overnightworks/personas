"""The token endpoint adapter's one log line per request it sends."""

from __future__ import annotations

import httpx2
import pytest
from agents.member_outcomes import INVALID_ANSWER_CODE, TokenStatusFailure, UnusableAnswer

from personas.failures import NO_ANSWER_REASON
from personas.tokens import HttpTokenSource
from tests.support.fakes import credentials

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

ENDPOINT = "https://realm.test/token"


def source_answering(handler):
    return HttpTokenSource(ENDPOINT, httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))


@pytest.mark.parametrize(
    ("answer", "raised", "reason"),
    [
        (httpx2.Response(401), TokenStatusFailure, NO_ANSWER_REASON),
        (httpx2.Response(200, json={"access_token": "t", "expires_in": 5}), UnusableAnswer, INVALID_ANSWER_CODE),
    ],
    ids=["a refusal", "an answer without token_type"],
)
async def test_each_fetch_writes_one_token_request_line_with_its_outcome_and_a_closed_reason_for_a_failure(
    entry_log, answer, raised, reason
):
    """LOG-14."""
    granting = httpx2.Response(200, json={"access_token": "t", "expires_in": 5, "token_type": "Bearer"})
    answers = iter([answer, granting])
    source = source_answering(lambda request: next(answers))
    agent = credentials()

    with pytest.raises(raised):
        await source.fetch(agent, "mcp-app")
    await source.fetch(agent, "mcp-app")

    failed, granted = entry_log.events("token_request.ended")
    assert (failed["outcome"], failed["reason"], granted["outcome"]) == ("failed", reason, "ok")
    assert failed["error_type"] == raised.__name__
    assert {failed["agent_id"], granted["agent_id"]} == {agent.client_id}
    assert all(isinstance(line["duration_ms"], float) for line in (failed, granted))
