"""The token endpoint adapter: what the realm answers becomes a grant or a failure the loop understands."""

from __future__ import annotations

import asyncio
import base64
import json
import secrets

import httpx2
import pytest
from agents.member_outcomes import INVALID_ANSWER_CODE, Unreachable, UnusableAnswer
from logline import current_traceparent, unit_trace

from personas.decision import RENEW_BEFORE_EXPIRY_SECONDS
from personas.failures import NO_ANSWER_REASON, TokenStatusFailure
from personas.secret import Secret
from personas.tokens import AgentTokens, GrantedToken, HttpTokenSource, facts_of
from tests.support.fakes import FakeClock, FakeTokens, HeldCallTimes, credentials, grant
from tests.support.hopin import LIMIT_SECONDS, trace_id_of
from tests.support.hopin_places import ISSUER
from tests.support.realm import jwt_of
from tests.support.waiting import until_changed

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

ENDPOINT = "https://realm.test/token"


def source_answering(handler):
    return HttpTokenSource(ENDPOINT, httpx2.AsyncClient(transport=httpx2.MockTransport(handler)))


async def test_a_grant_carries_the_token_and_its_lifetime():
    token = secrets.token_urlsafe(24)
    source = source_answering(
        lambda request: httpx2.Response(200, content=json.dumps({"access_token": token, "expires_in": 300}))
    )

    granted = await source.fetch(credentials(), "mcp-app")

    assert (granted.value.reveal(), granted.lifetime_seconds) == (token, 300.0)


@pytest.mark.parametrize("status", [400, 401, 403])
async def test_a_refusal_of_the_realm_is_its_status(status):
    source = source_answering(lambda request: httpx2.Response(status, json={"error": "invalid_client"}))
    agent = credentials()

    with pytest.raises(TokenStatusFailure) as failure:
        await source.fetch(agent, "mcp-app")

    assert failure.value.status == status


@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b"[]",
        b'{"expires_in": 300}',
        b'{"access_token": "%s", "expires_in": 0}' % secrets.token_urlsafe(8).encode(),
        b'{"access_token": 7, "expires_in": 5}',
    ],
    ids=["not json", "not an object", "no token", "no lifetime left", "token not text"],
)
async def test_an_answer_that_is_no_token_is_an_unusable_answer(body):
    source = source_answering(lambda request: httpx2.Response(200, content=body))
    agent = credentials()

    with pytest.raises(UnusableAnswer) as failure:
        await source.fetch(agent, "mcp-app")

    assert failure.value.code == INVALID_ANSWER_CODE


async def test_a_realm_that_cannot_be_reached_is_unreachable():
    def refuse_connection(request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError("no route")

    source = source_answering(refuse_connection)
    agent = credentials()

    with pytest.raises(Unreachable):
        await source.fetch(agent, "mcp-app")


async def test_the_request_asks_for_client_credentials_with_the_apps_scope():
    seen: list[dict[str, str]] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(dict(pair.split("=") for pair in request.content.decode().split("&")))
        return httpx2.Response(401)

    agent = credentials("agent-bach")
    source = source_answering(record)
    with pytest.raises(TokenStatusFailure):
        await source.fetch(agent, "mcp-app")

    assert seen == [
        {
            "grant_type": "client_credentials",
            "client_id": "agent-bach",
            "client_secret": agent.client_secret.reveal(),
            "scope": "mcp-app",
        }
    ]


async def test_each_fetch_writes_one_token_request_line_with_its_outcome_and_a_closed_reason_for_a_failure(entry_log):
    """LOG-14."""
    answers = iter([httpx2.Response(401), httpx2.Response(200, json={"access_token": "t", "expires_in": 5})])
    source = source_answering(lambda request: next(answers))
    agent = credentials()

    with pytest.raises(TokenStatusFailure):
        await source.fetch(agent, "mcp-app")
    await source.fetch(agent, "mcp-app")

    refused, granted = entry_log.events("token_request.ended")
    assert (refused["outcome"], refused["reason"], granted["outcome"]) == ("failed", NO_ANSWER_REASON, "ok")
    assert refused["error_type"] == TokenStatusFailure.__name__
    assert {refused["agent_id"], granted["agent_id"]} == {agent.client_id}
    assert all(isinstance(line["duration_ms"], float) for line in (refused, granted))


@pytest.mark.usefixtures("restored_logging")
async def test_the_request_to_the_realm_carries_the_current_trace_and_none_outside_one():
    seen: list[str | None] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.headers.get("traceparent"))
        return httpx2.Response(200, json={"access_token": "t", "expires_in": 5})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(record))
    source = HttpTokenSource(ENDPOINT, client)
    agent = credentials()

    await source.fetch(agent, "mcp-app")
    with unit_trace(None):
        inside = current_traceparent()
        await source.fetch(agent, "mcp-app")

    assert inside is not None
    assert (seen[0], seen[1] and trace_id_of(seen[1])) == (None, trace_id_of(inside))


def _claims(**changes: object) -> dict[str, object]:
    return {
        "iss": ISSUER,
        "sub": secrets.token_hex(8),
        "groups": [secrets.token_hex(4), secrets.token_hex(4)],
        "agent_name": secrets.token_hex(4),
    } | changes


def test_the_facts_of_a_token_are_its_principal_its_groups_and_the_agents_name():
    """CONFIG-20."""
    claims = _claims()

    facts = facts_of(Secret(jwt_of(claims)))

    assert (facts.principal.iss, facts.principal.sub, facts.name) == (
        claims["iss"],
        claims["sub"],
        claims["agent_name"],
    )
    assert facts.groups == frozenset(claims["groups"])


def test_a_token_that_names_no_groups_has_none():
    claims = {name: value for name, value in _claims().items() if name != "groups"}

    assert facts_of(Secret(jwt_of(claims))).groups == frozenset()


def _segments(payload: bytes) -> str:
    return f"header.{base64.urlsafe_b64encode(payload).decode()}.signature"


@pytest.mark.parametrize(
    "token",
    [
        "no-dots-at-all",
        "header.payload",
        "header.payload.signature.extra",
        "header.%%%not-base64%%%.signature",
        _segments(b"not json"),
        _segments(b'["iss"]'),
        _segments(b"\xff\xfe"),
        jwt_of(_claims(iss="")),
        jwt_of(_claims(sub=7)),
        jwt_of(_claims(agent_name=None)),
        jwt_of(_claims(groups="a-group")),
        jwt_of(_claims(groups=[7])),
        jwt_of({name: value for name, value in _claims().items() if name != "sub"}),
        jwt_of({name: value for name, value in _claims().items() if name != "agent_name"}),
    ],
    ids=[
        "no segments",
        "two segments",
        "four segments",
        "payload not base64",
        "payload not JSON",
        "payload not an object",
        "payload not text",
        "empty issuer",
        "subject not text",
        "name null",
        "groups not a list",
        "group not text",
        "no subject",
        "no name",
    ],
)
def test_a_token_that_is_no_jwt_with_these_claims_is_an_unusable_answer(token):
    granted = Secret(token)

    with pytest.raises(UnusableAnswer) as failure:
        facts_of(granted)

    assert failure.value.code == INVALID_ANSWER_CODE


async def test_the_token_request_runs_under_the_clients_own_timeout():
    seen: list[object] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request.extensions["timeout"])
        return httpx2.Response(200, json={"access_token": "t", "expires_in": 5})

    client = httpx2.AsyncClient(transport=httpx2.MockTransport(record), timeout=7.0)

    await HttpTokenSource(ENDPOINT, client).fetch(credentials(), "mcp-app")

    assert seen == [client.timeout.as_dict()]


class HeldRealm:
    """A token source whose requests wait until the test answers them."""

    def __init__(self) -> None:
        self.scopes: list[str] = []
        self._answers: list[asyncio.Future[GrantedToken]] = []
        self._asked = asyncio.Event()

    async def fetch(self, agent, scope):
        answer: asyncio.Future[GrantedToken] = asyncio.get_running_loop().create_future()
        self.scopes.append(scope)
        self._answers.append(answer)
        self._asked.set()
        return await answer

    async def request(self, number: int) -> asyncio.Future[GrantedToken]:
        """The answer the ``number``-th request, from one, waits for, once it was sent."""
        await until_changed(self._asked, lambda: len(self._answers) >= number, "a token request", LIMIT_SECONDS)
        return self._answers[number - 1]


@pytest.mark.parametrize(
    ("seconds_left", "asked"),
    [(RENEW_BEFORE_EXPIRY_SECONDS + 1, 1), (RENEW_BEFORE_EXPIRY_SECONDS, 2)],
    ids=["not due yet, kept", "due, asked for again"],
)
async def test_a_kept_token_is_asked_for_again_only_once_it_is_due(seconds_left, asked):
    clock = FakeClock()
    first, second = grant(), grant()
    source = FakeTokens(clock, [first, second])
    token = AgentTokens(source, credentials(), clock).of("mcp-app")
    await token.renewed()

    clock.time += first.lifetime_seconds - seconds_left
    await token.renewed()

    assert (source.fetched, token.bearer()) == (asked, [first, second][asked - 1].value)


async def test_a_token_that_lives_no_longer_than_the_margin_is_asked_for_at_every_renewal():
    """TURNS-170."""
    clock = FakeClock()
    short = grant(RENEW_BEFORE_EXPIRY_SECONDS)
    source = FakeTokens(clock, [short, grant(RENEW_BEFORE_EXPIRY_SECONDS)])
    token = AgentTokens(source, credentials(), clock).of("mcp-app")

    await token.renewed()
    await token.renewed()

    assert source.fetched == 2


async def test_a_tokens_lifetime_is_counted_from_before_its_request_left():
    """TURNS-169."""
    realm, clock = HeldRealm(), FakeClock()
    token = AgentTokens(realm, credentials(), clock).of("mcp-app")
    granted = grant()
    asked_at = clock.now()
    asker = asyncio.create_task(token.renewed())
    answer = await realm.request(1)
    clock.time += 5
    answer.set_result(granted)
    async with asyncio.timeout(LIMIT_SECONDS):
        await asker

    clock.time = asked_at + granted.lifetime_seconds - RENEW_BEFORE_EXPIRY_SECONDS
    later = asyncio.create_task(token.renewed())
    (await realm.request(2)).set_result(grant())
    async with asyncio.timeout(LIMIT_SECONDS):
        await later

    assert len(realm.scopes) == 2


async def test_each_scope_has_a_token_of_its_own_which_every_caller_of_that_scope_gets():
    realm = HeldRealm()
    tokens = AgentTokens(realm, credentials(), FakeClock())
    first, second = grant(), grant()

    async with asyncio.TaskGroup() as group:
        group.create_task(tokens.of("mcp-app").renewed())
        (await realm.request(1)).set_result(first)
        group.create_task(tokens.of("mcp-songs").renewed())
        (await realm.request(2)).set_result(second)

    assert realm.scopes == ["mcp-app", "mcp-songs"]
    assert (tokens.of("mcp-app").bearer(), tokens.of("mcp-songs").bearer()) == (first.value, second.value)


async def test_callers_that_want_one_due_token_at_once_send_one_request():
    realm = HeldRealm()
    token = AgentTokens(realm, credentials(), FakeClock()).of("mcp-app")
    granted = grant()

    callers = [asyncio.create_task(token.renewed()) for _ in range(3)]
    answer = await realm.request(1)
    answer.set_result(granted)
    async with asyncio.timeout(LIMIT_SECONDS):
        await asyncio.gather(*callers)

    assert (len(realm.scopes), token.bearer()) == (1, granted.value)


async def test_a_cancelled_asker_leaves_the_waiter_to_ask_for_a_token_of_its_own():
    realm = HeldRealm()
    token = AgentTokens(realm, credentials(), FakeClock()).of("mcp-app")
    granted = grant()
    asker = asyncio.create_task(token.renewed())
    await realm.request(1)
    waiter = asyncio.create_task(token.renewed())
    await asyncio.sleep(0)

    asker.cancel()
    (await realm.request(2)).set_result(granted)
    async with asyncio.timeout(LIMIT_SECONDS):
        await waiter

    assert asker.cancelled()
    assert token.bearer() == granted.value


@pytest.mark.parametrize("leaves_by", ["a cancel", "its call time"])
async def test_a_waiter_that_leaves_takes_nothing_from_the_asker_and_holds_up_no_later_caller(leaves_by):
    realm, clock = HeldRealm(), FakeClock()
    call_times = HeldCallTimes(clock)
    token = AgentTokens(realm, credentials(), clock).of("mcp-app")
    granted = grant()

    async def waiting_within_its_call_time():
        async with clock.timeout(LIMIT_SECONDS):
            await token.renewed()

    asker = asyncio.create_task(token.renewed())
    answer = await realm.request(1)
    waiter = asyncio.create_task(waiting_within_its_call_time())
    await asyncio.sleep(0)
    if leaves_by == "a cancel":
        waiter.cancel()
    else:
        call_times.pass_the_call_time(LIMIT_SECONDS)
    (left,) = await asyncio.gather(waiter, return_exceptions=True)

    answer.set_result(granted)
    async with asyncio.timeout(LIMIT_SECONDS):
        await asker
        token.drop()
        later = asyncio.create_task(token.renewed())
        (await realm.request(2)).set_result(grant())
        await later

    assert isinstance(left, asyncio.CancelledError if leaves_by == "a cancel" else TimeoutError)
    assert len(realm.scopes) == 2


async def test_a_failed_request_reaches_its_caller_and_is_not_kept():
    clock = FakeClock()
    granted = grant()
    source = FakeTokens(clock, [Unreachable("the token endpoint did not answer"), granted])
    token = AgentTokens(source, credentials(), clock).of("mcp-app")

    with pytest.raises(Unreachable):
        await token.renewed()
    await token.renewed()

    assert (source.fetched, token.bearer()) == (2, granted.value)


async def test_a_dropped_token_stays_readable_and_is_asked_for_at_the_next_renewal():
    clock = FakeClock()
    first, second = grant(), grant()
    source = FakeTokens(clock, [first, second])
    token = AgentTokens(source, credentials(), clock).of("mcp-app")
    await token.renewed()

    token.drop()
    read_after_drop = token.bearer()
    await token.renewed()

    assert (read_after_drop, token.bearer(), source.fetched) == (first.value, second.value, 2)
