"""The token boundary: client credentials against the realm's token endpoint, and the tokens an agent keeps."""

from __future__ import annotations

import asyncio
import base64
import json
import math
from dataclasses import dataclass, replace
from http import HTTPStatus
from typing import TYPE_CHECKING, Protocol

import httpx2
from agents.member_outcomes import INVALID_ANSWER_CODE, Unreachable, UnusableAnswer
from agents.turn import NonEmptyUnicodeText, Principal
from logline import StepTimer
from pydantic import BaseModel, ConfigDict, SecretStr

from personas.decision import NO_TOKEN, Token, renewal_due
from personas.failures import TokenStatusFailure
from personas.reporting import LOG, stepping

if TYPE_CHECKING:
    from personas.clock import Clock
    from personas.config import AgentCredentials


@dataclass(frozen=True)
class GrantedToken:
    value: SecretStr
    lifetime_seconds: float


class TokenSource(Protocol):
    async def fetch(self, agent: AgentCredentials, scope: str) -> GrantedToken:
        """Raises ``TokenStatusFailure`` when the realm refuses, ``UnusableAnswer`` when it answers no token
        and ``Unreachable`` when it does not answer."""
        ...


class HttpTokenSource:
    def __init__(self, endpoint: str, client: httpx2.AsyncClient) -> None:
        self._endpoint = endpoint
        self._client = client

    async def fetch(self, agent: AgentCredentials, scope: str) -> GrantedToken:
        form = {
            "grant_type": "client_credentials",
            "client_id": agent.client_id,
            "client_secret": agent.client_secret.get_secret_value(),
            "scope": scope,
        }
        with stepping(StepTimer("token_request.ended", LOG, agent_id=agent.client_id)):
            try:
                response = await self._client.post(self._endpoint, data=form)
            except httpx2.HTTPError:
                raise Unreachable("the token endpoint did not answer") from None
            if response.status_code != HTTPStatus.OK:
                raise TokenStatusFailure(response.status_code)
            return _granted(response.content)


class AppToken:
    """One agent's token for one scope: kept until it is due, asked for by one caller at a time.

    A caller that meets another's request waits for it. A request that fails or is cancelled stores nothing, so the
    next caller asks for itself.
    """

    def __init__(self, source: TokenSource, agent: AgentCredentials, scope: str, clock: Clock) -> None:
        self._source = source
        self._agent = agent
        self._scope = scope
        self._clock = clock
        self._token = NO_TOKEN
        self._asking = asyncio.Lock()

    async def renewed(self) -> None:
        """Asks the realm for a token when the kept one is due, and raises as the source does."""
        async with self._asking:
            asked_at = self._clock.now()
            if renewal_due(self._token, asked_at):
                granted = await self._source.fetch(self._agent, self._scope)
                # The realm counts the lifetime from a moment after the request left, never before it.
                self._token = Token(granted.value, asked_at + granted.lifetime_seconds)

    def bearer(self) -> SecretStr:
        """The kept token's value, empty before the first grant; a session reads it at each call."""
        return self._token.value

    def drop(self) -> None:
        """Due at once. The value stays readable, since sessions still open present it."""
        self._token = replace(self._token, expires_at=-math.inf)


class AgentTokens:
    """One agent's tokens, one for each scope, so no request carries another agent's or another scope's token."""

    def __init__(self, source: TokenSource, agent: AgentCredentials, clock: Clock) -> None:
        self._source = source
        self._agent = agent
        self._clock = clock
        self._by_scope: dict[str, AppToken] = {}

    def of(self, scope: str) -> AppToken:
        if scope not in self._by_scope:
            self._by_scope[scope] = AppToken(self._source, self._agent, scope, self._clock)
        return self._by_scope[scope]


def _granted(body: bytes) -> GrantedToken:
    try:
        grant = json.loads(body)
        token = grant["access_token"]
        lifetime = grant["expires_in"]
    except ValueError, KeyError, TypeError:
        raise UnusableAnswer(INVALID_ANSWER_CODE) from None
    if not isinstance(token, str) or not token or not isinstance(lifetime, int | float) or lifetime <= 0:
        raise UnusableAnswer(INVALID_ANSWER_CODE)
    return GrantedToken(SecretStr(token), float(lifetime))


@dataclass(frozen=True)
class TokenFacts:
    """What the realm signed into a granted token about the agent itself."""

    principal: Principal
    groups: frozenset[str]
    name: str


class _Claims(BaseModel):
    model_config = ConfigDict(strict=True, extra="ignore", frozen=True)

    iss: NonEmptyUnicodeText
    sub: NonEmptyUnicodeText
    agent_name: NonEmptyUnicodeText
    groups: list[str] = []


def facts_of(token: SecretStr) -> TokenFacts:
    """The facts in the payload of a granted token; its signature is the app's to check, never read here.

    Raises ``UnusableAnswer`` when the token is no JWT with these claims.
    """
    try:
        _, payload, _ = token.get_secret_value().split(".")
        claims = _Claims.model_validate_json(base64.urlsafe_b64decode(payload + "=" * (-len(payload) % 4)))
    except ValueError:
        raise UnusableAnswer(INVALID_ANSWER_CODE) from None
    return TokenFacts(Principal(iss=claims.iss, sub=claims.sub), frozenset(claims.groups), claims.agent_name)
