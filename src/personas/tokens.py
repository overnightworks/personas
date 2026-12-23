"""The token boundary: agents' client-credentials grant at the realm's token endpoint, and the tokens an agent keeps."""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Protocol

from agents.mcp_client import KeptToken, client_credentials_token
from logline import StepTimer

from personas.reporting import LOG, stepping

if TYPE_CHECKING:
    import httpx2
    from agents.mcp_client import GrantedToken

    from personas.clock import Clock
    from personas.config import AgentCredentials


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
        with stepping(StepTimer("token_request.ended", LOG, agent_id=agent.client_id)):
            return await client_credentials_token(
                self._client,
                self._endpoint,
                client_id=agent.client_id,
                client_secret=agent.client_secret,
                scope=scope,
            )


class AgentTokens:
    """One agent's tokens, one for each scope, so no request carries another agent's or another scope's token."""

    def __init__(self, source: TokenSource, agent: AgentCredentials, clock: Clock) -> None:
        self._source = source
        self._agent = agent
        self._clock = clock
        self._by_scope: dict[str, KeptToken] = {}

    def of(self, scope: str) -> KeptToken:
        if scope not in self._by_scope:
            grant = partial(self._source.fetch, self._agent, scope)
            self._by_scope[scope] = KeptToken(grant, clock=self._clock.now)
        return self._by_scope[scope]
