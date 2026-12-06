"""What a misbehaving MCP server writes: one request read, one answer, a stream or a cut connection."""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Any

from agents.member import STANDING_URI
from mcp.shared.subscriptions import SUBSCRIPTION_ID_META_KEY
from mcp_types import (
    INVALID_PARAMS,
    ErrorData,
    JSONRPCError,
    ListToolsResult,
    ResourceUpdatedNotification,
    ResourceUpdatedNotificationParams,
    SubscriptionFilter,
    SubscriptionsAcknowledgedNotification,
    SubscriptionsAcknowledgedNotificationParams,
    SubscriptionsListenResult,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from pydantic import BaseModel

JSON = "application/json"
EVENT_STREAM = "text/event-stream"


class ConnectionCutError(Exception):
    """Ends the answer without its end, so the client sees a lost connection."""


@dataclass(frozen=True)
class Rpc:
    """The JSON-RPC request a handler answers."""

    id: int | str
    method: str
    params: dict[str, Any]


@dataclass
class Reply:
    """The answer to one request, written through the ASGI ``send``."""

    rpc: Rpc
    send: Callable[[dict[str, Any]], Awaitable[None]]
    receive: Callable[[], Awaitable[dict[str, Any]]]
    keep_alives: int = 0

    async def result(self, result: BaseModel) -> None:
        await self.raw_result(result.model_dump(by_alias=True, mode="json", exclude_none=True))

    async def raw_result(self, result: dict[str, Any]) -> None:
        await self._whole(HTTPStatus.OK, {"jsonrpc": "2.0", "id": self.rpc.id, "result": result})

    async def end(self) -> None:
        await self.send({"type": "http.response.body", "body": b"", "more_body": False})

    async def error(self, code: int, *, status: HTTPStatus = HTTPStatus.BAD_REQUEST, data: object = None) -> None:
        error = JSONRPCError(jsonrpc="2.0", id=self.rpc.id, error=ErrorData(code=code, message="refused", data=data))
        await self._whole(status, error.model_dump(by_alias=True, mode="json", exclude_none=True))

    async def status(self, status: HTTPStatus) -> None:
        await self._start(status, None)
        await self.send({"type": "http.response.body", "body": b""})

    async def body(self, status: HTTPStatus, content_type: str | None, content: bytes) -> None:
        """Answers with the content as it is, of the content type given or of none."""
        await self._start(status, content_type)
        await self.send({"type": "http.response.body", "body": content})

    async def undecodable(self, status: HTTPStatus) -> None:
        """Answers with a JSON body whose declared gzip encoding does not decode."""
        headers = [(b"content-type", JSON.encode()), (b"content-encoding", b"gzip")]
        await self.send({"type": "http.response.start", "status": status.value, "headers": headers})
        await self.send({"type": "http.response.body", "body": b"not gzip at all"})

    async def open_stream(self) -> None:
        await self._start(HTTPStatus.OK, EVENT_STREAM)

    async def acknowledge(self, honored: list[str], *, tools: bool = False) -> None:
        notification = SubscriptionsAcknowledgedNotification(
            params=SubscriptionsAcknowledgedNotificationParams(
                notifications=SubscriptionFilter(
                    resource_subscriptions=honored or None, tools_list_changed=tools or None
                ),
                _meta=self._meta,
            )
        )
        await self.event(notification.model_dump(by_alias=True, mode="json", exclude_none=True) | {"jsonrpc": "2.0"})

    async def pulse(self, uri: str) -> None:
        notification = ResourceUpdatedNotification(params=ResourceUpdatedNotificationParams(uri=uri, _meta=self._meta))
        await self.event(notification.model_dump(by_alias=True, mode="json", exclude_none=True) | {"jsonrpc": "2.0"})

    async def keep_alive(self) -> None:
        await self.send({"type": "http.response.body", "body": b": traffic\n\n", "more_body": True})
        self.keep_alives += 1

    async def keep_alives_until_closed(self) -> None:
        """Writes keep-alives, paced by the connection's own backpressure, until the client closes it."""
        closed = asyncio.create_task(self.receive())
        try:
            while not closed.done():
                await self.keep_alive()
                await asyncio.sleep(0)
        finally:
            closed.cancel()

    async def complete(self) -> None:
        result = SubscriptionsListenResult(_meta=self._meta)
        await self.event(
            {
                "jsonrpc": "2.0",
                "id": self.rpc.id,
                "result": result.model_dump(by_alias=True, mode="json", exclude_none=True),
            }
        )
        await self.end()

    def cut(self) -> None:
        raise ConnectionCutError

    @property
    def _meta(self) -> dict[str, Any]:
        return {SUBSCRIPTION_ID_META_KEY: self.rpc.id}

    async def event(self, document: dict[str, Any]) -> None:
        body = f"event: message\ndata: {json.dumps(document)}\n\n".encode()
        await self.send({"type": "http.response.body", "body": body, "more_body": True})

    async def _whole(self, status: HTTPStatus, document: dict[str, Any]) -> None:
        await self._start(status, JSON)
        await self.send({"type": "http.response.body", "body": json.dumps(document).encode()})

    async def _start(self, status: HTTPStatus, content_type: str | None) -> None:
        headers = [(b"content-type", content_type.encode())] if content_type else []
        await self.send({"type": "http.response.start", "status": status.value, "headers": headers})


type Handler = Callable[[Reply], Awaitable[None]]


async def hangs(reply: Reply) -> None:
    await asyncio.Event().wait()


async def lists_nothing(reply: Reply) -> None:
    await reply.result(ListToolsResult(tools=[]))


def hangs_once_entered(entered: asyncio.Event) -> Handler:
    async def hang(reply: Reply) -> None:
        entered.set()
        await asyncio.Event().wait()

    return hang


def answers_once_met(entered: asyncio.Event, awaited: asyncio.Event, then: Handler) -> Handler:
    """A request that sets ``entered`` and waits until ``awaited`` is set, which another app's request does, and then
    answers as ``then``."""

    async def answer(reply: Reply) -> None:
        entered.set()
        await awaited.wait()
        await then(reply)

    return answer


def answers_once_released(entered: asyncio.Event, released: asyncio.Event, text: str) -> Handler:
    """A request that waits, once entered, until ``released`` is set and then answers as a tool that ran."""

    async def ran(reply: Reply) -> None:
        await reply.raw_result({"content": [{"type": "text", "text": text}], "isError": False})

    return answers_once_met(entered, released, ran)


def lost_on_demand(said: asyncio.Event, lost: asyncio.Event, place_window: str) -> Handler:
    """A stream that opens, stands the place's window once ``said`` is set and is cut once ``lost`` is set."""

    async def is_lost_on_demand(reply: Reply) -> None:
        await reply.open_stream()
        await reply.acknowledge([STANDING_URI])
        await said.wait()
        await reply.pulse(place_window)
        await lost.wait()
        reply.cut()

    return is_lost_on_demand


async def cuts(reply: Reply) -> None:
    await reply.open_stream()
    reply.cut()


async def refuses_with_a_server_error(reply: Reply) -> None:
    await reply.status(HTTPStatus.INTERNAL_SERVER_ERROR)


def answers_with(status: HTTPStatus) -> Handler:
    async def answer(reply: Reply) -> None:
        await reply.status(status)

    return answer


refuses_the_token = answers_with(HTTPStatus.UNAUTHORIZED)


async def answers_invalid_params(reply: Reply, status: HTTPStatus = HTTPStatus.OK) -> None:
    await reply.error(INVALID_PARAMS, status=status)
