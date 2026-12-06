"""An ASGI app on a real loopback socket: an in-process transport would buffer a stream and hold its acknowledgement."""

from __future__ import annotations

import asyncio
import signal
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING

import httpx2
import uvicorn

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from typing import Any

    from uvicorn._types import ASGI3Application

SHUTDOWN_SECONDS = 0.1


@asynccontextmanager
async def serving(app: ASGI3Application) -> AsyncIterator[str]:
    """The origin of ``app`` served on an ephemeral loopback port, stopped at the end."""
    config = uvicorn.Config(
        app,
        host="127.0.0.1",
        port=0,
        lifespan="off",
        interface="asgi3",
        log_config=None,
        access_log=False,
        timeout_graceful_shutdown=SHUTDOWN_SECONDS,
    )
    config.load()
    server = uvicorn.Server(config)
    server.lifespan = config.lifespan_class(config)
    await server.startup()
    main_loop = asyncio.create_task(server.main_loop())
    try:
        port = server.servers[0].sockets[0].getsockname()[1]
        yield f"http://127.0.0.1:{port}"
    finally:
        server.handle_exit(signal.SIGTERM, None)
        await main_loop
        await server.shutdown()


async def _read(receive: Any) -> bytes:
    body = b""
    while True:
        message = await receive()
        body += message.get("body", b"")
        if not message.get("more_body"):
            return body


def over_http(transport: httpx2.AsyncBaseTransport, origin: str) -> Any:
    """An ASGI app that answers each request through an in-process transport."""

    async def answer(scope: dict[str, Any], receive: Any, send: Any) -> None:
        request = httpx2.Request(
            scope["method"],
            f"{origin}{scope['path']}",
            headers=[(name.decode(), value.decode()) for name, value in scope["headers"]],
            content=await _read(receive),
        )
        response = await transport.handle_async_request(request)
        content = await response.aread()
        await send({"type": "http.response.start", "status": response.status_code, "headers": response.headers.raw})
        await send({"type": "http.response.body", "body": content})

    return answer
