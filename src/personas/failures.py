"""How a call to the realm, an app or the store fails; the loop decides what each failure means."""

from __future__ import annotations

import asyncio
import re
from contextlib import asynccontextmanager, contextmanager
from typing import TYPE_CHECKING, Final, cast

from agents.member_outcomes import CallFailure, StatusFailure, Unreachable, UnusableAnswer, status_code

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator, Callable, Generator, Iterator

NETWORK_FAILURE_CODE: Final = "network"
STORE_UNREACHABLE_CODE: Final = "store_unreachable"
"""The code of a store that could not be reached or ended the connection."""
STORE_CONFLICT_CODE: Final = "store_conflict"
"""The code of a write the store ended itself, as a deadlock or a serialization failure, which a later write may win."""
STORE_TIMEOUT_CODE: Final = "store_timeout"
"""The code of a write that did not finish within its bound."""
STORE_DEFECT_CODE: Final = "store_defect"
"""The code of a database error that is no outage."""


class TokenStatusFailure(StatusFailure):
    """The realm's token endpoint answered with such a status."""


class CallTimedOut(Unreachable):
    """The app did not answer within its call time."""


class CallTime:
    """The running call time of one app's request."""

    def __init__(self, call_seconds: float, bound: asyncio.Timeout) -> None:
        self._call_seconds = call_seconds
        self._bound = bound

    @contextmanager
    def paused(self) -> Generator[None]:
        """Runs its body outside the call time, for a body that bounds each of its own steps by it; the call time
        then runs again for its whole length."""
        self._bound.reschedule(None)
        try:
            yield
        finally:
            self._bound.reschedule(asyncio.get_running_loop().time() + self._call_seconds)


@asynccontextmanager
async def within_call_time(
    bound_by: Callable[[float], asyncio.Timeout], call_seconds: float
) -> AsyncGenerator[CallTime]:
    """Runs its body under an app's call time, which ``bound_by`` (the clock's ``timeout``) sets; an expired bound
    raises ``CallTimedOut``."""
    bound = bound_by(call_seconds)
    try:
        async with bound:
            yield CallTime(call_seconds, bound)
    except TimeoutError:
        if not bound.expired():
            raise
        raise CallTimedOut("the app did not answer in time") from None


class StoreUnavailableError(Exception):
    """The store could not keep a window or be read now; ``code`` says why and the loop goes on without memory."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class StoreDefectError(Exception):
    """A database error that is no outage; the message holds a code and no parameter, row or secret."""


class AgentRowsDefectError(StoreDefectError):
    """What the store holds of one agent is not what a write left: a hole in the rows that hold his history, a row above
    them without its JSON, a person no ``people`` row holds, or a stored value no write made. That agent stops on this
    pod and is tried again; any other store defect ends the runner."""


class OrdinalReusedError(AgentRowsDefectError):
    """The record of an agent holds another entry at an ordinal that a write hands over, as an erase by an older release
    leaves it: the write took nothing and the agent stops on this pod, until an erase removes the record."""


class MigrationRefusedError(Exception):
    """A migration found what the database holds is no state it can be made on; the message names counts and client ids,
    never content, and the migration changed nothing."""


class StaleGenerationError(Exception):
    """A write of an agent's state carried a generation that is not the agent's current one: another pod has taken the
    agent over since, and the write changed nothing."""


class SchemaNotAtHeadError(Exception):
    """The database is not at the newest migration; the message names the field and the revisions, no secret."""


class ReleaseBelowFloorError(SchemaNotAtHeadError):
    """The database's release floor is a revision this release's migrations lack: running here could damage what a
    newer release keeps; the message names the floor and this release's head, no secret."""


def leaves_of(error: BaseException) -> Iterator[BaseException]:
    """The errors an exception group holds, however deep; any other error is its own leaf."""
    if isinstance(error, BaseExceptionGroup):
        for inner in cast("BaseExceptionGroup[BaseException]", error).exceptions:
            yield from leaves_of(inner)
    else:
        yield error


def task_is_being_cancelled() -> bool:
    """Whether the running task has a cancellation requested that it has not yet taken."""
    task = asyncio.current_task()
    return task is not None and task.cancelling() > 0


def raise_if_cancelled() -> None:
    """Stops a task whose cancellation was swallowed on the way, as by a fetch or an SDK task group.

    The task still counts the request; without this the loop would go on instead of ending.
    """
    if task_is_being_cancelled():
        raise asyncio.CancelledError


async def until_ended(*tasks: asyncio.Task[object]) -> None:
    """Returns once every task has ended, however often the caller is cancelled meanwhile; a cancellation that
    arrived is raised then, and none of them reaches a task."""
    try:
        await asyncio.wait(tasks)
    finally:
        if not all(task.done() for task in tasks):
            await until_ended(*tasks)


def known[Value](value: Value | None, why: str) -> Value:
    """The value that the program's own order guarantees; ``why`` names that order and is the message of the defect
    raised when it does not hold."""
    if value is None:
        raise AssertionError(why)
    return value


def failure_code(failure: CallFailure) -> str:
    """The code a failure logs: the HTTP status of a server error, the code of an unusable answer, else a fixed word
    for the network."""
    if isinstance(failure, StatusFailure):
        return status_code(failure.status)
    if isinstance(failure, UnusableAnswer):
        return failure.code
    return NETWORK_FAILURE_CODE


INVALID_PARAMS_REASON: Final = "invalid_params"
"""The reason of a JSON-RPC invalid-params error, which an app also answers to a tool it does not serve."""
_JSONRPC_ERROR_REASONS: Final = {
    -32700: "parse_error",
    -32600: "invalid_request",
    -32601: "method_not_found",
    -32602: INVALID_PARAMS_REASON,
    -32603: "internal_error",
}
_MEDIA_TYPE_REASONS: Final = {"application/json": "json", "text/html": "html", "text/plain": "plain_text"}
_JSONRPC_CODE: Final = re.compile(r"jsonrpc_(-?\d+)")
NO_ANSWER_REASON: Final = "no_answer"
"""The reason of an error status that carried neither a JSON-RPC error nor a media type."""
OTHER_JSONRPC_REASON: Final = "other_jsonrpc_error"
OTHER_MEDIA_TYPE_REASON: Final = "other_media_type"
"""The one word of every media type no reason names: an app's content type is no closed set."""
UNEXPECTED_STATUS_REASON: Final = "unexpected_status"
"""The reason of a redirect, which no call expects."""


def _jsonrpc_reason(code: str) -> str | None:
    matched = _JSONRPC_CODE.fullmatch(code)
    return None if matched is None else _JSONRPC_ERROR_REASONS.get(int(matched[1]), OTHER_JSONRPC_REASON)


def _answer_reason(answer: str | None) -> str:
    """The reason an error status's answer gives: the JSON-RPC error by name, a known media type by name, else a
    fixed word; an app's own value never reaches the line."""
    if answer is None:
        return NO_ANSWER_REASON
    return _jsonrpc_reason(answer) or _MEDIA_TYPE_REASONS.get(answer, OTHER_MEDIA_TYPE_REASON)


def failure_reason(failure: CallFailure) -> str:
    """The closed reason a failure logs; its status and failed method are logged beside it."""
    if isinstance(failure, StatusFailure):
        return _answer_reason(failure.answer)
    if isinstance(failure, UnusableAnswer):
        if failure.code.startswith("http_"):
            return UNEXPECTED_STATUS_REASON
        return _jsonrpc_reason(failure.code) or failure.code
    return NETWORK_FAILURE_CODE
