"""The call place the stack tests play in, and the lines said in it."""

from __future__ import annotations

import asyncio
import secrets

from agents.member import STANDING_URI, PartyKind, PlaceRef, place_window_uri

from personas.reporting import Event
from tests.support.standings import AGENT_SUBJECT, active, party

PLACE_ID = "room-7"
CALL_PLACE = PlaceRef(kind="call", id=PLACE_ID)
PERSON = "visitor-subject"
ADDRESSED = "Mozart, are you there?"
ANSWER = "Here I am."


def say_in_the_call(
    runner,
    text,
    *,
    author=PERSON,
    name="Ada",
    spoken=False,
    cut=False,
    act=False,
    continues=False,
    traceparent=None,
    by=None,
    origin=None,
):
    return runner.app.speak(
        PLACE_ID,
        author,
        name,
        text,
        spoken=spoken,
        cut=cut,
        act=act,
        continues=continues,
        traceparent=traceparent,
        by=by,
        origin=origin,
    )


async def restarted_in_the_call(runner, place_id=PLACE_ID):
    """The runner starts with the place active and has read its window once: whatever it holds was said before."""
    runner.app.stand(AGENT_SUBJECT, active(place_id))
    runner.start()
    await runner.app.until_window_read(place_id)


def anna_in_the_call(app):
    """The app serves parties and the call's window holds Anna and him; it returns Anna, Peter, who is not there, and
    him."""
    app.serves_parties = True
    anna, peter = party(secrets.token_hex(8)), party(secrets.token_hex(8))
    him = party(AGENT_SUBJECT, PartyKind.AGENT)
    app.present[PLACE_ID] = (anna, him)
    return anna, peter, him


async def addressed_in_the_call(runner):
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)


async def a_turn(runner, number: int, text: str = ADDRESSED) -> None:
    """A line addressed to him, and the turn for it asked its first request: the request that arrives as this number."""
    say_in_the_call(runner, f"{text} {secrets.token_hex(3)}")
    await runner.gateway.until_requested(number)


async def a_turn_whose_model_waits_for(runner, number: int, awaited) -> None:
    """A whole turn whose model request is answered only once ``awaited`` has returned, so that what it waits for
    happens before the turn's end can cut what runs beside it. ``number`` is that of its first model request, and the
    turns before it have ended."""
    ended = len(runner.reports.turn_endings)
    held = runner.gateway.hold_request(number)
    await a_turn(runner, number)
    await awaited()
    held.set()
    await runner.reports.until_a_turn_ended(count=ended + 1)


def addresses_once_joined(runner, line: str = ADDRESSED):
    """A report callback: when the agent joins, the place is active in its window and ``line`` is said in the call."""

    def addressed_once_joined(change) -> None:
        if change.event is Event.JOINED:
            runner.app.stand(AGENT_SUBJECT, active(PLACE_ID))
            say_in_the_call(runner, line)

    return addressed_once_joined


async def restarted(runner) -> None:
    """The runner stops and starts again over the history the store kept, at the call it stood in."""
    reads = runner.app.window_reads(PLACE_ID)
    runner.task.cancel()
    await asyncio.gather(runner.task, return_exceptions=True)
    runner.start()
    await runner.app.until_window_read(PLACE_ID, reads + 1)


def pulses_the_window_once(line_said: asyncio.Event, *, ended: asyncio.Event | None = None):
    """A listen that pulses the call's window once the line is said, then ends: at once, or when `ended` is set."""

    async def answered(reply) -> None:
        await reply.open_stream()
        await reply.acknowledge([STANDING_URI])
        await line_said.wait()
        await reply.pulse(place_window_uri(CALL_PLACE))
        if ended is not None:
            await ended.wait()
        await reply.complete()

    return answered
