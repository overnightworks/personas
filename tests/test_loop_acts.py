"""The whole runner, the acts: every call relayed for an agent is told to his next turns with the app's answer."""

from __future__ import annotations

import asyncio
import contextlib
import secrets

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.member import STANDING_URI, PartyKind
from agents.member_outcomes import INVALID_ANSWER_CODE, Unreachable, jsonrpc_code, status_code
from agents.tools import ToolOutcome
from agents.turn import TOOL_IMAGE_MEDIA_TYPE, Principal, person_fingerprint
from mcp_types import INVALID_PARAMS, CallToolResult, TextContent

from personas.decision import BACKOFF_BASE_SECONDS, SUSPENDED_RETRY_SECONDS
from personas.entries import ActDone, KeptLine, Room, SkillRead, Stamp, ToolsLoaded
from personas.failures import NETWORK_FAILURE_CODE
from personas.outcomes import TURN_CANCELLED_CODE
from personas.reporting import Event
from tests.support.app_driving import present_in_the_call, said_and_taken, settled, waits
from tests.support.call import (
    ADDRESSED,
    ANSWER,
    CALL_PLACE,
    PERSON,
    PLACE_ID,
    anna_in_the_call,
    restarted_in_the_call,
    say_in_the_call,
)
from tests.support.fakes import CANCELLED_TURN, HangsPast, HeldCallTimes
from tests.support.gateway import Gateway, loading, reading, says_after_a_hold
from tests.support.history import (
    OTHER_CALL_ID,
    REMARK,
    SPEAKER,
    act_entry,
    after_start,
    answered,
    bounded_history,
    entry,
    history_of,
    serving,
    told_line_bytes,
    unanswered,
    url_of,
    view_entry,
    view_turns,
    written_turns,
)
from tests.support.hopin import CALL, LISTEN, PLAY_TOOL, READ, SAY_TOOL, SKILLS_GET
from tests.support.hopin_places import ISSUER
from tests.support.pictures import a_picture, a_real_picture, base64_of
from tests.support.realm import AGENT_NAME
from tests.support.skills import SONGMAKER, Shelf, a_skill_file, skilled
from tests.support.songmaker import CALLS, CREATE_SONG, songmaker_url
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import GENERATION, active, party
from tests.support.wire import (
    answers_invalid_params,
    answers_once_released,
    cuts,
    hangs_once_entered,
    refuses_the_token,
    refuses_with_a_server_error,
)

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

AGAIN = f"{ADDRESSED} Again."
TOOLS_ONLY_CALL_SECONDS = 0.3
"""Names the requests of the tools-only app among the held call times; no time passes by itself."""
SECOND_AGENT, SECOND_SUBJECT, SECOND_NAME = "agent-bach", "agent-subject-2", "Bach"


def say_round(*texts: str) -> object:
    return tool_round(
        *(tool_call(f"say-{index}", SAY_TOOL, {"place": PLACE_ID, "text": text}) for index, text in enumerate(texts))
    )


def song_round(count: int) -> object:
    return tool_round(*(tool_call(f"song-{index}", CREATE_SONG, {"title": "t"}) for index in range(count)))


def a_say(runner, text: str, outcome: dict[str, object]) -> dict[str, object]:
    return act_entry(url_of(runner, 0), "say", {"place": PLACE_ID, "text": text}, outcome)


def a_song_act(app_url: str, outcome: dict[str, object]) -> dict[str, object]:
    return act_entry(app_url, CREATE_SONG, {"title": "t"}, outcome)


async def second_written_turn(runner, text: str = AGAIN):
    """A line that names him is taken once the first turn went through its last round; the turn it starts."""
    await runner.gateway.until_requested(2)
    await settled(runner.app)
    await said_and_taken(runner.app, PLACE_ID, text)
    await runner.gateway.until_turns(2)
    return written_turns(runner)[1]


async def test_a_say_the_app_answered_is_told_to_his_next_turn_before_his_own_line_read_back_and_no_closing_text(
    runner,
):
    closing = secrets.token_hex(8)
    runner.gateway = Gateway(say_round(ANSWER), completion(closing), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    app = url_of(runner, 0)
    assert second.room["history"] == history_of(
        [
            entry(app, PLACE_ID, ADDRESSED),
            a_say(runner, ANSWER, answered("said")),
            entry(app, PLACE_ID, ANSWER, seq=2, name=AGENT_NAME, own=True),
            entry(app, PLACE_ID, AGAIN, seq=3),
        ]
    )
    assert second.woke_seqs == [3]
    assert closing not in second.user


async def test_an_error_result_the_app_answers_is_told_as_an_answer_that_is_an_error_and_the_turn_goes_on(runner):
    runner.app.say_outcomes.append(ToolOutcome("gone", is_error=True))
    runner.gateway = Gateway(say_round(ANSWER), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    assert second.room["history"]["entries"][1] == a_say(runner, ANSWER, answered("gone", is_error=True))
    assert len(runner.gateway.requests) == 3
    assert runner.app.said == []


async def test_a_picture_the_app_answered_reaches_the_models_next_request_and_his_next_turn_is_told_a_mark_only(runner):
    """TURNS-33."""
    picture = a_picture()
    runner.app.say_outcomes.append(ToolOutcome("", is_error=False, image=picture))
    runner.gateway = Gateway(say_round(ANSWER), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    assert runner.gateway.pictures_in(2) == [f"data:{TOOL_IMAGE_MEDIA_TYPE};base64,{base64_of(picture)}"]
    assert second.room["history"]["entries"][1] == a_say(runner, ANSWER, answered("", image=True))
    assert runner.gateway.pictures_in(3) == []
    assert base64_of(picture) not in runner.gateway.requests[2].content.decode()


def answers_a_picture_that_breaks_the_wire(app):
    """The app's next call is answered with a real JPEG's data under a media type the wire does not take."""
    picture = base64_of(a_real_picture())
    app.content.add(picture)

    async def answers_with_a_png(reply):
        await reply.raw_result(
            {"resultType": "complete", "content": [{"type": "image", "data": picture, "mimeType": "image/png"}]}
        )

    app.script(CALL, answers_with_a_png)


async def test_a_picture_that_breaks_the_wire_suspends_the_loop_at_the_places_app(runner):
    answers_a_picture_that_breaks_the_wire(runner.app)
    runner.gateway = Gateway(say_round(ANSWER), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until(Event.SUSPENDED)

    assert runner.reports.reported() == [(Event.STARTED, None), (Event.SUSPENDED, INVALID_ANSWER_CODE)]


async def test_a_picture_that_breaks_the_wire_is_the_failure_of_the_tools_only_app_that_answered_it(runner, songmaker):
    answers_a_picture_that_breaks_the_wire(songmaker)
    runner.gateway = Gateway(song_round(1), say_round(ANSWER), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    acts = [each for each in second.room["history"]["entries"] if each["entry"] == "act"]
    assert acts[0] == a_song_act(songmaker_url(runner), unanswered(INVALID_ANSWER_CODE))
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, INVALID_ANSWER_CODE, songmaker_url(runner))
    ]


@pytest.mark.parametrize(
    ("fails", "code", "waited"),
    [
        (cuts, NETWORK_FAILURE_CODE, BACKOFF_BASE_SECONDS),
        (refuses_the_token, status_code(401), 0),
        (answers_invalid_params, jsonrpc_code(INVALID_PARAMS), SUSPENDED_RETRY_SECONDS),
    ],
    ids=["transport", "401", "protocol error"],
)
async def test_a_relayed_say_that_fails_is_told_as_not_answered_with_the_failures_code_and_the_turn_ends_as_before(
    runner, fails, code, waited
):
    """TURNS-21."""
    runner.gateway = Gateway(say_round(ANSWER), say_round(ANSWER), completion("done"))
    await restarted_in_the_call(runner)
    runner.app.script(CALL, fails)
    say_in_the_call(runner, ADDRESSED)
    await runner.app.log.until(LISTEN, 2)
    await runner.app.log.until(READ, 3)
    say_in_the_call(runner, AGAIN)
    await runner.gateway.until_requested(3)
    await runner.gateway.until_turns(2)

    app = url_of(runner, 0)
    assert written_turns(runner)[1].room["history"] == history_of(
        [
            entry(app, PLACE_ID, ADDRESSED),
            act_entry(app, "say", {"place": PLACE_ID, "text": ANSWER}, unanswered(code)),
            entry(app, PLACE_ID, AGAIN, seq=2, at=after_start(int(waited))),
        ]
    )
    assert runner.gateway.round_sizes() == [3, 4, 6]


async def test_calls_past_the_places_own_bound_enter_no_act(runner, songmaker):
    """TURNS-21."""
    own_bound = runner.config.apps[0].max_tool_calls
    runner.gateway = Gateway(say_round(*[ANSWER] * (own_bound + 1)), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    acts = [each for each in second.room["history"]["entries"] if each["entry"] == "act"]
    assert acts == [a_say(runner, ANSWER, answered("said"))] * own_bound


async def test_a_tools_only_call_and_the_say_after_it_are_acts_in_the_order_made(runner, songmaker):
    runner.gateway = Gateway(song_round(1), say_round(ANSWER), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(3)

    second = await second_written_turn(runner)

    acts = [each for each in second.room["history"]["entries"] if each["entry"] == "act"]
    assert acts == [
        a_song_act(songmaker_url(runner), answered(songmaker.results[CREATE_SONG])),
        a_say(runner, ANSWER, answered("said")),
    ]


@pytest.mark.parametrize("tools_only", [False, True], ids=["call to his own app", "call to another app"])
async def test_a_call_is_kept_with_the_room_and_visit_of_the_turn_that_made_it_whichever_app_it_went_to(
    runner, songmaker, tools_only
):
    runner.gateway = Gateway(
        song_round(1) if tools_only else say_round(ANSWER), completion("done"), completion("again")
    )
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await second_written_turn(runner)

    [act] = [each for each in runner.histories.entries() if isinstance(each, ActDone)]
    [line, *_] = [each for each in runner.histories.entries() if isinstance(each, KeptLine)]
    assert act.app == (songmaker_url(runner) if tools_only else url_of(runner, 0))
    assert act.room == Room(url_of(runner, 0), CALL_PLACE, line.visit.generation)


async def test_calls_past_a_tools_only_apps_own_bound_enter_no_act(runner, songmaker):
    runner.gateway = Gateway(song_round(CALLS + 1), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    acts = [each for each in second.room["history"]["entries"] if each["entry"] == "act"]
    assert acts == [a_song_act(songmaker_url(runner), answered(songmaker.results[CREATE_SONG]))] * CALLS


@pytest.mark.parametrize(
    ("handler", "code"),
    [
        (refuses_with_a_server_error, status_code(500)),
        (HangsPast(TOOLS_ONLY_CALL_SECONDS), NETWORK_FAILURE_CODE),
    ],
    ids=["an error of the app", "a hang past the call time"],
)
async def test_a_tools_only_call_that_fails_is_told_as_not_answered_with_the_failures_code_never_cancelled(
    runner, songmaker, handler, code
):
    songmaker.script(CALL, HeldCallTimes(runner.clock).served(handler))
    runner.bound_tools_only_calls_to(TOOLS_ONLY_CALL_SECONDS)
    runner.gateway = Gateway(song_round(1), say_round(ANSWER), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    acts = [each for each in second.room["history"]["entries"] if each["entry"] == "act"]
    assert acts[0] == a_song_act(songmaker_url(runner), unanswered(code))
    assert runner.reports.reported(apps=True, started=False) == [
        (Event.TOOLS_ONLY_APP_FAILED, code, songmaker_url(runner))
    ]
    assert runner.gateway.tool_results(2)[0].startswith("Error")


CUT_IN_FLIGHT = pytest.mark.parametrize("tools_only", [False, True], ids=["the places app", "a tools-only app"])


async def a_call_waiting_for_its_app_while_its_place_leaves(runner, songmaker, *, tools_only, open_session=None):
    """The call of the first turn hangs at its app, the place leaves, and a line names him at another place.

    The act the call made, as the turn at the other place is told it.
    """
    entered = asyncio.Event()
    if tools_only:
        songmaker.script(CALL, hangs_once_entered(entered))
        runner.gateway = Gateway(song_round(1), completion("done"))
        act = a_song_act(songmaker_url(runner), unanswered(TURN_CANCELLED_CODE))
    else:
        runner.app.script(CALL, hangs_once_entered(entered))
        runner.gateway = Gateway(say_round(ANSWER), completion("done"))
        act = a_say(runner, ANSWER, unanswered(TURN_CANCELLED_CODE))
    runner.app.stand(SUBJECT, active(PLACE_ID), active(OTHER_CALL_ID))
    runner.open_session = open_session
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await runner.app.until_window_read(OTHER_CALL_ID)
    say_in_the_call(runner, ADDRESSED)
    async with asyncio.timeout(10):
        await entered.wait()
    runner.app.stand(SUBJECT, active(OTHER_CALL_ID))
    await runner.reports.until_a_turn_ended()
    runner.app.speak(OTHER_CALL_ID, PERSON, SPEAKER, ADDRESSED)
    await runner.gateway.until_turns(2)
    return act, written_turns(runner)[1]


@CUT_IN_FLIGHT
async def test_a_call_cut_in_flight_because_its_place_left_is_told_cancelled_to_a_turn_at_another_place(
    runner, songmaker, tools_only
):
    """TURNS-21."""
    act, second = await a_call_waiting_for_its_app_while_its_place_leaves(runner, songmaker, tools_only=tools_only)

    assert second.room["history"] == history_of(
        [
            entry(url_of(runner, 0), PLACE_ID, ADDRESSED),
            act,
            entry(url_of(runner, 0), OTHER_CALL_ID, ADDRESSED),
        ]
    )
    await runner.reports.until_a_turn_ended()
    assert runner.reports.reported() == [(Event.STARTED, None)]
    assert runner.reports.turn_endings == [CANCELLED_TURN]


async def test_a_call_whose_relay_ends_after_its_place_left_is_kept_with_the_visit_it_went_out_in(runner, songmaker):
    await a_call_waiting_for_its_app_while_its_place_leaves(runner, songmaker, tools_only=False)

    [act] = [each for each in runner.histories.entries() if isinstance(each, ActDone)]
    assert act.room == Room(url_of(runner, 0), CALL_PLACE, GENERATION)


def the_visit_turns(runner) -> None:
    runner.app.join(PLACE_ID)
    runner.app.present[PLACE_ID] = (party(secrets.token_hex(8)),)
    say_in_the_call(runner, AGAIN)


def the_window_is_lost(runner) -> None:
    runner.app.without_window.add(PLACE_ID)
    say_in_the_call(runner, AGAIN)


OTHER_SKILL = "other"

CHANGES = pytest.mark.parametrize(
    "changes", [the_visit_turns, the_window_is_lost], ids=["the visit turns", "the window is lost"]
)


def serving_a_circle(runner):
    """The window serves a circle of three at the place, him the last; it returns him and the circle."""
    runner.app.serves_parties = True
    him = party(SUBJECT, PartyKind.AGENT)
    circle = (party(secrets.token_hex(8)), party(secrets.token_hex(8)), him)
    runner.app.present[PLACE_ID] = circle
    return him, circle


async def changed_while_in_flight(runner, changes, entered: asyncio.Event, released: asyncio.Event) -> None:
    """Once the request in flight entered, the visit changes and the loop reads the window; then the request is released
    and the turn ends."""
    async with asyncio.timeout(10):
        await entered.wait()
    reads = runner.app.reads[STANDING_URI]

    changes(runner)
    await runner.app.until_standing_read(reads + 1)
    released.set()
    await runner.reports.until_a_turn_completed()


@CHANGES
async def test_a_call_keeps_the_visit_and_circle_it_went_out_in_when_they_change_while_its_request_is_in_flight(
    runner, songmaker, changes
):
    entered, released = asyncio.Event(), asyncio.Event()
    songmaker.script(CALL, answers_once_released(entered, released, "made"))
    him, circle = serving_a_circle(runner)
    runner.gateway = Gateway(song_round(1), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    await changed_while_in_flight(runner, changes, entered, released)

    [act] = [each for each in runner.histories.entries() if isinstance(each, ActDone)]
    assert act.app == songmaker_url(runner)
    assert act.room == Room(url_of(runner, 0), CALL_PLACE, GENERATION)
    assert act.stamp == Stamp(him, circle, circle, him)


def skill_reads_named(runner, name: str) -> list[SkillRead]:
    return [each for each in runner.histories.entries() if isinstance(each, SkillRead) and each.name == name]


@CHANGES
async def test_a_skill_read_the_model_asks_for_keeps_the_circle_it_went_out_in_when_the_visit_changes_in_flight(
    runner, songmaker, changes
):
    skilled(runner, songmaker)
    entered, released = asyncio.Event(), asyncio.Event()
    songmaker.script(SKILLS_GET, songmaker.shelf.entry_held_until(entered, released))
    him, circle = serving_a_circle(runner)
    runner.gateway = Gateway(tool_round(reading(SONGMAKER)), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    await changed_while_in_flight(runner, changes, entered, released)

    [read] = skill_reads_named(runner, SONGMAKER)
    assert read.stamp == Stamp(him, circle, circle, him)


@CHANGES
async def test_a_skill_read_of_a_turns_block_keeps_the_circle_it_went_out_in_when_the_visit_changes_in_flight(
    runner, other, changes
):
    other.shelf = Shelf({OTHER_SKILL: a_skill_file(OTHER_SKILL, tools=PLAY_TOOL)})
    entered, released = asyncio.Event(), asyncio.Event()
    other.script(SKILLS_GET, other.shelf.entry_held_until(entered, released))
    him, circle = serving_a_circle(runner)
    other.stand(SUBJECT, serving())
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    await changed_while_in_flight(runner, changes, entered, released)

    [read] = skill_reads_named(runner, OTHER_SKILL)
    assert read.stamp == Stamp(him, circle, circle, him)


async def test_a_call_cut_in_flight_whose_request_ends_as_a_transport_failure_is_told_cancelled_not_network(
    runner, songmaker
):
    class EndsACutCallAsAFailure:
        def __init__(self, session):
            self._session = session

        def __getattr__(self, name):
            return getattr(self._session, name)

        async def invoke(self, name, arguments):
            with contextlib.suppress(asyncio.CancelledError):
                return await self._session.invoke(name, arguments)
            raise Unreachable("cut")

    @contextlib.asynccontextmanager
    async def opened(app, bearer, agent_id):
        async with runner.real_session(app, bearer, agent_id) as session:
            yield EndsACutCallAsAFailure(session)

    act, second = await a_call_waiting_for_its_app_while_its_place_leaves(
        runner, songmaker, tools_only=False, open_session=opened
    )

    assert second.room["history"]["entries"][1] == act
    await runner.reports.until_a_turn_ended()
    assert runner.reports.reported() == [(Event.STARTED, None)]
    assert runner.reports.turn_endings == [CANCELLED_TURN]


async def test_a_say_whose_only_effect_is_an_act_starts_no_further_turn_once_his_own_line_is_read(runner):
    runner.gateway = Gateway(say_round(ANSWER), completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(2)
    await said_and_taken(runner.app, PLACE_ID, REMARK, author=SUBJECT, name=AGENT_NAME)

    assert len(runner.gateway.openings()) == 1
    assert len(runner.gateway.requests) == 2


@pytest.mark.parametrize(
    ("bytes_over_the_three", "kept_kinds"),
    [
        pytest.param(0, ["act", "line", "line"], id="the bound is the act's, his line's and the new line's size"),
        pytest.param(-1, ["line", "line"], id="the bound lies one byte below them"),
    ],
)
async def test_the_bound_counts_an_act_by_the_utf8_bytes_of_its_told_json(runner, bytes_over_the_three, kept_kinds):
    text = "Grüße ♠"
    told_act = f'["act","say",{{"place":"{PLACE_ID}","text":"{text}"}},"said"]'
    act_bytes = len(told_act.encode())
    own_line_bytes = told_line_bytes(text, seq=2, name=AGENT_NAME, own=True)
    new_line_bytes = told_line_bytes(AGAIN, seq=3)
    runner.config = bounded_history(runner.config, act_bytes + own_line_bytes + new_line_bytes + bytes_over_the_three)
    runner.gateway = Gateway(say_round(text), completion("done"), completion("again"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)

    second = await second_written_turn(runner)

    history = second.room["history"]
    assert [each["entry"] for each in history["entries"]] == kept_kinds
    assert history["older_dropped"] is True


async def test_each_agent_is_told_only_his_own_acts(runner):
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT, SECOND_NAME)
    first, second = (person_fingerprint(Principal(iss=ISSUER, sub=subject)) for subject in (SUBJECT, SECOND_SUBJECT))
    runner.gateway = Gateway(completion("done"))
    runner.gateway.script_for(first, say_round("Hello."), completion("done"))
    runner.gateway.script_for(second, completion("done"), say_round("Goodbye."), completion("done"))
    runner.app.stand(SUBJECT, active(PLACE_ID))
    runner.app.stand(SECOND_SUBJECT, active(PLACE_ID))
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    await said_and_taken(runner.app, PLACE_ID, ADDRESSED)
    await runner.app.said_count(1)
    await settled(runner.app, SECOND_SUBJECT)
    await said_and_taken(runner.app, PLACE_ID, f"{SECOND_NAME}, are you there?")
    await runner.app.said_count(2)
    await said_and_taken(runner.app, PLACE_ID, AGAIN)

    told = {
        user: [
            each
            for each in (await runner.gateway.until_written_turn(PLACE_ID, 5, user)).room["history"]["entries"]
            if each["entry"] == "act"
        ]
        for user in (first, second)
    }
    assert told == {
        first: [a_say(runner, "Hello.", answered("said"))],
        second: [a_say(runner, "Goodbye.", answered("said"))],
    }


async def test_an_act_is_told_after_the_line_taken_while_its_turn_ran_and_is_told_the_moment_its_answer_came(
    runner, other
):
    async def answers_after_a_while(reply):
        runner.clock.time += 30
        await reply.result(CallToolResult(content=[TextContent(text="said")], is_error=False))

    runner.gateway = Gateway(*says_after_a_hold(OTHER_CALL_ID, ANSWER, tool=PLAY_TOOL))
    running = runner.gateway.hold_request(1)
    other.script(CALL, answers_after_a_while)
    other.stand(SUBJECT, serving())
    await restarted_in_the_call(runner)
    first = waits(other, 1)
    await runner.gateway.until_requested(1)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    running.set()
    await runner.gateway.until_requested(3)
    second = waits(other, 2)
    await runner.gateway.until_turns(2, why="view")

    table = url_of(runner, 1)
    assert view_turns(runner)[1].room["history"] == history_of(
        [
            view_entry(table, first, revision=1),
            entry(url_of(runner, 0), PLACE_ID, REMARK),
            act_entry(table, PLAY_TOOL, {"place": OTHER_CALL_ID, "text": ANSWER}, answered("said"), at=after_start(30)),
            view_entry(table, second, revision=2, at=after_start(30)),
        ]
    )


async def a_first_request_held(runner, *replies) -> asyncio.Event:
    """The turn for a line said in the call, whose first request, sent once the turn read who listens, is held until
    the returned event is set."""
    runner.gateway = Gateway(*replies)
    held = runner.gateway.hold_request(1)
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.gateway.until_requested(1)
    return held


def his_own_app(runner) -> str:
    return url_of(runner, 0)


@pytest.mark.parametrize(
    ("act_round", "kind", "app_of"),
    [
        (say_round(ANSWER), ActDone, his_own_app),
        (song_round(1), ActDone, songmaker_url),
        (tool_round(reading(SONGMAKER)), SkillRead, songmaker_url),
        (tool_round(loading(SONGMAKER)), ToolsLoaded, songmaker_url),
    ],
    ids=["a call to the place's own app", "a call to another app", "a skill read", "a tool load"],
)
async def test_an_act_made_after_someone_joined_the_turn_leaves_him_out_of_its_audience(
    runner, songmaker, act_round, kind, app_of
):
    """TURNS-208."""
    skilled(runner, songmaker)
    anna, peter, him = anna_in_the_call(runner.app)
    held = await a_first_request_held(runner, act_round, completion("done"))

    await present_in_the_call(runner.app, anna, peter, him)
    held.set()
    await runner.reports.until_a_turn_completed()

    [act] = [each for each in runner.histories.entries() if isinstance(each, kind) and each.app == app_of(runner)]
    assert act.stamp == Stamp(him, (anna, him), (anna, peter, him), him)


async def test_a_call_of_a_turn_whose_listeners_are_unknown_has_an_unknown_audience(runner, songmaker):
    """TURNS-210."""
    anna, _, him = anna_in_the_call(runner.app)
    del runner.app.present[PLACE_ID]
    held = await a_first_request_held(runner, song_round(1), completion("done"))

    await present_in_the_call(runner.app, anna, him)
    held.set()
    await runner.reports.until_a_turn_completed()

    [act] = [each for each in runner.histories.entries() if isinstance(each, ActDone)]
    assert act.stamp == Stamp(him, None, (anna, him), him)


async def test_every_read_and_load_of_a_turns_block_names_who_listened_to_the_turn_though_he_left_meanwhile(
    runner, other
):
    """TURNS-208."""
    other.shelf = Shelf(
        {"first": a_skill_file("first", tools=None), OTHER_SKILL: a_skill_file(OTHER_SKILL, tools=PLAY_TOOL)}
    )
    entered, released = asyncio.Event(), asyncio.Event()
    other.script(SKILLS_GET, other.shelf.entry_held_until(entered, released))
    other.stand(SUBJECT, serving())
    anna, peter, him = anna_in_the_call(runner.app)
    runner.app.present[PLACE_ID] = (anna, peter, him)
    runner.gateway = Gateway(completion("done"))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    async with asyncio.timeout(10):
        await entered.wait()

    await present_in_the_call(runner.app, anna, him)
    released.set()
    await runner.reports.until_a_turn_completed()

    block = [each for each in runner.histories.entries() if isinstance(each, SkillRead | ToolsLoaded)]
    assert {(type(each), each.app) for each in block} >= {
        (SkillRead, url_of(runner, 1)),
        (ToolsLoaded, url_of(runner, 1)),
    }
    assert [each.stamp.audience for each in block] == [(anna, peter, him)] * len(block)
