"""The whole runner, a turn a view woke: it ends after the round whose last call answered without an error once the view
no longer waits for him, and goes on in every other case."""

from __future__ import annotations

import secrets
from typing import TYPE_CHECKING

import pytest
from agents.backend.fake_gateway import completion, tool_round
from agents.member_outcomes import NETWORK_CODE
from agents.tools import ToolOutcome

from personas.failures import NO_ANSWER_REASON
from personas.reporting import Event
from tests.support.app_driving import said_and_taken, settled, waits
from tests.support.call import ADDRESSED, ANSWER, PLACE_ID, say_in_the_call
from tests.support.configfiles import MAX_TOOL_CALLS
from tests.support.fakes import HeldCallTimes
from tests.support.gateway import Gateway, counted, loading, reading, recalling, say
from tests.support.history import REMARK, TABLE, a_state, answered, serving
from tests.support.hopin import SAY_TOOL, ViewMove
from tests.support.skills import SONGMAKER, skilled
from tests.support.songmaker import CREATE_SONG, a_song
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import active
from tests.support.store import ScriptedStore, stored_in
from tests.support.voice import in_a_voice_call_and_at_a_table

if TYPE_CHECKING:
    from agents.backend.fake_gateway import Reply
    from agents.member import Standing

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

RESTS = ViewMove()
WAITS_AGAIN = ViewMove(awaits_you=True)
REFUSED = ToolOutcome("refused", is_error=True)
CALL_SECONDS = 0.3
FIRST_REQUEST_TOKENS = (100, 40, 5)
"""The input, cached input and output tokens the first request of a turn counts."""


def at_the_table():
    """A call of the line tool at his table."""
    return say(ANSWER, TABLE.id)


def counting_tokens(input_tokens: int, cached: int, output: int) -> dict[str, object]:
    return counted(input_tokens, cached, 0, output)


async def wakes_a_turn_at_a_table(
    runner,
    *calls,
    move: ViewMove | None = RESTS,
    news: bool = False,
    standings: tuple[Standing, ...] = (serving(),),
    later_rounds: tuple[Reply, ...] = (),
) -> None:
    """The runner with his table, whose view waits for him, wakes a turn whose first round makes these ``calls``,
    which goes on with the ``later_rounds`` and then says ``done``, each request counting its tokens. Once a call of
    his is accepted the app moves the view as ``move`` says, or moves nothing. With ``news``, a line of someone else's
    act arrives while the model thinks.
    Returns when the turn ended and the loop took what it read."""
    runner.app.says_move_the_view = move is not None
    runner.app.view_move = move or RESTS
    runner.gateway = Gateway(
        tool_round(*calls, usage=counting_tokens(*FIRST_REQUEST_TOKENS)),
        *later_rounds,
        completion("done", usage=counting_tokens(150, 100, 3)),
    )
    thinking = runner.gateway.hold_request(1) if news else None
    runner.app.stand(SUBJECT, *standings)
    waits(runner.app, 1)
    runner.start()
    if thinking is not None:
        await runner.gateway.until_requested(1)
        await said_and_taken(runner.app, TABLE.id, REMARK, act=True, place_kind=TABLE.kind)
        thinking.set()
    await runner.reports.until_a_turn_ended()
    await settled(runner.app)


def assert_the_turn_ended_after_its_round(runner, entry_log) -> None:
    """The turn made one request, which its end counts, and starts no pause."""
    (ended,) = entry_log.events("turn.ended")
    tokens = (ended["input_tokens"], ended["cached_input_tokens"], ended["output_tokens"])
    assert (ended["outcome"], ended["model_request_count"], tokens) == ("ok", 1, FIRST_REQUEST_TOKENS)
    assert ended["ended_at_view"] is True
    assert ended["results_bytes"] > 0
    assert len(runner.gateway.requests) == 1
    assert Event.PAUSED not in {event for event, _ in runner.reports.reported()}


def assert_the_turn_went_on(entry_log) -> None:
    """The first turn made a second request and its end names no view."""
    ended = entry_log.events("turn.ended")[0]
    assert "ended_at_view" not in ended
    assert ended["model_request_count"] == 2


async def the_next_turn(runner):
    """The turn that the view's next revision, which waits for him, wakes."""
    runner.app.viewless.clear()
    waits(runner.app, 3)
    await runner.gateway.until_turns(2, why="view")
    first, second = runner.gateway.openings()
    assert first.own in second.messages
    return second


@pytest.mark.parametrize(
    ("move", "revisions_taken"),
    [pytest.param(RESTS, 1, id="the-view-rests"), pytest.param(ViewMove(vanishes=True), 0, id="the-app-shows-no-view")],
)
async def test_a_turn_a_view_woke_ends_when_the_last_call_of_a_round_answered_and_the_view_no_longer_waits(
    runner, entry_log, move, revisions_taken
):
    """TURNS-153, TURNS-154, TURNS-156, TURNS-160, TURNS-26, LOG-50, LOG-52."""
    await wakes_a_turn_at_a_table(runner, at_the_table(), move=move)

    assert_the_turn_ended_after_its_round(runner, entry_log)
    second = await the_next_turn(runner)
    assert [(each["tool"], each["outcome"]) for each in second.told("act")] == [(SAY_TOOL, answered("said"))]
    assert [each["revision"] for each in second.told("view")].count(2) == revisions_taken


@pytest.mark.parametrize("last", [reading, loading], ids=["the-last-call-reads-a-skill", "the-last-call-loads-tools"])
async def test_a_turn_a_view_woke_ends_after_a_round_whose_last_call_took_a_skill_or_a_load_into_his_history(
    runner, entry_log, songmaker, last
):
    """TURNS-153, TURNS-157."""
    skilled(runner, songmaker)
    await wakes_a_turn_at_a_table(runner, at_the_table(), last(SONGMAKER))

    assert_the_turn_ended_after_its_round(runner, entry_log)
    await the_next_turn(runner)
    assert len(runner.gateway.tool_rounds(2, skill=SONGMAKER)) == 1


@pytest.mark.parametrize(
    "calls",
    [
        pytest.param(lambda: [at_the_table(), at_the_table()], id="two-acts-at-the-table"),
        pytest.param(lambda: [at_the_table(), say(ANSWER, PLACE_ID)], id="an-act-and-after-it-a-line-in-the-call"),
        pytest.param(lambda: [say(ANSWER, PLACE_ID), at_the_table()], id="a-line-in-the-call-and-after-it-an-act"),
    ],
)
async def test_a_turn_a_view_woke_ends_after_a_round_of_two_calls_whatever_their_order_and_place(
    runner, entry_log, calls
):
    """TURNS-153, TURNS-161."""
    round_of = calls()
    await wakes_a_turn_at_a_table(runner, *round_of, standings=(active(PLACE_ID), serving()))

    assert_the_turn_ended_after_its_round(runner, entry_log)
    assert len(runner.app.said) == len(round_of)


async def test_a_turn_a_view_woke_ends_after_a_round_whose_last_call_is_relayed_to_another_app(
    runner, entry_log, songmaker
):
    """TURNS-153, TURNS-157."""
    await wakes_a_turn_at_a_table(runner, at_the_table(), a_song(secrets.token_hex(4)))

    assert_the_turn_ended_after_its_round(runner, entry_log)
    assert songmaker.called == [(CREATE_SONG, SUBJECT)]


async def test_a_turn_a_view_woke_ends_after_a_later_round_whose_earlier_round_answered_an_error(runner, entry_log):
    """TURNS-159."""
    runner.app.say_outcomes.append(REFUSED)
    await wakes_a_turn_at_a_table(runner, at_the_table(), later_rounds=(tool_round(at_the_table()),))

    (ended,) = entry_log.events("turn.ended")
    assert (ended["outcome"], ended["ended_at_view"]) == ("ok", True)
    assert len(runner.gateway.requests) == 2
    assert Event.PAUSED not in {event for event, _ in runner.reports.reported()}
    second = await the_next_turn(runner)
    assert [each["outcome"] for each in second.told("act")] == [answered("refused", is_error=True), answered("said")]


@pytest.mark.parametrize(
    ("calls", "move", "news", "errors"),
    [
        pytest.param(lambda: [at_the_table()], None, False, [], id="the-view-still-waits-at-the-same-revision"),
        pytest.param(lambda: [at_the_table()], WAITS_AGAIN, False, [], id="the-view-waits-at-a-new-revision"),
        pytest.param(lambda: [at_the_table()], RESTS, False, [REFUSED], id="the-answer-is-an-error"),
        pytest.param(
            lambda: [at_the_table(), at_the_table()],
            RESTS,
            False,
            [REFUSED],
            id="an-earlier-answer-of-the-round-is-an-error",
        ),
        pytest.param(lambda: [at_the_table()], RESTS, True, [], id="the-call-is-held-back"),
        pytest.param(
            lambda: [at_the_table(), at_the_table()], RESTS, True, [], id="a-call-earlier-in-the-round-is-held-back"
        ),
        pytest.param(
            lambda: [at_the_table() for _ in range(MAX_TOOL_CALLS + 1)],
            RESTS,
            False,
            [],
            id="the-call-is-past-the-apps-bound",
        ),
    ],
)
async def test_a_turn_a_view_woke_goes_on_when_the_view_still_waits_or_the_round_is_not_a_clean_answer(
    runner, entry_log, calls, move, news, errors
):
    """TURNS-155, TURNS-159."""
    runner.app.say_outcomes.extend(errors)
    round_of = calls()
    await wakes_a_turn_at_a_table(runner, *round_of, move=move, news=news)

    assert_the_turn_went_on(entry_log)
    assert len(runner.gateway.tool_results(2)) == len(round_of)


async def test_a_turn_a_view_woke_goes_on_when_the_last_call_is_a_lookup(runner, entry_log):
    """TURNS-158, TURNS-41."""
    stored_in(runner, ScriptedStore())
    await wakes_a_turn_at_a_table(runner, at_the_table(), recalling("the last card"))

    assert_the_turn_went_on(entry_log)
    assert len(runner.gateway.tool_results(2)) == 2


async def test_a_turn_a_view_woke_goes_on_when_the_last_call_loads_nothing(runner, entry_log, songmaker):
    """TURNS-158."""
    skilled(runner, songmaker)
    await wakes_a_turn_at_a_table(
        runner, at_the_table(), loading(SONGMAKER, "load-first"), loading(SONGMAKER, "load-again")
    )

    assert_the_turn_went_on(entry_log)


@pytest.mark.parametrize(
    ("hangs", "reason", "error_type"),
    [
        pytest.param(False, NO_ANSWER_REASON, "StatusFailure", id="a-server-error"),
        pytest.param(True, NETWORK_CODE, "CallTimedOut", id="a-hang-past-the-call-time"),
    ],
)
async def test_a_turn_a_view_woke_goes_on_when_the_read_of_its_view_fails_and_the_read_is_a_failed_step(
    runner, entry_log, hangs, reason, error_type
):
    """TURNS-155, LOG-51."""
    runner.bound_listening_calls_to(CALL_SECONDS)
    hang = HeldCallTimes(runner.clock).hangs_past(CALL_SECONDS)
    move = ViewMove(signals=False, hangs_the_read=hang) if hangs else ViewMove(signals=False, fails_the_read=True)
    await wakes_a_turn_at_a_table(runner, at_the_table(), move=move)

    assert_the_turn_went_on(entry_log)
    (read,) = entry_log.events("view_read.ended")
    assert (read["outcome"], read["reason"], read["error_type"]) == ("failed", reason, error_type)


async def test_the_read_of_the_view_after_a_call_is_a_step_that_ends_ok(runner, entry_log):
    """LOG-51."""
    await wakes_a_turn_at_a_table(runner, at_the_table())

    (read,) = entry_log.events("view_read.ended")
    assert read["outcome"] == "ok"


@pytest.mark.parametrize(
    ("news", "errors"),
    [
        pytest.param(True, [], id="a-call-is-held-back"),
        pytest.param(False, [REFUSED], id="the-answer-is-an-error"),
    ],
)
async def test_no_read_of_the_view_follows_a_call_held_back_or_an_error_answer(runner, entry_log, news, errors):
    """LOG-51, TURNS-159."""
    runner.app.say_outcomes.extend(errors)
    await wakes_a_turn_at_a_table(runner, at_the_table(), news=news)

    assert entry_log.events("view_read.ended") == []


async def test_a_turn_lines_woke_goes_on_after_a_call_that_leaves_a_table_view_resting(runner, entry_log):
    """TURNS-155."""
    runner.app.says_move_the_view = True
    runner.gateway = Gateway(tool_round(at_the_table()), completion("done"))
    runner.app.stand(SUBJECT, active(PLACE_ID), serving())
    runner.app.show_view(TABLE.id, 1, a_state(), awaits_you=False)
    runner.start()
    await runner.app.until_window_read(PLACE_ID)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()

    (ended,) = entry_log.events("turn.ended")
    assert "ended_at_view" not in ended
    assert len(runner.gateway.requests) == 2
    assert entry_log.events("view_read.ended") == []


async def test_a_spoken_turn_goes_on_after_a_call_that_leaves_a_table_view_resting_and_speaks_its_answer(
    runner, entry_log
):
    """TURNS-155."""
    runner.app.says_move_the_view = True
    runner.app.show_view(TABLE.id, 1, a_state(), awaits_you=False)
    await in_a_voice_call_and_at_a_table(runner, tool_round(at_the_table()), completion(ANSWER))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)
    await runner.reports.until_a_turn_ended()

    (ended,) = entry_log.events("turn.ended")
    assert "ended_at_view" not in ended
    assert len(runner.gateway.requests) == 2
    assert entry_log.events("view_read.ended") == []
