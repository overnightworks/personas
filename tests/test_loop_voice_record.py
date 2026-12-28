"""The whole runner, the record of a hold: each continue_speaking and stop_speaking sent for him, his or the runner's
own stop of a hold his turn left undecided, is handed to the record with its hold, its line and style, the changes he
was told and the app's answer. And whom each sentence of his is kept as heard by."""

from __future__ import annotations

import asyncio
from functools import partial
from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import completion, tool_call, tool_round
from agents.floor import HoldEnding
from agents.member import CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL, SpeakRefusal
from agents.member_outcomes import status_code

from personas.entries import (
    HoldAnswer,
    HoldDecisionSent,
    LookupMade,
    NotDecided,
    SaidAloud,
    Stamp,
    TurnStateStated,
    Unanswered,
)
from personas.outcomes import TURN_CANCELLED_CODE
from personas.recall import RECALL_TOOL
from personas.reporting import Event
from tests.support.app_driving import present_in_the_call
from tests.support.call import ADDRESSED, CALL_PLACE, PLACE_ID, anna_in_the_call, say_in_the_call
from tests.support.history import url_of
from tests.support.hopin import CALL, LIMIT_SECONDS
from tests.support.store import ScriptedStore
from tests.support.voice import (
    FIRST,
    HOLD_ID,
    SAID,
    SECOND,
    SECOND_ANSWER,
    SECOND_HOLD,
    SECOND_LINE,
    THIRD,
    TWO_SENTENCES,
    a_voice_call,
    calling_while_held,
    continuing,
    decided,
    deciding,
    ended_by,
    held_in_the_first_sentence,
    holding_sentence_ends,
    play_out,
    refusing,
)
from tests.support.wire import hangs_once_entered, refuses_with_a_server_error

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

LINE = "Right, one moment."
STYLE = "louder and angrier"
BOB_SAYS = ("Bob", "no, wait")


async def kept(runner, count: int) -> list[tuple[str, HoldEnding, str | None, str | None, int | None, object]]:
    """The decisions handed to the record once ``count`` were: each hold, ending, line, style, told changes, outcome."""
    return [
        (each.hold_id, each.ending, each.line, each.style, each.told_changes, each.outcome)
        for each in await runner.histories.until_untold(HoldDecisionSent, count)
    ]


@pytest.mark.parametrize(
    ("reply", "tool_ending", "line", "style"),
    [
        pytest.param(deciding(CONTINUE_SPEAKING_TOOL), HoldEnding.CONTINUED, None, None, id="continue"),
        pytest.param(deciding(STOP_SPEAKING_TOOL), HoldEnding.STOPPED, None, None, id="stop"),
        pytest.param(
            continuing({"finish": True}),
            HoldEnding.FINISHED,
            None,
            None,
            id="finish",
        ),
        pytest.param(continuing({"line": LINE}), HoldEnding.SAID_THEN_CONTINUED, LINE, None, id="line"),
        pytest.param(
            continuing({"line": LINE, "style": STYLE}), HoldEnding.SAID_THEN_CONTINUED, LINE, STYLE, id="styled line"
        ),
    ],
)
async def test_each_decision_of_his_is_handed_to_the_record_with_its_hold_line_and_style_and_that_the_app_took_it(
    runner, reply, tool_ending, line, style
):
    """TURNS-133, TURNS-134."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, reply, completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)

    assert await kept(runner, 1) == [(HOLD_ID, tool_ending, line, style, None, HoldAnswer.DECIDED)]
    (sent,) = runner.histories.untold_of(HoldDecisionSent)
    assert (sent.app, sent.place) == (url_of(runner, 0), CALL_PLACE)


@pytest.mark.parametrize("tool", [CONTINUE_SPEAKING_TOOL, STOP_SPEAKING_TOOL], ids=["continue", "stop"])
async def test_a_decision_told_fewer_changes_than_the_app_counted_is_kept_as_stale_with_the_count_it_was_told(
    runner, tool
):
    """TURNS-133, TURNS-134."""
    runner.remember_in(ScriptedStore())
    runner.app.count_worded_changes()
    runner.app.words_before_decision.append((("Ada", "wait a moment please"),))
    await held_in_the_first_sentence(
        runner, completion(TWO_SENTENCES), deciding(tool, time=1), deciding(tool, time=2), completion()
    )
    ending = HoldEnding.CONTINUED if tool == CONTINUE_SPEAKING_TOOL else HoldEnding.STOPPED

    assert await kept(runner, 2) == [
        (HOLD_ID, ending, None, None, 1, NotDecided.STALE),
        (HOLD_ID, ending, None, None, 2, HoldAnswer.DECIDED),
    ]


async def test_a_decision_the_app_refuses_as_not_interrupted_is_kept_as_gone(runner):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    runner.app.new_holds_before_decision.append((SECOND_HOLD, BOB_SAYS))
    await held_in_the_first_sentence(
        runner,
        completion(TWO_SENTENCES),
        deciding(CONTINUE_SPEAKING_TOOL),
        completion("[silent]"),
        deciding(CONTINUE_SPEAKING_TOOL, SECOND_HOLD),
        completion(),
        completion(),
    )

    (first, *_) = await kept(runner, 2)

    assert first == (HOLD_ID, HoldEnding.CONTINUED, None, None, None, NotDecided.GONE)


async def test_a_decision_the_app_does_not_answer_is_kept_with_the_code_of_the_failure_and_the_one_made_again_after_it(
    runner,
):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    await held_in_the_first_sentence(
        runner, completion(TWO_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), deciding(STOP_SPEAKING_TOOL), completion()
    )
    runner.app.script(CALL, refuses_with_a_server_error)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.CONTINUED, None, None, None, Unanswered(status_code(HTTPStatus.INTERNAL_SERVER_ERROR))),
        (HOLD_ID, HoldEnding.STOPPED, None, None, None, HoldAnswer.DECIDED),
    ]


async def test_a_line_the_app_refuses_is_kept_as_refused_and_the_stop_that_follows_as_the_runners_own(runner):
    """TURNS-134, TURNS-135."""
    runner.remember_in(ScriptedStore())
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TOO_LONG))
    await a_voice_call(runner, continuing({"line": LINE}), completion(TWO_SENTENCES))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.SAID_THEN_CONTINUED, LINE, None, None, HoldAnswer.REFUSED),
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED),
    ]


async def test_the_runners_own_stop_of_a_hold_his_turn_left_undecided_is_kept_as_dropped_with_no_changes(runner):
    """TURNS-135."""
    runner.remember_in(ScriptedStore())
    await held_in_the_first_sentence(runner, completion(TWO_SENTENCES), completion("[silent]"))

    assert await kept(runner, 1) == [(HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED)]


async def test_the_runners_own_stop_by_a_later_read_of_a_hold_a_turn_left_undecided_is_kept_once(runner):
    """TURNS-135."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, completion("[silent]"))

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 1) == [(HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED)]


async def test_without_a_memory_no_decision_of_a_hold_is_handed_to_the_record(runner):
    """TURNS-138."""
    await a_voice_call(runner, deciding(CONTINUE_SPEAKING_TOOL), completion(TWO_SENTENCES))
    say_in_the_call(runner, ADDRESSED)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)
    await runner.app.spoken_count(1)
    await runner.histories.until_written(lambda: bool(runner.histories.turns))

    assert runner.histories.untold() == []


async def test_a_stop_of_a_hold_whose_call_failed_is_kept_as_unanswered_and_the_stop_sent_again_as_decided(runner):
    """TURNS-134, TURNS-135."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, completion("[silent]"))
    runner.app.script(CALL, refuses_with_a_server_error)

    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until(Event.BACKOFF)
    runner.sleeps.let_through()
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)

    assert await kept(runner, 2) == [
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, Unanswered(status_code(HTTPStatus.INTERNAL_SERVER_ERROR))),
        (HOLD_ID, HoldEnding.DROPPED, None, None, None, HoldAnswer.DECIDED),
    ]


@pytest.mark.parametrize(
    "reply", [deciding(CONTINUE_SPEAKING_TOOL), continuing({"line": LINE})], ids=["decision", "line"]
)
async def test_a_decision_his_stop_cuts_in_flight_is_kept_as_cancelled(runner, reply):
    """TURNS-134."""
    runner.remember_in(ScriptedStore())
    deciding_round = await calling_while_held(runner, reply, hold_round=True)
    entered = asyncio.Event()
    runner.app.script(CALL, hangs_once_entered(entered))
    deciding_round.set()
    async with asyncio.timeout(LIMIT_SECONDS):
        await entered.wait()

    runner.task.cancel()
    await ended_by(runner.task)

    assert [outcome for *_, outcome in await kept(runner, 1)] == [Unanswered(TURN_CANCELLED_CODE)]


@pytest.mark.parametrize(
    ("reply", "ending"),
    [
        pytest.param(deciding(CONTINUE_SPEAKING_TOOL), HoldEnding.CONTINUED, id="continue"),
        pytest.param(deciding(STOP_SPEAKING_TOOL), HoldEnding.STOPPED, id="stop"),
        pytest.param(continuing({"line": LINE}), HoldEnding.SAID_THEN_CONTINUED, id="line"),
    ],
)
@pytest.mark.parametrize(
    ("newer_reply", "newer_kept"),
    [
        pytest.param(
            deciding(STOP_SPEAKING_TOOL, SECOND_HOLD),
            [(SECOND_HOLD, HoldEnding.STOPPED, HoldAnswer.DECIDED)],
            id="stopped",
        ),
        pytest.param(completion(SECOND_ANSWER), [], id="answered instead"),
    ],
)
async def test_a_decision_the_round_of_a_newer_hold_cuts_in_flight_is_kept_as_cancelled_and_logged_as_none(
    runner, reply, ending, newer_reply, newer_kept
):
    """TURNS-134, TURNS-214, LOG-17."""
    runner.remember_in(ScriptedStore())
    await a_voice_call(runner, reply, newer_reply)
    entered = asyncio.Event()
    runner.app.script(CALL, hangs_once_entered(entered))
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    async with asyncio.timeout(LIMIT_SECONDS):
        await entered.wait()

    runner.app.hold(PLACE_ID, SECOND_HOLD, SAID)

    decisions = [*newer_kept, (HOLD_ID, ending, Unanswered(TURN_CANCELLED_CODE))]
    assert [(hold_id, ending, outcome) for hold_id, ending, *_, outcome in await kept(runner, len(decisions))] == (
        decisions
    )
    await runner.reports.until_a_turn_completed()
    assert [each.hold_id for each in runner.reports.changes_of(Event.HOLD_DECIDED)] == [SECOND_HOLD]


async def test_an_answer_instead_the_stop_of_a_newer_hold_cuts_in_flight_is_kept_as_cancelled_and_logged_as_none(
    runner,
):
    """TURNS-134, TURNS-214, LOG-17."""
    runner.remember_in(ScriptedStore())
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion(SECOND_ANSWER), deciding(STOP_SPEAKING_TOOL, SECOND_HOLD))
    told_turn, newer_round = runner.gateway.hold_request(1), runner.gateway.hold_request(2)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.gateway.until_requested(1)
    runner.app.hold(PLACE_ID, SECOND_HOLD, SAID)
    await runner.gateway.until_requested(2)
    entered = asyncio.Event()
    runner.app.script(CALL, hangs_once_entered(entered))
    told_turn.set()
    async with asyncio.timeout(LIMIT_SECONDS):
        await entered.wait()

    newer_round.set()

    await runner.reports.until_a_turn_completed()
    assert [each.hold_id for each in runner.reports.changes_of(Event.HOLD_DECIDED)] == [SECOND_HOLD]
    assert [(each.text, each.outcome) for each in runner.histories.entries() if isinstance(each, SaidAloud)] == [
        (SECOND_ANSWER, Unanswered(TURN_CANCELLED_CODE))
    ]


async def stamps_said(runner, *texts: str) -> list[Stamp]:
    """The stamp each of these sentences of his was kept with, once all of them were."""

    def said() -> dict[str, Stamp]:
        return {each.text: each.stamp for each in runner.histories.entries() if isinstance(each, SaidAloud)}

    await runner.histories.until_written(lambda: said().keys() >= set(texts))
    return [said()[text] for text in texts]


async def a_second_sentence_after(runner, *present) -> Stamp:
    """The stamp of a turn's second sentence, said once the call's window serves these parties as present."""
    await a_voice_call(runner, completion("done"))
    reply = runner.gateway.pause_request(1, "First sentence. Sec", "ond sentence.")
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.spoken_count(1)

    await present_in_the_call(runner.app, *present)
    reply.release()

    (stamp,) = await stamps_said(runner, SECOND)
    return stamp


async def test_a_sentence_said_after_someone_joined_names_him_as_present_and_not_in_its_audience(runner):
    """TURNS-208."""
    anna, peter, him = anna_in_the_call(runner.app)

    stamp = await a_second_sentence_after(runner, anna, peter, him)

    assert stamp == Stamp(him, (anna, him), (anna, peter, him), him)


async def test_a_sentence_of_a_turn_whose_listeners_are_unknown_has_an_unknown_audience(runner):
    """TURNS-210."""
    anna, _, him = anna_in_the_call(runner.app)
    del runner.app.present[PLACE_ID]

    stamp = await a_second_sentence_after(runner, anna, him)

    assert stamp == Stamp(him, None, (anna, him), him)


async def a_voice_turn_after(replies, runner, peter_joins) -> None:
    """A spoken turn whose first round, answered by ``replies``, is held back until ``peter_joins`` ran."""
    await a_voice_call(runner, *replies)
    started = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.gateway.until_requested(1)
    await peter_joins()
    started.set()


@pytest.mark.parametrize(
    "joins_after_the_turn_began", [False, True], ids=["he listened to the turn", "he joined after the turn began"]
)
async def test_a_queued_sentence_names_nowhere_someone_who_left_before_it_played(runner, joins_after_the_turn_began):
    """TURNS-207."""
    anna, peter, him = anna_in_the_call(runner.app)
    if not joins_after_the_turn_began:
        runner.app.present[PLACE_ID] = (anna, peter, him)
    holding_sentence_ends(runner)
    await a_voice_turn_after(
        (completion(TWO_SENTENCES),), runner, partial(present_in_the_call, runner.app, anna, peter, him)
    )
    await runner.app.until_called(2)

    await present_in_the_call(runner.app, anna, him)
    runner.app.end_sentence()

    assert await stamps_said(runner, SECOND) == [Stamp(him, (anna, him), (anna, him), him)]


HOLD_ANSWERS = pytest.mark.parametrize(
    ("reply", "texts"),
    [
        # The second sentence completes in the reading that answers the hold, the third in a later one.
        (completion(f"{SECOND_ANSWER} {SECOND} Th", "ird sentence."), (SECOND_ANSWER, SECOND, THIRD)),
        (continuing({"line": SECOND_LINE}), (SECOND_LINE,)),
    ],
    ids=["a text answer", "a short line"],
)


async def a_round_held(runner, reply, **arranging) -> asyncio.Event:
    """A spoken turn whose hold round, which replies ``reply``, is held back until the returned event is set."""
    round_held = await calling_while_held(runner, reply, completion(), completion(), hold_round=True, **arranging)
    await runner.gateway.until_requested(3)
    return round_held


async def a_hold_round_after(reply, runner, peter_joins) -> None:
    round_held = await a_round_held(runner, reply)
    await peter_joins()
    round_held.set()


@HOLD_ANSWERS
async def test_what_answers_a_hold_after_someone_joined_the_round_leaves_him_out_of_its_audience(runner, reply, texts):
    """TURNS-208."""
    anna, peter, him = anna_in_the_call(runner.app)

    await a_hold_round_after(reply, runner, partial(present_in_the_call, runner.app, anna, peter, him))
    await play_out(runner, len(texts) + 1)

    assert await stamps_said(runner, *texts) == [Stamp(him, (anna, him), (anna, peter, him), him)] * len(texts)


@HOLD_ANSWERS
async def test_what_answers_a_hold_names_nowhere_someone_who_left_before_the_app_took_it(runner, reply, texts):
    """TURNS-207."""
    anna, peter, him = anna_in_the_call(runner.app)
    runner.app.present[PLACE_ID] = (anna, peter, him)
    round_held = await a_round_held(runner, reply)
    taken = runner.app.hold_next_speak()
    calls = len(runner.app.calls)
    round_held.set()
    await runner.app.until_called(calls + 1)

    await present_in_the_call(runner.app, anna, him)
    taken.set()
    await play_out(runner, len(texts) + 1)

    assert await stamps_said(runner, *texts) == [Stamp(him, (anna, him), (anna, him), him)] * len(texts)


@HOLD_ANSWERS
async def test_a_round_that_begins_after_someone_joined_counts_him_as_listening_to_its_answer(runner, reply, texts):
    """TURNS-208, TURNS-211."""
    anna, peter, him = anna_in_the_call(runner.app)

    async def peter_joins() -> None:
        await present_in_the_call(runner.app, anna, peter, him)

    round_held = await a_round_held(runner, reply, before_the_hold=peter_joins)
    round_held.set()
    await play_out(runner, len(texts) + 1)

    assert await stamps_said(runner, *texts) == [Stamp(him, (anna, peter, him), (anna, peter, him), him)] * len(texts)


@pytest.mark.parametrize(
    ("act_after", "kind", "nth"),
    [
        (partial(a_hold_round_after, continuing({"line": SECOND_LINE})), HoldDecisionSent, 1),
        (partial(a_hold_round_after, deciding(CONTINUE_SPEAKING_TOOL)), HoldDecisionSent, 1),
        (
            partial(a_voice_turn_after, (tool_round(tool_call("recall", RECALL_TOOL, {"text": "fox"})), completion())),
            LookupMade,
            1,
        ),
        # The first state, thinking, goes out before the first round and so before he joined.
        (partial(a_voice_turn_after, (completion(),)), TurnStateStated, 2),
    ],
    ids=["the decision of a short line", "a decision made with the tools", "a lookup", "the state that ends a turn"],
)
async def test_a_hold_decision_a_lookup_and_a_turn_state_keep_someone_who_joined_the_turn_in_their_audience(
    runner, act_after, kind, nth
):
    """TURNS-209."""
    runner.remember_in(ScriptedStore())
    anna, peter, him = anna_in_the_call(runner.app)

    await act_after(runner, partial(present_in_the_call, runner.app, anna, peter, him))

    kept_of_it = (await runner.histories.until_untold(kind, nth))[nth - 1]
    assert kept_of_it.stamp == Stamp(him, (anna, peter, him), (anna, peter, him), him)


@pytest.mark.parametrize("refusal", [SpeakRefusal.TAKEN, SpeakRefusal.STOPPED])
async def test_sentences_that_go_unheard_keep_the_audience_of_the_turn_that_made_them(runner, refusal):
    """TURNS-208."""
    anna, peter, him = anna_in_the_call(runner.app)
    runner.app.speak_outcomes.append(refusing(refusal))
    await a_voice_call(runner, completion("done"))
    reply = runner.gateway.pause_request(1, f"{FIRST} {SECOND} Th", "ird sentence.")
    started = runner.gateway.hold_request(1)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.gateway.until_requested(1)

    await present_in_the_call(runner.app, anna, peter, him)
    started.set()
    await runner.reports.until(Event.SPEAK_REFUSED)
    reply.release()

    stamps = await stamps_said(runner, FIRST, SECOND, THIRD)
    assert [each.audience for each in stamps] == [(anna, him)] * 3
