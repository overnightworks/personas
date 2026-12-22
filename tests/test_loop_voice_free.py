"""The whole runner, one more turn once the place is free: who is owed one after a sentence refused as ``taken``, and
which read of the window gives it."""

from __future__ import annotations

import pytest
from agents.backend.fake_gateway import completion, tool_round
from agents.member import CONTINUE_SPEAKING_TOOL, PlaceFloor, SpeakRefusal
from agents.turn import Principal, person_fingerprint

from personas.reporting import Event
from tests.support.app_driving import settled, started
from tests.support.call import ADDRESSED, PLACE_ID, say_in_the_call
from tests.support.gateway import say
from tests.support.hopin_places import ISSUER
from tests.support.standings import AGENT_SUBJECT as SUBJECT
from tests.support.standings import SECOND_AGENT, active, paused
from tests.support.voice import (
    FIRST,
    HOLD_ID,
    SAID,
    SECOND,
    THIRD,
    THREE_SENTENCES,
    TWO_SENTENCES,
    a_voice_call,
    deciding,
    holding_sentence_ends,
    refusing,
)

pytestmark = [pytest.mark.anyio, pytest.mark.integration]

SILENT = "[silent]"
SECOND_SUBJECT, SECOND_NAME = "agent-subject-2", "Bach"
NUMBER = 60.0
"""The number the waits of a moment turn around; the runner's drawn half makes a wait last exactly it."""
LONG_DURATION_SECONDS = 3600
"""A longest duration no time these scenarios pass reaches."""


async def refused_in_a_call(
    runner, *later_replies, floor: PlaceFloor | None = PlaceFloor.TAKEN, refusal: SpeakRefusal = SpeakRefusal.TAKEN
) -> None:
    """A spoken turn for a line has ended whose first sentence the app refused, so its second went unsaid too; every
    window of the call states ``floor``."""
    if floor is not None:
        runner.app.state_floor(PLACE_ID, floor)
    await a_voice_call(runner, completion(TWO_SENTENCES), *(later_replies or (completion(SILENT),)))
    runner.app.speak_outcomes.append(refusing(refusal))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until(Event.SPEAK_REFUSED)
    await runner.reports.until_a_turn_completed()
    await settled(runner.app)


async def reads_give_no_turn(runner, entry_log, turns: int) -> None:
    """The loop reads the call again and again, and still ``turns`` turns have started."""
    await settled(runner.app)
    assert started(entry_log) == turns


async def every_read_asked(runner) -> int:
    """Returns once the call's window was read for both standing signals sent here, so an idle loop reads nothing more
    until something new happens; how many reads of it there were."""
    reads = runner.app.window_reads(PLACE_ID)
    await settled(runner.app)
    await runner.app.until_window_read(PLACE_ID, reads + 2)
    return runner.app.window_reads(PLACE_ID)


def fell_due(entry_log) -> list[object]:
    return [line["occasion"] for line in entry_log.events("turn.fell_due")]


async def test_a_refused_agent_gets_one_turn_told_the_unsaid_sentences_once_a_read_states_the_place_free(
    runner, entry_log
):
    """TURNS-198, TURNS-199, TURNS-200, TURNS-206."""
    await refused_in_a_call(runner)
    await reads_give_no_turn(runner, entry_log, 1)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until_a_turn_completed(count=2)

    owed = runner.gateway.turns()[1]
    assert owed.woke_seqs == []
    assert owed.aloud
    unheard = {"answered": True, "refused": SpeakRefusal.TAKEN.value}
    assert [(each["text"], each["outcome"]) for each in owed.told("speech")] == [(FIRST, unheard), (SECOND, unheard)]
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await reads_give_no_turn(runner, entry_log, 2)


async def test_the_speakers_line_and_a_free_place_in_one_read_give_one_turn_for_the_line(runner, entry_log):
    """TURNS-200."""
    await refused_in_a_call(runner)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE, signals=False)
    seq = say_in_the_call(runner, "I was speaking.", spoken=True)
    await runner.reports.until_a_turn_completed(count=2)

    await reads_give_no_turn(runner, entry_log, 2)
    assert fell_due(entry_log) == ["line", "line"]
    assert runner.gateway.turns()[1].woke_seqs == [seq]


async def test_a_line_that_gives_no_turn_does_not_end_what_is_owed(runner, entry_log):
    """TURNS-198, TURNS-202."""
    await refused_in_a_call(runner)
    say_in_the_call(runner, "And another thing,", spoken=True, continues=True)
    await reads_give_no_turn(runner, entry_log, 1)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until_a_turn_completed(count=2)

    assert runner.gateway.turns()[1].woke_seqs == []


async def test_a_place_that_fell_free_before_the_refusal_arrived_is_read_again_and_gives_the_turn(runner, entry_log):
    """TURNS-203."""
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await a_voice_call(runner, completion(TWO_SENTENCES), completion(SILENT))
    reads = await every_read_asked(runner)
    answering = runner.app.hold_next_speak()
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until_a_turn_completed()
    await runner.app.until_window_read(PLACE_ID, reads + 2)
    assert started(entry_log) == 1

    answering.set()
    await runner.reports.until_a_turn_completed(count=2)

    assert runner.gateway.turns()[1].woke_seqs == []


async def test_a_read_begun_before_the_refusal_gives_no_turn_however_free_it_states_the_place(runner, entry_log):
    """TURNS-199."""
    await a_voice_call(runner, completion(TWO_SENTENCES), completion(SILENT))
    answering = runner.app.hold_next_speak()
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(1)
    await runner.reports.until_a_turn_completed()
    await every_read_asked(runner)
    reading = runner.app.hold_next_window_read()
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.app.until_window_read_held()
    runner.app.state_floor(PLACE_ID, PlaceFloor.TAKEN, signals=False)

    answering.set()
    await runner.reports.until(Event.SPEAK_REFUSED)
    reading.set()
    await reads_give_no_turn(runner, entry_log, 1)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until_a_turn_completed(count=2)


async def test_a_refusal_while_the_turn_still_runs_a_call_makes_the_place_due_at_once_and_its_turn_follows(
    runner, entry_log
):
    """TURNS-203."""
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    said = runner.app.hold_next_say()
    first = tool_round(say("Written.", PLACE_ID), content=TWO_SENTENCES)
    await a_voice_call(runner, first, completion(SILENT))
    answering = runner.app.hold_next_speak()
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    reads = await every_read_asked(runner)

    answering.set()
    await runner.app.until_window_read(PLACE_ID, reads + 1)
    await settled(runner.app)

    assert fell_due(entry_log) == ["line", "free"]
    assert started(entry_log) == 1
    said.set()
    await runner.reports.until_a_turn_completed(count=2)

    assert runner.gateway.turns()[1].woke_seqs == []


async def test_a_place_that_turned_free_without_a_signal_gives_the_turn_at_the_next_read(runner):
    """TURNS-199."""
    await refused_in_a_call(runner)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE, signals=False)
    await settled(runner.app)
    await runner.reports.until_a_turn_completed(count=2)

    assert runner.gateway.turns()[1].woke_seqs == []


async def test_the_owed_turn_earns_no_further_one_until_a_line_gives_him_a_turn(runner, entry_log):
    """TURNS-201, TURNS-202."""
    await refused_in_a_call(runner, completion("Again."))
    runner.app.speak_outcomes.extend([refusing(SpeakRefusal.TAKEN), refusing(SpeakRefusal.TAKEN)])
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until(Event.SPEAK_REFUSED, count=2)
    await runner.reports.until_a_turn_completed(count=2)
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await reads_give_no_turn(runner, entry_log, 2)

    say_in_the_call(runner, f"{ADDRESSED} Again.", spoken=True)
    await runner.reports.until(Event.SPEAK_REFUSED, count=3)
    await runner.reports.until_a_turn_completed(count=4)

    assert [bool(turn.woke_seqs) for turn in runner.gateway.turns()] == [True, False, True, False]


@pytest.mark.parametrize(
    ("floor", "refusal"),
    [(None, SpeakRefusal.TAKEN), (PlaceFloor.FREE, SpeakRefusal.STOPPED)],
    ids=["the app states nothing of the place", "a stopped ended his speech"],
)
async def test_no_turn_is_owed(runner, entry_log, floor, refusal):
    """TURNS-199, TURNS-202."""
    await refused_in_a_call(runner, floor=floor, refusal=refusal)

    await reads_give_no_turn(runner, entry_log, 1)


async def test_a_refused_moment_owes_no_turn(runner, entry_log):
    """TURNS-202."""
    moments = runner.give_quiet(NUMBER)
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await a_voice_call(
        runner, completion("Shall we play?"), completion(SILENT), max_duration_seconds=LONG_DURATION_SECONDS
    )
    runner.app.speak_outcomes.append(refusing(SpeakRefusal.TAKEN))
    await settled(runner.app)

    moments.pass_time(NUMBER + 1)
    await runner.reports.until(Event.SPEAK_REFUSED)
    await runner.reports.until_a_turn_completed()

    await reads_give_no_turn(runner, entry_log, 1)


@pytest.mark.parametrize("gone", [(), (paused(PLACE_ID),)], ids=["he left", "he was paused"])
async def test_what_is_owed_ends_once_he_no_longer_holds_the_place(runner, entry_log, gone):
    """TURNS-204."""
    await refused_in_a_call(runner)
    runner.app.stand(SUBJECT, *gone)
    await settled(runner.app)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    runner.app.stand(SUBJECT, active(PLACE_ID))
    await settled(runner.app)

    await reads_give_no_turn(runner, entry_log, 1)


async def test_what_is_owed_ends_with_the_generation_of_the_window_the_refused_turn_answered(runner, entry_log):
    """TURNS-204."""
    await refused_in_a_call(runner)

    runner.app.join(PLACE_ID)
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)

    await reads_give_no_turn(runner, entry_log, 1)


async def test_a_sentence_of_the_answer_refused_after_a_holds_turn_still_owes_the_lines_turn_one_more(
    runner, entry_log
):
    """TURNS-198, TURNS-202."""
    holding_sentence_ends(runner)
    runner.app.state_floor(PLACE_ID, PlaceFloor.TAKEN)
    silent = completion(SILENT)
    await a_voice_call(runner, completion(THREE_SENTENCES), deciding(CONTINUE_SPEAKING_TOOL), silent, silent)
    runner.app.speak_outcomes.extend([None, None, refusing(SpeakRefusal.TAKEN)])
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await runner.reports.until(Event.SPEAK_REFUSED)
    await runner.reports.until_a_turn_completed(count=2)
    await reads_give_no_turn(runner, entry_log, 2)

    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until_a_turn_completed(count=3)

    owed = runner.gateway.turns()[-1]
    assert owed.woke_seqs == []
    assert [each["text"] for each in owed.told("speech") if "refused" in each["outcome"]] == [THIRD]


async def test_two_refused_agents_get_one_turn_each_and_the_one_refused_again_gets_no_other(runner):
    """TURNS-202."""
    runner.add_agent(SECOND_AGENT, SECOND_SUBJECT, SECOND_NAME)
    runner.app.stand(SECOND_SUBJECT, active(PLACE_ID))
    runner.app.state_floor(PLACE_ID, PlaceFloor.TAKEN)
    await a_voice_call(runner, completion(SILENT))
    mozart = person_fingerprint(runner.app_principal)
    bach = person_fingerprint(Principal(iss=ISSUER, sub=SECOND_SUBJECT))
    for agent in (mozart, bach):
        runner.gateway.script_for(agent, completion("I think so."), completion("As I said."), completion(SILENT))
    runner.app.speak_outcomes.extend([refusing(SpeakRefusal.TAKEN)] * 3)
    say_in_the_call(runner, "Both of you, hello.", spoken=True)
    await runner.reports.until(Event.SPEAK_REFUSED, count=2)
    await runner.reports.until_a_turn_completed(count=2)

    speaking = runner.app.hold_next_speak()
    runner.app.state_floor(PLACE_ID, PlaceFloor.FREE)
    await runner.reports.until(Event.SPEAK_REFUSED, count=3)
    speaking.set()
    await runner.reports.until_a_turn_completed(count=5)
    await settled(runner.app, SECOND_SUBJECT)
    await settled(runner.app)

    for agent in (mozart, bach):
        owed = [turn for turn in runner.gateway.turns() if turn.user == agent and not turn.woke_seqs]
        assert len(owed) == 1
    assert len(runner.gateway.turns()) == 5
