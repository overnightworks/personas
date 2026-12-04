"""The whole runner, a turn that ends with its final event: what the line of its end says of the tokens it used."""

from __future__ import annotations

from http import HTTPStatus

import pytest
from agents.backend.fake_gateway import Reply, completion, tool_round
from agents.tools import ToolOutcome
from agents.turn import TOOL_IMAGE_MEDIA_TYPE

from tests.support.app_driving import said_and_taken, settled
from tests.support.call import ADDRESSED, ANSWER, PLACE_ID, a_turn, restarted_in_the_call, say_in_the_call
from tests.support.gateway import Gateway, reading, say, words
from tests.support.history import OTHER_TABLE, REMARK, at_table
from tests.support.logs import lines_of
from tests.support.pictures import a_picture, base64_of
from tests.support.skills import SONGMAKER, skilled
from tests.support.standings import AGENT_SUBJECT, active
from tests.support.voice import HOLD_ID, SAID, THREE_SENTENCES, a_voice_call, decided, holding_sentence_ends, play_out

pytestmark = [pytest.mark.anyio, pytest.mark.integration]


def counted(prompt: int, cached: int, written: int, completed: int) -> dict[str, object]:
    """A usage chunk as the gateway sends it."""
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completed,
        "prompt_tokens_details": {"cached_tokens": cached, "cache_write_tokens": written},
    }


_SIZE_FIELDS = ("tools_bytes", "told_bytes", "results_bytes", "images_bytes")
_NEW_FIELD = "told_new_bytes"
_COUNT_FIELDS = ("input_tokens", "cached_input_tokens", "cache_write_tokens", "output_tokens", "model_request_count")


def the_turn_ended_line(caplog) -> dict[str, object]:
    """The one `turn.ended` line."""
    (ended,) = lines_of(caplog.get_records("call"), "turn.ended")
    return ended


@pytest.mark.parametrize(
    ("rounds", "counts"),
    [
        pytest.param(
            (tool_round(say(ANSWER), usage=counted(100, 40, 10, 5)), completion("done", usage=counted(150, 100, 0, 3))),
            dict(zip(_COUNT_FIELDS, (250, 140, 10, 8, 2), strict=True)),
            id="a turn with one tool round gives the library's sum once and two requests",
        ),
        pytest.param(
            (tool_round(say(ANSWER)), completion("done")),
            {},
            id="rounds without usage give none of the five fields",
        ),
        pytest.param(
            (tool_round(say(ANSWER), usage=counted(100, 40, 10, 5)), completion("done")),
            {},
            id="a round without usage gives no partial sum",
        ),
    ],
)
@pytest.mark.parametrize("aloud", [False, True], ids=["written", "aloud"])
async def test_a_turn_that_ends_with_its_final_event_logs_the_tokens_it_used_or_none(
    runner, caplog, rounds, counts, aloud
):
    """LOG-31."""
    if aloud:
        await a_voice_call(runner, *rounds)
    else:
        runner.gateway = Gateway(*rounds)
        await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED, spoken=aloud)
    await runner.reports.until_a_turn_completed()

    ended = the_turn_ended_line(caplog)
    assert {key: ended[key] for key in _COUNT_FIELDS if key in ended} == counts


async def the_sizes_of_a_turn(runner, caplog, *rounds) -> tuple[int, int, int, int]:
    runner.gateway = Gateway(*rounds)
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_completed()
    ended = the_turn_ended_line(caplog)
    return tuple(ended[field] for field in _SIZE_FIELDS)


async def test_a_turn_with_no_call_results_logs_its_sizes_and_zero_results(runner, caplog):
    """LOG-30."""
    tools, told, results, images = await the_sizes_of_a_turn(runner, caplog, completion("done"))

    assert tools > 0
    assert told > 0
    assert results == 0
    assert images == 0


@pytest.mark.parametrize("calls", [1, 2, 3])
async def test_a_turn_logs_the_sum_of_its_call_results(runner, caplog, calls):
    """LOG-30."""
    answer = "x" * 100
    runner.app.say_outcomes.extend(ToolOutcome(answer, is_error=False) for _ in range(calls))
    runner.app.content.add(answer)

    _, _, results, images = await the_sizes_of_a_turn(
        runner, caplog, tool_round(*(say(ANSWER) for _ in range(calls))), completion("done")
    )

    assert images == 0

    assert results % calls == 0
    assert results // calls >= len(answer)
    assert results // calls < 2 * len(answer)


@pytest.mark.parametrize("pictures", [1, 2], ids=["one picture", "two pictures"])
async def test_a_turn_logs_the_decoded_bytes_of_its_pictures_apart_from_its_results(runner, caplog, pictures):
    """LOG-42."""
    answer = "x" * 100
    shown = [a_picture(size) for size in (5000, 7000)[:pictures]]
    runner.app.say_outcomes.extend(ToolOutcome(answer, is_error=False, image=each) for each in shown)
    runner.app.content.add(answer)

    _, _, results, images = await the_sizes_of_a_turn(
        runner, caplog, tool_round(*(say(ANSWER) for _ in shown)), completion("done")
    )

    assert images == sum(len(each.content) for each in shown)
    assert results < pictures * 2 * len(answer)


async def test_an_aloud_turn_logs_its_picture_and_sends_it_to_the_model_like_a_written_one(runner, caplog):
    picture = a_picture()
    runner.app.say_outcomes.append(ToolOutcome("", is_error=False, image=picture))
    await a_voice_call(runner, tool_round(say(ANSWER)), completion("done"))
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until_a_turn_completed()

    assert the_turn_ended_line(caplog)["images_bytes"] == len(picture.content)
    assert runner.gateway.pictures_in(2) == [f"data:{TOOL_IMAGE_MEDIA_TYPE};base64,{base64_of(picture)}"]


async def test_a_turn_counts_the_result_of_a_held_call_among_its_results(runner, caplog):
    first, held_text = words(2)
    runner.gateway = Gateway(tool_round(say(first)), tool_round(say(held_text)), completion("done"))
    second = runner.gateway.hold_request(2)
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.app.said_count(1)
    await said_and_taken(runner.app, PLACE_ID, REMARK)
    second.set()
    await runner.reports.until_a_turn_completed()

    (held,) = runner.gateway.held_result_texts(3)
    results = the_turn_ended_line(caplog)["results_bytes"]
    assert results >= len(held)


async def test_a_turn_that_fails_after_its_request_logs_its_sizes_and_no_usage(runner, caplog):
    """LOG-30, LOG-31."""
    runner.gateway = Gateway(Reply(status=HTTPStatus.SERVICE_UNAVAILABLE))
    await restarted_in_the_call(runner)
    say_in_the_call(runner, ADDRESSED)
    await runner.reports.until_a_turn_ended()

    ended = the_turn_ended_line(caplog)
    assert {*_SIZE_FIELDS, _NEW_FIELD} <= ended.keys()
    assert not set(_COUNT_FIELDS) & ended.keys()


async def turns_answered(runner, caplog, first: int, last: int) -> list[dict[str, object]]:
    """The `turn.ended` lines of the turns numbered ``first`` to ``last``, each answered before the next is asked."""
    for number in range(first, last + 1):
        await a_turn(runner, number)
        await runner.reports.until_a_turn_completed(count=number)
    return lines_of(caplog.get_records("call"), "turn.ended")[first - 1 :]


def history_before(ended: dict[str, object]) -> int:
    """What a turn told of the history it found: all it told, less its own span."""
    return ended["told_bytes"] - ended["told_new_bytes"]


async def after_the_block_turn(runner, *replies) -> None:
    """The runner started in his call and its first turn answered, which appended the block of the call's app."""
    runner.gateway = Gateway(*replies)
    await restarted_in_the_call(runner)
    await a_turn(runner, 1)
    await runner.reports.until_a_turn_completed()


async def test_a_turn_that_appends_nothing_leaves_the_next_turn_its_told_bytes_as_history(runner, caplog):
    """LOG-44."""
    await after_the_block_turn(runner, *(completion(str(each)) for each in range(3)))

    first, second = await turns_answered(runner, caplog, 2, 3)

    assert history_before(second) == first["told_bytes"]


async def test_a_block_counts_once_in_the_next_answered_turns_new_bytes(runner, other, caplog):
    """LOG-30, LOG-44."""
    await after_the_block_turn(runner, *(completion(str(each)) for each in range(4)))
    (first,) = await turns_answered(runner, caplog, 2, 2)
    reads = other.standing_reads()
    other.stand(AGENT_SUBJECT, at_table(), active(OTHER_TABLE.id, OTHER_TABLE.kind, serves_view=True))
    await other.until_standing_read(reads + 1)

    middle, third = await turns_answered(runner, caplog, 3, 4)

    assert runner.gateway.appended_rounds(3) != []
    assert history_before(third) == first["told_bytes"] + middle["told_new_bytes"]


async def test_a_turn_that_read_a_skill_leaves_the_next_turn_its_told_bytes_as_history(runner, songmaker, caplog):
    """LOG-44."""
    skilled(runner, songmaker)
    await after_the_block_turn(
        runner, completion("0"), tool_round(reading(SONGMAKER)), completion("read"), completion("again")
    )

    first, second = await turns_answered(runner, caplog, 2, 3)

    assert history_before(second) == first["told_bytes"]


async def test_the_text_that_tells_him_he_went_on_counts_in_no_new_bytes(runner, caplog):
    """LOG-44."""
    holding_sentence_ends(runner)
    await a_voice_call(runner, completion("first answer"), completion(THREE_SENTENCES), *[completion("[silent]")] * 3)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until_a_turn_ended()
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.app.until_called(2)
    runner.app.hold_wordless(PLACE_ID, HOLD_ID, ("Ada", "…"))
    await settled(runner.app)
    runner.app.go_on(PLACE_ID)
    await play_out(runner, 3)
    await runner.reports.until_a_turn_ended(count=2)
    for count in (3, 4):
        say_in_the_call(runner, ADDRESSED, spoken=True)
        await runner.reports.until_a_turn_ended(count=count)

    _, spoke, went_on, next_turn = lines_of(caplog.get_records("call"), "turn.ended")

    assert history_before(next_turn) == spoke["told_bytes"] + went_on["told_new_bytes"]


async def test_the_text_that_tells_him_of_a_hold_counts_in_no_new_bytes(runner, caplog):
    """LOG-44."""
    await a_voice_call(runner, completion("block"), completion("plain"), completion(ANSWER), completion("[silent]"))
    for count in (1, 2):
        say_in_the_call(runner, ADDRESSED, spoken=True)
        await runner.reports.until_a_turn_ended(count=count)
    runner.app.hold(PLACE_ID, HOLD_ID, SAID)
    await decided(runner)
    await runner.reports.until_a_turn_ended(count=3)
    say_in_the_call(runner, ADDRESSED, spoken=True)
    await runner.reports.until_a_turn_ended(count=4)

    _, plain, held, next_turn = lines_of(caplog.get_records("call"), "turn.ended")

    assert history_before(next_turn) == plain["told_bytes"] + held["told_new_bytes"]
