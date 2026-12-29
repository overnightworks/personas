"""What the store gives a turn and the period after which a line is swept: the lookup's declaration, its room, its
arguments and its result."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pytest
from agents.member import PlaceView, Spoken
from agents.tools import ToolEffect
from agents.turn import MAX_EVENT_BYTES

from personas.entries import (
    ActDone,
    KeptLine,
    LookupRefusal,
    SaidAloud,
    ToldEntry,
    Unanswered,
    ViewSeen,
    told_bytes,
    told_entry,
    told_json,
)
from personas.recall import (
    RECALL_DECLARATION,
    SCOPE_TEXT,
    SMALLEST_RESULT_BYTES,
    LookupAsked,
    LookupRefused,
    line_search,
    lookup_asked,
    swept_before,
)
from tests.support.history import (
    LATER,
    MORNING,
    TABLE,
    a_sentence,
    a_view,
    an_act,
    entry,
    history_holding,
    result_of_lookup,
    said,
)
from tests.support.standings import APP
from tests.support.told import read_entries

CLIENT = "mozart-client"
CUTOFF = LATER - timedelta(days=30)


LATER_TOLD = "2026-11-10T18:00:00Z"


@pytest.mark.parametrize(
    ("keep_days", "oldest_kept"),
    [
        (30.0, datetime(2026, 10, 11, 18, 0, tzinfo=UTC)),
        (0.5, datetime(2026, 11, 10, 6, 0, tzinfo=UTC)),
        (math.inf, None),
    ],
    ids=["a month", "half a day", "every line"],
)
def test_the_oldest_first_read_that_stays_is_the_keep_period_before_now_and_an_infinite_period_sweeps_nothing(
    keep_days, oldest_kept
):
    assert swept_before(LATER, keep_days) == oldest_kept


def test_a_keep_period_that_reaches_before_the_calendar_sweeps_nothing():
    assert swept_before(LATER, 1e12) is None


def test_the_lookup_is_declared_read_only_with_string_parameters_of_which_only_the_text_is_required():
    """TURNS-39, TURNS-218."""
    assert RECALL_DECLARATION.effect is ToolEffect.READ_ONLY
    properties = RECALL_DECLARATION.parameters["properties"]
    assert properties.keys() == {"text", "person", "since", "until"}
    assert {each["type"] for each in properties.values()} == {"string"}
    assert RECALL_DECLARATION.parameters["required"] == ["text"]


@pytest.mark.parametrize("words", ["lines", "views", "calls", "sentences"])
@pytest.mark.parametrize("told", [RECALL_DECLARATION.description, SCOPE_TEXT], ids=["description", "scope"])
def test_the_description_and_the_scope_of_the_lookup_name_every_kind_of_entry_it_finds(told, words):
    """TURNS-39."""
    assert words in told


@pytest.mark.parametrize(
    ("first", "its_time"),
    [
        (said(1, "a line"), LATER),
        (a_sentence(), LATER - timedelta(seconds=9)),
        (an_act(), LATER - timedelta(seconds=9)),
        (ViewSeen(APP, TABLE, a_view(1), LATER - timedelta(minutes=1)), LATER - timedelta(minutes=1)),
    ],
    ids=["a line", "a sentence of his", "a call of his", "a view"],
)
def test_a_search_is_for_this_agents_place_and_before_the_first_entry_his_history_still_holds(first, its_time):
    history = replace(history_holding((first, said(2, "newer"))), left_out=7)

    search = line_search(CLIENT, APP, TABLE, history, LookupAsked("a few words"), 8192, LATER, CUTOFF)

    assert (search.client_id, search.app, search.place, search.text) == (CLIENT, APP, TABLE, "a few words")
    assert (search.first_ordinal, search.first_read_before, search.not_older_than) == (7, its_time, CUTOFF)


def test_a_search_for_a_history_the_age_cut_left_empty_reads_the_lines_first_read_before_the_admission():
    history = replace(history_holding(()), left_out=7)

    search = line_search(CLIENT, APP, TABLE, history, LookupAsked("words"), 8192, LATER, CUTOFF)

    assert (search.first_ordinal, search.first_read_before) == (7, LATER)


@pytest.mark.parametrize(
    ("since", "swept", "not_older_than"),
    [
        (None, CUTOFF, CUTOFF),
        (CUTOFF - timedelta(days=1), CUTOFF, CUTOFF),
        (CUTOFF + timedelta(days=1), CUTOFF, CUTOFF + timedelta(days=1)),
        (CUTOFF, None, CUTOFF),
    ],
    ids=["the keep period alone", "an earlier since", "a later since", "since with every line kept"],
)
def test_a_search_reaches_back_to_the_later_of_since_and_the_keep_period_and_takes_the_person_and_the_end(
    since, swept, not_older_than
):
    """TURNS-17, TURNS-216."""
    asked = LookupAsked("", "Ada", since, LATER)

    search = line_search(CLIENT, APP, TABLE, history_holding((said(1, "x"),)), asked, 8192, LATER, swept)

    assert (search.person, search.before, search.not_older_than) == ("Ada", LATER, not_older_than)


def _empty_entries() -> list[ToldEntry]:
    return [
        KeptLine(MORNING, 0, LATER, "", "", "", own=False, spoken=False, cut=False, act=False),
        ViewSeen("a", TABLE, PlaceView(revision=0, awaits_you=False, state={}), LATER),
        ActDone("a", "", {}, Unanswered(""), LATER),
        SaidAloud("a", TABLE, "", Spoken(spoken=True), LATER),
    ]


@pytest.mark.parametrize("result_bytes", [SMALLEST_RESULT_BYTES, 400, 8192, 100_000, MAX_EVENT_BYTES * 3])
def test_a_search_asks_for_one_row_more_than_the_smallest_entries_that_fit_so_that_no_fitting_entry_is_missed(
    result_bytes,
):
    search = line_search(
        CLIENT, APP, TABLE, history_holding((said(1, "x"),)), LookupAsked(""), result_bytes, LATER, None
    )
    smallest = min(_empty_entries(), key=lambda each: told_bytes(told_entry(each)))

    kept = json.loads(result_of_lookup([smallest] * search.rows, result_bytes).text)["entries"]

    assert len(kept) == search.rows - 1


@pytest.mark.parametrize("empty", _empty_entries(), ids=["a line", "a view", "a call", "a sentence"])
def test_a_search_never_asks_for_fewer_rows_than_the_entries_of_any_kind_that_fit_the_result(empty):
    search = line_search(CLIENT, APP, TABLE, history_holding((said(1, "x"),)), LookupAsked(""), 1000, LATER, None)

    kept = json.loads(result_of_lookup([empty] * search.rows, 1000).text)["entries"]

    assert len(kept) < search.rows


def _lines_said(count: int, text: str = "x") -> list[ToldEntry]:
    """The lines newest first."""
    return [said(seq, text) for seq in range(count, 0, -1)]


def _told(count: int, text: str = "x") -> list[dict[str, object]]:
    return [
        entry(MORNING.app, MORNING.place.id, text, seq=seq, at=LATER_TOLD, name="Bo") for seq in range(count, 0, -1)
    ]


def _result(text: str) -> dict[str, object]:
    """A result as parsed, its entries read."""
    result = json.loads(text)
    return result | {"entries": read_entries(result["entries"])}


def _envelope(entries: list[dict[str, object]], *, older_dropped: bool = False, too_large: int = 0):
    return {"scope": SCOPE_TEXT, "older_dropped": older_dropped, "too_large": too_large, "entries": entries}


def test_a_result_holds_its_scope_and_the_entries_of_every_kind_in_the_historys_form_newest_first():
    found = [
        a_sentence(),
        an_act(),
        ViewSeen(APP, TABLE, a_view(2), LATER - timedelta(minutes=1)),
        said(1, "a line"),
    ]

    result = json.loads(result_of_lookup(found, 100_000).text)

    assert result == _envelope([told_entry(each) for each in found])


def test_a_result_without_an_entry_is_the_same_form_with_none():
    assert json.loads(result_of_lookup([], 100_000).text) == _envelope([])


def test_a_result_holds_the_newest_entries_that_fit_and_says_when_more_matched():
    """TURNS-89, CONFIG-37."""
    whole = len(result_of_lookup(_lines_said(5), 100_000).text.encode())

    all_fit = _result(result_of_lookup(_lines_said(5), whole).text)
    one_byte_short = result_of_lookup(_lines_said(5), whole - 1).text
    kept = _result(one_byte_short)

    assert all_fit["entries"] == _told(5)
    assert not all_fit["older_dropped"]
    assert kept["entries"] == _told(5)[: len(kept["entries"])]
    assert 0 < len(kept["entries"]) < 5
    assert kept["older_dropped"]
    assert len(one_byte_short.encode()) <= whole - 1


def test_a_result_within_the_least_bound_holds_no_entry_counts_the_hit_as_too_large_and_passes_no_bound():
    """TURNS-90, TURNS-219."""
    result = result_of_lookup(_lines_said(1), SMALLEST_RESULT_BYTES).text

    assert json.loads(result) == _envelope([], older_dropped=True, too_large=1)
    assert len(result.encode()) <= SMALLEST_RESULT_BYTES


def test_a_result_whose_matches_are_all_too_large_and_under_the_row_cap_says_nothing_older_matched():
    """TURNS-219."""
    huge = ViewSeen(APP, TABLE, PlaceView(revision=3, awaits_you=True, state={"hand": "x" * 5000}), LATER)

    result = result_of_lookup([huge], 1000).text

    assert json.loads(result) == _envelope([], too_large=1)


def test_a_result_that_says_more_matched_holds_the_newest_entry_when_it_fits_that_result_exactly():
    newest, older = _lines_said(2)
    bound = SMALLEST_RESULT_BYTES + told_bytes(told_entry(newest)) - 1

    result = result_of_lookup([newest, older], bound).text

    assert _result(result) == _envelope(_told(2)[:1], older_dropped=True)
    assert len(result.encode()) == bound


def test_a_result_never_passes_what_the_wire_carries_in_one_result_whatever_lookup_bytes_allows():
    lines = _lines_said(4, "x" * (MAX_EVENT_BYTES // 3))

    result = result_of_lookup(lines, MAX_EVENT_BYTES * 10).text

    assert len(result.encode()) <= MAX_EVENT_BYTES
    assert _result(result)["entries"] == _told(4, "x" * (MAX_EVENT_BYTES // 3))[:2]
    assert json.loads(result)["older_dropped"]


def test_a_result_of_lines_that_escape_to_three_times_their_size_holds_no_more_than_lookup_bytes():
    lines = _lines_said(6, "\x85" * 100)
    bound = SMALLEST_RESULT_BYTES + 3 * len(told_json(told_entry(lines[0])).encode())

    result = result_of_lookup(lines, bound).text

    assert len(result.encode()) <= bound
    assert 0 < len(json.loads(result)["entries"]) < len(lines)


def test_a_hit_too_large_for_the_result_on_its_own_is_counted_and_the_others_are_still_given():
    huge = ViewSeen(APP, TABLE, PlaceView(revision=3, awaits_you=True, state={"hand": "x" * 5000}), LATER)
    newer, older = said(2, "newer"), said(1, "older")

    result = result_of_lookup([newer, huge, older], 1000).text

    assert json.loads(result) == _envelope([told_entry(newer), told_entry(older)], too_large=1)
    assert len(result.encode()) <= 1000


def test_a_hit_too_large_for_the_result_is_counted_beside_the_older_hits_that_did_not_fit():
    huge = ViewSeen(APP, TABLE, PlaceView(revision=3, awaits_you=True, state={"hand": "x" * 5000}), LATER)
    found = [huge, *_lines_said(30, "y" * 100)]

    result = json.loads(result_of_lookup(found, 1000).text)

    assert result["too_large"] == 1
    assert 0 < len(result["entries"]) < 30
    assert result["older_dropped"]


def test_a_result_holds_as_parts_exactly_the_entries_it_shows_and_not_all_that_were_found():
    huge = ViewSeen(APP, TABLE, PlaceView(revision=3, awaits_you=True, state={"hand": "x" * 5000}), LATER)
    found = [huge, *_lines_said(30, "y" * 100)]

    result = result_of_lookup(found, 1000)

    shown = json.loads(result.text)["entries"]
    assert 0 < len(shown) < 30
    assert tuple(hit.entry for hit in result.hits) == tuple(found[1 : 1 + len(shown)])
    assert [hit.id for hit in result.hits] == list(range(2, 2 + len(shown)))


def _utc(*parts: int) -> datetime:
    return datetime(*parts, tzinfo=UTC)


@pytest.mark.parametrize(
    ("arguments", "longest", "asked"),
    [
        ({"text": "two words"}, 100, LookupAsked("two words")),
        ({"text": ""}, 100, LookupAsked("")),
        ({"text": "äöü"}, 6, LookupAsked("äöü")),
        ({"text": "", "person": "Zoë"}, 4, LookupAsked("", "Zoë")),
        ({"text": "", "person": None, "since": "", "until": " \t "}, 100, LookupAsked("")),
        (
            {"text": "", "since": "2026-12-28", "until": "2026-12-28"},
            100,
            LookupAsked("", None, _utc(2026, 12, 28), _utc(2026, 12, 29)),
        ),
        (
            {"text": "", "since": "2026-12-28T19:04:05Z", "until": "2026-12-28T19:04:05.9Z"},
            100,
            LookupAsked("", None, _utc(2026, 12, 28, 19, 4, 5), _utc(2026, 12, 28, 19, 4, 6)),
        ),
        (
            {"text": "", "since": "2026-12-28T19:04:05"},
            100,
            LookupAsked("", None, _utc(2026, 12, 28, 19, 4, 5)),
        ),
        (
            {"text": "", "until": "2026-12-28T01:30:00+02:00"},
            100,
            LookupAsked("", None, None, _utc(2026, 12, 27, 23, 30, 1)),
        ),
        (
            {"text": "", "since": "2026-12-28T10:00:00Z", "until": "2026-12-28"},
            100,
            LookupAsked("", None, _utc(2026, 12, 28, 10), _utc(2026, 12, 29)),
        ),
        ({"text": "", "since": "9999-12-31"}, 100, LookupAsked("", None, _utc(9999, 12, 31))),
    ],
    ids=[
        "words",
        "no word",
        "the longest text",
        "the longest person",
        "a filter left out, null or blank is none",
        "one day as both ends",
        "one second as both ends",
        "a time without an offset is UTC",
        "a time with an offset is converted",
        "a time up to the end of its day",
        "the last day of the calendar as the first wanted",
    ],
)
def test_arguments_are_read_as_what_the_lookup_asks_for_with_both_ends_included_whole(arguments, longest, asked):
    """TURNS-216, TURNS-217."""
    assert lookup_asked(arguments, longest) == asked


@pytest.mark.parametrize(
    ("arguments", "longest"),
    [
        ({}, 100),
        ({"text": 7}, 100),
        ({"text": None}, 100),
        ({"text": ["words"]}, 100),
        ({"text": "äöü"}, 5),
        ({"text": "\ud800"}, 100),
    ],
    ids=["missing", "a number", "null", "a list", "longer in bytes", "no text in UTF-8"],
)
def test_a_text_that_is_missing_no_string_or_longer_than_the_bound_in_bytes_is_refused(arguments, longest):
    refused = lookup_asked(arguments, longest)

    assert isinstance(refused, LookupRefused)
    assert refused.refusal is LookupRefusal.TEXT
    assert "text" in refused.why
    assert str(longest) in refused.why


@pytest.mark.parametrize(
    ("arguments", "longest", "named"),
    [
        ({"text": "words", "speaker": "Ada"}, 100, ("'speaker'", "text, person, since, until")),
        ({"query": "words"}, 100, ("'query'", "text, person, since, until")),
        ({"text": "", "\ud800": None}, 100, ("\\ud800",)),
        ({"text": "", "person": 7}, 100, ("person", "string")),
        ({"text": "", "person": ["Ada"]}, 100, ("person", "string")),
        ({"text": "", "person": "Zoë"}, 3, ("person", "3 bytes")),
        ({"text": "", "person": "\ud800"}, 100, ("person", "string")),
        ({"text": "", "since": 7}, 100, ("since", "YYYY-MM-DD")),
        ({"text": "", "since": "yesterday"}, 100, ("since", "YYYY-MM-DD")),
        ({"text": "", "until": "2026-13-01"}, 100, ("until", "YYYY-MM-DD")),
        ({"text": "", "until": "9999-12-31"}, 100, ("until", "YYYY-MM-DD")),
        ({"text": "", "since": "0001-01-01T00:00:00+01:00"}, 100, ("since", "YYYY-MM-DD")),
        ({"text": "", "since": "2026-12-29", "until": "2026-12-28"}, 100, ("since", "until")),
        ({"text": "", "since": "2026-12-28T10:00:01Z", "until": "2026-12-28T10:00:00Z"}, 100, ("since", "until")),
    ],
    ids=[
        "another argument",
        "a misnamed one",
        "a name that is no text",
        "a person that is a number",
        "a person that is a list",
        "a person longer in bytes",
        "a person that is no text in UTF-8",
        "a since that is a number",
        "a since that is no day",
        "an until that is no date",
        "an until that leaves the calendar",
        "a since that leaves the calendar",
        "a day after the until",
        "a second after the until",
    ],
)
def test_an_argument_the_lookup_does_not_take_or_cannot_read_is_refused_by_name(arguments, longest, named):
    """TURNS-217, CONFIG-37."""
    refused = lookup_asked(arguments, longest)

    assert isinstance(refused, LookupRefused)
    assert refused.refusal is LookupRefusal.ARGUMENTS
    assert all(each in refused.why for each in named)
    refused.why.encode()


def test_the_name_of_an_argument_the_lookup_does_not_take_is_told_back_cut_short():
    refused = lookup_asked({"text": "", "n" * 10_000: 1}, 100)

    assert isinstance(refused, LookupRefused)
    assert len(refused.why) < 200
