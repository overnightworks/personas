from __future__ import annotations

from dataclasses import replace

import pytest
from agents.floor import HoldEnding
from agents.member import (
    ContinueSpeakingRefusal,
    Interrupted,
    PartialSpeech,
    PlaceWindow,
    SpeakRefusal,
    Spoken,
    StopSpeakingRefusal,
    TalkedOver,
    WentOn,
    Written,
)

from personas.entries import NotDecided
from personas.speech import (
    Answered,
    DropReason,
    Held,
    HoldKey,
    Request,
    Sentence,
    SpeechRecord,
    Telling,
    Unheard,
    answered_as,
    hold_decided,
    hold_ended_as,
    hold_forgotten,
    hold_read,
    hold_stated,
    hold_tellable,
    hold_told,
    hold_turn_ended,
    hold_untold,
    sentence_taken,
    sentences_released,
    speech_answered,
    speech_continued,
    speech_dropping,
    speech_dropping_ended,
    speech_ended,
    speech_line_said,
    speech_over,
    speech_stopped,
    speech_unsaid,
    unsent_dropped,
    untold_words,
    went_on_marked_told,
    went_on_untold,
)
from tests.support.standings import NO_PLACE

ALLOWED, NOW = 30.0, 1000.0
ONE, TWO, THREE = Sentence("One.", 100.0, ALLOWED), Sentence("Two.", 100.0, ALLOWED), Sentence("Three.", 100.0, ALLOWED)


@pytest.mark.parametrize(
    ("ended", "answered"),
    [
        (Spoken(spoken=True), Answered.SPOKEN),
        (Written(written=True), Answered.WRITTEN),
        (SpeakRefusal.HELD, Answered.HELD),
        (SpeakRefusal.STOPPED, Answered.STOPPED),
        (SpeakRefusal.NOT_INTERRUPTED, Answered.REFUSED),
        (ValueError("a failure"), Answered.UNANSWERED),
        (None, Answered.UNANSWERED),
    ],
)
def test_a_request_is_answered_as_spoken_written_held_refused_or_not_at_all(ended, answered):
    assert answered_as(ended) is answered


@pytest.mark.parametrize(
    ("replacing", "unsent"),
    [(False, (ONE, TWO, THREE)), (True, (TWO, THREE))],
    ids=["a turn told a hold adds", "a turn told none replaces the rest"],
)
def test_the_sentences_a_turn_releases_are_added_to_the_unsent_ones_or_replace_them(replacing, unsent):
    record = SpeechRecord(in_flight=Request(Sentence("Sent.", 100.0, ALLOWED)), unsent=(ONE,))

    released, dropped = sentences_released(record, ("Two.", "Three."), 100.0, ALLOWED, None, None, replacing=replacing)

    assert released.unsent == unsent
    assert dropped == (1 if replacing else 0)
    assert released.in_flight == record.in_flight


@pytest.mark.parametrize(
    ("record", "now", "taken", "expired"),
    [
        pytest.param(SpeechRecord(unsent=(ONE, TWO)), 0.0, ONE, 0, id="the first unsent one goes out"),
        pytest.param(SpeechRecord(unsent=(ONE, TWO)), 100.0, None, 2, id="at its bound a sentence is dropped"),
        pytest.param(SpeechRecord(unsent=(ONE,), in_flight=Request(TWO)), 0.0, None, 0, id="one request is open"),
        pytest.param(SpeechRecord(unsent=(ONE,), held_unread=True), 0.0, None, 0, id="a held answer waits for a read"),
        pytest.param(
            SpeechRecord(unsent=(ONE,), hold=Held("h", "g", (), True, place=NO_PLACE)), 0.0, None, 0, id="a hold stands"
        ),
        pytest.param(
            SpeechRecord(unsent=(ONE,), hold=Held("h", "g", (), True, place=NO_PLACE)),
            100.0,
            None,
            0,
            id="a hold keeps them",
        ),
        pytest.param(SpeechRecord(), 0.0, None, 0, id="nothing unsent"),
    ],
)
def test_the_next_sentence_goes_out_unless_a_request_is_open_or_a_hold_stands_and_those_past_their_bound_drop(
    record, now, taken, expired
):
    after, sentence, dropped = sentence_taken(record, now)

    assert (sentence, dropped) == (taken, expired)
    assert after.in_flight == (record.in_flight if taken is None else Request(taken))


@pytest.mark.parametrize(
    ("answered", "unsent", "held_unread"),
    [
        pytest.param(Answered.SPOKEN, (TWO,), False, id="spoken leaves the unsent ones"),
        pytest.param(Answered.WRITTEN, (TWO,), False, id="written leaves the unsent ones"),
        pytest.param(Answered.UNANSWERED, (TWO,), False, id="unanswered leaves the unsent ones"),
        pytest.param(Answered.HELD, (ONE, TWO), True, id="held goes back first among the unsent"),
        pytest.param(Answered.REFUSED, (), False, id="any other refusal drops the unsent ones"),
    ],
)
def test_the_answer_to_the_open_request_decides_what_stays_unsent(answered, unsent, held_unread):
    record = SpeechRecord(in_flight=Request(ONE), unsent=(TWO,))

    after, _, _ = speech_answered(record, answered)

    assert (after.in_flight, after.unsent, after.held_unread) == (None, unsent, held_unread)
    assert not speech_over(after, ONE.turn)


@pytest.mark.parametrize(
    ("record", "unsent", "cut"),
    [
        pytest.param(
            speech_stopped(SpeechRecord(in_flight=Request(ONE)), DropReason.STOPPED)[0],
            (),
            DropReason.STOPPED,
            id="his stop the app took",
        ),
        pytest.param(
            speech_stopped(SpeechRecord(in_flight=Request(ONE)), DropReason.REPLACED)[0],
            (),
            DropReason.REPLACED,
            id="his answer the app took",
        ),
        pytest.param(
            speech_dropping(speech_stopped(SpeechRecord(in_flight=Request(ONE)), DropReason.STOPPED)[0]),
            (),
            DropReason.STOPPED,
            id="his stop taken before the next one on its way",
        ),
        pytest.param(speech_dropping(SpeechRecord(in_flight=Request(ONE))), (ONE,), None, id="his stop on its way"),
    ],
)
def test_a_request_answered_held_drops_its_sentence_once_the_app_took_his_stop_or_answer(record, unsent, cut):
    """TURNS-212, TURNS-31, TURNS-61."""
    after, request, _ = speech_answered(record, Answered.HELD)

    assert (after.unsent, after.held_unread, request.cut) == (unsent, True, cut)


@pytest.mark.parametrize(
    ("answered", "refusal"),
    [(Answered.TAKEN, SpeakRefusal.TAKEN), (Answered.STOPPED, SpeakRefusal.STOPPED)],
    ids=["taken", "a stopped he did not cause"],
)
def test_a_refusal_that_ends_the_speech_ends_it_for_the_turns_whose_sentences_drop_with_it_and_for_no_later_one(
    answered, refusal
):
    """TURNS-27, TURNS-186."""
    later = replace(TWO, turn=2)

    after, _, unheard = speech_answered(SpeechRecord(in_flight=Request(ONE), unsent=(later,)), answered)

    assert (after.unsent, unheard) == ((), Unheard((later,), refusal))
    assert [speech_over(after, turn) for turn in (ONE.turn, later.turn, 3)] == [refusal, refusal, None]


def test_a_stopped_the_app_answers_to_a_request_his_own_stop_or_answer_cut_leaves_the_unsent_sentences():
    """TURNS-186."""
    cut, _ = speech_stopped(SpeechRecord(in_flight=Request(ONE)), DropReason.STOPPED)
    answered, _, _ = speech_answered(replace(cut, unsent=(TWO,)), Answered.STOPPED)

    assert (answered.in_flight, answered.unsent) == (None, (TWO,))
    assert speech_over(answered, ONE.turn) is None


@pytest.mark.parametrize(
    ("record", "unsaid"),
    [
        (SpeechRecord(), ()),
        (SpeechRecord(in_flight=Request(ONE), unsent=(TWO, THREE)), ("One.", "Two.", "Three.")),
    ],
    ids=["nothing", "the one in flight and the unsent ones"],
)
def test_the_sentences_not_said_yet_are_the_one_in_flight_and_the_unsent_ones_in_order(record, unsaid):
    assert tuple(sentence.text for sentence in speech_unsaid(record)) == unsaid


def test_his_stop_drops_the_unsent_sentences_and_marks_the_request_in_flight_cut_which_runs_to_its_answer():
    stopped, dropped = speech_stopped(SpeechRecord(in_flight=Request(ONE), unsent=(TWO, THREE)), DropReason.STOPPED)

    assert (stopped.unsent, dropped) == ((), 2)
    assert stopped.in_flight == Request(ONE, cut=DropReason.STOPPED)
    assert stopped.in_flight.cut_by_stop(SpeakRefusal.STOPPED)
    assert not stopped.in_flight.cut_by_stop(SpeakRefusal.HELD)
    assert not Request(ONE).cut_by_stop(SpeakRefusal.STOPPED)


@pytest.mark.parametrize("cut_before", [None, DropReason.STOPPED], ids=["uncut request", "request his stop cut"])
def test_a_decision_the_app_took_none_of_leaves_the_request_in_flight_as_cut_as_before_it_was_sent(cut_before):
    """TURNS-186."""
    record = SpeechRecord(in_flight=Request(ONE, cut=cut_before), unsent=(TWO,))

    dropping = speech_dropping(record)
    ended = speech_dropping_ended(dropping)

    assert dropping.in_flight is not None
    assert (dropping.dropping, dropping.in_flight.cut) == (True, DropReason.STOPPED)
    assert (ended.dropping, ended.unsent) == (False, (TWO,))
    assert ended.in_flight is not None
    assert ended.in_flight.cut is cut_before


def test_a_decision_the_app_took_none_of_with_no_request_in_flight_only_lets_the_sender_send_again():
    ended = speech_dropping_ended(speech_dropping(SpeechRecord(unsent=(TWO,))))

    assert ended == SpeechRecord(unsent=(TWO,))


def test_his_continue_gives_the_unsent_sentences_the_bound_of_the_turn_that_decided():
    continued = speech_continued(SpeechRecord(unsent=(ONE, TWO)), 500.0)

    assert continued.unsent == (Sentence("One.", 500.0, ALLOWED), Sentence("Two.", 500.0, ALLOWED))


def test_unsent_sentences_drop_and_are_counted_whatever_else_the_record_holds():
    record = SpeechRecord(in_flight=Request(ONE), unsent=(TWO, THREE))

    dropped, count = unsent_dropped(record)

    assert (dropped, count) == (SpeechRecord(in_flight=Request(ONE)), 2)


def _window(*, interrupted: str | None, speech: tuple[PartialSpeech, ...] | None) -> PlaceWindow:
    talked_over = None if speech is None else TalkedOver(id="talk", playing=True, speech=speech)
    return PlaceWindow(
        generation="g",
        starts_at=1,
        entries=(),
        talked_over=talked_over,
        interrupted=None if interrupted is None else Interrupted(id=interrupted, place=NO_PLACE),
    )


ADA_SAYS = (PartialSpeech(name="Ada", text="wait"),)
ADA_STARTED = (PartialSpeech(name="Ada", text=""),)


@pytest.mark.parametrize(
    ("window", "seen", "stated"),
    [
        (_window(interrupted=None, speech=ADA_SAYS), None, None),
        (
            _window(interrupted="h1", speech=ADA_SAYS),
            None,
            Held("h1", "g", ADA_SAYS, record_gone=False, place=NO_PLACE),
        ),
        (
            _window(interrupted="h1", speech=None),
            Held("h1", "g", ADA_SAYS, record_gone=False, place=NO_PLACE),
            Held("h1", "g", ADA_SAYS, True, place=NO_PLACE),
        ),
        (
            _window(interrupted="h2", speech=None),
            Held("h1", "g", ADA_SAYS, record_gone=False, place=NO_PLACE),
            Held("h2", "g", (), True, place=NO_PLACE),
        ),
    ],
    ids=["not held", "held", "record gone keeps the words of the same hold", "record gone of a new hold has none"],
)
def test_a_window_states_the_hold_with_what_was_said_over_him(window, seen, stated):
    assert hold_stated(window, seen) == stated


@pytest.mark.parametrize(
    ("held", "tellable"),
    [
        (Held("h", "g", ADA_STARTED, record_gone=False, place=NO_PLACE), False),
        (Held("h", "g", ADA_SAYS, record_gone=False, place=NO_PLACE), True),
        (Held("h", "g", ADA_STARTED, record_gone=True, place=NO_PLACE), True),
        (Held("h", "g", (), record_gone=True, place=NO_PLACE), True),
        (Held("h", "g", (PartialSpeech(name="Ada", text="…"),), record_gone=False, place=NO_PLACE), False),
        (Held("h", "g", ADA_SAYS, record_gone=False, wordless=True, place=NO_PLACE), False),
        (Held("h", "g", (), record_gone=True, wordless=True, place=NO_PLACE), False),
    ],
    ids=[
        "a person started and said no words",
        "words",
        "record gone",
        "record gone, no one said anything",
        "an ellipsis is no word",
        "the app ends a wordless hold by itself",
        "the app ends a wordless hold by itself though its record is gone",
    ],
)
def test_a_hold_may_be_told_once_someone_has_said_words_or_the_record_is_gone(held, tellable):
    assert hold_tellable(held) is tellable


@pytest.mark.parametrize(
    ("said", "told", "untold"),
    [
        (ADA_SAYS, ADA_SAYS, ()),
        (ADA_SAYS, (), ADA_SAYS),
        (ADA_STARTED, (), ()),
        (
            (PartialSpeech(name="Ada", text="wait a moment"),),
            ADA_SAYS,
            (PartialSpeech(name="Ada", text="wait a moment"),),
        ),
        ((PartialSpeech(name="Ben", text="no"), *ADA_SAYS), ADA_SAYS, (PartialSpeech(name="Ben", text="no"),)),
    ],
    ids=["told", "not told", "no words yet", "more words", "another person"],
)
def test_the_words_said_over_him_that_were_not_told_are_each_partial_with_words_that_differs_from_the_told(
    said, told, untold
):
    assert untold_words(said, told) == untold


def _held(telling: Telling = Telling.NOT_TOLD) -> Held:
    return Held("h1", "g", ADA_SAYS, record_gone=False, telling=telling, place=NO_PLACE)


def _record_with(held: Held | None, *, decided: frozenset[HoldKey] = frozenset()) -> SpeechRecord:
    return SpeechRecord(hold=held, decided=decided)


def test_the_hold_a_window_states_stands_in_the_record_unless_it_was_decided():
    stating = _window(interrupted="h1", speech=ADA_SAYS)

    assert hold_read(SpeechRecord(), stating, NOW).hold == _held()
    assert hold_read(_record_with(None, decided=frozenset({HoldKey("g", "h1")})), stating, NOW).hold is None
    assert hold_read(_record_with(_held()), _window(interrupted=None, speech=None), NOW).hold is None


def test_a_read_of_the_same_hold_keeps_what_a_turn_was_told_of_it():
    told = hold_told(_record_with(_held()))[0]

    assert hold_read(told, _window(interrupted="h1", speech=ADA_SAYS), NOW).hold == _held(Telling.TELLING)


def test_only_a_hold_that_may_be_told_and_that_no_turn_was_told_is_to_be_told():
    assert hold_untold(_record_with(_held())) == _held()
    assert hold_untold(_record_with(_held(Telling.TELLING))) is None
    assert hold_untold(_record_with(Held("h1", "g", ADA_STARTED, record_gone=False, place=NO_PLACE))) is None
    assert hold_untold(SpeechRecord()) is None


@pytest.mark.parametrize(
    ("decided_ids", "generation", "hold_id", "stands"),
    [
        pytest.param(("h1",), "g", "h1", False, id="the decided hold"),
        pytest.param(("h1",), "g", "h2", True, id="a newer hold"),
        pytest.param(("h2", "h1"), "g", "h2", False, id="a decided hold, an older one decided after it"),
        pytest.param(("h1",), "g2", "h1", True, id="a decided id in a new window generation"),
    ],
)
def test_a_window_read_after_a_decision_holds_him_only_at_a_hold_not_decided(decided_ids, generation, hold_id, stands):
    record = _record_with(_held())
    for each in decided_ids:
        record = hold_decided(record, HoldKey("g", each))
    window = PlaceWindow(
        generation=generation, starts_at=1, entries=(), interrupted=Interrupted(id=hold_id, place=NO_PLACE)
    )

    held = hold_read(record, window, NOW).hold

    assert (None if held is None else held.key) == (HoldKey(generation, hold_id) if stands else None)


def test_a_place_that_left_forgets_the_hold_it_decided():
    decided = _record_with(None, decided=frozenset({HoldKey("g", "h1")}))

    assert hold_forgotten(decided) == SpeechRecord()


def test_a_hold_the_turn_that_was_told_it_did_not_decide_stays_undecided_and_a_decided_one_stands_no_more():
    told = hold_told(_record_with(_held()))[0]

    assert hold_turn_ended(told).hold == _held(Telling.UNDECIDED)
    assert hold_turn_ended(_record_with(_held())).hold == _held()
    assert hold_turn_ended(SpeechRecord()) == SpeechRecord()
    assert hold_decided(told, HoldKey("g", "h1")) == SpeechRecord(hold=None, decided=frozenset({HoldKey("g", "h1")}))


REFUSALS_THAT_DECIDE_NOTHING = {
    "not_interrupted": NotDecided.GONE,
    "stale": NotDecided.STALE,
    "not_active": NotDecided.NOT_ACTIVE,
}


@pytest.mark.parametrize(
    "refusal",
    [*ContinueSpeakingRefusal, *StopSpeakingRefusal, *SpeakRefusal],
    ids=lambda refusal: f"{type(refusal).__name__} {refusal}",
)
def test_a_refusal_of_a_call_that_decides_a_hold_leaves_it_undecided_when_the_app_took_nothing_of_it(refusal):
    """TURNS-53, TURNS-58, TURNS-62, TURNS-213."""
    expected = REFUSALS_THAT_DECIDE_NOTHING.get(refusal.value, HoldEnding.CONTINUED)

    assert hold_ended_as(HoldEnding.CONTINUED, refusal) == expected


def test_a_late_decision_of_an_older_hold_leaves_the_newer_one_standing_and_both_count_as_decided():
    """TURNS-53."""
    older, newer = HoldKey("g", "h0"), HoldKey("g", "h1")

    late = hold_decided(_record_with(_held()), older)

    assert (late.hold, late.decided) == (_held(), {older})
    assert hold_decided(hold_decided(late, newer), older).decided == {older, newer}


def test_the_end_of_the_sender_drops_the_unsent_sentences_and_keeps_the_hold():
    ended, dropped = speech_ended(SpeechRecord(in_flight=Request(ONE), unsent=(TWO,), hold=_held(), held_unread=True))

    assert (ended, dropped) == (SpeechRecord(hold=_held()), 1)


def test_his_short_line_gives_the_unsent_ones_the_deciding_bound_and_the_stopped_request_goes_back_first():
    """TURNS-186."""
    said = speech_line_said(SpeechRecord(in_flight=Request(ONE), unsent=(TWO,)), 500.0)

    assert said.unsent == (Sentence("Two.", 500.0, ALLOWED),)
    assert said.in_flight.cut_by_stop(SpeakRefusal.STOPPED)

    stopped, _, _ = speech_answered(said, Answered.STOPPED)

    assert stopped.unsent == (Sentence("One.", 500.0, ALLOWED), Sentence("Two.", 500.0, ALLOWED))
    assert stopped.in_flight is None
    assert speech_over(stopped, ONE.turn) is None


def test_his_short_line_with_no_request_in_flight_only_gives_the_unsent_sentences_the_deciding_bound():
    assert speech_line_said(SpeechRecord(unsent=(ONE,)), 500.0) == SpeechRecord(
        unsent=(Sentence("One.", 500.0, ALLOWED),)
    )


def test_a_partial_of_an_ellipsis_is_no_word_that_he_was_not_told():
    assert untold_words((PartialSpeech(name="Ada", text="…"), *ADA_SAYS), ()) == ADA_SAYS


def test_a_hold_that_went_on_by_itself_gives_what_waited_its_bound_again_and_is_told_once():
    window = _window(interrupted=None, speech=None).model_copy(update={"went_on": WentOn(id="h1")})
    waiting = SpeechRecord(in_flight=Request(Sentence("Sent.", 5.0, ALLOWED)), unsent=(Sentence("One.", 5.0, 10.0),))

    read = hold_read(waiting, window, NOW)

    assert read.unsent == (Sentence("One.", NOW + 10.0, 10.0),)
    assert read.in_flight == Request(Sentence("Sent.", NOW + ALLOWED, ALLOWED))
    assert went_on_untold(read)
    told = went_on_marked_told(read)
    assert not went_on_untold(told)
    assert hold_read(told, window, NOW + 1).unsent == read.unsent
    assert not went_on_untold(hold_read(told, window, NOW + 1))
