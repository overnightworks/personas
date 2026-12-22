"""How a request of his ends in the record: the app's answer, or the code that left it unanswered; with no process,
network or clock.

Within the pure chain it imports ``entries`` and ``speech`` and is imported by ``decision``: ``speech`` <- ``outcomes``
<- ``decision``.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Final

from agents.backend import TurnStopped
from agents.floor import HoldEnding
from agents.member import SpeakAnswer, SpeakRefusal
from agents.member_outcomes import CallFailure
from agents.turn import FailureCode

from personas.entries import ActOutcome, Answered, HoldAnswer, NotDecided, SpeechOutcome, Unanswered
from personas.failures import failure_code
from personas.speech import hold_ended_as

if TYPE_CHECKING:
    from agents.tools import ToolOutcome

TURN_CANCELLED_CODE: Final = "cancelled"
"""The code of an act whose call was cut while it was in flight, by a cancellation of its turn or by the turn's
deadline."""


def unanswered_by(ended: asyncio.CancelledError | CallFailure, *, cancelling: bool) -> Unanswered:
    """What a request that ended without an answer leaves in the record: the cancelled code where a cancel cut it in
    flight, or where it ended while cancelling (a cancellation can come out of a request as a failure), else the code
    of its failure."""
    if cancelling or isinstance(ended, asyncio.CancelledError):
        return Unanswered(TURN_CANCELLED_CODE)
    return Unanswered(failure_code(ended))


def hold_answer(
    ended: HoldEnding | NotDecided | CallFailure, *, cancelling: bool
) -> HoldAnswer | NotDecided | Unanswered:
    """What the app answered his decision of a hold, from how the hold ended: the code of a request that failed, else
    decided or why the app took no decision."""
    if isinstance(ended, CallFailure):
        return unanswered_by(ended, cancelling=cancelling)
    return ended if isinstance(ended, NotDecided) else HoldAnswer.DECIDED


def line_answer(
    answered: SpeakAnswer | SpeakRefusal | CallFailure, *, cancelling: bool
) -> HoldAnswer | NotDecided | Unanswered:
    """What the app answered the short line of his ``continue_speaking``: the line said, or the reason it took none, a
    refusal that leaves the hold undecided included."""
    if isinstance(answered, SpeakAnswer):
        return HoldAnswer.DECIDED
    if isinstance(answered, SpeakRefusal):
        ended = hold_ended_as(HoldEnding.SAID_THEN_CONTINUED, answered)
        return HoldAnswer.REFUSED if isinstance(ended, HoldEnding) else ended
    return unanswered_by(answered, cancelling=cancelling)


def _unanswered(ended: BaseException, *, cancelling: bool) -> Unanswered | None:
    """The outcome of a request that ended without an answer. A cancellation, or any ending while cancelling, is a
    request cut in flight; a failure is told by its code, and any other error is a defect, which records nothing."""
    if isinstance(ended, asyncio.CancelledError | CallFailure):
        return unanswered_by(ended, cancelling=cancelling)
    return Unanswered(TURN_CANCELLED_CODE) if cancelling else None


def act_outcome(ended: ToolOutcome | BaseException, *, cancelling: bool) -> ActOutcome | None:
    """The outcome of a relayed call from how its request ended and whether the turn's task is being cancelled.

    An answer is an answer even while a cancel is pending.
    """
    if not isinstance(ended, BaseException):
        return Answered(ended.content, ended.is_error, image_shown=ended.image is not None)
    return _unanswered(ended, cancelling=cancelling)


def sent_speech_outcome(
    ended: SpeakAnswer | SpeakRefusal | CallFailure | asyncio.CancelledError,
) -> SpeechOutcome:
    """The outcome of a sentence sent to ``speak`` that ended as its caller saw: the app's answer, else its failure or
    the cancel that cut it."""
    return ended if isinstance(ended, SpeakAnswer | SpeakRefusal) else unanswered_by(ended, cancelling=False)


def speech_outcome(ended: SpeakAnswer | SpeakRefusal | BaseException, *, cancelling: bool) -> SpeechOutcome | None:
    """The outcome of a sentence sent to ``speak`` from how its request ended and whether the turn's task is being
    cancelled. The app's answer, a refusal included, is an answer even while a cancel is pending; a request given up
    at the turn's deadline is unanswered with that code."""
    if isinstance(ended, SpeakAnswer | SpeakRefusal):
        return ended
    if not cancelling and isinstance(ended, TurnStopped) and ended.code is FailureCode.LIMIT_EXCEEDED:
        return Unanswered(ended.code.value)
    return _unanswered(ended, cancelling=cancelling)
