"""Which of his places has a turn due and in which order they are claimed, when his next turn may start, when a running
turn gives way to a spoken one, which place owes him one more turn once it is free, when a quiet gives him a moment of
his own and where, and what a pod that takes him over keeps of his turns; with no process, network or clock.

It imports ``entries``, ``decision`` and ``present`` and is imported by none of them: ``entries`` <- ``recall`` <-
``decision`` <- ``present`` <- ``due``.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Final

from personas.decision import AppPlace, Checkpoint, Joined, active_view_places, active_window_places
from personas.entries import (
    KeptCheckpoint,
    KeptDue,
    KeptLine,
    KeptTurns,
    Lines,
    Quiet,
    Reading,
    Visit,
    stamp_of,
)
from personas.present import spoke_since

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence, Set
    from datetime import datetime

    from agents.member import PlaceEntry, Standing

    from personas.entries import Entry, History, Occasion, Owed, Stamp


class WaitReason(StrEnum):
    """What first stood directly in front of a due place once its wait began: a due place that goes before it, else
    his running turn at the place's app or at another, else a pause of his turns; nothing when its turn could start at
    once. The time the place's app is parked counts into the wait and names no reason."""

    NONE = "none"
    OLDER_DUE = "older_due"
    TURN_HERE = "turn_here"
    TURN_ELSEWHERE = "turn_elsewhere"
    PAUSED = "paused"


@dataclass(frozen=True)
class Due[Woken: Occasion]:
    """What a due place's turn, or a moment, is for, ``since``, the earliest moment the place was due that the turn
    answers, on the clock's monotonic scale, and what first kept it waiting; a turn due again after one with no answer
    is due from the end of its pause, and a moment from the end of its wait. ``after_failure`` says a turn of it failed
    on a request to its app, so it is not due again should a later one fail so too; a pod that takes him over does not
    know."""

    occasion: Woken
    since: float
    waited_on: WaitReason = WaitReason.NONE
    after_failure: bool = False


type ClaimedDue = Due[Owed] | Due[Quiet]
"""What the running turn was claimed for: a due place's, which can be owed again, or a moment's."""

type Spoken = Callable[[AppPlace, Due[Owed]], bool]
"""Whether the turn of a due place would be spoken."""


@dataclass(frozen=True)
class Turns:
    """The place of the one turn of an agent that runs, if one does, which places have a turn due, in the order they
    became due, with what the turn is for, and until when, on the clock's monotonic scale, no turn of his may start.

    A written place gives way to a spoken place at most once until its turn has run to its end: ``gave_way`` holds the
    places that were passed over for a spoken place and ``cut`` those whose turn was cut for one that is not claimed
    yet; both stop a turn at the place from being cut.

    ``parked`` holds the apps whose loop waits to retry: their due places stay due, but no turn starts at them and
    they stand in front of no other place.
    """

    running: AppPlace | None = None
    due: Mapping[AppPlace, Due[Owed]] = field(default_factory=dict[AppPlace, "Due[Owed]"])
    not_before: float = 0.0
    gave_way: frozenset[AppPlace] = frozenset()
    cut: frozenset[AppPlace] = frozenset()
    parked: frozenset[str] = frozenset()


def _joined(held: Owed | None, occasion: Owed) -> Owed:
    """Lines of one generation join in the trace of the newer ones; any other occasion replaces what was held."""
    if isinstance(held, Lines) and isinstance(occasion, Lines) and held.generation == occasion.generation:
        newer = max(held, occasion, key=lambda lines: max(lines.seqs, default=0))
        return Lines(held.generation, held.seqs | occasion.seqs, held.missed or occasion.missed, newer.traceparent)
    return occasion


def with_due(turns: Turns, at: AppPlace, occasion: Owed, since: float) -> Turns:
    """A turn due at ``at`` for ``occasion`` from ``since``: a place already due keeps its position and its earliest
    ``since``, lines of one generation join, and lines of another generation or a newer view revision replace what
    was due."""
    held = turns.due.get(at)
    due = (
        Due(occasion, since)
        if held is None
        else replace(held, occasion=_joined(held.occasion, occasion), since=min(held.since, since))
    )
    return Turns(turns.running, {**turns.due, at: due}, turns.not_before, turns.gave_way, turns.cut, turns.parked)


def no_lines(generation: str) -> Lines:
    """What a hold or a place that fell free makes a place due for: lines of the window's generation with none."""
    return Lines(generation, frozenset(), missed=False)


def due_without_a_line(turns: Turns, at: AppPlace, generation: str, since: float) -> Turns:
    """A hold that may be told stands at ``at``, or a turn is owed there and the place is free: it is due from ``since``
    for lines of the window's generation with none, unless it is due already, when the turn it has is that one."""
    if at in turns.due:
        return turns
    return with_due(turns, at, no_lines(generation), since)


@dataclass(frozen=True)
class LineTurn:
    """The newest turn a line gave at a place: its number among his claimed turns, the window's generation it answered,
    and whether another agent had the place when it spoke, which owes him one more turn there once the place is free."""

    number: int
    generation: str
    refused: bool = False


type LineTurns = Mapping[AppPlace, LineTurn]
"""The newest turn a line gave at each place, until a read states the place free for what it is owed."""


def turn_began(line_turns: LineTurns, at: AppPlace, occasion: Occasion, number: int) -> LineTurns:
    """The line turns once turn ``number`` was claimed at ``at``; one that no line gave changes nothing."""
    if not isinstance(occasion, Lines) or not occasion.seqs:
        return line_turns
    return {**line_turns, at: LineTurn(number, occasion.generation)}


def turns_refused(line_turns: LineTurns, at: AppPlace, numbers: Set[int]) -> LineTurns:
    """The line turns once the app refused a sentence as taken: ``numbers`` are the turns of that sentence and of those
    dropped with it."""
    turn = line_turns.get(at)
    return line_turns if turn is None or turn.number not in numbers else {**line_turns, at: replace(turn, refused=True)}


def owed_once_free(line_turns: LineTurns, at: AppPlace) -> bool:
    """Whether he is owed one more turn at ``at`` once the place is free."""
    turn = line_turns.get(at)
    return turn is not None and turn.refused


def read_free(line_turns: LineTurns, at: AppPlace, generation: str) -> tuple[LineTurns, bool]:
    """The line turns once a read stated ``at`` free, which spends what is owed there, and whether that gives him a
    turn: only in a window of the ``generation`` the refused turn answered."""
    rest = {each: turn for each, turn in line_turns.items() if each != at}
    return rest, owed_once_free(line_turns, at) and line_turns[at].generation == generation


def _owed_again(turns: Turns, at: AppPlace, occasion: Occasion) -> Owed | None:
    """What a turn at ``at`` for ``occasion`` that ended before its answer leaves its place due for again: what it was
    for, joined with what made the place due meanwhile. None for a moment, which is never owed, and none for lines
    with none: the read after decides a hold, and a place that fell free gives its turn once."""
    if isinstance(occasion, Quiet):
        return None
    held = turns.due.get(at)
    joined = occasion if held is None else _joined(occasion, held.occasion)
    return None if isinstance(joined, Lines) and not joined.seqs else joined


def due_again(turns: Turns, at: AppPlace, occasion: Occasion, since: float, *, after_failure: bool) -> Turns:
    """A turn due again at ``at`` for ``occasion`` from ``since``, the end of the pause the turn left, which a turn
    ended without an answer: a place due meanwhile keeps what is newer, except that lines of the same generation join;
    any other place goes to the back of the order. A place due without a line brings no turn again, and
    neither does a moment. ``after_failure`` is what the ended turn was claimed with, and stays with what it was for."""
    if isinstance(occasion, Quiet) or _owed_again(turns, at, occasion) is None:
        return turns
    held = turns.due.get(at)
    if held is None or (
        isinstance(held.occasion, Lines)
        and isinstance(occasion, Lines)
        and held.occasion.generation == occasion.generation
    ):
        turns = with_due(turns, at, occasion, since)
    elif held.occasion != occasion:
        return turns
    if not after_failure:
        return turns
    due = {**turns.due, at: replace(turns.due[at], after_failure=True)}
    return Turns(turns.running, due, turns.not_before, turns.gave_way, turns.cut, turns.parked)


def without_due(turns: Turns, leaving: Callable[[AppPlace], bool]) -> Turns:
    """The turns without the due places for which ``leaving`` holds."""
    gone = frozenset(at for at in turns.due if leaving(at))
    due = {at: held for at, held in turns.due.items() if at not in gone}
    return Turns(turns.running, due, turns.not_before, turns.gave_way - gone, turns.cut - gone, turns.parked)


def parked_at(turns: Turns, app: str, *, parked: bool) -> Turns:
    """The turns once the loop of ``app`` parked, or has read its app again."""
    apps = turns.parked | {app} if parked else turns.parked - {app}
    return Turns(turns.running, turns.due, turns.not_before, turns.gave_way, turns.cut, apps)


def _claimable(turns: Turns) -> dict[AppPlace, Due[Owed]]:
    """The due places a turn may start at, in the order they became due: not those of a parked app."""
    return {at: due for at, due in turns.due.items() if at.app not in turns.parked}


def _claim_order(turns: Turns, spoken: Spoken) -> list[AppPlace]:
    """The claimable places in the order they are claimed: a written place that gave way before the spoken places, those
    in the order they became due, then the written places, a place cut for a spoken one among them; within each kind
    the place that became due first goes first."""

    def rank(at: AppPlace) -> int:
        if at in turns.cut:
            return 2
        if at in turns.gave_way:
            return 0
        return 1 if spoken(at, turns.due[at]) else 2

    return sorted(_claimable(turns), key=rank)


def _in_front(turns: Turns, at: AppPlace, now: float, spoken: Spoken) -> WaitReason:
    """What stands directly in front of the claimable place ``at`` at ``now``."""
    if _claim_order(turns, spoken)[0] != at:
        return WaitReason.OLDER_DUE
    if turns.running is not None:
        return WaitReason.TURN_HERE if turns.running.app == at.app else WaitReason.TURN_ELSEWHERE
    if now < turns.not_before:
        return WaitReason.PAUSED
    return WaitReason.NONE


def waited(turns: Turns, now: float, spoken: Spoken) -> Turns:
    """The turns once each claimable place whose wait has begun by ``now`` and that nothing kept waiting yet names what
    stands in front of it now; a place keeps the first reason it named."""
    claimable = _claimable(turns)
    due = {
        at: replace(held, waited_on=_in_front(turns, at, now, spoken))
        if at in claimable and held.waited_on is WaitReason.NONE and held.since <= now
        else held
        for at, held in turns.due.items()
    }
    return Turns(turns.running, due, turns.not_before, turns.gave_way, turns.cut, turns.parked)


def _first_in(turns: Turns, app: str, spoken: Spoken) -> tuple[AppPlace, Due[Owed]] | None:
    """The place that is claimed first and what its turn is for, when that place is in ``app``."""
    order = _claim_order(turns, spoken)
    if not order or order[0].app != app:
        return None
    return order[0], turns.due[order[0]]


def claimed(turns: Turns, app: str, now: float, spoken: Spoken) -> tuple[Turns, AppPlace, Due[Owed]] | None:
    """The turns after a turn starts at the place that is claimed first, with that place and what the turn is for and
    since when; none while a turn runs, while a pause holds his turns at ``now``, or when that place is not in ``app``.
    A spoken place claimed passes over the written places that became due before it."""
    first = _first_in(turns, app, spoken)
    if first is None or _in_front(turns, first[0], now, spoken) is not WaitReason.NONE:
        return None
    at, due = first
    passed = frozenset[AppPlace]()
    if spoken(at, due):
        order = list(_claimable(turns))
        passed = frozenset(each for each in order[: order.index(at)] if not spoken(each, turns.due[each]))
    rest = {each: held for each, held in turns.due.items() if each != at}
    after = Turns(at, rest, turns.not_before, turns.gave_way | passed, turns.cut - passed, turns.parked)
    return after, at, due


def paused_for(turns: Turns, now: float, seconds: float) -> Turns:
    """The turns while no turn of his may start for ``seconds`` from ``now``."""
    return Turns(turns.running, turns.due, now + seconds, turns.gave_way, turns.cut, turns.parked)


def pause_left(turns: Turns, app: str, now: float, spoken: Spoken) -> float:
    """The seconds a pause still holds the turn of the place that is claimed first, when it is in ``app``; zero when
    that turn waits for something else or for nothing."""
    first = _first_in(turns, app, spoken)
    waits_for_pause = first is not None and _in_front(turns, first[0], now, spoken) is WaitReason.PAUSED
    return turns.not_before - now if waits_for_pause else 0.0


def released(turns: Turns) -> Turns:
    """The turns once the running turn ended; what is due stays. A place whose turn ran to its end has not given way
    any more."""
    gone = frozenset[AppPlace]() if turns.running is None else frozenset({turns.running})
    return Turns(None, turns.due, turns.not_before, turns.gave_way - gone, turns.cut - gone, turns.parked)


@dataclass(frozen=True)
class Claim:
    """The running turn's place, what it was due for, whether the turn is spoken, and how many entries his history had
    taken when it was claimed."""

    at: AppPlace
    due: ClaimedDue
    mark: int
    aloud: bool


def yields_to_spoken(turns: Turns, claim: Claim, spoken: Spoken) -> bool:
    """Whether the running turn ends at its next safe point for a spoken place that is due: it is written, it has not
    given way to a spoken place since it started to run to its end, and a place whose turn would be spoken is due."""
    return (
        not claim.aloud
        and claim.at not in turns.gave_way
        and claim.at not in turns.cut
        and any(spoken(at, due) for at, due in _claimable(turns).items())
    )


def _due_again_first(turns: Turns, claim: Claim, occasion: Owed, *, failed: bool) -> dict[AppPlace, Due[Owed]]:
    """The due places with the claimed turn's place first again for ``occasion``, since it first became due."""
    rest = {at: due for at, due in turns.due.items() if at != claim.at}
    after_failure = failed or claim.due.after_failure
    return {claim.at: Due(occasion, claim.due.since, claim.due.waited_on, after_failure), **rest}


def cut_unanswered(turns: Turns, claim: Claim, history: History, *, sending: bool, failed: bool) -> Turns:
    """The turns once the claimed turn ended before its answer and not for its place: his stop or the end of its loop's
    session cut it, or, ``failed``, it failed on a request to its app that his loop renews its token or backs off for.
    One that spoke or acted leaves nothing due, since a line said twice is worse than one left unanswered; ``sending``
    says a sentence of it is on its way, which counts as spoken. One that did not leaves its place due again first, for
    what it was due for joined with what made it due meanwhile, so it is answered once; a place due without a line
    is not, and neither is a moment's. A place is due again for a failure only once, so an app that keeps
    failing does not take turn after turn for one line."""
    again = _owed_again(turns, claim.at, claim.due.occasion)
    failed_twice = failed and claim.due.after_failure
    if failed_twice or sending or again is None or spoke_since(history, claim.mark):
        return turns
    due = _due_again_first(turns, claim, again, failed=failed)
    return Turns(turns.running, due, turns.not_before, turns.gave_way, turns.cut, turns.parked)


def cut_for_spoken(turns: Turns, claim: Claim) -> Turns:
    """The turns once the claimed written turn ended at a safe point for a spoken place. The turn is no running turn
    any more and its place is due again first, for what it was due for joined with what arrived meanwhile, since it
    first became due; a place due without a line is not, and neither is a moment's. The place is
    behind the spoken places until one is claimed."""
    again = _owed_again(turns, claim.at, claim.due.occasion)
    if again is None:
        return Turns(None, turns.due, turns.not_before, turns.gave_way, turns.cut, turns.parked)
    due = _due_again_first(turns, claim, again, failed=False)
    return Turns(None, due, turns.not_before, turns.gave_way, turns.cut | {claim.at}, turns.parked)


def left_standing(app: str, standings: tuple[Standing, ...]) -> Callable[[AppPlace], bool]:
    """Whether a due place is one of ``app`` that is no active window place any more; a view place is one."""
    active = {AppPlace(app, place) for place in active_window_places(standings)}
    return lambda at: at.app == app and at not in active


@dataclass(frozen=True)
class Heard:
    """When he last heard someone at a place he holds, when a person, and whether it is a talking place, a window place
    that serves no view; both times are on the clock's monotonic scale, and the first read of a place counts as both.
    A line the app names no one for counts as a person's."""

    someone_at: float
    person_at: float
    talking: bool


@dataclass(frozen=True)
class KeptQuiet:
    """When the lines his history kept of one stay last let him hear someone, and a person, on the clock's monotonic
    scale; no person where every such line is an agent's."""

    someone_at: float
    person_at: float | None


@dataclass(frozen=True)
class Silence:
    """What a moment of his own is judged by: each window place he holds that his loops have read, which of them hold a
    view that waits for him, since when, on the clock's monotonic scale, a moment is his to take, and what his kept
    history says of the stays no loop has read yet. It lives in memory alone."""

    heard: Mapping[AppPlace, Heard] = field(default_factory=dict[AppPlace, Heard])
    waiting: frozenset[AppPlace] = frozenset()
    moment_since: float | None = None
    kept: Mapping[Visit, KeptQuiet] = field(default_factory=dict[Visit, KeptQuiet])


NO_SILENCE: Final = Silence()
"""The silence of an agent whose history holds no line of anyone else."""


def _lets_him_hear(*, own: bool, stamp: Stamp) -> tuple[bool, bool]:
    """Whether a line lets him hear someone, which one of his own does not, and whether a person, which one an agent is
    named for does not either."""
    return not own, not own and not stamp.made_by_an_agent()


def resumed_silence(entries: Sequence[Entry], now: float, wall: datetime) -> Silence:
    """The silence a pod resumes him with at ``now`` and ``wall``, from the lines not his own his history holds in the
    order they came."""
    kept: dict[Visit, KeptQuiet] = {}
    for line in entries:
        if not isinstance(line, KeptLine):
            continue
        someone, person = _lets_him_hear(own=line.own, stamp=line.stamp)
        if not someone:
            continue
        at = now - max(0.0, (wall - line.first_read_at).total_seconds())
        held = kept.get(line.visit)
        person_at = None if held is None else held.person_at
        kept[line.visit] = KeptQuiet(at, at if person else person_at)
    return Silence(kept=kept)


def _place_of(visit: Visit) -> AppPlace:
    return AppPlace(visit.app, visit.place)


def read_in_silence(
    silence: Silence, visit: Visit, new: Sequence[PlaceEntry], now: float, *, talking: bool
) -> tuple[Silence, bool]:
    """The silence once the window of ``visit`` was read with the ``new`` lines, and whether the wait starts anew: any
    new line does, his own included, and so does the first read of a place he began to hold. Only a line not his own is
    when he last heard someone there, and only one no agent is named for when he last heard a person; the first read
    counts as both, except that it takes them from his kept history where the stay goes on."""
    at = _place_of(visit)
    held = silence.heard.get(at)
    lets = tuple(_lets_him_hear(own=line.own, stamp=stamp_of(line)) for line in new)
    someone = any(someone for someone, _ in lets)
    person = any(person for _, person in lets)
    if held is None:
        before = silence.kept.get(visit)
        someone_at = now if before is None else before.someone_at
        person_at = now if before is None or before.person_at is None else before.person_at
    else:
        someone_at, person_at = held.someone_at, held.person_at
    heard = {**silence.heard, at: Heard(now if someone else someone_at, now if person else person_at, talking)}
    kept = {each: quiet for each, quiet in silence.kept.items() if _place_of(each) != at}
    anew = bool(new) or held is None or held.talking != talking
    return Silence(heard, silence.waiting, silence.moment_since, kept), anew


def view_in_silence(silence: Silence, at: AppPlace, *, waits: bool) -> Silence:
    """The silence once the view of ``at`` was read, which waits for him or does not."""
    waiting = silence.waiting | {at} if waits else silence.waiting - {at}
    return Silence(silence.heard, waiting, silence.moment_since, silence.kept)


def sync_waiting_views(silence: Silence, app: str, standings: tuple[Standing, ...]) -> Silence:
    """The silence after a standing read of ``app``: a place that is no active view place any more has its view read
    no more, so none waits for him there."""
    active = {AppPlace(app, place) for place in active_view_places(standings)}
    waiting = frozenset(at for at in silence.waiting if at.app != app or at in active)
    return Silence(silence.heard, waiting, silence.moment_since, silence.kept)


def _holds_a_talking_place(silence: Silence) -> bool:
    return any(each.talking for each in silence.heard.values())


def left_silence(silence: Silence, leaving: Callable[[AppPlace], bool]) -> tuple[Silence, bool]:
    """The silence without what was heard at the places for which ``leaving`` holds: held again, such a place is read
    for the first time again. And whether his last talking place left with them, which ends the wait."""
    heard = {at: each for at, each in silence.heard.items() if not leaving(at)}
    kept = {visit: quiet for visit, quiet in silence.kept.items() if not leaving(_place_of(visit))}
    left = Silence(heard, silence.waiting, silence.moment_since, kept)
    return left, _holds_a_talking_place(silence) and not _holds_a_talking_place(left)


def quiet_for(silence: Silence, now: float) -> float | None:
    """The seconds at ``now`` since he last heard someone at any place he holds, a parked app's included, which is what
    a moment tells him; none while he holds no talking place."""
    if not _holds_a_talking_place(silence):
        return None
    return now - max(each.someone_at for each in silence.heard.values())


def thinning_quiet_for(silence: Silence, now: float) -> float | None:
    """The seconds at ``now`` since he last heard a person at any place he holds, a parked app's included, which thins
    his moments out; none while he holds no talking place, when no wait runs."""
    if not _holds_a_talking_place(silence):
        return None
    return now - max(each.person_at for each in silence.heard.values())


def wait_length(number: float, quiet: float, unit: float) -> float:
    """How long a wait for a moment lasts: between half and one and a half times his ``number`` as ``unit``, drawn
    evenly from [0, 1), says; once the thinning ``quiet`` so far is longer than his number it takes the number's
    place, so each further moment of one quiet comes later."""
    return max(number, quiet) * (0.5 + unit)


def moment_place(turns: Turns, silence: Silence, unsaid: frozenset[AppPlace], now: float) -> AppPlace | None:
    """Where a moment may start at ``now``: the talking place, at an app that is not parked, where he last heard
    someone. None while a turn of his runs or a pause holds his turns, and while a turn is due, a view waits for him,
    or a place he holds is among ``unsaid``, where a hold stands or a sentence of his is not said yet, each at an app
    that is not parked."""
    in_the_way = turns.due.keys() | silence.waiting | (unsaid & silence.heard.keys())
    if turns.running is not None or now < turns.not_before or any(at.app not in turns.parked for at in in_the_way):
        return None
    talking = {at: each.someone_at for at, each in silence.heard.items() if each.talking and at.app not in turns.parked}
    return max(talking, key=talking.__getitem__, default=None)


def moment_offered(silence: Silence, turns: Turns, unsaid: frozenset[AppPlace], now: float) -> Silence:
    """The silence once a wait ended at ``now``: a moment is his to take from then when one may start, else none is."""
    may_start = moment_place(turns, silence, unsaid, now) is not None
    return Silence(silence.heard, silence.waiting, now if may_start else None, silence.kept)


def claimed_moment(
    turns: Turns, silence: Silence, unsaid: frozenset[AppPlace], app: str, now: float
) -> tuple[Turns, AppPlace, Due[Quiet]] | None:
    """The turns after his moment starts as a turn at ``app``, with its place and the quiet counted at ``now``; none
    when no moment is his to take, one may not start any more, or its place is not in ``app``."""
    at = moment_place(turns, silence, unsaid, now)
    quiet = quiet_for(silence, now)
    if silence.moment_since is None or at is None or quiet is None or at.app != app:
        return None
    running = Turns(at, turns.due, turns.not_before, turns.gave_way, turns.cut, turns.parked)
    return running, at, Due(Quiet(int(quiet)), silence.moment_since)


@dataclass(frozen=True)
class TurnState:
    """What a pod that takes him over needs of his turns: the turns, where reading each of his window places stands,
    and how many of his turns in a row ended without an answer."""

    turns: Turns = field(default_factory=Turns)
    checkpoints: Mapping[AppPlace, Checkpoint] = field(default_factory=dict[AppPlace, Checkpoint])
    unanswered: int = 0


NO_TURNS: Final = TurnState()
"""The turns of an agent no pod served before: none due, no checkpoint, no pause."""


def pause_deadline(not_before: float, now: float, wall: datetime) -> datetime | None:
    """The wall time at which a pause that holds his turns until ``not_before`` ends, read at ``now`` on the same
    monotonic scale and at ``wall``; none once it is over."""
    return wall + timedelta(seconds=not_before - now) if not_before > now else None


def kept_turns(state: TurnState, paused_until: datetime | None) -> KeptTurns:
    """His turns as the store keeps them. A running turn is not kept, so a pod that takes him over never answers what
    it was answering again; a place whose window was said before or while its sponsor was away keeps no checkpoint,
    since it resumes as such."""
    checkpoints = tuple(
        KeptCheckpoint(at.app, at.place, None if isinstance(checkpoint, Joined) else checkpoint)
        for at, checkpoint in state.checkpoints.items()
        if isinstance(checkpoint, Joined | Reading)
    )
    due = tuple(KeptDue(at.app, at.place, held.occasion) for at, held in state.turns.due.items())
    return KeptTurns(checkpoints, due, state.unanswered, paused_until)


def resumed_turns(kept: KeptTurns, now: float, wall: datetime) -> TurnState:
    """The turns a pod resumes him with at ``now`` and ``wall``: each kept due place due from ``now``, in the kept
    order, and the kept pause holding his turns for what is left of it."""
    left = 0.0 if kept.paused_until is None else max(0.0, (kept.paused_until - wall).total_seconds())
    due = {AppPlace(held.app, held.place): Due(held.occasion, now) for held in kept.due}
    checkpoints: dict[AppPlace, Checkpoint] = {
        AppPlace(held.app, held.place): Joined() if held.reading is None else held.reading for held in kept.checkpoints
    }
    return TurnState(Turns(due=due, not_before=now + left), checkpoints, kept.unanswered)
