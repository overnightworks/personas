"""One agent's mind: the present his requests hold, which is the history of the lines he took in, the views he read and
the calls relayed for him at any of his apps with the turns that were told of it, the apps where he holds an active
place, where reading each of his window places stands, the one turn he takes at a time, with the places that have
one due, and the quiet a moment of his own is judged by. His loops and turns feed it and every
turn reads it."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from typing import TYPE_CHECKING

from personas.circles import his_party, narrowed, own_stamp
from personas.decision import (
    AppPlace,
    backoff_delay,
    budget_pause,
    held_apps,
    refusal_retry_at,
    speaks_aloud,
    sync_checkpoints,
)
from personas.due import (
    NO_SILENCE,
    NO_TURNS,
    Claim,
    Silence,
    TurnState,
    claimed,
    claimed_moment,
    cut_for_spoken,
    cut_unanswered,
    due_again,
    due_without_a_line,
    left_silence,
    moment_offered,
    owed_once_free,
    parked_at,
    pause_left,
    paused_for,
    read_free,
    read_in_silence,
    released,
    sync_waiting_views,
    thinning_quiet_for,
    turn_began,
    turns_refused,
    view_in_silence,
    waited,
    with_due,
    without_due,
    yields_to_spoken,
)
from personas.entries import Reading, SaidAloud, SkillRead, ToolsLoaded
from personas.failures import known
from personas.present import (
    EMPTY_PRESENT,
    aged_out,
    answered_into,
    appended_by,
    first_in_period,
    round_call_id,
    taken_into,
)
from personas.speech import (
    NO_SPEECH,
    UNTRACED,
    Answered,
    DropReason,
    Held,
    HoldKey,
    Request,
    Sentence,
    SpeechRecord,
    Unheard,
    answerable_lines,
    hold_decided,
    hold_forgotten,
    hold_read,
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
    talk_told,
    unsent_dropped,
    went_on_marked_told,
    went_on_untold,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence
    from datetime import datetime

    from agents.member import PartialSpeech, Parties, Party, PlaceEntry, PlaceRef, PlaceWindow, Standing
    from agents.turn import Principal

    from personas.decision import Checkpoint
    from personas.due import ClaimedDue, Due, LineTurns
    from personas.entries import DerivedFrom, Entry, History, Occasion, Owed, Stamp, TurnRecord, UntoldEntry, Visit
    from personas.present import Present
    from personas.speech import TurnTrace


class Mind:
    """Holds one agent's present and turns in memory while this pod serves him, from the present and turns his kept
    history resumed as; the rules that bound the history and move the turns are ``decision``'s. Each method but
    ``until_written`` is synchronous, so a loop changes it between its awaits."""

    def __init__(
        self,
        history_bytes: int,
        history_keep_bytes: int,
        budget_pause_cap_seconds: float,
        present: Present = EMPTY_PRESENT,
        resumed: TurnState = NO_TURNS,
        *,
        silence: Silence = NO_SILENCE,
        keeping_record: bool = False,
    ) -> None:
        self._history_bytes = history_bytes
        self._history_keep_bytes = history_keep_bytes
        self._budget_pause_cap_seconds = budget_pause_cap_seconds
        self._unanswered_turns = resumed.unanswered
        self._present = present
        self._keeping_record = keeping_record
        self._unrecorded_first = present.history.taken
        self._unrecorded: tuple[Entry, ...] = ()
        self._untold_first = 0
        self._untold: tuple[UntoldEntry, ...] = ()
        self._changed = asyncio.Event()
        self._changes = 0
        self._written_changes = 0
        self._next_write = asyncio.Event()
        self._turns = resumed.turns
        self._claim: Claim | None = None
        self._claims = 0
        self._line_turns: LineTurns = {}
        self._stopping = False
        self._cut_wanted = asyncio.Event()
        self._voice_apps = frozenset[str]()
        self._checkpoints = resumed.checkpoints
        self._him: Party | None = None
        self._served: dict[AppPlace, tuple[str, Parties | None]] = {}
        self._placed = frozenset[str]()
        self._active: dict[str, frozenset[PlaceRef]] = {}
        self._claimed: dict[str, frozenset[PlaceRef]] = {}
        self._not_granted: dict[str, float] = {}
        self._wake_events: list[asyncio.Event] = []
        self._speech: dict[AppPlace, SpeechRecord] = {}
        self._speech_wakes: dict[AppPlace, asyncio.Event] = {}
        self._silence = silence
        self._wait_anew = asyncio.Event()

    @property
    def present(self) -> Present:
        return self._present

    @property
    def history(self) -> History:
        return self._present.history

    def take(self, entries: Iterable[Entry]) -> None:
        """Appends the lines, spoken sentences, views and acts taken, in order; taking nothing leaves the history as it
        is."""
        taken = tuple(entries)
        if not taken:
            return
        self._unrecorded = (*self._unrecorded, *appended_by(self._present.history.entries, taken))
        self._present = taken_into(self._present, taken, self._history_bytes, self._history_keep_bytes)
        self._change()

    def unrecorded(self) -> tuple[int, tuple[Entry, ...]]:
        """The entries taken since the takeover and not yet written to the record, the ordinal of the first of them and
        the entries: what his history held when it was loaded is in the record already."""
        return self._unrecorded_first, self._unrecorded

    def aged_out(self, cutoff: datetime | None) -> None:
        """The entries that aged before ``cutoff`` leave his history, and what waits to be recorded of them, so a write
        never keeps a row the sweep deleted; an entry inside the period waits whatever message it shares with an aged
        one, and nothing ages without a cutoff."""
        if cutoff is None:
            return
        aged = aged_out(self._present, cutoff)
        if aged.history.left_out == self._present.history.left_out:
            return
        self._unrecorded_through(first_in_period(self._present.history, cutoff))
        self._present = aged
        self._change()

    def recorded(self, through: int) -> None:
        """The record keeps every entry before the ordinal ``through`` now."""
        self._unrecorded_through(through)

    def _unrecorded_through(self, through: int) -> None:
        """No entry before the ordinal ``through`` waits to be recorded; one that no longer waits stays gone."""
        self._unrecorded = self._unrecorded[max(through - self._unrecorded_first, 0) :]
        self._unrecorded_first = max(through, self._unrecorded_first)

    def decided(self, decision: UntoldEntry) -> None:
        """He made a decision no turn is told: it waits for the record to keep it, and no history ever holds it. Without
        a record it is dropped."""
        if self._keeping_record:
            self._untold = (*self._untold, decision)
            self._change()

    def untold(self) -> tuple[int, tuple[UntoldEntry, ...]]:
        """The decisions made and not yet kept in the record, the position of the first of them among all his mind
        made and the decisions: a position names a decision for as long as his mind lives."""
        return self._untold_first, self._untold

    def untold_recorded(self, through: int) -> None:
        """The record keeps every decision before the position ``through`` now."""
        self._untold = self._untold[through - self._untold_first :]
        self._untold_first = through

    def sentences_released(
        self,
        at: AppPlace,
        texts: Iterable[str],
        bound: float,
        allowed: float,
        derived_from: DerivedFrom,
        listeners: Parties | None,
        said_at: datetime,
        *,
        replacing: bool,
        trace: TurnTrace = UNTRACED,
    ) -> int:
        """A spoken turn released sentences with its bound, which it gave for ``allowed`` seconds, whose words and views
        its request held (``derived_from``) and who listened to it (``listeners``); how many unsent ones of the turns
        before it dropped. Those of a turn that says nothing more at the place go unheard at ``said_at`` instead."""
        held = self._speech.get(at, NO_SPEECH)
        refusal = speech_over(held, self._claims)
        if refusal is not None:
            sentences = tuple(Sentence(text, bound, allowed, derived_from, listeners=listeners) for text in texts)
            self.unheard(at, Unheard(sentences, refusal), said_at)
            return 0
        record, dropped = sentences_released(
            held,
            texts,
            bound,
            allowed,
            derived_from,
            listeners,
            replacing=replacing,
            turn=self._claims,
            trace=trace,
        )
        self._set_speech(at, record)
        return dropped

    def sentence_to_send(self, at: AppPlace, now: float) -> tuple[Sentence | None, int]:
        """The next sentence to send at the place, which then counts as in flight, none while a hold stands or a request
        is open; and how many unsent ones past their bound dropped."""
        record, sentence, expired = sentence_taken(self._speech.get(at, NO_SPEECH), now)
        self._set_speech(at, record)
        return sentence, expired

    def speech_answered(self, at: AppPlace, answered: Answered) -> tuple[Request, Unheard | None]:
        """The request in flight at the place ended; the request it was, and the unsent sentences that went unheard with
        it, which the caller enters after its sentence (``unheard``)."""
        record, request, unheard = speech_answered(self._speech.get(at, NO_SPEECH), answered)
        self._set_speech(at, record)
        if unheard is not None and answered is Answered.TAKEN:
            numbers = {each.turn for each in (request.sentence, *unheard.sentences)}
            self._line_turns = turns_refused(self._line_turns, at, numbers)
            if self.owed_once_free(at):
                self.wake()
        return request, unheard

    def unheard(self, at: AppPlace, unheard: Unheard, said_at: datetime) -> None:
        """Sentences of his that are never sent, since his speech ended without him: each enters his history as a
        sentence the app refused with the code that ended it."""
        generation, stamp = self.own_act(at)
        self.take(
            SaidAloud(
                at.app,
                at.place,
                each.text,
                unheard.refusal,
                said_at,
                generation,
                each.derived_from,
                narrowed(stamp, each.listeners),
            )
            for each in unheard.sentences
        )

    def speech_unsaid(self, at: AppPlace) -> tuple[Sentence, ...]:
        """The sentences not said yet at the place: the one in flight, then the unsent ones."""
        return speech_unsaid(self._speech.get(at, NO_SPEECH))

    def speech_stopped(self, at: AppPlace, reason: DropReason) -> int:
        """His stop or answer at the place: how many unsent sentences dropped for ``reason``. A request in flight runs
        to its answer."""
        stopped, dropped = speech_stopped(self._speech.get(at, NO_SPEECH), reason)
        self._set_speech(at, stopped)
        return dropped

    def unsent_dropped(self, at: AppPlace) -> int:
        """The unsent sentences at the place drop: how many."""
        record, dropped = unsent_dropped(self._speech.get(at, NO_SPEECH))
        self._set_speech(at, record)
        return dropped

    def speech_ended(self, at: AppPlace) -> int:
        """The sender at the place ended: its request in flight is gone and its unsent sentences drop, how many. The
        hold stays."""
        record, dropped = speech_ended(self._speech.get(at, NO_SPEECH))
        self._set_speech(at, record)
        return dropped

    def drop_reason_at_end(self) -> DropReason:
        """Why the unsent sentences of a turn or a sender that ended unanswered drop: this pod stops serving him, or
        the turn or session failed."""
        return DropReason.STOPPED if self._stopping else DropReason.FAILED

    def speech_wake(self, at: AppPlace) -> asyncio.Event:
        """The event the place's sender waits on, set by every change of the place's record and by every read of its
        window; the sender clears it."""
        return self._speech_wakes.setdefault(at, asyncio.Event())

    def hold_read(self, at: AppPlace, window: PlaceWindow, now: float) -> Held | None:
        """The place's window was read at ``now``: the hold it states stands in the record, with the words people said
        over him kept after their record ends and whether a turn was told it; what waited has a renewed bound when a
        hold went on by itself. The hold that stands, none when it was decided."""
        record = hold_read(self._speech.get(at, NO_SPEECH), window, now)
        self._set_speech(at, record)
        self._speech_wake(at)
        return record.hold

    def hold_to_tell(self, at: AppPlace) -> Held | None:
        """The hold a turn that starts at the place is told, marked as told: the one that stands, that no turn was
        told and that may be told."""
        record, held = hold_told(self._speech.get(at, NO_SPEECH))
        if held is not None:
            self._set_speech(at, record)
        return held

    def went_on_to_tell(self, at: AppPlace) -> bool:
        """Whether a round started now is told that a hold went on by itself, once per hold, which it then counts as."""
        record = self._speech.get(at, NO_SPEECH)
        if not went_on_untold(record):
            return False
        self._set_speech(at, went_on_marked_told(record))
        return True

    def sentence_bound(self, at: AppPlace, sentence: Sentence) -> float:
        """The bound of the request in flight for ``sentence``, which a hold going on by itself renews."""
        request = self._speech.get(at, NO_SPEECH).in_flight
        return sentence.bound if request is None else request.sentence.bound

    def hold_makes_due(self, at: AppPlace) -> bool:
        """Whether the hold that stands at the place may be told to a turn, which a read of it then makes due."""
        return hold_untold(self._speech.get(at, NO_SPEECH)) is not None

    def hold_turn_ended(self, at: AppPlace) -> None:
        """The turn told the hold at the place ended: a hold it did not decide stays undecided."""
        self._set_speech(at, hold_turn_ended(self._speech.get(at, NO_SPEECH)))

    def speech_dropping(self, at: AppPlace) -> None:
        """His decision to drop what waited at the place is on its way to the app: nothing is sent meanwhile."""
        self._set_speech(at, speech_dropping(self._speech.get(at, NO_SPEECH)))

    def speech_dropping_ended(self, at: AppPlace) -> None:
        """His decision to drop what waited at the place is answered; what waited stays unless it was dropped."""
        self._set_speech(at, speech_dropping_ended(self._speech.get(at, NO_SPEECH)))

    def talk_told(self, at: AppPlace, speech: Iterable[PartialSpeech]) -> None:
        """A decision at the place is told what people say over him."""
        self._set_speech(at, talk_told(self._speech.get(at, NO_SPEECH), speech))

    def answerable_lines(self, at: AppPlace, lines: Iterable[PlaceEntry]) -> tuple[PlaceEntry, ...]:
        """The lines at the place left to answer: one that repeats the words a decision was told wakes no turn."""
        record, answerable = answerable_lines(self._speech.get(at, NO_SPEECH), lines)
        self._set_speech(at, record)
        return answerable

    def hold_decided(self, at: AppPlace, key: HoldKey) -> None:
        """The hold ``key`` at the place was decided: it stands no more and is not decided again."""
        self._set_speech(at, hold_decided(self._speech.get(at, NO_SPEECH), key))

    def speech_continued(self, at: AppPlace, bound: float) -> None:
        """His continue at the place: the unsent sentences have the deciding turn's ``bound``."""
        self._set_speech(at, speech_continued(self._speech.get(at, NO_SPEECH), bound))

    def speech_line_said(self, at: AppPlace, bound: float) -> None:
        """His short line before he goes on is on its way at the place: the unsent sentences have the deciding turn's
        ``bound``, and the request in flight, if the app drops it for the line, goes back first among them."""
        self._set_speech(at, speech_line_said(self._speech.get(at, NO_SPEECH), bound))

    def was_hold_decided(self, at: AppPlace, key: HoldKey) -> bool:
        """Whether the hold ``key`` at the place was decided, whatever was decided there since."""
        return key in self._speech.get(at, NO_SPEECH).decided

    def hold_standing(self, at: AppPlace) -> Held | None:
        """The hold that stands at the place."""
        return self._speech.get(at, NO_SPEECH).hold

    def skill_read(
        self, stamp: Stamp, app: str, name: str, uri: str, body: str, at: datetime, derived_from: DerivedFrom
    ) -> SkillRead:
        """Appends the entry of a skill the agent read in a turn, under the call id minted from its ordinal: the count
        of entries ever appended, which no cut or resume lowers while an entry is kept, so no kept entry holds the id.
        ``stamp`` is the one the read carried when it went out. It returns the entry."""
        entry = SkillRead(app, name, uri, body, at, round_call_id(self.history.taken), derived_from, stamp)
        self.take((entry,))
        return entry

    def tools_loaded(
        self, stamp: Stamp, app: str, skill: str, tools: tuple[str, ...], at: datetime, derived_from: DerivedFrom
    ) -> ToolsLoaded:
        """Appends the entry of tools the agent loaded in a turn, under a call id minted as a read's is, with the
        ``stamp`` the load went out with, and returns it."""
        entry = ToolsLoaded(app, skill, tools, at, round_call_id(self.history.taken), derived_from, stamp)
        self.take((entry,))
        return entry

    def known_as(self, principal: Principal) -> None:
        """The realm granted a token for ``principal``: it is the account every act of his comes from."""
        self._him = his_party(principal)

    def window_read(self, at: AppPlace, generation: str, present: Parties | None) -> None:
        """The window of the place, of the visit ``generation``, served ``present`` at its latest read."""
        self._served[at] = (generation, present)

    def window_present(self, at: AppPlace) -> Parties | None:
        """Who the window's latest read of the place's current visit served as present, none where it served none, and
        for a place joined, restarted or lost since."""
        served = self._served.get(at)
        return served[1] if served is not None and served[0] == self.generation_at(at) else None

    def own_act(self, at: AppPlace) -> tuple[str | None, Stamp]:
        """The visit an act of his going out now at the place belongs to, and the stamp it carries, from one read."""
        return self.generation_at(at), own_stamp(self._him, self.window_present(at))

    def _set_speech(self, at: AppPlace, record: SpeechRecord) -> None:
        if record == self._speech.get(at, NO_SPEECH):
            return
        if record == NO_SPEECH:
            del self._speech[at]
        else:
            self._speech[at] = record
        self._speech_wake(at)

    def _speech_wake(self, at: AppPlace) -> None:
        if (wake := self._speech_wakes.get(at)) is not None:
            wake.set()

    def changed(self) -> asyncio.Event:
        """The event every change of his present or of what ``turn_state`` holds sets, which stays set until its
        waiter clears it."""
        return self._changed

    def changes(self) -> int:
        """How many changes ``changed`` was set for so far: a writer reads it in the same synchronous step as what it
        writes, and a claim right after its change."""
        return self._changes

    def written(self, changes: int) -> None:
        """Everything that changed up to the ``changes``-th change is kept in the store now."""
        self._written_changes = changes
        previous, self._next_write = self._next_write, asyncio.Event()
        previous.set()

    async def until_written(self, changes: int) -> None:
        """Returns once everything that changed up to the ``changes``-th change is kept in the store."""
        while self._written_changes < changes:
            await self._next_write.wait()

    def _change(self) -> None:
        self._changes += 1
        self._changed.set()

    def turn_state(self) -> TurnState:
        """His turns, his checkpoints and his unanswered turns in a row, as a pod that takes him over resumes them."""
        return TurnState(self._turns, self._checkpoints, self._unanswered_turns)

    def checkpoint(self, at: AppPlace) -> Checkpoint | None:
        """Where reading the place stands, if it is one of his window places."""
        return self._checkpoints.get(at)

    def generation_at(self, at: AppPlace) -> str | None:
        """The visit an entry taken now at the place belongs to: the generation of its last window read, none for a
        place joined and not read since, restarted or paused, and for one without a checkpoint."""
        checkpoint = self._checkpoints.get(at)
        return checkpoint.generation if isinstance(checkpoint, Reading) else None

    def move_checkpoint(self, at: AppPlace, checkpoint: Checkpoint | None) -> None:
        """Reading the place stands at ``checkpoint`` now; none drops the place's checkpoint."""
        moved = dict(self._checkpoints)
        if checkpoint is None:
            moved.pop(at, None)
        else:
            moved[at] = checkpoint
        self._set_checkpoints(moved)

    def hold_places(self, app: str, places: frozenset[PlaceRef]) -> None:
        """He holds ``places`` active at ``app``, as its loop last read his standing; what it claimed meanwhile is
        settled by that read."""
        self._active = {**self._active, app: places}
        self._claimed = {**self._claimed, app: frozenset()}

    def claim_places(self, app: str, places: frozenset[PlaceRef]) -> None:
        """He is about to take ``places`` at ``app``: each counts as held at once, before the accept is awaited, until
        the next standing read of ``app`` or its ``release``."""
        self._claimed = {**self._claimed, app: self._claimed.get(app, frozenset()) | places}

    def release_places(self, app: str, places: frozenset[PlaceRef]) -> None:
        """An accept of ``places`` at ``app`` did not take them: they count as held no more."""
        self._claimed = {**self._claimed, app: self._claimed.get(app, frozenset()) - places}

    def active_place_elsewhere(self, app: str) -> AppPlace | None:
        """An active place of any kind he holds, or has claimed, in an app other than ``app``, none if there is none; a
        parked app's places are recorded as none."""
        return next(
            (
                AppPlace(each, place)
                for each, places in (*self._active.items(), *self._claimed.items())
                if each != app
                for place in places
            ),
            None,
        )

    def sync_checkpoints(self, app: str, standings: tuple[Standing, ...], before: tuple[Standing, ...]) -> None:
        """Keeps the checkpoints of ``app``'s places in line with a standing read there, given the one read before."""
        own = {at.place: checkpoint for at, checkpoint in self._checkpoints.items() if at.app == app}
        others = {at: checkpoint for at, checkpoint in self._checkpoints.items() if at.app != app}
        synced = sync_checkpoints(own, standings, before)
        self._set_checkpoints(others | {AppPlace(app, place): checkpoint for place, checkpoint in synced.items()})

    def _set_checkpoints(self, checkpoints: dict[AppPlace, Checkpoint]) -> None:
        self._served = {at: read for at, read in self._served.items() if at in checkpoints}
        if checkpoints != self._checkpoints:
            self._checkpoints = checkpoints
            self._change()

    def unanswered(self, *, budget_spent: bool, now: float) -> float:
        """A turn of his ended without an answer, refused for a spent budget or not: no turn of his starts for the
        seconds this returns, counted from ``now``, whatever becomes of the turn's own task or place meanwhile."""
        self._unanswered_turns += 1
        seconds = (
            budget_pause(self._unanswered_turns, self._budget_pause_cap_seconds)
            if budget_spent
            else backoff_delay(self._unanswered_turns)
        )
        self._turns = paused_for(self._turns, now, seconds)
        self._change()
        return seconds

    def answered(self, turn: TurnRecord) -> None:
        """A turn of his ended with an answer: the wait starts over and its message joins the present."""
        self._unanswered_turns = 0
        self._present = answered_into(self._present, turn)
        self._change()

    def stand_at(self, app: str, *, holds: bool) -> None:
        """Records whether he holds an active place at ``app``, as its loop last read his standing."""
        self._placed = self._placed | {app} if holds else self._placed - {app}

    def holds_place(self, app: str) -> bool:
        """Whether he holds an active place at ``app``, as its loop last read his standing."""
        return app in self._placed

    def set_parked(self, app: str, *, parked: bool) -> None:
        """Records whether the loop of ``app`` is parked: it backs off or waits out a refusal. Meanwhile the listings
        skip the app, and its due places stay due, but no turn starts at them; with no turn running a younger place
        may then go first. Unparked, a spoken one among them may cut the running turn."""
        self._turns = parked_at(self._turns, app, parked=parked)
        if not parked:
            self._ask_for_a_cut()
        elif self._turns.running is None and any(at.app == app for at in self._turns.due):
            self.wake()

    def is_parked(self, app: str) -> bool:
        """Whether the loop of ``app`` is parked."""
        return app in self._turns.parked

    def held_apps(self, own: str) -> frozenset[str]:
        """The apps, other than ``own``, where he holds an active place."""
        return held_apps(own, self._placed)

    def holds_back(self, app: str, now: float) -> bool:
        """Whether the realm refused him ``app`` and its retry is not yet due at ``now``."""
        retry_at = self._not_granted.get(app)
        return retry_at is not None and now < retry_at

    def refused(self, app: str, now: float) -> bool:
        """The realm or ``app`` did not grant him ``app`` at ``now``: it is asked again when the retry is due. Whether
        this is the first refusal since the last grant."""
        first = app not in self._not_granted
        self._not_granted[app] = refusal_retry_at(now)
        return first

    def granted(self, app: str) -> bool:
        """``app`` answered him. Whether it was refused before."""
        return self._not_granted.pop(app, None) is not None

    def wake_event(self) -> asyncio.Event:
        """A new event a loop waits on; the end of a turn or of a pause sets it, and so do a place dropped while no
        turn runs and a refusal of a sentence as taken that owes him a turn."""
        event = asyncio.Event()
        self._wake_events.append(event)
        return event

    def due(self, at: AppPlace, occasion: Owed, since: float) -> bool:
        """The place is due for ``occasion`` from ``since``, on the clock's monotonic scale. Whether it was not due
        before."""
        became_due = at not in self._turns.due
        self._turns = with_due(self._turns, at, occasion, since)
        self._change()
        self._ask_for_a_cut()
        return became_due

    def owed_once_free(self, at: AppPlace) -> bool:
        """Whether he is owed one more turn at the place once it is free; a read asks before it begins."""
        return owed_once_free(self._line_turns, at)

    def read_free(self, at: AppPlace, generation: str, since: float) -> bool:
        """A read begun while a turn was owed at the place stated it free. Whether the place became due."""
        self._line_turns, owed = read_free(self._line_turns, at, generation)
        return owed and self.due_without_a_line(at, generation, since)

    def due_without_a_line(self, at: AppPlace, generation: str, since: float) -> bool:
        """A hold that may be told stands at the place, or it fell free for a turn he is owed: it is due from ``since``
        as lines of the window's generation with none, unless it is due already. Whether it became due."""
        turns = due_without_a_line(self._turns, at, generation, since)
        if turns is self._turns:
            return False
        self._turns = turns
        self._change()
        self._ask_for_a_cut()
        return True

    def due_again(self, at: AppPlace, occasion: Occasion, since: float) -> None:
        """The turn at ``at`` ended without an answer: the place is due for ``occasion`` again from ``since``, the end
        of the pause the turn left, unless something newer made it due meanwhile. It waits for the running turn to
        end."""
        after_failure = self._running_claim().due.after_failure
        self._turns = due_again(self._turns, at, occasion, since, after_failure=after_failure)
        self._change()

    def left(self, leaving: Callable[[AppPlace], bool]) -> None:
        """The places for which ``leaving`` holds left the standing: the holds decided at each are forgotten, and the
        place is no longer due."""
        for at in [each for each in self._speech if leaving(each)]:
            self._set_speech(at, hold_forgotten(self._speech[at]))
        self.undue(leaving)
        self._line_turns = {at: turn for at, turn in self._line_turns.items() if not leaving(at)}
        self._silence, last_talking_place_left = left_silence(self._silence, leaving)
        if last_talking_place_left:
            # The wait that runs ends now and no other one starts.
            self._start_wait_anew()

    def window_heard(self, visit: Visit, new: Sequence[PlaceEntry], *, talking: bool, now: float) -> None:
        """The window of the visit was read with the ``new`` lines, which may start the wait for a moment anew."""
        self._silence, anew = read_in_silence(self._silence, visit, new, now, talking=talking)
        if anew:
            self._start_wait_anew()

    def view_heard(self, at: AppPlace, *, waits: bool) -> None:
        """The view of the place was read, which waits for him or does not."""
        self._silence = view_in_silence(self._silence, at, waits=waits)

    def sync_waiting_views(self, app: str, standings: tuple[Standing, ...]) -> None:
        """The standing of ``app`` was read: no view waits for him at a place that serves none any more."""
        self._silence = sync_waiting_views(self._silence, app, standings)

    def thinning_quiet_so_far(self, now: float) -> float | None:
        """The seconds at ``now`` since he last heard a person, which the next wait turns around; none while he holds no
        talking place."""
        return thinning_quiet_for(self._silence, now)

    def wait_anew(self) -> asyncio.Event:
        """The event set each time the wait for a moment of his own starts anew, which its waiter clears."""
        return self._wait_anew

    def _start_wait_anew(self) -> None:
        """A moment offered and not taken is gone with the wait it ended."""
        self._silence = replace(self._silence, moment_since=None)
        self._wait_anew.set()

    def offer_moment(self, now: float) -> None:
        """A wait ended at ``now``: a moment is his to take when one may start, and every loop of his is woken."""
        self._silence = moment_offered(self._silence, self._turns, self._unsaid_places(), now)
        if self._silence.moment_since is not None:
            self.wake()

    def _unsaid_places(self) -> frozenset[AppPlace]:
        """The places where a hold stands or a sentence of his is not said yet."""
        return frozenset(at for at, record in self._speech.items() if record.hold is not None or speech_unsaid(record))

    def undue(self, leaving: Callable[[AppPlace], bool]) -> None:
        """Drops the due places for which ``leaving`` holds; with no turn running a younger place may then go first."""
        remaining = without_due(self._turns, leaving)
        dropped = len(remaining.due) < len(self._turns.due)
        self._turns = remaining
        if dropped:
            self._change()
        if dropped and not remaining.running:
            self.wake()

    def claim(self, app: str, now: float) -> tuple[AppPlace, ClaimedDue] | None:
        """Takes the one turn for the place claimed first when it is at ``app`` and no pause holds it, else for a
        moment of his own at ``app`` that is still his to take. Before, each due place that nothing kept waiting yet
        names what stands in front of it at ``now``."""
        self._turns = waited(self._turns, now, self.spoken)
        taken = claimed(self._turns, app, now, self.spoken) or claimed_moment(
            self._turns, self._silence, self._unsaid_places(), app, now
        )
        if taken is None:
            return None
        self._turns, at, due = taken
        self._claim = Claim(at, due, self._present.history.taken, self.speaks(at, due.occasion))
        self._claims += 1
        self._line_turns = turn_began(self._line_turns, at, due.occasion, self._claims)
        self._cut_wanted.clear()
        self._change()
        return at, due

    def pause_left(self, app: str, now: float) -> float:
        """The seconds a pause still holds the turn of the place claimed first, when it is at ``app``."""
        return pause_left(self._turns, app, now, self.spoken)

    def voice_at(self, app: str, *, voice: bool) -> None:
        """Records whether the turns at the call places of ``app`` are spoken, as its loop decided for its session."""
        self._voice_apps = self._voice_apps | {app} if voice else self._voice_apps - {app}

    def speaks(self, at: AppPlace, occasion: Occasion) -> bool:
        """Whether a turn at the place for ``occasion`` would be spoken."""
        return speaks_aloud(at.app in self._voice_apps, occasion, self._checkpoints.get(at))

    def spoken(self, at: AppPlace, due: Due[Owed]) -> bool:
        """Whether the turn of the due place would be spoken."""
        return self.speaks(at, due.occasion)

    def _ask_for_a_cut(self) -> None:
        """A running written turn that has not given way yet is to end at its next safe point once a spoken place is
        due."""
        if self._claim is not None and yields_to_spoken(self._turns, self._claim, self.spoken):
            self._cut_wanted.set()

    def cut_wanted(self) -> asyncio.Event:
        """The event set while the running written turn is to end at its next safe point for a spoken place that is
        due; the turn's claim and its release clear it."""
        return self._cut_wanted

    def stopping(self) -> None:
        """This pod stops serving him; a SIGKILL never gets here."""
        self._stopping = True

    def cut(self, *, failed: bool = False) -> None:
        """The running turn ended before its answer and not for its place: it was cancelled as his stop or the end of
        its loop's session cut it, or, ``failed``, it failed on a request to its app that the loop renews its token or
        backs off for. Unless it acted, its place is due again, so it is answered once without a new line, by this pod
        or the one that takes him over; after a failure only once."""
        claim = self._running_claim()
        request = self._speech.get(claim.at, NO_SPEECH).in_flight
        sending = request is not None and request.sentence.turn == self._claims
        turns = cut_unanswered(self._turns, claim, self._present.history, sending=sending, failed=failed)
        if turns != self._turns:
            self._turns = turns
            self._change()

    def _running_claim(self) -> Claim:
        return known(self._claim, "a turn runs only from its claim until its release")

    def cut_for_spoken(self) -> None:
        """The running written turn ended at a safe point for a spoken place: its place is due again for what it was
        for, after the spoken places."""
        self._turns = cut_for_spoken(self._turns, self._running_claim())
        self._change()

    def release(self) -> None:
        """The running turn ended: every loop of his may claim now, and the wait for a moment starts anew."""
        self._turns = released(self._turns)
        self._claim = None
        self._cut_wanted.clear()
        self._start_wait_anew()
        self.wake()

    def wake(self) -> None:
        """Wakes every loop of his: the end of a pause is as much a reason to claim as the end of a turn, and a refusal
        that owes him a turn as much a reason to read the place again."""
        for event in self._wake_events:
            event.set()
