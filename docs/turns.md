# Turns reference

What the runner promises about an agent's turns: when one is due, what it is told, what it may do and how it
ends. What is stored, and for how long, is in [the architecture](ARCHITECTURE.md), Persistence. A test cites
each rule by its ID at the start of its docstring, such as `TURNS-1`. Every list item that opens with an ID and every table row is a rule;
prose without an ID is context.

## Joining and reading

Ruled by the operator.

- TURNS-1: An agent accepts an invitation to a call only while it holds no active place other than that call, of any kind and
  in any of its apps, and one call at a time, also when two apps invite it in the same instant: a place counts as held
  from the moment its accept is decided, until the accept is refused or fails, and a parked app's places count as
  not held. Any other call invitation is declined once with the reason `busy`, logged as `invitation.declined`, and
  the inviter invites again once the agent is free; a decline goes only to an app whose tool list names
  `decline_invitation`, else the invitation runs out, and one the app refuses is logged as
  `invitation.decline_refused` and not sent again. A table or tool reached from the active call is the same session
  and stays accepted.
  To a place of another kind it accepts only in an app where it
  can take turns (a persona, the gateway and bound tools); one left out for that is logged once as
  `invitation.left_out` with the reason `no_turns`. Only apps configured to listen can invite it.
- TURNS-3: After its own accept it reads the window from `seq` 1. A place whose reading is kept resumes where it
  stood; lines said while the place was paused are never taken; a place with no kept reading takes what its
  window holds as read and answers only what is said after.
- TURNS-4: A window that dropped lines past where reading stood is told as `missed`. A window the app lost makes its
  place start as with no kept reading.

An agent appears under the name the realm gives it and with the AI mark the app shows; it is removed with its
seat, its lease or its client.

## When a turn is due

Ruled by the operator.

- TURNS-5: Every line by someone else gives one turn, unless the app marked it as an act or as followed by more of the
  same speaker's speech, or it was said at a place with a view. His own lines give none.
- TURNS-6: One turn runs at a time across all his apps. What arrives meanwhile enters his history at once; each place
  with something for him gets one turn after it, told all that arrived; the order is TURNS-48.
- TURNS-48: A place whose turn would be spoken (a call place of his voice app whose last window does not state his voice
  unavailable) is claimed before the written places; within each kind the place that waited longest goes first.
  When such a place becomes due while a written turn of his runs, that turn ends at its next safe point: at
  once while the model thinks, or once a relayed call in flight has answered or ended and entered his history.
  Nothing more of it goes out, it adds no message (its entries go to the next turn's), it starts no pause, and
  its place is due again for what it was for, joined with what arrived meanwhile and from when it first became
  due. The spoken turn is told the cut turn's entries and holds the tools of its app (TURNS-18), so he may answer
  and do what the cut turn was for in that one turn; the cut place gets its turn after it only while something is
  left for him, so a view that no longer waits for him is not due. A written place gives way to a spoken place at
  most once until its turn has run to its end, whether passed over in the order or cut; after that it is claimed
  before the spoken places and its turn is not cut for one. A spoken turn is never cut.
- TURNS-7: A view that waits for him at a revision no turn was started for gives one turn, however that turn ends.
  The runner does not ask again by itself; an app that wants him to act again moves the revision. A turn whose
  tool list a tools notice overtook before it ended does not count for its view's revision.
- TURNS-8: The gateway's budget is the only limit on how often he thinks: in a lively call he thinks almost without a
  pause, and two agents in one call can keep each other talking.

## A moment of his own

Ruled by the operator.

- TURNS-168: An agent whose entry sets `quiet_seconds` waits for a moment of his own. The wait lasts between half and
  one and a half times his number.
- TURNS-169: A wait starts anew with every new line at a place he holds, his own included, at the end of every turn
  of his, and when it ends.
- TURNS-170: A wait runs only while he holds an active window place without a view.
- TURNS-171: The quiet he is told counts from the last line not his own at a place he holds, or from the first read of
  a place he began to hold; his own lines end neither quiet.
- TURNS-172: Once the quiet that thins his moments is longer than his number it takes the number's place in the wait,
  so a long quiet thins them out.
- TURNS-183: A line the app names an agent's starts the wait anew but does not end the quiet that takes the number's
  place; a line the app names no one for counts as a person's.
- TURNS-173: After a restart or a takeover, a place whose stay goes on counts the quiet he is told from the newest line
  not his own that his kept history holds for it.
- TURNS-184: There the quiet that thins his moments counts from the newest such line not named an agent's.
- TURNS-185: A place whose stay is new counts from its first read, and so does a quiet of which his kept history holds
  no such line.
- TURNS-174: When a wait ends, a moment is his to take until the wait next starts anew, unless a turn of his runs or
  is due or a pause holds his turns.
- TURNS-175: No moment starts while a sentence of his is unsent or on its way, a hold stands at a place of his, or a
  view he holds waits for him.
- TURNS-176: A due place, a waiting view, a standing hold and an unsent sentence count only at an active place he
  holds, at an app that is not parked.
- TURNS-177: No moment starts while he holds no active window place without a view at an app that is not parked.
- TURNS-178: The loop of the place where he last heard someone takes the moment in the step that claims a turn, after
  reading the place.
- TURNS-179: Its message says `"why": "quiet"` and `seconds`, the whole seconds of the quiet he is told at the claim, and no
  instruction.
- TURNS-180: It is spoken where a turn for lines would be, and he may answer or stay silent.

Decided by the head.

- TURNS-181: A moment makes no place due and is never owed: its turn ended without an answer pauses his turns
  (TURNS-37) and is not due again.
- TURNS-182: Nothing of a wait or a moment is kept. Its turn adds no message; the next turn's own message tells what
  he said in it as entries.

## Once the place is free

Decided by the head.

- TURNS-198: A turn for a line owes him one more turn at its place once that place is free, when a sentence of it was
  refused as `taken` or dropped with one that was (TURNS-186; HEARING-188 of overnightworks/agents).
- TURNS-199: The place is free when a read of its window begun after the refusal states `place_floor` `free`. An app
  that states no `place_floor` owes him no such turn.
- TURNS-200: The first such read gives the one turn there is. Where a line makes the place due before it or in the same
  read, that line's turn is the one.
- TURNS-201: A later turn for a line at the place ends what an earlier one is owed there, and earns its own when it is
  refused as `taken` too.
- TURNS-202: Only a turn for a line earns one or ends what is owed: a moment, a turn that only a hold made due and the
  owed turn itself do neither. A turn whose speech a `stopped` ended earns none.
- TURNS-203: A refusal that owes him a turn wakes his loops at once, so a place that fell free before the refusal
  arrived is read again.
- TURNS-204: What is owed ends when he leaves the place or is paused there, and with the `generation` of the window the
  refused turn answered.
- TURNS-205: What is owed is held in memory alone, so a restart or a takeover before the place is read free loses it.
- TURNS-206: The owed turn is told as a line wake with empty `seqs` and is spoken where a turn for lines would be.

## What a turn is told

Ruled by the operator.

Every turn, written, aloud or at a view, is sent the same front: the persona followed by the reply rules and the form of
what he is told (one fixed text) in the system text, then one line for each skill of every app the turn lists, which is
every configured app whether he holds a place there or not, except a listening app whose loop waits out a refusal or a
backoff (TURNS-148) and a tools-only app that refuses him (TURNS-42), and the runner's own tools, `read_skill`,
`load_tools`, `continue_speaking` and `stop_speaking` among them, with every tool a skill of those apps names sent
deferred (TURNS-118), so a join or a leave rewrites none of it. A line is the skill's name and its description as the
app declared them; an app that declares no skills extension has one implicit skill, whose description names the app by
its derived name. A name two apps' skills share goes to the first in the configuration's order. The rest is user
messages and the rounds of the skills he read and the tools he loaded, those the runner appended among them, none an
instruction:

1. A header: his name (`you`) and whether older entries have left his history (`older_dropped`).
2. One message for each earlier answered turn whose entries his history still holds; a moment's turn leaves no
   message of its own (TURNS-182). A turn whose entries hold skills he read or tools he loaded is told split around
   each one's round: a message of the entries before it, the round, and so on to the turn's message with the entries
   after the last round.
3. TURNS-9: The turn's own message, which alone says whether the turn is aloud.
4. The block the runner appends when one is due (TURNS-120 to TURNS-124): its rounds, after the turn's own message and
   before what the turn is told of a hold.

- TURNS-10: A message holds its admission (`at`, UTC to the whole second), what woke him (`woke`) and entries he took
  since the message or round before (`entries`), each told once, in order taken. A message before a round has `entries`
  alone.
- TURNS-139: An entry is a JSON array: its kind, then the facts every entry of that kind has, in the order below, then
  one object of what only some have, left out when empty.
- TURNS-140: A line, a table state and a spoken sentence are of an app and a place; a call is of the app it went to and
  of no place.
- TURNS-141: Where no `woke` stands (a message before a round, a held call's arrivals, a lookup's results) each entry's
  object names its `app`, its `at` and, unless it is a call, its `place`.
- TURNS-142: Every document he is told is compact JSON in which U+0085, U+2028 and U+2029 stand as their `\u` escapes.
- TURNS-143: In a message with `woke` an entry is of the app and place `woke` names and was taken at `at`, unless its
  object names `app` with `place` (`app` alone for a call) or `ago`, the whole seconds before `at`.
- TURNS-49: `woke` names its app and place. A line wake adds the `seqs` of the lines it is for, `missed` when older
  lines were missed, and whether his answer is heard aloud.
- TURNS-50: A view wake adds the `revision` it is for, and `missed` only when lines were missed.

An entry is one of:

| ID | Kind | Fields, in order, then the object |
|---|---|---|
| TURNS-11 | `"line"` | `seq`, name, kind, text; in the object `own`, `spoken`, `cut` (its text then the part heard, only when the app cut it) and `act` (only when it says what someone did), each only when true |
| TURNS-12 | `"view"` | `revision`, whether it waits for him, the state as the app sent it, told whole in the first turn that held it |
| TURNS-13 | `"act"` | `tool`, the `arguments` he sent, the answer's text or `null`; in the object `is_error` and `image` (a picture came) only when true, `code` when the app did not answer |
| TURNS-14 | `"speech"` | `text`; in the object `written` when the app wrote it instead, `refused` with its code, which for a sentence never sent is that of the refusal that dropped it, or `code` when the app did not answer |

- TURNS-15: Every message before the turn's own is byte for byte as the turn before sent it, the rounds that turn
  appended at its end included, so the gateway's cache reads it back; lines that arrived while that turn was set up are
  told before the rounds it appended. A skill he read, by `read_skill` or in a block, is told as a round of its own at
  its place among the messages: one `read_skill` call with the skill's name under the id the runner minted for it,
  answered with the text the model was shown, byte for byte in every later turn, after a restart or a take-over too.
  Tools he loaded, by `load_tools` or in a block, are told as a round likewise: one `load_tools` call with the skill's
  name under the id the runner minted for it, answered with references to the tools its app still sends deferred; a tool
  is left out of the round in every turn whose app does not offer it deferred, and back in it once the app offers it
  again, each change rewriting the cache from that round on, and a round with none answers "these tools are not offered
  now". A turn that ends without an answer adds no message; its entries go to the next turn's, which tells a block it
  appended after a message of the entries before it.
- TURNS-16: Past `history_bytes` the oldest whole messages leave in one step until what stays fits
  `history_keep_bytes`. When the newest message alone is past it, its oldest entries leave too until what
  stays fits; its newest entry always stays. A larger value keeps more and makes every request longer. A block the
  cut dropped is appended again at the end of his next turn while he holds an active place at its app, each round
  under a new id; one whose app he holds no place at is not. A turn judges what is due from his history at its
  admission, so a block the cut drops while a turn runs comes back at the turn after.
- TURNS-150: With `[memory]` and a finite `keep_days`, entries older than the period leave his history at its load
  and at each turn's admission, as whole messages (TURNS-16); one behind a newer entry waits for those before it.
- TURNS-17: What lies before his history's first entry reaches no turn unasked; with `[memory]` the turn can look it
  up (see Recall), except a row older than `keep_days`.

## Tools and calls

Ruled by the operator.

- TURNS-18: A turn holds every tool its own app listed after its last tools notice on the loop's open stream, or at the
  turn's start when that stream carries no notice. The own app counts as present whatever his standing there.
- TURNS-117: A turn also holds the tools of every other configured app, whether he holds an active place there or not,
  declared in the configuration's order.
- TURNS-118: A tool that a skill of its own app names is sent deferred: the model is shown it once a load in his history
  or in the turn names it. Every other tool is shown.
- TURNS-132: A call to a tool sent deferred is served as a call to a shown tool is (TURNS-145).
- TURNS-145: A tool call reaches the turn's own app, a tools-only app and a listening app where he holds an active place
  now, and no other; a join or a leave in mid-turn counts at the next call.
- TURNS-146: A tool call to a listening app where he holds no active place is refused with an error result after it counts
  against the app's bound, before any session or request, and enters no history.
- TURNS-119: An app without the skills extension has one implicit skill naming all its tools.
- TURNS-120: At the end of each turn's request the runner appends a block for each app where he holds an active place, in
  the configuration's order, from that app's own listing; an app where he holds none has no block.
- TURNS-121: A block holds, for each skill of its app that is not marked as loaded on request, in the listing's order, a
  `read_skill` round with the skill's text when his history holds no read of that skill of that app.
- TURNS-122: Then it holds a `load_tools` round naming the skill's tools that the app sends deferred and that no load
  of that app in his history names yet.
- TURNS-123: A skill whose tools are loaded already, or that names none, gets its read round alone, and a skill whose read
  his history holds gets its load round alone, so a tool a notice added loads at his next turn.
- TURNS-124: His first turn after a join appends that app's block once, and a second place or a second join at an app
  whose block his history holds appends none. A leave keeps the block's rounds as they were.
- TURNS-144: A skill its app marks as loaded on request gets no round in a block: its tools stay deferred until
  `load_tools` loads them, and `read_skill` reads it on request. A skill without the mark is appended as above.
- TURNS-125: A name two apps offer goes to the first; `accept_invitation`, `decline_invitation`, `speak`, `recall`,
  `read_skill`, `load_tools`, `continue_speaking`, `stop_speaking` and `set_turn_state` are the runner's own and never
  taken from an app.
- TURNS-126: `read_skill(skill)` is held in every turn and answers the text of a skill whose line the turn holds; it
  loads nothing. A read acts on nothing, so every listed app allows it.
- TURNS-127: `load_tools(skill)` is held in every turn and loads the tools of a skill whose line the turn holds that its
  app sends deferred and no round has loaded yet, answering references to them for the next round.
- TURNS-147: `load_tools` for a skill of a listening app where he holds no active place now loads nothing and answers
  an error that says so.
- TURNS-128: `load_tools` sends no request, and neither does `read_skill` of an implicit skill; neither is held back.
  A read of a declared skill is a call to its app (TURNS-19).
- TURNS-129: `continue_speaking` and `stop_speaking` are held in every turn, written or aloud, so a switch between them
  leaves the front as it was.
- TURNS-130: Called in a turn that is not aloud, `continue_speaking` and `stop_speaking` do nothing, and the model is
  told they act only in a spoken turn.
- TURNS-131: No request asks the gateway for `parallel_tool_calls`.
- TURNS-19: The turn's own app's list is kept on the loop's session for the stream and listed again after a tools notice, a
  new stream or a stream's end. The turn's relayed calls and `speak` go on the loop's session of that app, under the
  token the loop holds; a hold's decision and every call to another app go in a session of their own under a
  token for that app's scope. A call to another app that fails gives the model an error result and that app
  takes no more calls in the turn; a failed call to the turn's own app ends the turn, and a turn still running
  when the loop's session ends is cancelled before it closes. A tool's error result reaches the model inside
  the same turn. The skills of each app the turn lists are read in the session that lists its tools: an app
  that declares the skills extension is asked for its listing, and one that does not is sent no request; an app
  whose skills listing fails has no lines and the turn goes on. A `read_skill` the model calls is a call to
  its app: at another app in a session of its own, which fails as a call there does, and for the own app on the
  loop's session, which ends the turn as a failed call does. A skill the app serves a file for that is not what its
  listing promised, a name no line holds and a text past one result's bound answer an error and enter nothing. A
  block's read is part of the turn's setup instead, before its first model request: for the own app on the loop's
  session within its `call_seconds`, at another app in a session of its own. A block's read that fails, times out,
  meets such a file or is past one result's bound is left out of that turn's block, its load still enters, the turn
  goes on and the next turn asks again; only the own app's refusal of the agent (401 or 403) ends the turn, into the
  loop's reaction, as a refused listing of the own app does.
  A 401 from the turn's own app, at its tool list or on any call or skill read, a block's included, is the loop's: the
  first renews the token and the line the turn left unanswered is answered after it, and a second on the renewed
  token suspends the loop.
- TURNS-20: Before the turn's next call goes out, once per turn, a line not his own that arrived since the turn
  began holds that call: it is not sent, the model is told all that arrived, and decides again.
- TURNS-108: A view's revision alone holds nothing.
- TURNS-21: Every relayed call enters his history when the app answers or the relay ends without an answer, with the
  failure's code or `cancelled`; a call past an app's bound was never sent and does not enter. An answered
  `read_skill` enters as a skill entry instead, and a `load_tools` that loaded tools as a load entry; a block enters
  as the same entries, written by the runner as it appends them, never as a call entry.
- TURNS-22: A call past an app's bound is answered with an error and the model may go on.
- TURNS-80: The turn's total is the sum of the apps' bounds plus one for the held call and one for the speaking tools,
  which count eight in a turn told a hold.
- TURNS-81: `lookup_calls` with `[memory]`, the two reads `read_skill` takes and the two loads `load_tools` takes join the
  turn's total, so a model that keeps calling past a bound can spend it and end the turn without its `say`.
- TURNS-82: A block's reads and loads are the runner's: they take none of the two reads or two loads, no app's bound and
  nothing of the turn's total.
- TURNS-83: A round beside a parked run is bound to nine calls, whatever the parked turn's total is: the eight decisions
  and one call past them.
- TURNS-84: Any call of the round counts, a call that takes no decision included, so a round of nine calls without a
  decision ends the hold `dropped`.
- TURNS-23: In a call and at a table at once, a turn at either can answer in the call and act at the table, also
  when it is not his move; the table refuses what its rules do not allow.

## Spoken turns

Ruled by the operator.

- TURNS-24: In an app that declares `speak`, an agent with a `[agents.voice]` table speaks at its call places; the turn
  is told `"aloud": true`. Where the place's last window states his voice unavailable (`voice_state`) the
  turn is written instead.
- TURNS-25: The text is spoken sentence by sentence through `speak`, at most one sentence ahead of the one playing,
  a fixed rule, by his place's sender also after the turn, which ends once its last model round has
  returned. The app appends his own spoken line for each sentence as it ends, whole or cut. A call goes out
  at once, also while his sentences play or wait.
- TURNS-26: A round that opens with `[silent]` says nothing; a final round with no text and no call is a provider
  error, so the characters end a silent turn with `[silent]`. A turn TURNS-153 ended has no final round.
- TURNS-27: A refused sentence (`stopped` included) drops every unsent sentence at the place, is logged as
  `speak.refused`, and the turn goes on; a sentence answered as held stays first among the unsent and waits
  for his decision. A refusal as `stopped` of a request his own stop or answer cut is no refusal and drops
  nothing. A sentence the app wrote instead is entered as written. A `speak` that fails as a call ends the
  loop's session, and a turn running on it, into the loop's reaction.
- TURNS-212: A sentence answered as held whose request his stop or answer cut, once the app took that, drops with
  what waited instead, logged `speech.dropped`.
- TURNS-28: The persona's `maxDurationSeconds` bounds the turn from its first model request, not its setup, and each
  sentence it released: a turn past it ends `limit_exceeded`; a sentence still unsent past it is dropped and logged,
  except while a hold stands.
- TURNS-106: A continue gives a sentence that waited at a hold the deciding turn's bound.
- TURNS-107: A hold going on by itself (TURNS-103) gives the unsent sentences, and the request the app holds in its
  queue, the bound they were given for, from that moment.
- TURNS-45: A later spoken turn's first sentence at the place drops the earlier turn's unsent sentences, which is
  logged as `speech.dropped`; the sentence that plays and the one already sent stay, and the new one queues
  behind them. A silent or written turn keeps them.

Decided by the head.

- TURNS-186: A sentence refused as `taken`, or as `stopped` without his own stop, short line or answer, also ends the
  speech of its turn and of each turn whose sentence drops with it; the turn and its calls go on.
- TURNS-187: Each sentence that goes unsaid that way, the refused one, the dropped ones and those of a later round,
  enters his history as a sentence refused with the code that ended the speech.
- TURNS-189: A moment's opener refused as `taken` is told the same way and leaves no place due (TURNS-181).
- TURNS-197: An answer to a hold refused `taken`, which no app following HEARING-162 and HEARING-182 of
  overnightworks/agents sends, is handled as any refused answer or line (TURNS-68, TURNS-74, TURNS-75).

## Holds

Ruled by the operator.

- TURNS-29: While he speaks the app may hold him when a person's voice over him lasts longer than about 0.4 s, the
  app's trigger.
- TURNS-101: The window states the hold (`interrupted`, with an `id` and the `place` it stopped him at) and what each
  person said (`talked_over`).
- TURNS-102: He is decided on `interrupted` alone, unless the app states it `wordless`: no word (a letter or a digit) of
  the talk-over was heard.
- TURNS-103: The app ends a wordless hold by itself (`went_on`) once no one speaks, at the place where it stopped him, so
  that what waited plays.
- TURNS-104: A hold is decided as any hold from the change in which a word is heard.
- TURNS-105: A sound without words is no word: a partial of only `…` counts as none.
- TURNS-30: While a spoken turn of his runs at the place, a round beside his parked run is told his history and, once per
  hold id, what was said over him.
- TURNS-94: That round is told where every listener heard his sentence to: the part heard and the rest, or the whole
  sentence as unknown when the app cannot tell how far it was heard.
- TURNS-95: That round is told his unsaid sentences and his waiting call.
- TURNS-92: Once words were said over him or their record is gone, the hold makes the place due for its lines, and that
  turn is told the hold first.
- TURNS-96: A round or turn told a hold runs on `hold_model` when set.
- TURNS-97: A wordless hold is told to no round and makes no place due.
- TURNS-93: After a hold went on by itself, the result of a call or skill read that goes out then, or else the next round
  or turn, tells that a sound without words held him and he went on.
- TURNS-98: That telling happens once per window generation and hold id, and the runner never sends that id.
- TURNS-99: It reads `{"went_on": true}`, a line after the call's or skill's own result in the first case.
- TURNS-31: He calls `continue_speaking(id)` to go on or `stop_speaking(id)` to drop the rest: no unsent sentence is spoken and a waiting call is never sent. His unsaid sentences include an ended turn's still waiting at the place.
- TURNS-85: `continue_speaking(id, finish)` plays only the rest of the sentence he was held in and drops what he had not said, as a stop does once the app took it; the hold is logged `finished`.
- TURNS-86: An app whose `continue_speaking` declares no `finish` is sent nothing. That is no decision: his call is told the app does not serve it, he decides again, and nothing is logged.
- TURNS-51: A `finish` with a `line` or a `style` decides nothing.
- TURNS-52: A turn told a hold sends no other call until he decided: after a stop its sentences play at once, after a continue they follow the rest.
- TURNS-53: A round or turn that ends without a decision stops him and drops what waited unsaid. Each hold id of a window generation is logged once as `hold.decided`; a decision the app took none of is logged as none.
- TURNS-214: A `continue_speaking`, `stop_speaking` or `speak` answering instead, cut by his later stop before the app answered, is kept as `cancelled` (TURNS-134) and logged as none, since nobody knows whether the app took it.
- TURNS-54: A call made while a hold stands at the place where the turn speaks waits for his decision; a call already sent runs to its answer.
- TURNS-55: A call waits so for a wordless hold too, as does a sentence refused as held; both go once the hold stands no more, whether he decided it or the app ended it, also for another agent's `speak`.
- TURNS-56: When the turn's deadline passes first, the turn ends `limit_exceeded`, its waiting call is never sent and its unsent sentences drop, as for any failed turn; the runner ends no wordless hold, which lasts as long as someone speaks.
- TURNS-57: When the app states how many changes of words the talk-over made (`worded_changes`), his `continue_speaking`, `stop_speaking` and the `speak` naming the hold carry the count he was told (`told_changes`); the app refuses a decision told fewer as `stale`.
- TURNS-58: A `stale` decision is no decision: nothing is logged, nothing that waited is dropped, and his call's result tells what was said since, as for a call held back (`sent` false, `talked_over`), so that he decides again.
- TURNS-59: One hold takes eight decisions of his in a round or a turn; the round or turn that ends without the hold decided stops him, which names no count and so is never refused as `stale`.
- TURNS-60: The eight bound the model requests a talk-over that keeps changing may cost, beside the turn's deadline.
- TURNS-61: His stop drops what waited only once the app took it, and the place's sender sends nothing while the stop is on its way.
- TURNS-62: A decision the app refused as `not_interrupted`, because the hold no longer stands, drops and decides nothing for that id; he is told it is gone, and a new id gets its round as the first.
- TURNS-213: A decision the app refused as `not_active` decides nothing; what he had not said drops, logged `speech.dropped` `stopped`, and no more of that reply or its parked run is spoken.
- TURNS-63: A line of a person that repeats the words he was told of them wakes no turn.
- TURNS-64: Text in a reply while the hold he was told is undecided, in a round beside his parked run or a turn told the hold, answers it instead of either call; what he had not said drops, logged `speech.dropped` `replaced`.
- TURNS-65: The parked run is cut with its waiting call unsent, and a decision call of the same reply is answered that the hold is decided.
- TURNS-66: The first sentence of such a reply goes to `speak` naming the hold, in a session of its own, and counts in the turn's tally.
- TURNS-67: Once the app took the first sentence, the rest of the reply joins the record, which his place's sender sends plain, also after the turn.
- TURNS-68: A first sentence the app refused or never answered sends no further one and is logged; the hold is stopped with its id and ends `dropped`, unless refused as `not_interrupted` or `not_active`, which decides nothing for that id.
- TURNS-69: What he had not said drops only once the app took the first sentence.
- TURNS-70: A new hold during his answer starts no round and stands for his next turn; words said over him after it start no second decision. Text in a round after his decision says nothing.
- TURNS-46: `continue_speaking(id, line, style)` says one short line and then goes on: the line goes to `speak` naming the hold with `keeps_queue`, in a session of its own, with the optional `style` unchanged, and counts in the turn's tally.
- TURNS-71: The sentence he was held in is cut and not said again; his unsent sentences follow plain, without the style, with the deciding turn's bound. The hold ends `said_then_continued` once the app took the line.
- TURNS-72: An app whose `speak` declares no `keeps_queue` drops its queued sentences for the line, and the one it dropped first is sent again before the unsent ones.
- TURNS-73: The parked run is not cut: its waiting call goes on once the hold no longer stands; a turn told the hold sends its sentences after the line.
- TURNS-74: A line or style the app refused (`style_unavailable` for a style the voice does not take) or never answered sends no further sentence and is logged.
- TURNS-75: After such a refusal the hold is stopped with its id and ends `dropped`, unless refused as `not_interrupted` or `not_active`, which decides nothing for that id.
- TURNS-76: A line refused as `stale` is no decision: his call is told what was said since, as for `continue_speaking`.
- TURNS-77: A `line` or `style` that is no non-empty string decides nothing, and so does a `style` without a `line` and a line in a turn that does not speak.
- TURNS-78: In a turn told the hold no sentence of that turn is playing when the line is said, so none is cut.
- TURNS-79: After the line a new hold is a new hold, as after a continue: it starts one more round in the same turn.
- TURNS-47: Every further hold in one spoken turn, after a go on or a short line, is
  decided as the first: a decision does what it did for the first, and no decision drops what waited and he says
  nothing. A further hold that is wordless is no hold to decide: it starts no round, and what waited plays at its
  going on. The rule covers a hold decided by a round beside the running turn and, in a turn told the first hold, a
  second hold decided by a round beside that turn.
- TURNS-32: After he went on, a call of his is not sent while people said words no round told him; its result says
  so (`sent` false, `talked_over`).
- TURNS-100: A call or skill read that waited through a wordless hold goes out at its going on and its result tells he
  went on (TURNS-93); no later round or turn tells it again.

## Pictures

Decided by the head.

- TURNS-33: A tool result may carry one `image/jpeg` block: the model sees it in each later round of that turn, and the
  history tells the call with `"image": true`. Another media type, a second picture or data that is no JPEG
  is an unusable answer; audio and resource blocks are ignored.

## Places with a view

Ruled by the operator.

- TURNS-34: A place whose standing has `serves_view` is read through its view (newest state: `revision`, whether it
  waits for him, the app's `state`) and its window (lines). After every standing read he reads the views of
  his active view places, then the windows.
- TURNS-35: A window's new lines enter his history before that wake's view; a line newer than the view's revision is
  told before it. Every revision he reads enters his history once.
- TURNS-36: An app that lists no window beside a view, or answers its read as unknown, costs no turn and no failure.
- TURNS-153: A turn a view woke ends once the last call of a round answered without an error and the view, read on the
  loop's session after that answer, no longer waits for him (`PlaceView.awaits_you`).
- TURNS-154: No further model request is sent, the turn is answered with the usage of the requests it made, adds its
  message and starts no pause, and his next turn tells those calls with their answers.
- TURNS-155: The view still waiting at the same or a new revision, an error answer, a held or bounded call, or a failed
  view read leave the turn going as today. A turn lines woke is unchanged, and so is speech.

## How a view turn ends

Decided by the head.

- TURNS-156: A view the app no longer shows him does not wait.
- TURNS-157: A turn asks to end only when the last answer of a round enters his history: an act relayed to an app, a
  skill read, a load that loaded tools.
- TURNS-158: A lookup (TURNS-41) and a load that found nothing waiting enter nothing, so a round whose last call is one
  goes on, and his next turn can tell every call.
- TURNS-159: Once a call of the turn was held back the turn goes on, since the hold-back holds no later news and a later
  round could end without it; an error answer leaves only its round going.
- TURNS-160: The turn's own view read enters nothing into his history: the loop's reads alone take views (TURNS-35).
- TURNS-161: A turn a view woke writes in the call after its act only while TURNS-153 leaves it going.

## Pauses and retries

Decided by the head.

- TURNS-37: A turn that ends without an answer (the gateway refuses or fails it, a limit is exceeded) pauses all his
  turns: 1 second, doubling with each such turn in a row, up to `budget_pause_cap_seconds` for a spent
  budget and 30 seconds otherwise, logged once as `turns.paused`.
- TURNS-38: After the pause the place is due again with what the turn was for, joined with what arrived meanwhile. A
  place he left gets no turn, and a turn cancelled by his leaving or running at a kill is not retried. A
  stop (a SIGTERM or a lost lock) hands a turn it cut to the new holder only if the turn had relayed no call
  and sent no sentence, since a line said twice is worse than one unanswered. The first turn with an answer
  ends the pausing.
- TURNS-167: A turn that no line made due, but a hold or a place that fell free, is never due again; the next read
  decides a hold.
- TURNS-162: A lost stream, a backoff or a suspension drops no due place; while its app's loop waits to retry, a
  due place is claimed by nobody and holds up no other place.
- TURNS-163: Once the app is read again, a due place he still holds gets its turn, joined with what arrived
  meanwhile; a place he left or lost gets none.
- TURNS-164: A turn cut by the end of its loop's session (a lost stream, refusal or token renewal) is due again
  as TURNS-38 says for a stop.
- TURNS-165: For that rule and for a stop, a sentence still on its way counts as sent.
- TURNS-188: For TURNS-38 and TURNS-164 a sentence the app refused, or one dropped with it, was heard by nobody and is
  no sent sentence.
- TURNS-194: A turn that ends on a connection error, a 5xx or the own app's first 401 is due again as TURNS-38 says
  for a stop, which is also when TURNS-19 answers a line after a renewal.
- TURNS-195: A place is due again for TURNS-194 once: a second such failure drops what that turn was for. What
  arrived after it began gets its own turn. A pod that takes him over counts anew.
- TURNS-196: A request the app refused with 401 did nothing there, so TURNS-38, TURNS-164 and TURNS-194 count it as
  no call and no sentence; one that met a connection error or a 5xx counts.
- TURNS-166: A due place of an app the configuration no longer has him take turns in is dropped at his takeover.

## Recall

Ruled by the operator.

- TURNS-39: With `[memory]` every turn holds `recall`, first among its tools, read only from what he kept in the turn's
  own app and place, every visit of it: lines, views, his calls with their results and his sentences.
- TURNS-218: `recall` takes a string `text` and, where he gives them, `person`, `since` and `until`.
- TURNS-40: An entry matches when its words hold every word of `text` (Postgres full text, `simple`: no stemming); a
  `text` with no word matches every entry. `person`, `since` and `until` narrow the matches.
- TURNS-87: The words of an entry are a line's and a sentence's text, a view's state values, a call's tool name, its
  arguments' values and its result's text, never a key, a kind, an app or a place name.
- TURNS-88: Only entries from before his history are given: those of the record below the ordinal his history begins
  at, and the record's lines no turn was told, first read before his history's first entry.
- TURNS-89: The entries are given newest first, each whole as TURNS-10 says, as many as fit `lookup_bytes`, with
  `older_dropped` when more matched.
- TURNS-90: `too_large` counts the matches too large for a result on their own, so `entries` is empty when all are.
- TURNS-219: With every match too large, `older_dropped` is true only when the hits filled the row cap, so older matches
  may follow, which a lookup with an earlier `until` reaches.
- TURNS-41: A lookup takes nothing into his history and is never held back. A store that cannot answer gives an error
  result; the turn goes on.

Decided by the head.

- TURNS-215: `person` matches lines alone, his own included, by their name as told: equal to it, or holding every word
  of it, in any case; people who share a name are all given.
- TURNS-216: `since` and `until` are a day or a time, in UTC unless a time names its offset, both included whole; they
  bound an entry's `at`.
- TURNS-217: A blank or null filter counts as left out; an argument `recall` does not take, a value it cannot read or a
  `since` after `until` is an error result that names it, without a read.

## Grants

Ruled by the operator.

- TURNS-42: Which apps an agent reaches is the realm's group membership. When the realm or an app refuses him, that loop
  is suspended and resumes when the refusal ends, without a restart; a tools-only app that refuses him is
  left out of his turns and asked again every 30 seconds.
- TURNS-148: No listing lists a listening app while its loop waits out a refusal or a backoff; that loop alone reports
  the refusal. A refused listing of a listening app is reported as a failed call only.
- TURNS-149: Every other configured app is listed, tools and skills, in a session of its own beside the turn's other
  listings, whether he holds a place there or not.

## Lists kept for the next turn

Decided by the head.

- TURNS-220: A turn holds of each other app the list kept from the turns before, however old, and asks again beside
  itself for the next turn. A turn that finds no list waits for the listing.
- TURNS-221: That asking ends with its turn, which does not wait for it. Cut, it leaves the list from before; failed or
  refused, it leaves none, and a refusal counts from the next turn on (TURNS-42).
- TURNS-222: A listening app's list is dropped when its loop takes a tools notice, parks or loses its session. What was
  asked before the drop is not kept; a renewed stream drops nothing.
- TURNS-223: A kept list grants nothing: the app judges each call, and a call to a tool it no longer serves fails as
  any call there does (TURNS-19).
- TURNS-224: Where the app sends no notice, no stream was open or its loop has not taken the notice yet, changed tools
  reach his turns at other apps only after an asking that was not cut.
- TURNS-225: Kept lists are one agent's own, in memory only; a pod that takes him up starts without any.

## Tokens

Decided by the head.

- TURNS-190: While a pod serves an agent, it keeps his token for each scope in memory, shared by his loops, turns
  and hold decisions, and asks the realm again at first use once 60 seconds of its lifetime remain (agents'
  `RENEWAL_MARGIN_SECONDS`).
- TURNS-191: No session is opened and no call or listing is started under a kept token once 60 seconds of its
  lifetime remain, so a right withdrawn at the realm can be used for new ones until then.
- TURNS-192: A session, call or listing already started, and an open listening stream, end on their own bounds.
  At a lifetime of 60 seconds or less every renewal asks the realm.
- TURNS-193: An app's 401 or 403 to a turn's request in a session of its own drops the token: the refused request is
  not sent again, and the next one carries a new token.

## Turn state

Decided by the head.

- TURNS-43: Through the app's `set_turn_state` a turn states at its place that it is thinking before its first round,
  and once it ends what its end calls for.
- TURNS-110: A turn's end states that his turns answer after an answer, the gateway's refusal (`budget_spent`, `busy`,
  `not_enabled`) after one, `unavailable` after any failure.
- TURNS-111: A cancelled turn states again what the last turn end in this seat stated, that his turns answer when none
  did; at a seat he no longer holds nothing is stated, the runner's stop included.
- TURNS-112: A turn the runner's stop cuts restates the last turn end in this seat, that his turns answer when none
  did, on its own session within the first half of `cancel_margin_seconds`; his last write takes the second half.
- TURNS-113: A stop statement the app has not answered within the first half of `cancel_margin_seconds` is cut and kept
  as unanswered with the cancelled code, which the last write keeps.
- TURNS-114: One app's statements go out in order, so a turn's thinking never overtakes the end of the turn before it.
- TURNS-115: A refused or failed statement, or one the app does not answer within its `call_seconds`, is logged as
  `turn_state.failed` and the turn goes on.
- TURNS-116: A seat whose app answers that it serves no `set_turn_state` is logged once and gets no more statements
  until he no longer holds it; a new seat at the same place starts with nothing stated.
- TURNS-44: Once the loop stops taking turns in an app, at a suspension or a backoff past its first retry, it states
  `unavailable` at each seat he holds there, on a session of its own while it waits to retry; a blip that
  recovers on its first retry states nothing. The next full pass of standing, accepts and windows states
  at each held seat its last turn end in this seat again, that his turns answer when none did; so does the
  first full pass after a session that ended with a statement failed or in flight, and so does the runner's stop
  while that is still due and `unavailable` does not stand. Where `unavailable` stands, the stop states nothing
  more, because no full pass went through since: `unavailable` is what the app holds. Stating `unavailable`
  stops at the first seat whose statement the app does not answer.
- TURNS-109: With `[memory]` each statement sent is kept as a `turn_state` with its arguments and the app's refusal or
  failure code, once across write retries; without `[memory]` nothing is kept.

## Decisions and lookups kept

Decided by the head.

- TURNS-133: With `[memory]` each `continue_speaking` and `stop_speaking` sent for him is kept once as a `hold_decision`
  with the hold's id, how it was to end, the `line` and `style` of a short line and the changes he was told.
- TURNS-134: A `hold_decision` keeps the app's answer: `decided`, `stale`, `gone`, `not_active`, `not_served`,
  `refused` for a short line the app refused for another reason, or the code of the failure that left it unanswered,
  `cancelled` where his stop cut the request.
- TURNS-135: The runner's own stop of a hold his turn left undecided is kept as a `hold_decision` that ends `dropped`
  and names no changes.
- TURNS-136: With `[memory]` each lookup of his is kept as a `lookup`, once across write retries, with its `text`,
  `person` and asked range where the lookup took them, and the ids of the rows its result showed, newest first.
- TURNS-137: A lookup that gave no result is kept with why: `deciding_first`, `spent`, `text` for a text that was no
  string or too long, `arguments` for another argument it does not take or cannot read, or `store_unavailable`.
- TURNS-138: A `hold_decision` and a `lookup` are found by no lookup; `memory list` shows their kinds, and `memory erase`
  and the sweep past `keep_days` remove them. Without `[memory]` nothing is kept.
- TURNS-151: Each act of his (a call, sentence, skill read, tool load, `turn_state`, `hold_decision`, `lookup`) is kept
  with him as speaker and origin, and the `present` served for its place when it went out as present.
- TURNS-152: Those parts are unknown where the app served no `present`, the place's window was lost, or the place was
  joined or resumed and not read since; his own are unknown until a token is granted.
- TURNS-207: A sentence the app took names as present only those who were also present when the app took it.
- TURNS-208: The audience of a call, a sentence, a skill read and a tool load is him and those of its turn's listeners who
  are in that `present`; that of a block is him and all listeners of its turn.
- TURNS-209: The audience of a `turn_state`, a `hold_decision` and a `lookup` is that `present`; no turn is told them.
- TURNS-210: The audience is unknown too where the turn's listeners were, and a sentence's audience and present where the
  place's `present` was unknown when the app took it.
- TURNS-211: A hold round reads listeners of its own as it begins; they stand for the turn's in what answers its hold.
