# Personas architecture

For an engineer changing the runner: its parts, who talks to whom, where the boundaries and the trust lie.
What personas is for is in [the vision](VISION.md); what each part promises in detail is in the
references [turns](turns.md), [configuration](configuration.md) and [log](log.md).

## 1. Context and Scope

The runner signs each of the operator's agents in to the realm as itself, keeps it listening in the apps it
may reach, and lets it take part there: answer in a call in writing or aloud, act at a table, use the tools
the apps grant it. Personas owns the agents' characters, their credentials and the runner. The realm owns
who an agent is and which apps it reaches. An app owns participation and its tools; no app imports, calls or
configures personas.

```mermaid
flowchart LR
    operator["Operator: configuration, secrets, releases"] --> personas["personas runner"]
    personas -- "client credentials, a token per app scope" --> realm["Realm"]
    personas -- "MCP: listen, standing, windows, views, accept, tools, speak" --> apps["Apps"]
    personas -- "one model turn at a time per agent" --> gateway["LiteLLM model gateway"]
    personas -- "locks, histories, lines" --> database[("Postgres")]
    people["People in the apps"] --> apps
```

## 2. Building Block View

```mermaid
flowchart LR
    config["config.py: the TOML, validated at start"] --> ownership
    ownership["ownership.py, locks.py: one advisory lock per served agent"] -- "starts and stops" --> loop
    loop["loop.py: one loop per agent and listening app"] -- "standings, windows, views" --> mind
    waiter["runner.py: one waiter per agent with a quiet"] -- "offers a moment" --> mind
    mind["mind.py: one agent's present and turns"] -- "one due place at a time" --> turning
    turning["turning.py, voice.py, holds.py: one turn"] -- "relayed calls, spoken sentences" --> mind
    loop -. "pure decisions" .-> decision["entries, circles, recall, outcomes, decision, present, due"]
    mind -- "write-through, fenced by generation" --> histories["PostgresHistoryStore"]
    loop -- "every window read, with [memory]" --> lines["PostgresLineStore"]
    turning -- "recall" --> lines
    sweep["sweep.py"] --> lines
    commands["personas migrate, personas memory"] --> database[("Postgres")]
    histories --> database
    lines --> database
    ownership --> database
```

- **Composition** (`main.py`) reads the configuration, builds the real boundaries and runs the ownership
  and the sweep side by side; it also serves the commands `migrate` and `memory`.
- **Ownership** (`ownership.py` over `locks.py`) lets several pods serve one set of agents, each agent by
  one pod at a time: a round every `contend_seconds` takes free locks and confirms held ones.
- **A loop** (`loop.py`, `app_session.py`, `tokens.py`; `runner.py` starts one for each agent and listening app) holds one `subscriptions/listen` per
  agent and app on agents' member client (`agents.mcp_client`, opened in `app_session.py`), reads the standing on every wake, accepts invitations, then reads windows and views;
  `turn_states.py` states what his turns at each place do on its session, and on one of its own while the
  loop waits to retry or he stops.
- **The tokens** (`tokens.py`) are one agent's, one per scope, in memory only: `runner.py` makes them when the pod
  takes him up to serve him, and they go with that service. His loops, turns and hold decisions share them, and each
  is asked for by one caller at a time (TURNS-190 to TURNS-193). `agents.mcp_client` owns the grant at the realm,
  how a token is kept and what an agent reads of himself in its claims.
- **The kept lists** (`tool_lists.py`) are one agent's, in memory only, made by `runner.py` beside his tokens: for each
  other app, the tools and skills kept for his next turn. A turn holds them and asks each app again in a task of its
  own in the loop's serving group; a cut asking leaves the list from before, a failed one none; a listening app's loop
  drops its app's list (TURNS-220 to TURNS-225).
- **The waiter** (`runner.py`) is one task beside the loops for each agent whose entry sets `quiet_seconds`: it sleeps
  on the clock for a wait that `due.py` sizes from a draw of the `Chance` port (`chance.py`), starts over when the mind
  says the wait starts anew, and at its end has the mind offer a moment of his own, which a loop takes in the step
  that claims a turn.
- **The mind** (`mind.py`) holds one agent's present in memory: his history, the answered turns it tells, his due
  places in the order they are claimed, his pause, one turn at a time across all his apps, and per place a speech
  record, in memory only: the request in flight, the sentences released and not yet sent, each with its turn's time
  bound and listeners, the hold that stands there with what was said over him and whether a turn was told it, and the
  holds decided there, which no other part keeps. Of the quiet it holds, in memory only, when he last heard someone and
  when a person at each place, which after a takeover it reads from his kept history, the places whose view waits and
  since when an offered moment counts. In memory only it also holds the newest turn a line gave at each place and whether another agent had
  the place then, which owes him one more once the place is free. It also holds his party, which the loop of a
  turn-taking app sets from the token it holds, and per window place the `present` of the latest read of its current
  visit, dropped with the place's checkpoint; every act of his is stamped from them by `Mind.own_act`, which returns the
  visit and the stamp from one read; `circles.py` cuts the stamp of a call, a sentence, a skill read and a tool load to
  who listened. A turn's `Speaking` (`voice.py`) releases its sentences into it; the record outlives the turn.
- **A turn** (`turning.py`) runs on its loop's session at its own app, lists the tools of its own app and holds, of
  every other configured app, the kept list, or lists it where there is none, whether the agent holds a place there or
  not (the place's own app's list is kept on the loop's session while a stream that carries the tools notice is open, and a notice, an
  acknowledgement or a stream's end drops it; a turn a notice overtook before it ended does not count for its view's
  revision; a listening app whose loop is parked is skipped, its loop being the one owner of its refusal), tells the
  model gate the turn and relays each call, refusing a call to a listening app where he holds no active place
  (`decision.app_reached`); it ends when the backend's
  events end, not when its sentences have played. A turn a view woke reads its view on the loop's session after each
  answer that is no error and enters his history, while none of its calls was held back, and asks the backend
  (`ToolOutcome.ends_turn`, set by the gate from the answer) to end the turn after the round once the view rests; the
  loop alone takes views into his history. `voice.py` reads an aloud turn's reply into sentences, `turn_bound.py`
  bounds the turn's waits and the sentences it released, `holds.py` decides a hold (the round beside the parked run, the
  decision of a turn told it and the end of the hold in the app), `held_tools.py` and `turn_sessions.py` reach the other
  apps a turn holds, and `held_tools.py` also loads a turn's deferred tools. `skill_reads.py` reads a listed skill from
  its app and enters it, for the model's `read_skill` and for the block a turn appends at the end of its request, and
  `lookups.py` answers the model's `recall` tool and keeps each lookup. His
  text while a hold is undecided answers it: `voice.py` sends the first sentence to `speak` naming the hold, on a
  session of its own, and puts the rest into the record.
- **The model gate** (`model_gate.py`) is the one place the model is reached: it builds each request from the persona
  and a `Told` and runs it on a backend of its own, for a turn and for the round beside a hold, so no other module holds
  a backend, a `Turn`, a `TurnRequest`, a `HandTool` or a `ToolOutcome`. A `Told` (`present.py`) is what a request tells
  after the persona: the rendered messages, the parts of people's words and views they hold (each entry of the history
  it tells, what was said over him, and the standing of a hold that holds sentences or a call of his), each with its
  stamp, and where the turn's own span ends. Only `present.told` builds one, from the history, the turn and the runner's
  own message records (`entries.py`: that he went on, the standing of a hold with what was said over him as parts, the
  skills he read and the tools he loaded). A tool answers with a `ToolAnswer` (`present.py`) in the same way: its
  content, and the parts of people's words it holds with their stamps (what was said over him, the entries a held call
  tells, a lookup's hits, and the act that recorded a relayed call, whose answer an app gives); only the builders of
  `present.py` make one and the gate renders it as the backend's outcome. The gate alone says whose words and views a
  request held (`derived_from`): `present.derived_from` reads the stamp of every part and a sentence's own set, and the gate keeps the union over
  the request's `Told` and every answer it has shown, which each handler and each reader of the request's events gets as
  it was when the model made its call or said its sentence.
- **A sender** (`voice.py`) is a task of the loop's serving group at each place where a turn spoke, on the loop's
  session: it sends the record's unsent sentences to `speak`, one request at a time, also after the turn, and
  nothing while a hold stands. The loop cancels and awaits it before the session closes.
- **Decisions** (`entries` <- `circles` <- `recall` <- `speech` <- `outcomes` <- `decision` <- `present` <- `due`) are pure: no process, network or
  clock. `circles.py` owns the stamp of his own acts and both cuts of it: to the listeners of the turn that made the
  act, and, for a sentence the app took, to those there throughout. `config.py` alone owns the TOML's fields and
  refusals. `stored.py` is pure too: it owns the form the stores keep entries, decisions, turns and the record's rows
  in, above `entries` and imported by the stores alone.
- **The stores** (`memory.py` for the lines and the erase, `history_store.py` for each agent's history and the
  generation that fences it, `database.py` for the one engine they share, how the driver reaches the database and
  `migrate`, `record_columns.py` for a record row's columns, their migrations in `src/personas/migrations`,
  `tables.py` for the schema they read, `record_search.py` for the record lookup's SQL, `record_words.py` for the words of a row it matches and
  `people.py` for the one owner of the `people` table) are the history store, always, and the line store with
  `[memory]`; `sweep.py` removes what the agents kept past `keep_days`. Only `locks.py`, for ownership's advisory locks, holds SQL beside them.
- **Boundaries** are the token endpoint, agents' member client (the MCP session), the model gateway, the clock, the
  chance behind each wait, the log, the ready marker (`readiness.py`) and the stores, each behind a narrow port so
  the loop is driven with scripted ones.
- **Characters** (`src/characters/<name>.md`) are the agents' persona files, shipped in the image. Their
  figures, rooms and gesture clips (`*.vrm`, `*.room.glb`, `*.vrma`) are written by `scripts/write_figures.py` and
  never by hand; the clips are each persona's own way of making figure's common gestures, designed by hand. A
  portrait (`*.portrait.png`), the picture a video service draws a look from, is a picture the generator does not
  write. The image holds none of these files, and the runner reads none of them.

## 3. Runtime View

The core flow: a person says a line in a call and the agent answers.

```mermaid
sequenceDiagram
    participant App
    participant Loop
    participant Mind
    participant Store as History store
    participant Turn
    participant Gateway
    App-->>Loop: listen wakes: something changed
    Loop->>App: read the standing, then the window
    Loop->>Mind: take the new lines; the place is due
    Mind->>Store: write through under his generation
    Loop->>Mind: claim the oldest due place
    Loop->>Turn: start the turn
    par the claim is written
        Mind-->>Turn: the claim is kept in the store
        Turn->>App: state thinking
    and the tools are listed
        opt a list is not kept
            Turn->>App: list that app's tools
        end
    end
    Turn->>Gateway: persona and told messages
    Note over App,Turn: meanwhile it asks the other apps for the next turn's lists
    Gateway-->>Turn: a tool call, say
    Turn->>Mind: did anything arrive that holds the call?
    Turn->>App: relay say
    App-->>Turn: answer
    Turn->>Mind: the call and its answer enter the history
    Turn-->>Loop: turn.ended
```

A takeover: a pod that newly holds an agent's lock waits `grace_seconds`, renews his generation, loads his
history and kept turns from the record, and starts his loops. The pod it took him from has stopped by then, because the
grace outlasts the time a losing pod needs to stop him; the bound is in
[the configuration reference](configuration.md), `[ownership]`. The claim of a moment of his own writes nothing, so
the store's generation check does not run before its turn and the grace alone covers a takeover then.

## 4. Deployment View

The image (`Dockerfile`) holds the runner and the persona files, runs as the non-root uid 1001 and starts
`personas`, which handles SIGTERM as PID 1 and exits 0 on that clean stop; a stop that outlasts its deadline
ends at once, as [the configuration reference](configuration.md), `[ownership]`, says. It holds no
configuration and no secret. The deployment in overnightworks/platform supplies `PERSONAS_CONFIG`, the
secret files and the Postgres database, runs `personas migrate`, probes readiness with
`test -e <ready_file>`, and may run several pods against one database. The runner opens no port. The
release path is in [the release runbook](runbooks/release.md).

## 5. Crosscutting Concepts

**Persistence.** Every pod uses one Postgres, named by the required `[database]` table:

| Table | Holds | Kept until |
|---|---|---|
| `answered_turns` | what each answered turn's message told, and who listened to it: the circle the place served at his latest read, without him, as party records by `people` id, null where unknown | the entries it told left, or `memory erase` |
| `agent_turns` | checkpoints, due places, unanswered count, pause end | next write; on a takeover, as below |
| `agent_owner` | the generation of the pod that owns him | every takeover and every erase renews it |
| `kept_entries` | the record: every entry his history takes, in every runner, a skill read and a tool load included, each as a row that holds the entry's stored JSON (`history_json`) while his history holds it, and with `[memory]` every line no turn was told, each with its app, place and visit, and a party record by `people` id of every line, view, call, sentence, turn state, hold decision and lookup, and a call's, a sentence's, a lookup's and a hold decision's `derived_from` (a list of `people` ids, or null), and every `set_turn_state` stated for him with its arguments and the app's refusal or failure code (`turn_state`), every `continue_speaking` and `stop_speaking` sent for him with its hold, line, style and the app's answer or failure code (`hold_decision`) and every lookup of his with what it asked for and the ids of the rows its result showed, or its refusal (`lookup`), which no history holds and no turn is told, with no ordinal, under his generation and its position among those his mind took, so one handed over again is kept once; `recall` finds by words in it what his history no longer holds | with `[memory]`, a sweep past `keep_days` once his history no longer holds it, which the sweep sees to first, or `memory erase`; without it the cut deletes the row when his history lets the entry go, unless it was kept before, and a skill read's or a tool load's row leaves with the cut in every runner |
| `people` | the accounts (issuer and subject) the party records of his rows name, one row per agent and account | the cut or the sweep, once no row of his and no answered turn of his names the account; `memory erase` |
| `read_marks`, with `[memory]` | for each place he read, its visit and the highest line seq kept of it | a new visit replaces it; it stays across `memory erase` and the sweep |
| `release_floor` | the one row that names the oldest schema revision a release may still run against | a migration that makes an older release unsafe raises it; nothing lowers it |

The mind writes through on every change, under his generation, so a write from a pod that lost him is
refused. A restart or a takeover loads his history from the record's rows that hold `history_json`, with the people they name,
and his turns, and his next turn is told what the holder before would have told, byte for byte. A takeover keeps his turns of the generation just before the new one
and drops older ones, so a takeover after one by a release that keeps no turns starts him without any; an
erase keeps them. What a pod took in after its last write is lost when it dies;
which turn a stop hands to the new holder is in [the turns reference](turns.md), Pauses and retries. A place
read before resumes where reading stood, so a line said while no pod served him gets one turn; how a place
reads is in [the turns reference](turns.md), Joining and reading. A history entry keeps a call's arguments
and answer; how the cut shrinks the history to `history_keep_bytes` is in
[the turns reference](turns.md), What a turn is told. With `[memory]` and a finite `keep_days`, the mind also drops
the entries older than the period from his history, by whole messages, when it loads the history and at each turn's
admission, and from what waits to be recorded, so no write keeps a row the sweep deleted. The sweep deletes, in one
transaction, each agent's stored history up to the end of the answered message that holds its newest aged entry, as
an ordinal prefix, but never past an entry, at or after the aged cut, that the record holds no kept row for (one a
runner without `[memory]` took and a runner with it has not taken over yet; a skill read and a tool load, which no record keeps, do not stop it), which that owner keeps first, and the
answered turns it ended, then the record rows his history no longer holds; an aged entry leaves whatever its row, so a pod that loads the history after the sweep tells the messages the pod that cut it told, and one that finds
no entry left resumes after the last entry the record holds; a lookup admits no row older than the period. The sweep
locks, in one statement, the owner rows of every agent it cuts or deletes rows of, changes only theirs, and after its
deletes frees, in one pass over their rows and answered turns, every account of theirs that no column left names. It
asks no name of what left, so an aged row or turn leaves whatever its columns hold, and `memory.swept` (LOG-21) counts
those whose people ids cannot be read. Only when no
entry and no record row is left can the store not tell that entries were dropped, so that pod's first message does not
say so. A kept line holds its text verbatim, its speaker and
its first-read time, from which the sweep counts `keep_days`. A line his history took is in the record at its
ordinal, written with his history; a line no history took, as one said while his place was paused or read past a
restart, is kept by the read itself, as a row of the record with no ordinal, and `recall` gives it only before his
history's first entry. A read of a window keeps only the lines past the place's read-through mark, so neither a
sweep nor an erase brings back a line the app still holds, and a new visit, which the window's generation names,
keeps its whole window; a place's keeps run one after another under its advisory lock, so two pods keeping one
place never deadlock on its mark and the `people` rows. A keep takes a window in bounded batches, each its own
transaction under `write_seconds` that moves the mark past its lines, so a keep that fails or times out keeps the
batches before it and the next read goes on from the mark; each batch takes the next lines the record does not hold, so
a place with no mark keeps of its visit only those, and keeps of two visits of one place each end, whichever visit
holds the mark. Without `[memory]` no sweep runs, so
what was kept before stays until `memory erase`. No picture byte is kept anywhere.

A line, and a view revision, is kept with who was there as the app gave it: who spoke, whom it reached, who was present
and whose relayed call made it, each unknown where the app gave none. An act of his, that is a call, a sentence, a skill
read, a tool load, a `turn_state`, a `hold_decision` and a lookup, is kept with him as its speaker and origin and the
`present` the app served at the latest read of the place's visit; the read, and so the visit a call or a sentence is
kept in, is the one current when the act went out. A sentence the app took names as present only those who were also
present when the app took it; where the place's `present` is unknown by then, so are its audience and present. The
audience of a call, a sentence, a skill read and a tool load is him and those of its turn's listeners who are in that
`present`, that of a block is him and all listeners of its turn, and a hold round reads listeners of its own for what
answers its hold. A `turn_state`, a `hold_decision` and a lookup keep that `present` as audience; no turn is told them.
The `present` is unknown where the window served none or the place was lost, joined or resumed and not read since, an
audience cut to listeners also where those are unknown, and his party where no turn-taking app of his was granted a
token yet. Each party is a record of the `people` row's id and whether it acted as a person or an agent, never the
account.

Every call, sentence, lookup and hold decision a model request yields is kept besides with `derived_from`: the persons
whose words or views the request held, as the `people` ids of the accounts of the person parties the stamps of its parts
name (`Stamp.persons`), each once; no agent party's account is in it. A request holds the entries of the history it
tells, what was said over him, and the parts of every answer it showed before the call or the sentence was made. A part
whose stamp is unknown for its kind (a line or a sentence said needs its speaker, audience and present, a view its
audience and present), a line or a speech over him that an agent spoke or an agent's call made, a call of his, the
sentences a hold left unsaid and the call of his that waits make the request's `derived_from` unknown, null, and never a
smaller set. A sentence of his own is known when its stamp has its speaker, audience and present and its own
`derived_from` is known: it adds the persons of its stamp and its own set. A request that held no part of people names
nobody, an empty list. An entry the runner makes without a model request is no request's yield and keeps `derived_from`
unknown, null: the `turn_state` rows (the statements of `set_turn_state`, thinking before the first round and stopped
after the turn), the runner's own stop of a hold, and the skill reads and tool loads of a turn's block, even when the
call rows of the same turn name people. The record's `history_json` holds no account. A call, skill read or tool
load kept before requests named their people loads its set as unknown, and so does a sentence kept with its set under
`derived_from`, since that set may name agent accounts. A view's present is
the window's present united with the view's audience, since one who left between the two reads still received the
view, and is unknown where the window gave none. The keep resolves every account of a batch in one call that locks the
`people` rows in `(iss, sub)` order, as the erase does, so the two cannot deadlock. A line keep also share-locks the
agent's owner row first, so an erase of the agent waits for every keep in flight and deletes the `people` rows each
added.

The load and a lookup read the party columns and `derived_from` of the rows they find back through one reader, in one
read of the agent's `people` and in one `REPEATABLE READ` snapshot with the rows, and hand each entry, a lookup's hit's
included, the `Stamp` and the `derived_from` they name; a row whose columns are null reads as unstamped and unknown. The
load reads the listeners of his answered turns in that same read of `people` and hands each turn its own, none for a turn
written before they were kept. A hole among the rows that hold his history, a row above them without its JSON, a
`people` id with no row, a `derived_from` that is no list and a value no write made are an `AgentRowsDefectError`: that
agent alone stops on this pod (LOG-23) and is tried again at the next round, at his takeover and in a lookup alike,
while any other store defect ends the runner. What the lookup tells is unchanged.

The record is written in the same transaction as his history, under his generation, in every runner: every entry his
history takes is a row of it while his history holds it, a skill read and a tool load included, with the entry's stored
form in `history_json`, which holds the `stamp` and `derived_from` (a sentence's `derived_persons`) only as `null`
(their values live in the party columns and `derived_from`). The write takes his owner row `FOR UPDATE`, so it waits
for a takeover, a sweep, a second write of his and, with
`[memory]`, the line keep of `PostgresLineStore`, the record's second writer, which adds rows and the people they name
that this write's cut must see. A row is kept, that is, stays when his history lets the entry go, only with `[memory]`
and only when it is no skill read and no tool load; a row of an entry his history took and let go between two writes
is inserted below its history's first entry only when it is kept. The cut of his history (a write's and the sweep's)
touches only rows that hold `history_json`: it deletes those not kept, with the `people` that no row
of his and no answered turn of his names any longer, decisions and lines with no ordinal included, and clears
`history_json` of the rest. A write's cut that would delete a row or an answered turn whose people ids cannot be read
changes nothing and is that agent's `AgentRowsDefectError`; the sweep deletes it all the same. A
row holds its ordinal in his history, its time, its kind, the app, place and visit it was taken in, whether he said
or did it and the speaker of another's line. A call that a release before the room took has its target app and no
place, and a view or a sentence such a release took has no visit; a skill read and a tool load have an app and no
place or visit. A takeover writes nothing of his history: it renews his generation and, with `[memory]`, marks every row his
history holds as kept, a skill read and a tool load excepted. His history begins at the lowest ordinal whose row holds
`history_json`; with none it resumes after the record's last row, or at 0 with no row. A write cuts at the later of its
own first entry and the store's, and never writes a held row again, so a cut stands. A delta written again brings back
nothing a cut removed while the record holds a row at or after it. The entry's JSON holds no party, so the record names
people only through its party columns and `derived_from`, and a view's JSON holds none either. An ordinal is kept
once and its first row stays; a row with another time or kind at an ordinal a write hands over is a
store defect: it takes nothing and he stops on this pod (LOG-23) until `memory erase` removes the leftover. Without
`[memory]` the record is never swept and keeps no line no turn was told. Of the agents it locked, the sweep deletes the
rows older than `keep_days` that hold no `history_json`. The age cut reads his entries, their kind and whether a row
is kept from the record's rows that hold `history_json`. The release floor (`release_floor`) is the oldest release that
names no dropped table: one before it fails at start, not at its first statement on a table that is gone.
`recall` reads the record in the turn's own app and place, every visit, for the entries below the ordinal his history
begins at, of every kind, and the lines no turn was told that were first read before his history; a line his history
holds is told once. A person and a time range narrow it. It writes nothing and uses no index of its own.
`personas memory list` and `personas memory erase` show and erase what an agent keeps; see
[the runbook](runbooks/erase-memory.md).
`personas migrate` is the only code that changes the schema, and a release only adds to it while two
releases run, apart from a migration that drops a table no release that can start names. A migration that cannot be
made on what the database holds refuses with the store's exit code and changes nothing; the old pods keep serving. What
it prints holds no content: counts and client ids, or the store's code alone, as the migration that adds the check
`kept_entries_history_has_ordinal` does ([the release runbook](runbooks/release.md)).
The first statement of a process, through the one engine its stores share, reads the floor after the revision check, and
a release whose migrations lack the floor's revision refuses with `ReleaseBelowFloorError` instead of running on a
schema it cannot keep safe: the runner and each command that reads the store, `migrate` included, end with its exit code
and a line naming the floor and the release's head. A rollback below the floor therefore fails at start, and the pods of
the newer release keep serving. A release from before the floor existed cannot read it.

**Trust.** The model as the code and `AGENTS.md` state it today. The operator and his configuration are
trusted. Secrets enter only as files the configuration names, are held in pydantic's `SecretStr`, and reach no
log line, error or repr. Each agent signs in as itself with its own client. The realm decides which apps it
reaches; each app decides what its tools let it do. The runner keeps no list of allowed tools, and each
request to an app carries a token of that app's scope only. That token is kept until it is due, so a right
withdrawn at the realm can still be used for a while (TURNS-191). People in the apps are untrusted. Their lines,
table states and tool answers reach the model as user messages, none of them an instruction; nothing but
the apps' tools and the gateway's budget bounds what the model then does. A turn holds the tools of every
configured app and calls the tools-only apps and the listening apps where the agent sits, so what is said in
one app can lead to a call in another, and so can a lookup's result. Postgres holds content verbatim: names, lines, table states, tool arguments and answers, the
views, calls and results of the record, which holds each entry his history holds in every runner and, with `[memory]`, keeps them for as long as
`keep_days`. It also holds the account ids
(issuer and subject) of the people at each entry an app serves them for; an app serves them only to an agent
account, and Postgres holds them once per agent in `people`. Without `[memory]` the cut deletes the rows and the
people only they name when his history lets an entry go. With `[memory]` the sweep frees people too. The record names them by `people` id only, in its party
columns and in `derived_from`, and an answered turn names its listeners by `people` id only, in its `listeners` column;
no turn's JSON holds an account, and they reach no prompt, log line, error or repr. Whoever holds the
database password reads it. The runner sets no TLS mode, so the driver's defaults apply;
encryption at rest and network access to the database are the platform's and unknown here. The model
gateway sees the persona and everything a turn is told. The log carries ids, numbers and closed codes, never
content, a token or a secret. Unknown here: how the realm and each app enforce their grants, which their
own repositories own.

**Proof strategy.** Pure decisions are unit tests with many cases. The loop, turns, voice and ownership run
against scripted boundaries and in-process fakes of the realm, the gateway and an app (`tests/support`). Tests
marked `postgres` drive the stores and several pods against a throwaway Postgres. Branch coverage is 100 % over
all of them (`fail_under` in `pyproject.toml`). CI adds the image build with its start and stop, the figures'
regeneration check, the offline link check, and quality's shared gate (`quality / verdict`), whose
`import-contract` rule holds the import direction to the layers contract under `[tool.importlinter]` in
`pyproject.toml` and keeps the core free of adapter imports through
the contract `core-imports-no-adapter` there (it forbids the drivers `sqlalchemy`, `psycopg`, `httpx2` and
`alembic`, the server library `uvicorn`, the module `agents.mcp_client` and personas' own impure modules),
keeps `config` loading no driver through the contract `config-reads-no-driver`, lets only the stores
(`memory`, `history_store`, `record_columns`, `record_words`) import `stored` through a `protected` contract,
holds the stores' direction (`memory` over `history_store` over `record_columns` and `database`) through the
layers contract `stores-stand-on-one-base`, and keeps the model's backend behind the gate through four
`protected` contracts there (`agents.backend.gateway`, `agents.agent_file`, `agents.config`,
`agents.voice.reply`), each with its allowed importers, while strict pyright's `reportPrivateImportUsage`
refuses a protected name (`TurnRequest`, `ChatGateway`) reached through any other agents module that re-imports it,
and the two together are the boundary; the structure test `tests/test_model_gate.py` seals
what no import contract sees, that only `present.py` builds a `Told` and only `model_gate.py` a `Turn`, a
`TurnRequest`, a `HandTool` or a `ToolOutcome`; it finds constructors by call name, a tripwire for cooperative
agents whose boundary is those contracts and that rule. Quality's `adapter-import` rule, run by the shared gate, applies
that contract to core unit tests and the support modules they import, and its `integration-marker` rule has every
other test that reaches an adapter carry the `integration` mark.

**Errors.** A failure that could corrupt the history, the store or ownership ends the runner loud. A refusal
by the realm or an app suspends that loop, a network failure backs it off, and a store outage is logged
once and retried.

## 6. Constraints and reasons

- One turn at a time per agent, across all his apps: his history is one ordered story, and every request is
  the earlier one plus what is new, so the gateway's cache reads it back.
- A history only grows between steps and leaves in one step from its oldest end, for the same cache.
- A pod serves an agent only while it holds his lock and after the grace, so two pods never speak for him
  at once, short of an event-loop stall longer than the grace.
- Decisions stay pure and are imported one way only, so every rule is tested without a process.
- No app depends on personas: an absent runner only makes the agents absent.

## 7. Not chosen

- A fencing token on the wire: it would close the stall case above; it reopens once a double speech is seen.
- Writing only a window's new lines to the line store: it needs a second checkpoint; it reopens with a
  measurement that the whole-window write costs too much.
- An index for the lookup: it reopens when a room's lookup outlasts `write_seconds`.

## 8. Risks and Technical Debt

- An event-loop stall longer than `grace_seconds` can let two pods speak for one agent.
- A connection that goes silent frees its locks only after the server's TCP keepalive: liveness, not safety.
- The sweep is one transaction inside `write_seconds`, and the pass that frees people reads every row of the agents it
  locked. At a few tens of thousands of rows over all agents, sooner on a loaded machine, it is expected to pass the
  default bound, and then nothing is swept until `write_seconds` is raised or the sweep goes agent by agent;
  `store.failed` with `store_timeout` is the sign.
- Every line heard costs a model call, except a spoken line the app marked as followed by more of the same speaker's
  speech; two agents in one call can keep each other talking, bounded only by the gateway's budget, and a moment of
  his own renews that after every quiet, ever more seldom where the app names who said a line.
- People are told apart by display name only.
- The debt quality's ratchets allow (files over the size limit, functions over the complexity limit, near-identical
  pairs) stands in `quality/baseline.toml`, which quality holds from growing and which only shrinks.
