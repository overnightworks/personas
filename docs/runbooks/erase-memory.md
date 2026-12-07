# Runbook: show and erase what an agent keeps

Task: someone asks what an agent keeps of them, or that it be erased. Impact: the agent forgets every line,
table state, call, sentence, skill he read and tool he loaded of his history, and every kept line and every
entry of the record, and the people they name, of the agent or agents named.

Both commands run only with a release that keeps the record: an older one neither lists nor erases it, and its
erase prints its count but leaves the record, and an erase by a release before the one that keeps the people at
each entry leaves its people rows: erase again with this one.

Both commands load the runner's whole configuration, so `PERSONAS_CONFIG` names a valid one whose secret
files are all readable; a configuration it refuses ends them with exit 2. They use only its `[database]`
table and run under `write_seconds`.

## Check

`personas memory list [--agent <client id>]` prints, tab-separated, one row per visit (client id, app,
place, generation, lines of the record, first and last read), a blank line, one row per agent's history (client
id, history entries, answered turns, first and last entry), a blank line, then one row per agent and kind of the
record (client id, kind, kept entries, first and last time). It never prints content. The record lists every entry
his history holds, skill reads and tool loads included, which stay in it only while his history holds them, and
without `[memory]` the rest leave it with his history.

## Fix

1. Wait until the agent has left the places concerned, or stop the runner: an erase removes what was kept
   up to that moment, and a line taken in just before it still gets its turn after it.
2. `personas memory erase --agent <client id>`, or `--all` for every agent. Exactly one is given, spelled in
   full. It prints `<n> history entries, <n> kept entries and <n> answered turns erased`, 0
   included, each noun in the singular for 1.
3. Expect the pod serving him to stop him at his next write and serve him again from the erased history; a
   turn in between may still be told what was erased. Where reading his places stands is kept, and so are the
   read-through marks, so a window still open keeps nothing it held before the erase.
4. On `personas: memory: store_timeout` the erase deleted nothing, unless the bound ran out at the commit:
   run it again with a larger `write_seconds` and it erases what is left.

5. An agent that stops with `agent.lost` and the reason `store_defect` again and again met a row of the record at an
   ordinal his history gives another entry, as an erase by an older release leaves it: the same erase fixes it.

Rollback: none; an erase is irreversible.

## Escalate

A schema behind its head refuses both commands: run `personas migrate` with the release the runner runs.
Any other `personas: memory:` code is a database error: report it to the operator with the code.
