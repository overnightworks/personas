# Runbook: release the runner

Task: a change on `main` should reach the deployment. Impact: the image is the runner's release, so a
release changes the runner, its characters, their figures, rooms and portraits together. The rules it follows are owned by
[quality's release path](https://github.com/overnightworks/quality/blob/v0.41.0/docs/release.md).

## Check

1. `main`'s CI is green on the commit to release.
2. A release waits when its agents bump changes or removes a tool, record or field that a served app
   uses, or adds a tool that `docs/calling.md` requires an app to serve, until every such app pins that
   agents version or a newer one. A tool that `docs/calling.md` lets an app leave unserved does not hold
   a release, since that app answers "unknown tool". A record or field that a release only adds holds
   nothing, an optional argument of a tool included, since the runner leaves out an optional argument the app's
   declared schema does not name and logs `argument.left_out`: the added-tool clause is the only addition that
   holds. A removed, renamed or newly required argument still holds. Read each agents release's `Member-tool wire:` line,
   from the version in `pyproject.toml` at the newest `v<version>` tag up to the one on `main`. The line's
   labels (`changed:`, `fields added:`, `descriptions only:`) are read without regard to case. A name under
   `changed:` is a change, removal or addition: a name is an addition when `docs/calling.md` at the previous
   release does not list it (compare the two files), and otherwise a change or removal. A line that says
   `unchanged.` holds nothing, and so does an agents release-note line `fields added: <records>`, since the
   runner reads a standing, window and view with the keys it does not know ignored. A name the line lists
   under `descriptions only:` holds nothing either, since only the prose the model reads differs and no
   argument, result or record changes. A line that says
   `changed` and names nothing (its change is written in prose) is read by hand: it holds when a kept app
   uses the change its prose describes, judged against the previous release's notes.
   The ordering rule covers changed names only; the rules above for additions and for removed, renamed or newly
   required arguments stay. Agents' `docs/releases.md` owns the order (REL-16, REL-19, REL-20). A changed name
   holds when the release page's `**Breaking changes:**` and `**Member-tool wire:**` lines, read at the agents
   version `pyproject.toml` pins on `main`, make an app receive the change (an argument of a tool the runner
   calls, a value the runner sends). It holds nothing when the runner receives it (an answer, a resource or
   relayed-call record). A change the release page does not place on a side is read by hand against the
   changed schema and the breaking paragraph, and holds when an app receives it.
   For each name that holds, keep the served apps from the deployment's runner configuration
   (`apps/personas/personas.toml` in platform) that use the changed or removed tool, record or field, or every
   served app for an added tool, then read each kept app's `main` for its agents pin.

## Fix

1. Dispatch the `Release` workflow (`.github/workflows/release.yml`) on `main` with the version as
   `YYYY.MM.DD.N`, for example `2026.11.08.1`.
2. Expect quality's gate to refuse a commit whose checks are not green, and one whose dependencies are not
   clean that day, as when an advisory was published since CI ran. Otherwise the image is pushed to
   GHCR with an attestation, and the tag `v<version>` is created with the figures `src/characters/*.vrm`,
   their gesture clips `src/characters/*.vrma`, the rooms `src/characters/*.room.glb` and the portraits
   `src/characters/*.portrait.png` as assets.
3. The release notes open with the configuration changes, written by
   `scripts/configuration_release_notes.sh`: each field of the runner's file added, removed, newly
   required or changed in what it takes (its type, its bounds, a map's key or value type) or in its
   default, a table's included, since the newest tag the commit reaches, with the TOML it needs and
   where that goes in the file as it is, and each new rule across fields, or the sentence that none
   changed. They are derived from `src/personas/config.py` at both tags, so no change needs a note of
   its own, and they say what a `<kind>` placeholder asks for. The deployment's bump applies them all
   to its runner configuration.
4. Then come one `figure` line per agent and one `room` line per agent that has a room, written by
   `scripts/figure_release_notes.sh`, each with the sha256 of the file the release carries, a `figure` line
   with his clips as `gestures`: paste them,
   without the name and its colon, into that agent's `[[agents]]` entry. An app that shows figures and
   rooms fetches them only from the prefix its platform allows (hopin accepts
   `https://github.com/overnightworks/personas/releases/download/`).
5. Last comes one line per portrait, from the same script, with its address and sha256, ready for the
   [video service's look file](https://github.com/overnightworks/video/blob/main/docs/configuration.md), under the
   name an agent's `video_look` gives. The video service fetches a picture only from an address its
   configuration allows.

Rollback: none here; a pushed image and its tag stay, and the deployment in overnightworks/platform
chooses which release runs. A release below the database's release floor fails at start with the store's exit
code and a line naming the floor and its own head, so the old pods keep serving; roll back to a release at or
above the floor.

A migration that cannot be made on what the database holds refuses too: `personas migrate` ends with the store's
exit code and changes nothing, so the init container fails and the old pods keep serving.

- The migration that drops `lines` prints counts and client ids, no content, naming the agents whose history and
  record disagree: serve each of them once with the release before it, or erase him as below, then migrate again.
- The migration that adds the check `kept_entries_history_has_ordinal` prints only
  `personas: memory: store_defect` and exits with 4: a row of `kept_entries` holds a `history_json` and no
  `ordinal`. Find it by those two columns; its `client_id` names the agent.
- The migration that empties `history_entries` prints counts and client ids, no content, naming the agents with a
  row there that the record has no row for. A row below his history's first entry is harmless and leaves with his
  next write, so after the report migrate again once he has written, for example after a line to him; being served
  alone leaves the row.
- The migration that drops `history_entries` prints counts and client ids, no content, naming the agents with a
  row in the table. Such a row came after the table was emptied, so nothing checked it against the record.

No release leaves what the last three refuse: report it as a defect first and erase nothing. For the drop of
`history_entries`, that is all. For the other two, only if the refusal stays, and only with the operator's yes,
erase the agent with `personas memory erase --agent <client id>` from the release still running, since the new
one refuses a schema behind its head. The erase deletes everything he keeps. Then migrate again.

## Escalate

A gate refusal is fixed on `main` first and dispatched again. A served app that pins an older agents version
than a bump that holds a release under Check 2 (a changed name an app receives under Check 2, a removed,
renamed or newly required argument, a removed or renamed tool, record or field, or an added tool
`docs/calling.md` requires it to serve) needs: the release waits, and the operator hears which app holds it.
