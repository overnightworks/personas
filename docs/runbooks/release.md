# Runbook: release the runner

Task: a change on `main` should reach the deployment. Impact: the image is the runner's release, so a
release changes the runner, its characters, their figures and their rooms together. The rules it follows are owned by
[quality's release path](https://github.com/overnightworks/quality/blob/v0.21.1/docs/release.md).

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
   The rollout order covers changed names only; the rules above for additions and for removed, renamed or newly
   required arguments stay. A changed name holds when agents' `docs/connector.md`, "Rollout order", at the agents
   version `pyproject.toml` pins on `main`, has apps take that change first without a condition on what each
   app does or does not place it, and holds nothing when it has runners take it first. An entry that has a
   runner take the change only once every app it serves does something (states a field, sends a value) holds
   when a kept app's `main` lacks that behaviour, judged there and cited by path and line; an app that holds
   no window the change touches (never does what the condition governs) meets it, and the agents pin decides
   nothing for it. The section places a change only where it names that change (its
   tool, record or field) with the side that takes it first; its general sentence that runners take each release
   first places nothing on its own. Agents owns the order: read it there.
   For each name that holds, keep the served apps from the deployment's runner configuration
   (`apps/personas/personas.toml` in platform) that use the changed or removed tool, record or field, or every
   served app for an added tool, then read each kept app's `main` for its agents pin, except for a name judged
   by an app-behaviour condition, which is judged by that behaviour in each kept app's `main`.

## Fix

1. Dispatch the `Release` workflow (`.github/workflows/release.yml`) on `main` with the version as
   `YYYY.MM.DD.N`, for example `2026.11.08.1`.
2. Expect quality's gate to refuse a commit whose checks are not green. Otherwise the image is pushed to
   GHCR with an attestation, and the tag `v<version>` is created with the figures `src/characters/*.vrm`
   and the rooms `src/characters/*.room.glb` as assets.
3. The release notes open with the configuration changes, written by
   `scripts/configuration_release_notes.sh`: each field of the runner's file added, removed, newly
   required or changed in what it takes (its type, its bounds, a map's key or value type) or in its
   default, a table's included, since the newest tag the commit reaches, with the TOML it needs and
   where that goes in the file as it is, and each new rule across fields, or the sentence that none
   changed. They are derived from `src/personas/config.py` at both tags, so no change needs a note of
   its own, and they say what a `<kind>` placeholder asks for. The deployment's bump applies them all
   to its runner configuration.
4. Then come one `figure` line per agent and one `room` line per agent that has a room, written by
   `scripts/figure_release_notes.sh`, each with the sha256 of the file the release carries: paste them,
   without the name and its colon, into that agent's `[[agents]]` entry. An app that shows figures and
   rooms fetches them only from the prefix its platform allows (hopin accepts
   `https://github.com/overnightworks/personas/releases/download/`).

Rollback: none here; a pushed image and its tag stay, and the deployment in overnightworks/platform
chooses which release runs. A release below the database's release floor fails at start with the store's exit
code and a line naming the floor and its own head, so the old pods keep serving; roll back to a release at or
above the floor.

A migration that cannot be made on what the database holds refuses too: `personas migrate` ends with the store's
exit code and a message of counts and client ids, no content, and changes nothing, so the init container fails and the
old pods keep serving. For the migration that drops `lines` the message names the agents whose history and record
disagree: serve each of them once with the release before it, or erase him with `personas memory erase --agent`, which
deletes everything he keeps and needs the operator's yes, then migrate again.

## Escalate

A gate refusal is fixed on `main` first and dispatched again. A served app that pins an older agents version
than a bump that holds a release under Check 2 (a changed name the app uses that the rollout order has apps
take first without a behaviour condition or does not place, a changed name whose behaviour condition the
app's `main` does not meet, a removed, renamed or newly required argument, a removed or renamed tool, record
or field, or an added tool `docs/calling.md` requires it to serve) needs: the release waits, and the operator
hears which app holds it.
