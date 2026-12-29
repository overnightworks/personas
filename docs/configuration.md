# Configuration reference

What the stores keep is in [the architecture](ARCHITECTURE.md), Persistence. A test
cites each rule by its ID at the start of its docstring, such as `CONFIG-1`. Every list item that opens with an
ID and every table row is a rule; prose without an ID is context.

## The file

Ruled by the operator.

- CONFIG-1: The runner reads one TOML file named by `PERSONAS_CONFIG`. `src/personas/config.py` owns every field and
  refusal; every value is checked at start, an unknown key is refused, and an error names the field or path,
  never a secret.

## Top level

Ruled by the operator.

| ID | Name | Type | Default | Meaning |
|---|---|---|---|---|
| CONFIG-2 | `token_endpoint` | URL | required | the realm's token endpoint |
| CONFIG-3 | `ready_file` | absolute path | required | the readiness marker |
| CONFIG-4 | `history_bytes` | integer above 0 | 49152 | the history each agent keeps and tells every turn, counted in the bytes each entry is told in, without its app, place and age; a table state by its state's JSON |
| CONFIG-5 | `history_keep_bytes` | integer above 0, at most `history_bytes` | 32768 | what stays after a cut; see [the turns reference](turns.md), What a turn is told |
| CONFIG-6 | `budget_pause_cap_seconds` | number, at least 1 | 300 | the longest pause between his turns while the gateway refuses for a spent budget |

A skat game adds about 8.5 KB to the history, so the default holds almost six games and half of it almost three.

## `[[apps]]`

Decided by the head.

| ID | Name | Type | Default | Meaning |
|---|---|---|---|---|
| CONFIG-7 | `mcp_url` | URL, once per file | required | the app's MCP endpoint, an http or https URL whose host holds a letter or a digit; it names the app in the history and the lines |
| CONFIG-8 | `scope` | string | required | the token scope for this app |
| CONFIG-9 | `max_tool_calls` | integer above 0 | none | binds every tool the app offers to its agents' turns, that many calls per turn |
| CONFIG-10 | `listens` | boolean | true | `false` serves tools only: no loop runs, its tools join the turns of the other apps deferred, shown to the model once `load_tools` loads them; needs `max_tool_calls` |
| CONFIG-11 | `call_seconds` | number above 0 | 30 | bounds each request a turn of another app makes to it, and the tool list and turn state requests of a turn at its own places; keep it below the persona's `maxDurationSeconds` |

- CONFIG-12: At least one app listens. Apps are declared in the file's order, which settles a name two
  apps' tools share: list first the apps whose tools win. An app with `max_tool_calls` requires `[gateway]` and a
  `persona_file` for every agent.

## `[[agents]]`

Ruled by the operator.

| ID | Name | Type | Default | Meaning |
|---|---|---|---|---|
| CONFIG-13 | `client_id` | string, once per file | required | the agent's realm client; two whose lock keys collide are refused |
| CONFIG-14 | `secret_file` | absolute path | required | the file holding its client secret |
| CONFIG-15 | `persona_file` | absolute path | none | its agent file `<name>.md`; the image holds them at `/app/characters/` |
| CONFIG-16 | `model` | `text/<model>` | the agent file's | the gateway model his turns run on; needs `persona_file` |
| CONFIG-17 | `hold_model` | `text/<model>` | the agent's model | the model of the round or turn that decides a hold; needs `persona_file` |
| CONFIG-18 | `[agents.figure]` | `url` (absolute `https`, no user, query or fragment), `sha256` (64 lowercase hex), `gestures` | none | every accept carries it as his figure look; an app that shows figures and allows the address shows him with it |
| CONFIG-39 | `[agents.room]` | `url`, `sha256` as `[agents.figure]`; needs `[agents.figure]` | none | drawn behind his figure; every accept carries it as the `room` of his figure look, and an app that does not declare `looks[].room` gets the accept without it |
| CONFIG-41 | `[agents.figure.gestures.<gesture>]` | `url`, `sha256` as `[agents.figure]` | none | every accept carries it in the `gestures` of his figure look; apps play it instead of figure's neutral clip |
| CONFIG-42 | `video_look` | 1 to 64 ASCII letters, digits, `.`, `_` or `-` | none | the name of his look on the app's video service; every accept carries it as a video look ahead of his figure look, and an app shows the first look it can; needs no figure and no persona file |
| CONFIG-19 | `[agents.voice]` | table, optional `names`: 1 to 8 distinct voice ids, first choice first | none | turns spoken turns on; every accept carries `names` as `voices` |
| CONFIG-40 | `quiet_seconds` | finite number above 0 | none: he gets no moment | the number his wait for a moment of his own turns around, in seconds; needs `persona_file`; see [the turns reference](turns.md), A moment of his own |

- CONFIG-20: The agent file names no tools and no call bound, offers the role `user`, and has no `voice` section. The
  token's `agent_name` claim is the name a line must carry to address the agent. A change of a figure, a video
  look or a model needs a restart; the runner fetches and checks nothing about a figure's address or bytes, and
  leaves it to the app's video service whether it offers a video look.

## `[gateway]`

Ruled by the operator.

- CONFIG-21: The table holds the fields of the agents library's `AgentConfig` that reach the model gateway: `api_group`
  and `[gateway.gateway]` with `origin`, `key_file` and, for HTTPS, `ca_file`. It is required
  when an app sets `max_tool_calls`. What an agent may spend is bounded at the gateway's budget; the runner
  sets no limit of its own.

## `[database]`, required

Ruled by the operator.

| ID | Name | Type | Default | Meaning |
|---|---|---|---|---|
| CONFIG-22 | `host`, `dbname`, `user`<br>`port` | strings<br>integer, 1 to 65535 | required | the Postgres every pod shares |
| CONFIG-23 | `password_file` | absolute path | required | the file holding the password |
| CONFIG-24 | `write_seconds` | number above 0, or `inf` | 2 | the bound on one write or read against a database that answers |

- CONFIG-25: A connection that goes dark mid-write is given up only after the driver's own cancel wait, about five
  seconds more. A write runs inside the listen's deadline, so a bound from about 40 seconds on, or `inf`, lets
  a dark database hold that loop until the deadline and cancel the running turn, with no `store.failed`.

## `[ownership]`

Decided by the head.

| ID | Name | Default | Meaning |
|---|---|---|---|
| CONFIG-26 | `contend_seconds` | 5 | how often a pod takes free locks and confirms its own |
| CONFIG-27 | `heartbeat_timeout_seconds` | 3 | how long one such round may take |
| CONFIG-28 | `cancel_margin_seconds` | 2 | the time a pod that lost an agent has to stop him |
| CONFIG-29 | `grace_seconds` | 12 | how long a pod that took an agent waits before it starts him |
| CONFIG-30 | `stop_seconds` | 10 | how long after a SIGTERM a pod may take to stop before it ends at once |

- CONFIG-31: Each is a finite number above 0. A grace at or below the first three together is refused, and so is a
  stop at or below `cancel_margin_seconds`, the time each agent's last write has. A handover takes at most
  `contend_seconds + heartbeat_timeout_seconds + grace_seconds`, 20 seconds by default, inside agents' member
  lease of 120 seconds.

- CONFIG-32: A stop that reaches `stop_seconds` is logged as `runner.stop_cut` and exits 5, whatever still hangs then;
  with `terminationGracePeriodSeconds` above it, Kubernetes sees that exit instead of killing the pod.

## `[memory]`

Ruled by the operator.

- CONFIG-33: Its presence keeps every line the agents read and every entry their history takes in the record,
  sweeps both, ages their history and gives every turn the lookup `recall`; removing it stops all four; the
  record stays until `memory erase`.

What then happens to lines kept before is in [the architecture](ARCHITECTURE.md),
Persistence.

| ID | Name | Type | Default | Meaning |
|---|---|---|---|---|
| CONFIG-34 | `keep_days` | number above 0, or `inf` | 30 | how long an entry of the record or of his history stays after its time; `inf` keeps every entry |
| CONFIG-35 | `sweep_minutes` | number above 0, or `inf` | 60 | how often the sweep runs after its first at start; `inf` sweeps once |
| CONFIG-36 | `lookup_calls` | integer above 0 | 2 | lookups one turn may make; they join the turn's call total |
| CONFIG-37 | `lookup_bytes` | integer, at least an empty result's size | 8192 | the bytes of one result and the longest `text` or `person` a lookup takes |

## Connection budget

Decided by the head.

- CONFIG-38: A pod holds 1 lock connection and one pool of 5 with an overflow of 10, 16 with and without `[memory]`.
  `personas migrate` and each `personas memory` command hold 1.

A rolling update with two replicas and a surge of one runs three pods. Set the server's `max_connections` above the sum
of these and everything else that uses the database.
