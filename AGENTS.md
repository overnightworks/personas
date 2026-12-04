# personas

## Commands

- `uv sync`: installs the locked dependencies; run once in a new worktree, then use `uv run --no-sync`.
- `uv run ruff check .` and `uv run ruff format --check src tests scripts`: lint and format.
- `uv run pyright`: strict types.
- `uv run vulture`: dead code.
- `uv run pytest tests/<module>.py --no-cov`: one test module; never the whole suite.
- `scripts/test_postgres.sh uv run --no-sync pytest -m postgres -n auto --no-cov`: the tests that need Postgres, against a throwaway container; a marked test fails without `PERSONAS_TEST_POSTGRES_URL`.
- `uv run --no-sync python scripts/write_figures.py src/characters`: rewrites `src/characters/*.vrm`, which are the generator's output and never edited by hand.
- `scripts/check_figures.sh`: what the `Figures` job runs, the generator's output against the tracked figures and figure's pinned release on each; needs `node` 24 or newer and the network.
- `uvx --python 3.14 --from "overnightworks-quality @ git+https://github.com/overnightworks/quality@<sha>" quality check`: the shared gate's rules, at the sha `.github/workflows/ci.yml` pins on `uses: overnightworks/quality/...`; run after committing, because it reads tracked files only.

## Rules

- A decision that needs no process, network or clock goes into `src/personas/decision.py`, `speech.py`, `present.py`, `due.py`, `recall.py` or `entries.py`, imported one way only (`entries` <- `recall` <- `speech` <- `decision` <- `present` <- `due`, the layers contract and the forbidden contract `core-imports-no-adapter` under `[tool.importlinter]` in `pyproject.toml`, both held by quality's `import-contract` rule on `src`; the forbidden contract keeps the six modules above and `mind` free of adapter imports, and quality's `adapter-import` rule applies it to core unit tests and the support modules they import, and its `integration-marker` rule has every other test that reaches an adapter carry the `integration` mark); `loop.py` performs it through the boundaries, and `config.py` alone owns the TOML's fields and refusals. Extend the owner of a question, never a second decider.
- The model is reached only through `src/personas/model_gate.py`, which takes request messages only as a `present.Told`; `present.told` is `Told`'s one builder, from parts and the runner's own message records in `entries.py`. The four `protected` contracts under `[tool.importlinter]` and `tests/test_model_gate.py` hold it.
- A secret or token is held in `secret.Secret` and reaches no log line, error message, repr or test literal; tests generate theirs.
- Every `except asyncio.CancelledError` re-raises (Sonar S7497); decide what follows in a `finally` or outside the handler.
- Async tests carry `pytestmark = pytest.mark.anyio`.
- A test module's name starts, at a word boundary, with the name of the `src/personas` module it tests (quality's `test-layout` rule).
- A new CI job that must pass joins `mandatory_jobs` in `quality/config.toml`.
- A new root entry needs a `[[root.allow]]` entry with its reason in `quality/config.toml`.
- A new directory of code joins `sonar.sources` in `sonar-project.properties` in the change that brings it.
- lychee's arguments live in `.github/workflows/ci.yml`; the root holds no lychee config.
- Only `.github/workflows/release.yml` pushes an image.

## Owners

- The operator: the words of `docs/VISION.md`.
- overnightworks/agents: the client library and its wire contract; personas takes its releases.
- overnightworks/quality: the shared gate (`quality / verdict`) and its rules.
- overnightworks/platform: the runner's deployment, the realm and the model gateway (LiteLLM).

## Documents

- `README.md`: read when configuring or starting the runner.
- `docs/runbooks/release.md`: read when releasing the runner.
- `docs/configuration.md`: read when writing the TOML or changing a field of it.
- `docs/turns.md`: read when changing when a turn is due, what it is told or what it may do.
- `docs/log.md`: read when adding, changing or alerting on a log event.
- `docs/runbooks/`: read when showing or erasing what an agent keeps.
- `docs/ARCHITECTURE.md`: read when changing the runner's parts, their boundaries or the checks.
- `docs/VISION.md`: read when judging whether a change serves what personas is for.
