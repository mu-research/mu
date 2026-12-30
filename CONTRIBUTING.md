# Contributing to mu

`mu` is a lightweight, zero-dependency machine learning framework.
Contributions that keep the code small, tested, and measured are welcome.

## Development setup

Requirements: Python 3.12+, `uv`, and a system C compiler (`cc`, `gcc`, or
`clang`) on macOS or Linux.

```sh
uv sync
./scripts/check.sh
```

The gates are:

- `uv run ruff check .`
- `uv run ruff format --check .`
- `uv run mypy`
- `uv run pytest -q`

Run `./scripts/package_smoke.sh` when touching packaging or public exports.

## Where to start

- Start with [`docs/README.md`](docs/README.md) for the documentation map.
- Read [`docs/architecture.md`](docs/architecture.md) for the layers and seams.
- Read [`docs/workflow.md`](docs/workflow.md) for the change loop and contract
  triggers.
- Read [`docs/limitations.md`](docs/limitations.md) before proposing broad
  scope.
- `AGENTS.md` records the project's engineering rules and architecture
  constraints; keep changes consistent with it.

## Pull requests

- Keep changes focused and include a test for every behavior change.
- Prefer differential tests against NumPy and the reference interpreter.
- Add or update docs when behavior, public APIs, or measured numbers change.
- Do not add runtime dependencies; NumPy is allowed only in tests and
  benchmarks.
- Structural changes (IR, seams, scheduler rules, cache keys, device boundary)
  need a short design contract in `docs/` before implementation.
- Performance changes need a before/after number on a named workload, recorded
  in `docs/performance.md`.
- Do not commit unrelated refactors.

## Reporting bugs and security issues

Use GitHub issues for reproducible bugs and feature proposals. Report security
issues privately as described in [`SECURITY.md`](SECURITY.md).
