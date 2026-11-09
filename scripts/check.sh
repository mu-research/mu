#!/usr/bin/env sh
# Run every gate in the definition of done, fastest first.
set -eu
cd "$(dirname "$0")/.."

echo "== ruff check =="
uv run ruff check .
echo "== ruff format --check =="
uv run ruff format --check .
echo "== mypy =="
uv run mypy
echo "== pytest =="
uv run pytest -q
echo "all gates passed"
