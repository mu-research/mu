#!/usr/bin/env sh
# Build the wheel, install it into a clean venv, and run a smoke import from
# outside the source checkout. Keeps packaging mistakes out of releases.
set -eu
cd "$(dirname "$0")/.."

TMP=$(mktemp -d "${TMPDIR:-/tmp}/mu-package-smoke.XXXXXX")
trap 'rm -rf "$TMP"' EXIT

uv build --out-dir "$TMP/dist" >/dev/null
WHEEL=$(ls "$TMP"/dist/*.whl)
python3 - "$WHEEL" <<'PY'
import sys
import zipfile

names = set(zipfile.ZipFile(sys.argv[1]).namelist())
assert "mu/__init__.py" in names, "wheel is missing mu/__init__.py"
assert "mu/py.typed" in names, "wheel is missing mu/py.typed"
assert "mu/backends/metal/runtime.mm" in names, "wheel is missing Metal runtime source"
for forbidden in ("tests/", "bench/", "docs/", "docs/notes/"):
    assert not any(name.startswith(forbidden) for name in names), (
        f"wheel unexpectedly contains {forbidden}"
    )
PY

uv venv "$TMP/venv" >/dev/null
uv pip install --python "$TMP/venv/bin/python" --no-deps "$WHEEL" >/dev/null
(
    cd "$TMP"
    "$TMP/venv/bin/python" - <<'PY'
from mu import Tensor

x = Tensor([[1.0, 2.0]])
y = Tensor([[3.0], [4.0]])
assert (x @ y).tolist() == [[11.0]]
PY
)
echo "package smoke passed"
