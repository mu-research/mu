"""Enforce the dependency direction (see `docs/architecture.md`, Layers).

Layers are the top-level subpackages/submodules of the single import root
`mu/`. Imports are absolute (`mu.x.y`), so a dependency edge is just the
second path component of an intra-package import.
"""

import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "mu"

LAYERS: dict[str, tuple[str, ...]] = {
    "dim": (),
    "dtype": (),
    "storage": ("dim", "dtype"),
    "stitch": ("dim", "dtype"),
    "region_ir": ("dim", "stitch"),
    "region_builders": ("dim", "dtype", "region_ir", "regions", "stitch"),
    "region_groups": ("dim", "dtype", "region_ir", "stitch"),
    "region_match": ("regions", "stitch"),
    "regions": ("backends",),
    "trace": (),
    "tensor": (
        "dim",
        "dtype",
        "storage",
        "stitch",
        "executor",
        "scheduler",
        "region_match",
        "regions",
        "trace",
    ),
    "scheduler": ("stitch", "dim", "region_match", "regions"),
    "backends": ("region_ir", "storage", "stitch", "device", "dtype", "dim"),
    "executor": (
        "stitch",
        "storage",
        "region_ir",
        "backends",
        "scheduler",
        "dim",
        "region_builders",
        "region_groups",
        "region_match",
        "regions",
        "trace",
        "dtype",
    ),
    "device": ("storage",),
    "io": ("dtype", "storage"),
    "nn": ("tensor",),
    "llm": ("nn", "io", "tensor"),
}

# Ratchet: remove an entry once the import is gone.
KNOWN_DEBT: dict[tuple[str, str], str] = {}


def _files(module: str) -> list[Path]:
    directory = PACKAGE / module
    if directory.is_dir():
        return sorted(directory.rglob("*.py"))
    single = PACKAGE / f"{module}.py"
    return [single] if single.exists() else []


def _module_deps(module: str) -> set[str]:
    deps: set[str] = set()
    for path in _files(module):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            for name in names:
                parts = name.split(".")
                if parts[0] != "mu" or len(parts) < 2:
                    continue
                dep = parts[1]
                if dep in LAYERS and dep != module:
                    deps.add(dep)
    return deps


def test_layers_only_depend_downward():
    violations = [
        f"{package} -> {dep}"
        for package in sorted(LAYERS)
        for dep in sorted(_module_deps(package))
        if dep not in LAYERS[package] and (package, dep) not in KNOWN_DEBT
    ]
    assert not violations, (
        "Dependency direction violated (see docs/architecture.md): "
        + ", ".join(violations)
    )


def test_known_debt_is_still_present():
    for package, dep in KNOWN_DEBT:
        assert dep in _module_deps(package), (
            f"{package} -> {dep} is no longer imported; remove it from KNOWN_DEBT"
        )


def test_no_import_cycles():
    visiting: set[str] = set()
    done: set[str] = set()

    def visit(node: str, stack: list[str]) -> None:
        if node in done:
            return
        if node in visiting:
            raise AssertionError("import cycle: " + " -> ".join([*stack, node]))
        visiting.add(node)
        for dep in sorted(_module_deps(node)):
            visit(dep, [*stack, node])
        visiting.remove(node)
        done.add(node)

    for package in sorted(LAYERS):
        visit(package, [])
