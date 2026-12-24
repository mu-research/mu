# mu — Agent Rules

Early-stage ML framework (PyTorch-like frontend, lazy graph, CPU interpreter).
Python 3.12, `uv`, zero runtime dependencies. Read this before touching code.

## Read first

1. `README.md` — status, layout, how to run.
2. `docs/architecture.md` — layers, seams, and dependency direction.
3. `docs/performance.md` — how measurements are taken, and on what.
4. `docs/limitations.md` — scope: what the framework does not do.
5. `docs/workflow.md` — the change loop, gates, and triggers.

Working notes in `docs/notes/` are private (gitignored). Do not link them,
quote them, or record their paths in tracked files.

The reference workload is decided: training-first, with a batch-1 edge sanity
check (method in `docs/performance.md`). The strategic gate is decided:
long road — a trainable transformer / SLM, components first on CPU, then Apple
Silicon Metal as the intended second backend (scope approved 2026-12-18).
Approved order: 3.5a-1 (CPU-local region Matmul schedule) -> 3.5a-2 (legacy
groups on the region IR) -> 3.5b -> 3.5c (delete the Kernel lowering) -> trace
& interpretability Layer 1 (`docs/trace-interpretability.md`) -> thin
static-shape Metal spike on the Region IR -> Stage 4 (symbolic shapes + KV
cache designed across CPU and Metal). Do not start Metal code before the spike
stage; before work that depends on the compile strategy or device backends,
check current constraints (`device/cpu.py`, system `cc`) and the written
contracts. See `docs/single-ir-contract.md` and `docs/architecture.md` for the
seam.

If docs conflict: `README.md` states what exists; `docs/architecture.md`
explains why.

## Current state

Lazy `Tensor` graph (matmul, add/sub/mul/div, sum, views), autograd with
checkpoint sharing, one `Region` execution IR with composed group builders and
fused attention/LayerNorm regions, compiled C bundles, whole-step capture
(`CompiledStep`), an `nn` surface over lazy Tensors with stdlib-only init,
Layer 1 tracing (`mu/trace.py`: taps, derived monitors, interventions,
`stop_grad`), and an experimental Apple Silicon Metal spike
(`mu/backends/metal/`: static float32 forward elementwise/reduction/matmul/PAD/
copy + fused LayerNorm/Attention, multi-output Attention backward, tracing,
and captured Program replay via `backend="metal"`).
`examples/train_mlp.py` trains a tiny MLP demo. Details in `README.md`;
measured numbers and method in `docs/performance.md`. Working history lives
in the private plan, not here — this file states rules, not status.

## Commands

```sh
./scripts/check.sh                    # all gates (pytest, ruff, mypy)
uv run pytest -q                      # full suite (must stay green)
uv run pytest tests/test_tensor.py -v # focused
uv run pytest tests/test_architecture.py -v  # dependency direction
uv run ruff check .                   # lint (must stay clean)
uv run ruff format --check .          # formatting (must stay clean)
uv run mypy                           # type checking (must stay clean)
uv run python bench/report.py         # named-workload evidence report
uv run python -c "..."                # scratch checks
```

Ruff (`check` + `format`, config in `pyproject.toml`) is the enforced style
gate, in CI and locally. E501 is intentionally off — the formatter owns
layout. Mypy is the type gate (config in `pyproject.toml`, tinygrad-style:
checks everything, annotations not mandatory); bench monkeypatching uses
targeted `type: ignore`s. No presence rule: hints on new public APIs are
convention only.

## Layout and dependency direction

All importable code lives under the single package root `mu/`; `tests/`,
`bench/`, `examples/` and `docs/` stay at the repository root and are not
shipped. Module names below are `mu.<name>`.

```text
dim              (leaf)
dtype            (leaf)
regions          (leaf)
trace            (leaf)
storage          -> dim, dtype
stitch           -> dim, dtype
region_ir        -> stitch
region_builders  -> dim, dtype, region_ir, regions, stitch
region_groups    -> dim, dtype, region_ir, stitch
region_match     -> regions, stitch
scheduler        -> stitch, dim, region_match, regions
backends         -> region_ir, storage, stitch, device
executor         -> stitch, storage, region_ir, backends, scheduler, dim,
                    region_builders, region_groups, region_match, regions
                    (never imports Tensor)
device           -> storage
tensor           -> dim, dtype, storage, stitch, scheduler, executor, backends,
                    region_match, regions, trace
nn               -> tensor
```

- `mu/tensor/` — public `Tensor` API and construction helpers (`autograd.py`).
- `mu/stitch.py` — semantic graph: `Node`, `Op`, `ShapeInference`, `Stitch`.
- `mu/scheduler.py` — fusion into `KernelCandidate` groups and fused-region selection.
- `mu/region_ir.py` — the single execution IR (`Region`, `Axis`, `Buffer`, `Matmul`, `Reduce`, `bound_input_nodes`).
- `mu/region_groups.py` / `mu/region_builders.py` — composed-group and fused-region builders; `mu/region_match.py` and `mu/regions.py` hold matching and policy.
- `mu/executor/` — trusted reference interpreter (the correctness oracle), planning, capture, and sessions.
- `mu/trace.py` — `trace()`, `TraceContext`, `Tensor.tap()`, monitors, interventions, and `Op.STOP_GRAD`.
- `mu/backends/` — C region lowering and runtime; `mu/device/` — compile/load/allocate.
- `docs/` — public documentation (index, getting started, architecture, API, performance).

Lower layers never import higher layers. No import cycles. `stitch` and
`executor` must never import `tensor`.

## Architecture enforcement

`tests/test_architecture.py` parses imports and enforces the direction above.
It must stay green. `KNOWN_DEBT` is a ratchet: when you remove a listed import,
delete that entry in the same change.

## Non-negotiable rules

- **Zero runtime dependencies.** Do not add to `[project].dependencies` without
  asking. NumPy is allowed in tests only, as the differential oracle.
- **Tests are the contract.** Every behavior change or new op gets a test.
  Prefer differential tests against NumPy (shapes, dtypes, broadcasting, edges).
- **No perf claim without a number.** Traffic (bytes), launches, peak memory, or
  wall time, measured on a named workload. Record it in `docs/performance.md`.
- **Do not change the seams** (`docs/architecture.md`: symbolic dims,
  storage/views, node identity, device boundary, realization policy, cache
  key) without updating the docs and asking first.
- **Do not rewrite architecture claims.** Claims are promoted or demoted only by
  measured results, not by editing prose.
- **Evidence over prose.** For design claims, state the assumptions and what
  would falsify them. Cite the code or a measured number; do not present
  confident synthesis as fact.
- **Do not delete, skip, or weaken tests** to make a change pass.
- **Small, focused changes.** Keep the full suite green.
- **Do not commit unless asked.** Before committing, run `scripts/check.sh`
  and report the result.

## Single source of truth

- Shape, broadcasting, stride, and dtype logic lives in exactly one place
  (`dim`, `dtype`, `storage`). Callers reuse it.
- Do not add a second broadcasting or stride implementation in `Tensor`, the
  scheduler, or the executor.
- Reuse `ShapeInference`; do not add a parallel shape rule.
- Prefer composition and pure functions over inheritance. No base classes,
  registries, or design-pattern scaffolding until a second implementation exists.
- Abstract on the second or third real caller, not the first.
- Before writing code, search for the existing helper and name it in your plan.

## Code style

- Match existing naming and structure; Python 3.12.
- Type hints on new public APIs and on `Dim`/`Buffer`/`View`.
- No narrative comments that restate code; docstrings only for public APIs.

## Code conventions

- **Naming:** `CamelCase` classes, `snake_case` functions and methods,
  `UPPER_SNAKE` constants. Modules are named for the noun they implement
  (e.g. `mu/nn/linear.py`); tests as `tests/test_<name>.py`; runnable scripts
  as `examples/<name>.py`.
- **Placement:** new components live in the layer they belong to and are
  exported from that package's `__init__.py` (e.g. new `nn` layers go in
  `mu/nn/` and are added to `mu/nn/__init__.py`). Examples and tests use the
  public surface (`from mu.nn import ...`); engine internals keep full import
  paths so renames stay mechanical.
- **What counts as optimized:** measured or it isn't an optimization. No
  hand-tuned kernels, caches, SIMD, or special cases without a before/after
  number (wall time, launches, peak live bytes, or traffic) on a named
  workload, recorded in `docs/performance.md`. Correctness first; reuse the
  existing scheduler and lowering.
- **Reuse before expansion:** reuse `ShapeInference`, the `dtype` helpers,
  `FAMILY`, and `Tensor` ops. Do not add a second broadcasting, stride, or
  dtype implementation — a new op follows the "Adding an op" slice below in
  full.

## Adding an op

1. Family entry in `mu/stitch.py` `FAMILY` (view / elementwise / reduction / heavy) plus the `Op` entry.
2. Shape rule in `ShapeInference`.
3. Dtype rule through the `dtype` helpers.
4. Reference implementation in the executor (correct, may be slow).
5. Grad rule in `Tensor._vjp` (or explicit deferral with reason).
6. Differential test vs NumPy: shapes, broadcasting, dtype edges.
7. Gradcheck test vs finite differences.
8. If it needs compiled support, extend the one `Region` IR and its builders /
   C lowering (`mu/region_ir.py`, `mu/region_groups.py` or
   `mu/region_builders.py`, `mu/backends/c/region.py`); do not add a per-kind
   builder or emitter. New group kinds follow `docs/single-ir-contract.md`.

## Definition of done

A task is done when:

- the change is minimal and reuses existing helpers (no duplicate
  shape/broadcast/stride/dtype logic),
- tests cover the behavior and its edges (differential vs NumPy where possible),
- every behavior change has an observable check — a test, a coverage metric, or
  a measured number; a silent fallback or a missing metric is a regression,
- `uv run pytest -q` is green (includes `tests/test_architecture.py`),
- no new dependencies and no unrelated refactors,
- any scope or seam change is reflected in `docs/architecture.md` (and the
  relevant docs page).

## Stop and ask

Ask before: adding a dependency, changing a seam, changing public `Tensor`
semantics, removing tests, or editing claims in `docs/architecture.md` or
`docs/performance.md`.

A structural change (seam, lowering IR, scheduler rule, cache key, device
boundary) starts with a written contract in `docs/`: invariants, single sources
of truth, deletion rule, and the metric that proves it. Use
`docs/design-contract-template.md`. No code before the contract is reviewed.
