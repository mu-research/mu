# mu — Agent Rules

Early-stage ML framework (PyTorch-like frontend, lazy graph, CPU interpreter).
Python 3.12, `uv`, zero runtime dependencies. Read this before touching code.

## Read first

1. `docs/notes/PLAN.md` — current phase, seams, order of work. **Source of truth for what to build now.**
2. `docs/notes/ARCHITECTURE.md` — hypotheses, not proven claims. Do not cite its comparisons as fact.

Check `PLAN.md` §3 before work that depends on the compile strategy or device
backends; those decisions are still open. §3.1 (reference workload) is decided:
training-first with a batch-1 edge sanity check.

If they conflict: `PLAN.md` wins for *what to do*; `ARCHITECTURE.md` explains *why*.

## Current phase

**Phase 4 core done: autograd + matmul/reduce** (`Tensor.backward` with VJP
rules, finite-diff gradchecked; linear regression trains; 127 green).
**B2/B3 measured into `docs/notes/BENCHMARKS.md`** (mu-C vs tinygrad-CPU:CLANG;
remat unmeasured).
**Phase 5 done: byte-backed buffers** (struct-packed `bytearray`, C backend
zero-copy; W1 C steady 200 ms -> 0.88 ms; 137 green).
**Phase 6 done: matmul hot path** (tiled C matmul + timed 3-config search;
W2 0.14 s -> 7.3 ms, within 3x of tinygrad; 150 green).
**Phase 8a done: sum/reduce C + compiled backward** (W2 fully compiled at
0.4 ms; 202 green, incl. a stale-binding guard on every compiled eval). **Phase 8b done: dense inputs** (`Tensor.from_bytes`;
bench feeds raw bytes; warm training 0.020 s with replay, cold 4-12 s).
**Direction: training-first (§3.1 decided). Phase 8c done: reference
workload harness** (deep MLP 32x128->6x512->64, scaled square+residual;
harness `b8c-*` in `bench/compare.py`; warm 0.41 s vs tinygrad 0.79 s
like-for-like, cold ~8 s (tuning opt-in via `MU_TUNE=1`; batch via
`REF_BATCH`);
batch-1 edge steady 0.75-1.1 ms; 204 green). **Phase 9a done: liveness**
(last-use freeing in `Executor`, `peak_live_bytes`; 192 KB at batch 32,
linear; 210 green). **Phase 9b done: checkpoint-sharing** (grad-as-value +
forward checkpoints shared across grad graphs; wall 1.42 -> 0.42 s at
batch 32, parity with tinygrad at 1024; 212 green). **Gate verdict
pending — see PLAN §3.1 note; do not record commit/pivot unasked.**
**Phase 10a done: cold-start breakdown** — cold is a compile/load pipeline
problem, not IR: 35 unique kernels; per-kernel macOS `dlopen` scan
dominates (35 files 17.8-21.9 s) vs 0.14 s for one bundled library. **Phase 10b done: cross-graph sessions** — backward bundles ckpt+grads
(placeholder checkpoints), `detach_all` bunches updates; 2 files, 0 legacy;
cold median 0.95 s (was 6.7-31 s), warm 0.45 s; 223 green. **Phase 10c done
as a measured no-go**: 35 kernels are mostly distinct (9 matmuls = 8
`(m,n,k)`); shape-generic kernels would cut 35 -> 21 but save zero launches
and risk warm regressions. **10d done: gate-vs-refine** — pipeline lever
exhausted, profiler gating does not pay, remaining fork is strategic
(niche vs long road) and stays unrecorded until you decide. **Fusion policy resolved by measurement: legality-only** — PLAN §3.6's
candidate experiment landed as op segregation (`docs/notes/OP_SEGREGATION.md`):
one `FAMILY` map (view / elementwise / reduction / heavy) drives grouping,
views never schedule, reductions absorb single-consumer producers, matmuls
absorb single-consumer epilogues. Reference workload 347 -> 287 launches,
2 bundles, warm/losses/peak unchanged. No cost model was needed; the
trigger for one (ambiguous fusion) has not fired.
**Phase 11 done: device seam** — `device/cpu.py` holds CpuAllocator/
CpuCompiler/CpuDevice; backends lower C and call the device to compile,
load, and allocate; 7 seam tests, suite green, numbers unchanged. **nn
surface done (usable-now slice)**: `Module`/`Linear`/`MSELoss`/`SGD` over
lazy Tensors, stdlib-only init, 8 contract tests; `examples/train_mlp.py` trains a tiny
MLP demo. Do not start GPU, profiler-gated tiling, or distributed unless
the user explicitly asks.

## Commands

```sh
uv run pytest -q                      # full suite (must stay green)
uv run pytest tests/test_tensor.py -v # focused
uv run pytest tests/test_architecture.py -v  # dependency direction
uv run ruff check .                   # lint (must stay clean)
uv run ruff format --check .          # formatting (must stay clean)
uv run mypy                           # type checking (must stay clean)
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
`bench/`, `examples/` and `docs/notes/` stay at the repository root and are not
shipped. Module names below are `mu.<name>`.

```text
dim              (leaf)
dtype            (leaf)
storage          -> dim, dtype
stitch           -> dim, dtype            (never imports Tensor)
tensor           -> dim, storage, stitch, dtype, executor, scheduler, executor
scheduler        -> stitch, dim
kernel_ir        -> stitch, dim
backends         -> kernel_ir, storage, stitch, device
executor         -> stitch, storage, kernel_ir, backends, scheduler, dim   (never imports Tensor)
device           -> storage
```

- `mu/tensor/` — public `Tensor` API and construction helpers (`autograd.py`).
- `mu/stitch/` — semantic graph: `Node`, `Op`, `ShapeInference`, `Stitch`.
- `mu/scheduler/` — fusion into `KernelCandidate` groups.
- `mu/executor/` — trusted reference interpreter (the correctness oracle).
- `mu/backends/` — C lowering and runtime; `mu/device/` — compile/load/allocate.
- `docs/notes/` — plan, architecture, benchmarks.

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
  wall time, measured on a named workload. Record it in `docs/notes/BENCHMARKS.md`
  once that file exists.
- **Do not change the seams** in `PLAN.md` §4 (symbolic dims, storage/views,
  node identity, device boundary, realization policy, cache key) without
  updating `PLAN.md` and asking first.
- **Do not rewrite architecture claims.** Claims are promoted or demoted only by
  measured results, not by editing prose.
- **Do not delete, skip, or weaken tests** to make a change pass.
- **Small, focused changes.** Keep the full suite green.
- **Do not commit unless asked.**

## Single source of truth

- Shape, broadcasting, stride, and dtype logic lives in exactly one place
  (`dim`, `dtype`, `storage` once they exist). Callers reuse it.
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

## Adding an op

1. Family entry in `stitch/stitch.py` `FAMILY` (view / elementwise / reduction / heavy) plus the `Op` entry.
2. Shape rule in `ShapeInference`.
3. Dtype rule through the `dtype` helpers.
4. Reference implementation in the executor (correct, may be slow).
5. Grad rule in `Tensor._vjp` (or explicit deferral with reason).
6. Differential test vs NumPy: shapes, broadcasting, dtype edges.
7. Gradcheck test vs finite differences.
8. If it needs a kernel: `*Kernel` + `build_*` + `lower_*` (see `docs/notes/IMPLEMENTING_COMPONENTS.md` for the full slice).

## Definition of done

A task is done when:

- the change is minimal and reuses existing helpers (no duplicate
  shape/broadcast/stride/dtype logic),
- tests cover the behavior and its edges (differential vs NumPy where possible),
- `uv run pytest -q` is green (includes `tests/test_architecture.py`),
- no new dependencies and no unrelated refactors,
- any scope or seam change is reflected in `docs/notes/PLAN.md`.

## Stop and ask

Ask before: adding a dependency, changing a seam, changing public `Tensor`
semantics, removing tests, or editing claims in `docs/notes/ARCHITECTURE.md`.
