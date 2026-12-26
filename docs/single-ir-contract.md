# Single lowering IR contract (composed fallback on the region IR)

## Status

Accepted 2026-12-18 after review (items 1-4a approved; Apple Silicon Metal
approved as the intended second backend, with a thin static-shape spike on the
region IR after 3.5c and trace Layer 1, before Stage 4). **3.5a-1**,
**3.5a-2**, **3.5b**, and **3.5c** are implemented: `Region` is the one
execution IR and the legacy `Kernel` lowering/backend surface is deleted. Trace
& interpretability Layer 1 is implemented on top of the Region IR. Next is the
thin static-shape Metal spike. Follows
[the contract template](design-contract-template.md).

## Problem

The semantic graph, autograd, scheduler, and fusion policy are shared. Before
3.5c there were **two compiled execution IRs** underneath them (kept here as
the historical problem statement):

| Path | Semantic input | Execution IR | C lowering | Backend entry |
|---|---|---|---|---|
| composed / fallback groups | `Stitch` + `Scheduler` groups | `Kernel` (`mu/kernel_ir.py`) | `mu/backends/c/lower.py` | `compile_group` / `plan_group` |
| fused regions (attention, LayerNorm) | matched `Region` builders | `Region` (`mu/region_ir.py`) | `mu/backends/c/region.py` | `compile_region` |

The composed path is also the fallback and correctness oracle for every
backend, so a second backend cannot skip `Kernel`: it would implement two
lowerings, two schedule/plan paths, two copy paths, and two runner shapes. The
roadmap's target is `kinds + backends`, not `2 IRs × backends`; Stage 3 kept
both IRs as a measured migration tradeoff, and the architecture
already names one iteration-level lowering IR as the target seam. That migration
is now the prerequisite before a second hardware target is added.

## Evidence

- Before 3.5c, two execution IRs and two backend pipelines were live:
  - `mu/kernel_ir.py` / `mu/backends/c/lower.py` / `compile_group` /
    `plan_group` / `Executor._execute_candidate` legacy branch;
  - `mu/region_ir.py` / `mu/backends/c/region.py` / `compile_region` /
    `Executor._execute_region`;
  - `mu/backends/c/runtime.py` had separate `CompiledKernel`, `CompiledCopy`,
    and `CompiledMultiKernel` runners; `mu/backends/protocol.py` exposed both
    `compile_group`/`plan_group` and `compile_region`. All of the legacy names
    were deleted in 3.5c.
- The composed path must remain reachable on every backend (fallback for
  unsupported masks/dtypes/patterns and the oracle comparison), so the second
  lowering is not optional for a new target.
- Stage 3C made the C backend's two paths performance-comparable:
  elementwise/reduction threading was added before the threshold decision, and
  thresholds now select composed versus region by measured crossover. Any
  unification must preserve those numbers, not assume the region path's current
  scalar schedules are sufficient for composed groups.
- Existing tests pin behavior but not a single lowering: `tests/test_session.py`
  compares planned/compiled sources for the region path; `tests/test_region_route.py`
  pins region route and capture; `tests/test_program.py` and
  `tests/test_compiled_step.py` pin capture/replay; `tests/test_backend_seam.py`
  pins the protocol boundary.

## Assumptions and falsifiers

- Assumption: every current `Kernel` group form can be expressed as a `Region`
  program — fused elementwise, reduction with prologue/epilogue, matmul with
  batched strides and prologue/epilogue, write (`PAD`), copy/view
  materialization, and multi-output `keep`.
  Falsified by: a group form that requires a Region extension that is not
  generic (for example an attention-only field), or a group that needs a
  second kernel launch to preserve semantics.
- Assumption: the C tuned/tiled/threaded matmul and epilogue-before-store
  behavior can remain a **schedule variant** of the `Region` `Matmul` stage,
  not a second IR. Prologue placement must still be a schedule choice, and the
  epilogue must still apply to the accumulator before the single store.
  Falsified by: a measured regression on a named workload that can only be
  avoided by keeping a separate matmul emitter/IR, or by
  generic-and-tuned schedules disagreeing numerically beyond the recorded
  tolerance.
- Assumption: composed fallback programs as degenerate regions do not change
  launches, peak live bytes, losses, or interpreter coverage.
  Falsified by: a new extra launch per group (for example materializing a
  prologue or epilogue outside the single kernel), a peak regression, or a
  `keep`/multi-output graph that previously compiled but now needs the
  interpreter.
- Assumption: capture/replay, session planning, and `run_into` can stay
  artifact-shape-agnostic when the region runner is the only runner.
  Falsified by: a backend needing a different session plan shape for composed
  groups versus fused regions, or multi-output capture remaining unsupported
  after the migration when it was previously covered by the per-terminal path.

## Decision

Make `Region` / the iteration IR the **one execution IR** that a backend
lowers. Keep the semantic graph (`Stitch`, `Op`, `FAMILY`, `Scheduler`),
autograd VJP rules, fusion policy, and the reference interpreter unchanged. The
composed path remains a semantic/scheduling path and the oracle/fallback; it
stops having its own kernel language on the backend side.

- A composed group is lowered to a **degenerate region** — simple loops,
  explicit global-buffer loads/stores, one reduction or matmul stage, no
  cross-kind fusion beyond what the scheduler already selected. No S×S scratch
  is implied for ordinary groups.
- `Region` gains only the generic capabilities needed to express the existing
  `Kernel` stages, not pattern-specific nodes:
  - `Matmul` carries optional per-element operand expressions (prologue) and an
    optional per-element epilogue expression evaluated on the accumulator
    before the single store; both are ordinary `Elem` trees over the same loop
    axes.
  - the `Region` IR itself stays declarative (axis kind/tile, buffer address
    space). Schedule choices (tiles, thread count, generic vs tuned) are
    **C-backend-local** for now, in the C region lowering/tuner; no shared
    cross-backend schedule descriptor is built while only one lowering exists.
    A shared schedule abstraction is promoted only after a second lowering
    exists and proves which annotations both targets need.
  - copy/view materialization is a region program (one input, one contiguous
    output, strided loads) lowered by the same region entry point.
- The backend protocol exposes one lowering/plan surface for regions (with
  existing `compile_region` naming generalized to the canonical runner), one
  artifact runner shape for single and multi-output regions, and one bind
  order derived from the region's buffer order. `Kernel` objects, `build_kernel`,
  `lower`, `lower_copy`, `Kernel`-specific plan/compile/bind helpers, and the
  separate copy runner are deleted at the end of the migration, not kept behind
  a flag.

## Invariants

- Semantic graph, public `Tensor` semantics, autograd rules, mask rules, and
  `should_fuse_region` selection do not change.
- Shape, broadcast, stride, and dtype logic remain in `dim`, `dtype`, `storage`,
  and `ShapeInference`; the region builder reuses them, never reimplements
  them.
- One bind order: the region buffer order is the only source; executor,
  planner, and runtime call the same function.
- One cache identity: the content hash of the lowered source plus the existing
  structural key; no per-IR or per-kind cache key.
- One dispatch path for composed and fused groups: group classification,
  planning, execution, and capture read the same rule.
- Epilogue applies to the accumulator before the single store; prologue
  placement is a measured schedule choice (recompute vs materialize).
- The composed path stays reachable as the fallback for every unsupported
  input; interpreter fallback behavior and compiled coverage do not regress.
- Multi-output/`keep` values and capture/replay remain correct; a missing
  multi-output capture capability is an explicit refusal, not a silent
  interpreter fallback.
- Numeric policy is explicit on the IR (`dtype`, `acc_dtype`, `stat_dtype` where
  applicable); no backend guesses an accumulator.

## Single sources of truth

- **Execution IR:** `mu/region_ir.py` only; `mu/kernel_ir.py` and its lowering
  were migrated into region builders/emitters and deleted in 3.5c.
- **Lowering entry:** one region entry per backend (`mu/backends/c/region.py`'s
  `lower_region`; schedule variants live inside it, not in a second module).
- **Bind order:** region buffers — outputs first, then inputs in binding order —
  with one helper used by executor, planner, and runtime.
- **Runner:** one compiled-region runner shape; copy and multi-output are
  region calls/artifacts, not separate runtime classes with duplicated ctypes
  binding.
- **Plan/compile:** one plan kind and one source path; planner and executor
  classify groups through the same route.
- **Schedule/selection:** `should_fuse_region` remains the one selection seam;
  the C backend's generic-vs-tuned matmul and loop threading live inside its
  region lowering/tuner and are not duplicated per pattern or builder. Any
  shared schedule descriptor waits for the second lowering.

## Deletion rule

Completed in 3.5c (2026-12-19). Deleted: `mu/kernel_ir.py`,
`mu/backends/c/lower.py`, `mu/backends/c/group.py`, `mu/backends/c/plan.py`,
`mu/backends/c/tune.py`, the `compile_group` / `plan_group` / `build_fused` /
legacy copy protocol methods, `CompiledCopy` / `CompiledKernel` /
`CompiledMultiKernel` duplication, `CopyCall`, and the legacy branch of
`Executor._execute_candidate`. The session plan kind is `"region"`; the one
runner is `CompiledRegion`. No temporary flag keeps a second lowering path
alive. Schedule variants of the single region lowering are allowed; a second
IR is not.

## Metric and proof

No performance claim without a before/after number on a named workload.

- **Numeric parity:** differential tests against the interpreter for every
  legacy group form, including broadcast, dtypes, batched/transposed matmul,
  prologue/epilogue, reduction axes/epilogue, write, copy views, `keep` and
  multi-output.
  - Schedules that only reorder tile traversal or split rows while preserving
    per-output `k` accumulation order stay **bit-identical** to serial; this is
    a strict bug/race detector and the existing `test_stage2_lowering.py` /
    `test_matmul_threads.py` checks stay.
  - A named schedule variant that intentionally changes floating-point
    evaluation order (SIMD `k`-reduction, FMA contraction, later Metal) is
    gated by tight `rtol`/`atol` against the float64/interpreter oracle, with
    the tolerance and worst observed error recorded. It does not weaken the
    bit-identical tests for order-preserving schedules.
  - Cross-backend comparisons use the oracle tolerance, never bit-identity to a
    CPU generic loop.
- **S=4096 gate on this host:** the 24 GiB development host cannot run the
  predicted ~29.27 GiB composed training baseline; do not chase it with swap.
  The measured S=256-2048 peak curve (6.0-45.2x lower), the fitted composed
  quadratic law, and linear fused scaling are recorded as the evidence;
  S=4096 stays marked predicted/unmeasured on this host until a larger-memory
  host measures it.
- **Behavior/coverage:** full suite green; `tests/test_compilation_coverage.py`
  still reports zero interpreter groups where it did; architecture and backend
  seam tests stay green (updated only to the one-IR protocol).
- **Named workloads (`bench/report.py`):** `tiny-lm-train`, `t1`, `t2`, and the
  attention core at its named gate shapes: warm time, launches, peak live,
  losses, and compiled coverage must be unchanged or better. Matmul prologue /
  epilogue and write/copy groups must keep the same launch count (no extra
  materialization kernel).
- **One-lowering count:** a C backend exposes one region lowering entry and one
  runner shape for composed and fused programs; the number of backend lowering
  entry points drops from two to one, and the run/session path has one bind
  order.

## Stages

1. **3.5a-1 — CPU-local region `Matmul` schedule (performance only).** Fix the
   C region `Matmul` lowering to use cache tiling and threaded work mapping
   (including nested `parallel` axes / tile work, not only the top-level axis),
   with the schedule kept C-backend-local in the tuner/emitter. Measure the
   attention forward and training speedup in isolation against the recorded
   Stage 3C numbers at S=256/1024/2048, and keep order-preserving schedules
   bit-identical (tolerance gate only for a named order-changing variant).
   Gate: full suite green; attention forward/training time improved or
   unchanged, launches/peak/no numeric drift within the recorded contract;
   record before/after in `performance.md`.
2. **3.5a-2 — Region builders for legacy groups (no behavior switch).**
   Implemented 2026-12-18 (`mu/region_groups.py`): generic `Matmul`
   operand/epilogue expressions and single-store overwrite, multi-axis
   `Reduce`, builders for elementwise, reduction, batched/strided matmul,
   write/PAD, copy, elementwise multi-output, and keep-terminal tests;
   differential/bit-identical tests against the interpreter and current C
   `Kernel` outputs. No default route switched.
3. **3.5b — Route composed groups through the region lowering (A/B).**
   Implemented 2026-12-18: direct `Region` builders in `mu/region_groups.py`
   (no `Kernel` round-trip), `plan_region`/`compile_region` route under
   `MU_LEGACY_KERNEL=1` A/B, content-keyed lowering memo, and a C-local matmul
   schedule dispatch (scratchpad fused stages use the 4x4 register schedule;
   global composed matmuls use the tile-buffer schedule; tuned/generic remain
   bit-identical). Gate evidence: 741 tests, ruff/mypy clean; A/B losses and
   stats bit-identical, launches/peak unchanged; `tiny-lm`/`t1` within ~1% of
   legacy and `t2` ~12% faster; composed attention 1.2-1.7x faster than the
   legacy-composed baseline. Keep `MU_LEGACY_KERNEL=1` only as the A/B
   reference until 3.5c.
4. **3.5c — Delete the second IR and backend surface.** Implemented
   2026-12-19: removed `Kernel` lowering and old protocol/session methods;
   docs (`architecture`, `lowering-ir`, `region-ir`, this contract) updated to
   one execution IR. Gate: 722 tests green with no `Kernel` lowering references
   in backend/protocol paths; named workloads unchanged from 3.5b (see
   `performance.md`); one lowering entry and one runner shape proven.
5. **Trace & interpretability Layer 1 (after 3.5c and before Metal).**
   Implemented 2026-12-22: [the trace contract](trace-interpretability.md)
   adds `mu/trace.py`, `Tensor.tap()`/`stop_grad()`, `Op.STOP_GRAD`,
   trace-aware `keep`/`extra_roots` wiring in the eager and session paths,
   selective fused-region de-fusion, and standard transformer tap names.
   `CompiledStep` explicitly refuses active traces in v1; multi-output monitor
   fusion and `CompiledStep` trace replay are deferred.
6. **Metal spike (approved second backend, after trace Layer 1 and before
   Stage 4).** A thin static-shape Apple Silicon Metal lowering on `Region` IR
   (at least elementwise + matmul + one fused region) proves the IR/lowering
   seam twice and forces `Buffer`/memory-space/program-replay abstractions to
   face async command buffers before Stage 4 symbolic shapes and KV-cache decode
   are designed.
7. **Stage 4a** designs symbolic dimensions, persistent state, and KV-cache
   decode once across CPU and Metal rather than retrofitting async buffers
   later; see [the Stage 4a contract](stage4-symbolic-kv-contract.md). **Stage
   4b** (open-weight dense LLM ops, quantization, safetensors, and manual model
   benchmarks) follows as a separate contract after Stage 4a's gates pass.

No stage starts before the previous stage's gate is green. No Metal code is
written during 3.5a-c or trace Layer 1.

## Non-goals

- No new fused patterns, mask kinds, ops, or model features.
- No GPU/Metal code or second-backend scaffolding in the 3.5 migration itself;
  the thin Metal spike is the separate approved stage after 3.5c.
- No symbolic/dynamic shapes (Stage 4a).
- No replacement of the interpreter oracle, the composed semantic path, or
  `Tensor.softmax`.
- No new dependencies and no unrelated refactors.
- No typed `Attention` stage or per-pattern macro node.

## Accepted tradeoffs

- Region construction for simple composed groups adds a small Python-side build
  cost; cached compiled artifacts and warm execution are the target metric, and
  cold compile cost must be measured before claiming no regression.
- The C tuned matmul may remain a specialized schedule variant inside the one
  region lowering; it is not a separate IR. If it cannot match the generic
  region lowering numerically or earn its keep on a named workload, the variant
  deletion rule applies.
- The C backend's schedule and threading choices stay backend-internal; the
  contract unifies the IR and protocol, not the schedule policy of every
  target. A shared schedule descriptor is deliberately deferred until the
  Metal lowering shows what both need.
- The 24 GiB host cannot measure the ~29 GiB composed S=4096 training
  baseline; that point is recorded as predicted/unmeasured with the measured
  S=2048 crossover as evidence until a larger host is available.
- Multi-output capture remains an explicit `UnsupportedKernel` refusal and
  callers use the composed path (unchanged through 3.5c).
- The migration is one-time plumbing; it intentionally does not promise new
  speedups on its own. The payoff is one lowering/IR/runtime surface per
  backend and `kinds + backends` instead of `2 IRs × backends`.

## References

- [Lowering IR roadmap](lowering-ir.md)
- [Fused-region IR contract](region-ir.md)
- [Architecture](architecture.md)
- [Performance](performance.md)
- [Design contract template](design-contract-template.md)
