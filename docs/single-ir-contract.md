# Single lowering IR contract (composed fallback on the region IR)

## Status

Proposed 2026-12-18. Not implemented; no code starts until this contract is
reviewed and accepted. Follows
[the contract template](design-contract-template.md).

## Problem

The semantic graph, autograd, scheduler, and fusion policy are shared, but
there are still **two compiled execution IRs** underneath them:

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

- Two execution IRs and two backend pipelines are live today:
  - `mu/kernel_ir.py` / `mu/backends/c/lower.py` / `compile_group` /
    `plan_group` / `Executor._execute_candidate` legacy branch;
  - `mu/region_ir.py` / `mu/backends/c/region.py` / `compile_region` /
    `Executor._execute_region`;
  - `mu/backends/c/runtime.py` has separate `CompiledKernel`, `CompiledCopy`,
    and `CompiledMultiKernel` runners; `mu/backends/protocol.py` exposes both
    `compile_group`/`plan_group` and `compile_region`.
- The composed path must remain reachable on every backend (fallback for
  unsupported masks/dtypes/patterns and the oracle comparison), so the second
  lowering is not optional for a new target.
- Stage 3C made the C backend's two paths performance-comparable:
  elementwise/reduction threading was added before the threshold decision, and
  thresholds now select composed versus region by measured crossover. Any
  unification must preserve those numbers, not assume the region path's current
  scalar schedules are sufficient for composed groups.
- Existing tests pin behavior but not a single lowering: `tests/test_session.py`
  compares planned/compiled sources for `Kernel`; `tests/test_region_route.py`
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
  - loop/matmul schedule choices (tiles, thread count, generic vs tuned) are a
    schedule descriptor on the region program, not a second IR.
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
  are migrated into region builders/emitters and then deleted.
- **Lowering entry:** one region entry per backend (the C emitter's schedule
  variants live inside the one region lowering, not in a second module path).
- **Bind order:** region buffers — outputs first, then inputs in binding order —
  with one helper used by executor, planner, and runtime.
- **Runner:** one compiled-region runner shape; copy and multi-output are
  region calls/artifacts, not separate runtime classes with duplicated ctypes
  binding.
- **Plan/compile:** one plan kind and one source path; planner and executor
  classify groups through the same route.
- **Schedule/selection:** `should_fuse_region` remains the one selection seam;
  `Kernel`-style generic vs tuned matmul is a schedule variant of `Region`.

## Deletion rule

When the region-only path passes the A/B gates below, delete in the same
change window: `mu/kernel_ir.py` (or reduce it to nothing if absorbed into the
region builder), `mu/backends/c/lower.py`'s Kernel emitters,
`mu/backends/c/plan.py` if it only serves `Kernel`, the `compile_group` /
`plan_group` / `build_fused` / legacy copy protocol methods, `CompiledCopy` /
`CompiledKernel` duplication, and the legacy branch of
`Executor._execute_candidate`; the session plan kind stays `"region"` or the
surviving single kind.
No temporary flag may keep both lowering paths alive after parity is measured.
Schedule variants of the single region lowering are allowed; a second IR is
not.

## Metric and proof

No performance claim without a before/after number on a named workload.

- **Numeric parity:** differential tests against the interpreter for every
  legacy group form, including broadcast, dtypes, batched/transposed matmul,
  prologue/epilogue, reduction axes/epilogue, write, copy views, `keep` and
  multi-output. C region outputs match the current `Kernel` outputs bit-for-bit
  where the schedule order is preserved; any signed-off tolerance is recorded
  with the reason.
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

1. **3.5a — Region expressiveness (no behavior switch).** Add the generic
   `Matmul` operand/epilogue expressions and schedule descriptor, region
   builders for every legacy group form (elementwise, reduce, write, matmul,
   copy), and multi-output/`keep` support. Differential tests against the
   interpreter and against the current C `Kernel` source outputs; no default
   path changes yet. Gate: full suite green; all existing group forms build as
   regions; launches/time unchanged because nothing is switched.
2. **3.5b — Route composed groups through the region lowering (A/B).** Build a
   composed group's region program in the scheduler/executor route, plan it in
   the session, execute it through the region runner, and capture it through the
   unified call shape. Keep the `Kernel` lowering only as the A/B reference
   during this stage. Gate: same suite + coverage; named-workload numbers
   unchanged or better; bit-identical (or signed-off tolerance) outputs;
   capture/replay and session plan-source identity hold.
3. **3.5c — Delete the second IR and backend surface.** Remove `Kernel` lowering
   and old protocol/session methods and update docs (`architecture`,
   `lowering-ir`, `region-ir`, this contract) to one execution IR. Gate:
   suite green with no `Kernel` lowering references in backend/protocol paths;
   named workloads unchanged from 3.5b; one-lowering count proven; then a
   second backend, when requested, implements one region lowering.

No stage starts before the previous stage's gate is green.

## Non-goals

- No new fused patterns, mask kinds, ops, or model features.
- No GPU work and no second-backend scaffolding in this migration.
- No symbolic/dynamic shapes (Stage 4).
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
  target.
- Multi-output capture may be delivered in 3.5a/b; until then its explicit
  `UnsupportedKernel` refusal stays and callers use the composed path.
- The migration is one-time plumbing; it intentionally does not promise new
  speedups on its own. The payoff is one lowering/IR/runtime surface per
  backend and `kinds + backends` instead of `2 IRs × backends`.

## References

- [Lowering IR roadmap](lowering-ir.md)
- [Fused-region IR contract](region-ir.md)
- [Architecture](architecture.md)
- [Performance](performance.md)
- [Design contract template](design-contract-template.md)
