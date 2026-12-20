# Duplication audit

Status: measured 2026-11-11, after the `PAD` fold (`7253c93`). Scope: `mu/`
source. This page records where the same decision is implemented more than
once, which of those are deliberate separations, and which should be collapsed.
Historical: written before Stage 3.5; the `Kernel` IR (`kernel_ir.py`),
`lower.py`, `plan.py`, `tune.py`, `CopyCall`, and separate compiled runners were
deleted in 3.5c. Current architecture is in [Architecture](architecture.md).

## Why this matters

Lowering cost grows with the number of group *kinds* and backends. When one
decision is restated in several places, adding a kind or fixing a bug costs
edits in every copy, and the copies can drift. The target is the cost model in
[the lowering roadmap](lowering-ir.md): `kinds + backends`, not
`kinds x backends`.

## Method

For each suspect site the code was read and the call sites were enumerated:

- **Duplication:** the same decision is restated in more than one place, so a
  change must be made in all of them.
- **Separation:** the sites answer different questions, even when they touch
  the same data.

Falsifier: if a single bug fix would have to change two places in lockstep,
they are duplicates, not a separation.

## Summary

| Site | Copies | Verdict | Action |
|---|---|---|---|
| Fusion classification | `scheduler.py`, `executor/routing.py`, `kernel_ir.split_*` | Separation, one restated rule | Share the both-side guard |
| Plan vs compile | `backends/c/plan.py`, `backends/c/runtime.py`, `backends/c/tune.py` | Required split, duplicated bodies | Done: one `lower_group` |
| View address math | `storage.py`, `executor/interpreter.py`, `executor/plan.py` | Partly duplicated | One evaluator, buffer factory |
| Slot allocation | `executor/slots.py` (`assign_slots`, `assign_from_calls`) | Shared algorithm | One allocator, order parameter |
| Compiled runners | `CompiledKernel`, `CompiledPad` | Real duplication | Done: `PAD` folded |

## 1. Fusion classification

Three readers describe one scheduled group:

- `mu/scheduler.py` decides which nodes join a group.
- `mu/executor/routing.py` decides whether the group is plannable, and splits
  it into terminal sub-groups.
- `mu/kernel_ir.py` (`split_matmul_group`, `split_reduction_group`) decides
  sub-group membership when building the kernel.

These answer different questions, so all three stay. The duplication was that
one legality rule was restated: a matmul with a prologue on **both** operands
must stay split. It now lives in `split_matmul_group` only; `build_kernel`
raises `UnsupportedKernel` and `route_group` returns `None` through it. The
rule is still **broader** than the shared-node case, which is the debt recorded
in [the lowering roadmap](lowering-ir.md) as "both-side prologue guard is
over-broad"; relaxing it is a separate change.

**Action.** Let the other two call the shared rule instead of re-deriving it.
**Gate.** `tests/test_group_split.py`, `tests/test_stage1_routing.py` unchanged
and green; no change to scheduled group counts.

## 2. Plan vs compile

Planning must lower **before** execution (no buffers exist yet) so a
[compile session](../mu/executor/session.py) can bundle many groups into one
translation unit. That split is required. The duplication was the body:

- `mu/backends/c/plan.py` `plan_group`: `build_kernel` + `lower`.
- `mu/backends/c/runtime.py` `compile_group`: the same two steps, then
  `compile_source`.
- `mu/backends/c/tune.py`: the matmul lower/compile pair restated the same
  pattern for the tuned schedule.

Those now share `group.lower_group`, which builds and lowers once and returns
`(kernel, source)`. `plan_group` returns the pair or raises `NeedsTuning`;
`compile_group` compiles it, retrying through `tune.compile_matmul_kernel` only
when the timed tile search needs real buffers. The tuned pair shares
`_apply_schedule` and `lower_matmul_kernel`.

**Gate.** `tests/test_session.py` (including its monkeypatch of
`c_plan.plan_group`), `bench/cold_breakdown.py` monkeypatching
`runtime.compile_group`, and unchanged compile counts.

## 3. View address math

`reshape`, `permute`, `expand`, and `narrow` appear in three places:

- `mu/storage.py`: the address recipes (`reshape_view`, `permute_view`,
  `expand_view`, `narrow_view`).
- `mu/executor/interpreter.py` `_execute_view`: dispatch plus the
  non-contiguous `reshape` copy.
- `mu/executor/plan.py` `_plan_view`: the same math over placeholder bases.

The three differ in consequence, not in rule: `storage.reshape_view`
materializes eagerly, execution compiles a copy, and planning substitutes a
placeholder. That difference is why `PAD` planning once diverged from execution
(recorded in [the lowering roadmap](lowering-ir.md)).

**Action.** One evaluator parameterized by a buffer factory (real buffer,
compiled copy, or placeholder), so the address rule has one implementation.
Capture must keep recording `CopyCall`.
**Gate.** `tests/test_compile_session.py`, `tests/test_compiled_step.py`,
`tests/test_replay.py`, and unchanged launches on the reference workloads.

## 4. Slot allocation

`mu/executor/slots.py` has two entry points: `assign_slots` (before execution,
from the scheduler's group order) and `assign_from_calls` (from recorded call
order). Both exist for a real reason: the group-list index is not a safe
liveness timeline (`_execution_order` says so), so capture must use the order
that actually ran.

The duplicated part is the allocator itself: both restate `allocate()` and the
liveness walk. Sharing them is safe only when the order is a parameter, not
baked into either function.

**Action.** One allocator parameterized by the execution order.
**Gate.** `tests/test_slots.py`, `tests/test_program.py`; identical slot plans
and workspace sizes for the same graphs.

## 5. Compiled runners (closed)

`CompiledKernel` and `CompiledPad` duplicated ctypes binding, output sizing,
`run`, and `run_into`, differing by one input and a kernel attribute. The
`PAD` fold deleted `CompiledPad` and made `PAD` a `Write` stage on `Kernel`.

Measured: 568 tests before, 571 after; warm times, launches, peak live bytes,
and losses unchanged on `tiny-lm`, `t1`, and `t2`; `tiny-lm` backward still
executes zero interpreter groups.

## What is not duplication

Do not merge these; they are boundaries, not copies:

- **`stitch` and `kernel_ir`.** Semantic graph versus execution plan. One says
  what to compute, the other how to iterate.
- **`storage` and `device`.** Bytes plus address math versus allocation and
  compilation.
- **`tensor` and `executor`.** Lazy frontend versus execution and liveness.
- **`dim` and `dtype`.** Single sources for dimensions and dtype rules.
- **Interpreter and compiled path.** The interpreter is the correctness oracle;
  its overlap with codegen is the point.
- **Backend module delegation.** `CBackend` forwards to sibling modules so
  diagnostics can monkeypatch them (see `bench/cold_breakdown.py`).
- **Plan and compile themselves.** Planning without buffers is a real mode.

## Deviations from staged decision-making

These are not duplicate code. They are places where a decision is made later
than the information allows, or a rule blocks a legal fusion. Dispositions are
recorded so they are not rediscovered.

| Deviation | Disposition |
|---|---|
| Planner re-derives view address math (`executor/plan.py` vs `executor/interpreter.py` vs `storage.py`) | Fix after Stage 3A, as item 4 below. Dispatch duplication is already gone; only the address rules remain. |
| Copy compile had a private cache key (`_COPY_CACHE`) | Fixed 2026-12-04: deleted. `compile_source` hashes the emitted source, so the artifact identity has one source. |
| Scheduler rule gaps | `x @ w + b` does fuse (epilogue experiment, launches 338 to 287). The softmax `max` to `sub`/`exp` join is blocked by "groups never mix matmul and reduction"; that is a Stage 3 capability, not a scheduler tweak. |
| Elementwise/reduction kernels are not threaded | Resolved 2026-12-18 (Stage 3C prerequisite): GCD row-split threading with `MU_THREAD_MIN_ELEMS`, bit-identical parity tests; `t2` 164.71 -> ~130.2 ms/step, composed attention core forward/training ~1.4-1.6x faster, launches/peak unchanged. |

## Order of work

Each step is its own change with its own gate, smallest first:

1. ~~Share the both-side prologue guard (one function, three callers).~~ Done:
   the rule lives in `split_matmul_group`; callers surface it.
2. ~~Collapse `plan_*`/`compile_*` into `lower_group` plus `compile_source`.~~
   Done: `group.lower_group` is the one build-and-lower entry.
3. Share the slot allocator; keep both entry points.
4. Unify the view evaluator with a buffer factory.

Steps 1 and 2 are mechanical. Steps 3 and 4 touch capture and liveness, so
they land after the reference workloads confirm unchanged launches.

## Non-goals

- No new IR, scheduler rule, or backend.
- No change to kernel numerics, cache keys, or bind order.
- No performance claim without a before/after number on a named workload.
