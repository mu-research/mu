# Lowering IR roadmap

Status: **decision recorded 2026-11-08. Stages 0-3C are implemented; the
single-IR migration (3.5) is complete — 3.5a-1, 3.5a-2, 3.5b, and 3.5c are
implemented. `Region` is the only execution IR and the legacy `Kernel` lowering
is deleted. Trace & interpretability Layer 1 is implemented on the Region IR;
next is the thin static-shape Metal spike before Stage 4.** Each stage is gated
on a named workload and a measured number, in that order.

This page records the target lowering design, why it is the right target for a
production framework, and the order the current per-kind lowering is replaced.

## Why

The semantic graph is already uniform: one `Op` enum, one `FAMILY` map, one
`Stitch`, one `Scheduler`. Lowering is not.

| Layer | Shape at the decision (before 3.5) | Shape now (after 3.5c) |
|---|---|---|
| Descriptions | `Kernel` (`mu/kernel_ir.py`, deleted) | `Region` (`mu/region_ir.py`) only |
| C emitters | `lower` (`mu/backends/c/lower.py`, deleted) | `lower_region` (`mu/backends/c/region.py`) |
| Dispatch | one path per legacy kind | one region path for composed and fused groups |
| Backend methods (`mu/backends/protocol.py`) | compile/plan/build for one kernel kind | `build_region` / `compile_region` / `plan_region` |

Groups also never mix kinds: `mu/scheduler.py` states that matmul and reduction
groups stay separate, so the intermediate between them is materialized.

Stage 1 collapsed the two reduction schemas; Stage 2 collapsed matmul into the
same `Kernel`, runtime, compile/plan, and dispatch path; Stage 2.5 folded the
`narrow` adjoint write into the same `Kernel` and deleted the pad path. Stage
3.5 then folded all of those stages onto the region IR and deleted `Kernel`
itself (the stage notes below are historical records of that path).

The cost is per group *kind*, not per op:

- A new elementwise op is a `FAMILY` entry, an interpreter-table entry, and a
  lowering op-table entry (`region_ir.ELEM_OPS`, `region.py`): a few lines plus
  tests.
- A new reduction op composes on the unified region IR and lowering.
- A new group kind (gather, fused attention) still needs a lowering; Stages 3-4
  target those and dynamic shapes.

Production pressure grows kinds and backends, not elementwise ops. Fused
attention, gather/scatter, top-k, mixed precision, and dynamic shapes are all
new kinds. Keeping the cost additive means `kinds + backends`, not
`kinds x backends`.

### What a uniform IR does and does not buy

It does not, by itself, change latency or memory: the same kernels run the same
way. The runtime payoff only comes through optimizations the IR makes possible:

- **Cross-kind fusion.** One kernel for matmul, mask, softmax, and matmul avoids
  materializing the score matrix. That matrix is `batch * heads * seq^2 * 4`
  bytes; at batch 8, 8 heads, and seq 4096 it is 4 GiB, before backward keeps a
  copy.
- **Shared scheduling and autotuning** over one language instead of per-kind
  heuristics.
- **Layout and rewrite passes** that apply to every backend.

A low-level uniform IR can also be slower than a specialized emitter. That is
why the tuned matmul lowering stays as a variant, and why every stage is
measured rather than assumed.

## Decision

One lowering target: a **general fused-region / iteration-level IR**, tile-first:
loop axes carry a kind (`serial`, `parallel`, `reduction`) and an optional tile
factor, and buffers carry an address space (`global`, `scratchpad`). Inside
those loops the region holds index expressions, loads and stores, elementwise
ops, reductions, and matmul stages as composites of those. A scalar CPU loop
nest is the degenerate schedule (one global space, no tiling); a GPU backend
maps the same annotations to threadgroups, shared memory, and matrix units.

- The target is a general IR, not a typed compiler stage per pattern.
  Specializations such as attention are schedules or registered lowerings
  behind it, with the composed path as the fallback. The accepted
  [single lowering IR contract](single-ir-contract.md) specifies the migration
  that folded the existing `Kernel` stages onto the region IR before Metal; it
  was accepted 2026-12-18 (items 1-4a; Metal approved as second backend) and
  completed with 3.5c.
- `Stitch` and `FAMILY` remain the semantic graph and the scheduler input.
- The interpreter remains the correctness oracle; every lowering is
  differential-tested against it.
- New capability composes on the IR or adds a rewrite pass. It does not add a
  per-kind `build_*` / `lower_*` / `compile_*` triple.
- A tuned matmul emitter may remain as an autotuning variant of the composite,
  provided its numerics match.
- The fused-region layer is general by structure, not by declaration. Prove it
  with a second consumer before calling it general. Existing typed stages
  migrate only when measured; a new typed macro stage is a regression.

## Current state

Stage 0 is implemented (2026-11-08). Measured on `tiny-lm-train` (batch 4,
seq 32, d_model 32, 4 heads, d_ff 64, 2 blocks, vocab 64):

- Backward graph: 252 scheduled groups, 252 compiled, **0 nodes executed by
  the interpreter**. Forward: 53 groups, 53 compiled.
- Warm training step: about 0.017 s, down from about 0.33 s.
- Fixes: a reduction with a fused prologue takes its input metadata from the
  prologue; `PAD` has a copy lowering and is planned; and planning degrades per
  group instead of abandoning the graph.
- Before the fixes the same graph executed 84 nodes in Python: an unmodelable
  `PAD` abandoned the session, and the legacy path then exposed a binder bug in
  28 reduction groups.
- No arithmetic op was missing; both causes were plumbing.

Stage 1 is also implemented (2026-11-09). Fused and reductions share one
`Kernel`, one `lower`, one `CompiledKernel`, and one `compile_group` /
`plan_group` path; the separate `SumKernel`, `MaxKernel`, `lower_sum`,
`lower_max`, `CompiledSum`, `compile_sum`, `compile_max`, `plan_sum`, and
`plan_max` paths are deleted. Bind order and the fused/reduce dispatch each
have one source, and 537 tests pass with launches, peak live, and losses
unchanged. (These `Kernel` names were later deleted in 3.5c.)

Stage 2 is implemented (2026-11-10). Matmul is a `Matmul` stage on `Kernel`;
the tuned tiled/threaded emitter is the default schedule and a generic
loop-nest composite is the bit-identical reference. `CompiledKernel` runs it;
one compile/plan path, one route, and one result key cover fused, reduce, and
matmul. `MatmulKernel`, `build_matmul`, `CompiledMatmul`, `_MATMUL_CACHE`,
`_matmul_cache_key`, `compile_matmul_auto`, and `plan_matmul` are deleted.
567 tests pass; launches, peak live, and losses are unchanged. (Later folded
onto `Region` and deleted in 3.5c.)

Stage 2.5 is implemented (2026-11-11). `PAD` is a `Write` stage on `Kernel`;
`PadKernel`, `build_pad`, `lower_pad`, `CompiledPad`, `compile_pad`,
`plan_pad`, the executor pad branch, and the session `"pad"` kind are deleted.
571 tests pass; warm times, launches, peak live, and losses are unchanged.
(Later folded onto `Region` and deleted in 3.5c.)

Stage 3A is partially implemented (2026-12-17). The tile-first region IR
(`mu/region_ir.py`), its C lowering (`mu/backends/c/region.py`), fused LayerNorm
and attention builders (`mu/region_builders.py`), the scheduler matcher
(`mu/region_match.py`), the executor route, and the CPU policy are in place;
the composed path stays the fallback. Measured on `(B, H, S, D) = (8, 8, S, 64)`,
warm min of 3: launches 5 -> 1, tracked peak live 32.06 -> 4.00 MiB and time
20.9 -> 14.4 ms at S=256; 512.25 -> 16.00 MiB and 328.7 -> 209.3 ms at S=1024
(1.46-1.57x faster; top-level parallel axis threaded with GCD on macOS, Matmul
stage uses 4-wide j-block accumulators). Capture/replay records region calls and
their view copies. Fused LayerNorm is also wired (4 -> 1 launches, 1.29x/1.72x
faster at 512x32 and 1024x64). Stage 3B is wired: `grad_expressions` swaps a
matched forward attention chain's ordinary VJPs for one fused backward region
via the group-level seam (buffers `[dq, dk, dv, q, k, v, dout, o, mask?]`,
`Region.n_outputs = 3`), with composed fallback for short/non-divisible seq,
non-float32, mask-requires-grad, interpreter backend, and policy rejection.
Training gradients match composed for none/causal masks and finite-difference
gradcheck. Stage 3C measured the crossover after threading elementwise and
reduction kernels too. Stage 3.5a-1 added the C-local tiled region matmul
schedule (16x16 cache/4x4 register tiles) and flattened nested-parallel task
mapping: tuned vs generic is bit-identical, region forward is now 6.64 vs
12.84 ms at S=256 and 90.55 vs 192.12 ms at S=1024, and region training is
1.83-3.75x faster than composed at S=256-2048 with unchanged launches/peak.
That moved the measured crossover to the tile minimum, so the attention
threshold is now **S=32** (region wins time and memory at every tile-aligned
size measured; non-divisible sequences fall back). LayerNorm requires
`cols >= 128` and `rows * cols >= 131072` (region wins 1.06-1.80x there).
Recorded in `performance.md`. Multi-output region capture is refused with
`UnsupportedKernel` for now, so `CompiledStep` stays on the composed backward
path, and the composed path remains the oracle and fallback. 678 tests pass.
The 24 GiB development host cannot measure the predicted ~29.27 GiB composed
S=4096 training baseline; that point is recorded as predicted/unmeasured with
the measured S=256-2048 curve and fitted scaling as evidence (do not chase it
with swap), pending a larger-memory host.

Approved sequence from 2026-12-18: **3.5a-1** (CPU-local region Matmul schedule
and isolated attention measurement; implemented 2026-12-18: 16x16 cache/4x4
register tiles + flattened nested-parallel task mapping, tuned vs generic
bit-identical, region forward 6.64 vs 14.5 ms at S=256 and 90.55 vs 240.8 ms at
S=1024; see `performance.md`) -> **3.5a-2** (legacy group builders on the
region IR; implemented 2026-12-18 in `mu/region_groups.py`: elementwise,
multi-axis reduction, batched/strided matmul with prologue/epilogue and
overwrite store, PAD write, copy, elementwise multi-output and keep-terminal
parity; no route switch; 717 tests) -> **3.5b** (route composed groups through
the region lowering; implemented 2026-12-18: direct Region builders without a
`Kernel` round-trip, bounded content-keyed lowering memo, C-local matmul
schedule dispatch — 4x4 register tiles for scratchpad fused stages, tile-buffer
for global composed matmuls — bit-identical A/B outputs/stats, region ~parity
on `tiny-lm`/`t1`, ~12% faster on `t2`, composed attention 1.2-1.7x faster;
741 tests; see `performance.md`; legacy `Kernel` lowering remained only behind
`MU_LEGACY_KERNEL=1` for the A/B reference) -> **3.5c** (delete the Kernel
lowering and second backend surface; implemented 2026-12-19: `mu/kernel_ir.py`,
`mu/backends/c/lower.py`, `group.py`, `plan.py`, and `tune.py` deleted; one
`Region` IR, one `CompiledRegion` runner, one region plan kind; 724 tests pass
with named-workload parity in `performance.md`) -> thin static-shape **Metal
spike on the Region IR** (proving the IR lowers twice and shaping async
buffer/program abstractions before symbolic shapes) -> **Stage 4** (symbolic
shapes + KV cache designed across CPU and Metal). No Metal code is written
before the spike stage.

## Carried-over debts and the IR contract

The migration must not port today's seams forward. This section lists what is
broken or fragile in the current implementation, how the iteration IR resolves
it, and the invariants every stage must satisfy. Mechanical items are fixed by
construction; performance items are targets that need a named workload and a
number.

### Debts

Stage 1 resolved bind order and the fused/reduce dispatch; Stage 2 resolved the
matmul cache and dispatch rows; Stage 3.0 deleted the copy memo, so the content
hash is the only artifact key; 2026-12-16 applied epilogues to the accumulator
before the single store (`tests/test_epilogue_store.py`). The remaining entries
are prologue placement, per-side prologues, `keep` multi-output, and symbolic
shapes.

| Debt | Where | Consequence | Resolution | Proof |
|---|---|---|---|---|
| Matmul prologue recomputed per output element | `mu/backends/c/lower.py` (`_matmul_operand_value` inside the `kk` loop) | a prologue on A runs once per output column (N times per element); on B, M times. Cheap for `x + b`, expensive for `sqrt`/`exp` | prologue placement becomes a scheduling decision: recompute vs materialize | before/after on a prologue-heavy workload |
| Epilogue was a second pass, not register-fused | `mu/backends/c/lower.py` (matmul and reduction epilogues) | the output was written, re-read, and written again | resolved 2026-12-16: epilogue applies to the register accumulator before the single store; no `out` read in the emitted C | matmul+epilogue 3.07 → 1.72 ms; reduce+epilogue 4.37 → 3.28 ms (`MU_TUNE` off, min of 7) |
| Bind order had two sources | `mu/kernel_ir.py:bound_input_nodes` and `mu/backends/c/runtime.py:bound_input_nodes` (now one helper in `mu/region_ir.py`) | a silent mismatch bound the wrong buffers; the copies said "keep in sync" | one function owns bind order; the runtime delegates | one shared implementation and a test |
| Planning duplicates executor dispatch | `mu/executor/plan.py` and `mu/executor/interpreter.py` | divergence caused the `PAD` incident: the planner could not model a node the executor could | one dispatch path: plan and execute derive from the same group classification | no parallel branches remain |
| Cache identity was scattered | `mu/executor/fingerprint.py` and `mu/backends/c/runtime.py:_COPY_CACHE` | the matmul key builders are gone and the copy memo is deleted; the content hash is the only artifact key | one result key plus the content hash | `tests/test_session.py` compares planned and compiled sources |
| Both-side prologue guard is over-broad | `mu/region_groups.py` rejects any group with prologues on both sides | two independent per-side prologues are rejected even though only a node feeding both operands is unsafe | reject only a node shared by both operands; allow independent per-side chains | a test with a prologue on each side |
| `keep` terminals force the interpreter | `mu/executor/interpreter.py` (extra terminals branch) | checkpointing can silently de-optimize a fused chain | multi-output kernels | coverage test with `keep` |
| Symbolic shapes rejected | `mu/region_groups.py` (concrete-shape gate) | decode/KV-cache graphs fall back | symbolic-capable dims in the IR and cache key | a decode-shaped test at Stage 4 |

### The IR contract

Every stage states which of these it satisfies. Items 2, 3, 8, and 9 are
mechanical: they are either true or not. Items 4, 5, 7, and 10 need a measured
result.

1. **Node set and granularity.** The execution IR holds elementwise ops,
   reductions, matmul, and the iteration primitives (loop nest, index
   expression, load, store). Semantic ops stay high-level until the scheduling
   stage; the IR is not lowered to raw loops up front. Loop axes may be marked
   serial or parallel and buffers carry an address space (`global` or
   `scratchpad`); the CPU backend maps scratchpad to local arrays and parallel
   axes to GCD threads on macOS, while a GPU backend maps the same annotations
   to threadgroups and shared memory.
2. **One bind order.** A single function produces the external inputs in
   binding order (`region_ir.bound_input_nodes`); executor, planner, and
   runtime call it, with no mirrored copy.
3. **One cache identity.** A single function produces the structural key used
   by in-process caches, replay, sessions, and symbol names. It includes op
   sequence, shapes, dtypes, node args, and every external buffer's shape,
   strides, offset, and dtype.
4. **Prologue placement is scheduled.** Recompute and materialize are both
   legal; the scheduler chooses with a cost rule and a named workload. The
   default must not silently choose the expensive one.
5. **Epilogue applies before the store.** No write/re-read/write pass. The
   accumulator feeds the chain, and the chain result is stored once.
   Implemented 2026-12-16 (`tests/test_epilogue_store.py`).
6. **Multi-output.** A group can produce more than one retained value, so
   `keep` terminals do not force the interpreter.
7. **Symbolic-capable dims.** The IR and cache key accept symbolic dimensions
   from the start, even if only concrete paths are tested before Stage 4.
8. **One dispatch path.** Group classification, planning, and execution read
   the same rule. There is no second planner branch to keep in sync.
9. **Per-side prologues.** A prologue on A, on B, or on both is legal when the
   chains are independent. Only a node that feeds both operands stays split.
10. **Mixed fusion needs legality and a cost check.** Allowing mixed groups is
    not the same as always fusing them; fusion can lose (measured crossover
    between 1M and 10M elements).
11. **Deletion rule for variants.** A tuned kernel (for example the tiled
    matmul) is a schedule variant, not a second IR. If it does not match the
    generic path numerically and earn its keep in a measurement, one of the two
    is deleted within a fixed window.

### Explicitly accepted tradeoffs

These are not debts; they are chosen limits, and the IR keeps them until a
workload changes the trade:

- prologue and epilogue chains are elementwise only;
- epilogues preserve shape and dtype;
- one stage per composed group (degenerate regions); fused multi-stage patterns
  (attention, LayerNorm) build explicit `Region` programs;
- float32 reductions accumulate in `double` by default on CPU; the region
  stage's `acc_dtype` overrides the accumulator, and matmul accumulates in the
  output dtype unless overridden or `MU_ACC=double`;
- bool and integer edge cases fall back to the interpreter;
- fusion is single-consumer and legality-only, with no general cost model; Stage
  3 may add one measured short-S threshold.

### Contract acceptance

- Each stage names the contract items it satisfies and the items it defers.
- New tests: bind-order identity, cache-key identity, prologue/epilogue
  matrix, `keep` coverage, per-side prologue, mixed-group legality.
- No performance claim without a before/after number on a named workload.

## Stages

### Stage 0: correctness and coverage metric (done)

Status: implemented 2026-11-08; `tiny-lm` backward is fully compiled.

**Goal:** remove the known fallbacks, stop one unmodelable node from disabling
the whole step, and make coverage observable.

1. **Fix the reducer binder.** A reduction with a fused prologue must take its
   input descriptor from the prologue's output metadata, not re-resolve the
   in-group source node as an external buffer.
2. **Model `PAD` in the session planner and lower it as a copy.** `PAD` is the
   `narrow` gradient: zero the output and copy the slice in. Same shape as view
   materialization. A temporary emitter is acceptable here if it is marked for
   replacement by the iteration IR.
3. **Degrade planning per group, not per graph.** Today `Planner._plan_values`
   raises on the first unmodelable node and `plan_into` registers nothing, so a
   single node costs the whole step its compiled session. Unmodelable groups
   must fall back alone while the rest stay planned and compiled.
4. **Add the coverage test.** Record interpreted-node counts for `tiny-lm` and
   a transformer block (`t1` shapes), forward and backward, so a regression
   fails CI instead of being found by hand.

**Acceptance:**
- `tiny-lm` backward: 0 nodes executed by the interpreter (measured; the
  forward stays 53/53 compiled).
- `t1`, `t2`, and the reference MLP unchanged.
- An unmodelable node added in a test disables only its own group.
- The measured numbers above are re-run and recorded in
  [Performance](performance.md#compilation-coverage).
- Full suite, lint, format, and type gates green.

**Gate:** the re-measured coverage table. No arithmetic op is added.

### Stage 1: unify fused, sum, and max (done)

Status: implemented 2026-11-09.

**Goal:** one emitter for the cheap kinds.

- `sum` and `max` are the same loop nest with a reduce accumulator over the
  iteration IR.
- The separate `SumKernel` / `MaxKernel` descriptions and `lower_sum` /
  `lower_max` are gone.
- The generic fused path is the degenerate case with no reduction.

**Acceptance (measured):** 537 tests pass; the unified lower was source-identical
to the old reduce emitters during the A/B step and is numerically identical
after their deletion; launches, peak live, and losses are unchanged on `t1`,
`t2`, and `tiny-lm-train`.

**Gate:** the re-measured workload table. No arithmetic op was added.

### Stage 2: matmul as a composite (done)

Status: implemented 2026-11-10.

**Goal:** matmul is a stage on the same execution IR, lowered by a schedule.

- Matmul is a `Matmul` stage on `Kernel`, not a separate schema.
- The current tiled and threaded emitter is the default schedule; a generic
  loop-nest composite is the reference and must agree bit-for-bit.
- Remove the separate matmul schema, runtime, cache key, and dispatch branch.

**Acceptance (measured):** 567 tests pass; tuned and generic schedules agree
bit-for-bit across the matmul matrix; the tuned 2D source is unchanged; launches,
peak live, and losses are unchanged.

**Gate:** matmul time and launches unchanged on the reference workloads.

Deferred: per-side prologues and epilogue-before-store; revisit only if a
fused pattern needs them.

### Stage 2.5: fold `PAD` into `Kernel` (contract)

Status: proposed 2026-11-11, implemented 2026-11-11 before this section was
committed.

**Problem.** `PAD` is the last per-kind path in lowering. It has its own
description (`PadKernel`), builder (`build_pad`), emitter (`lower_pad`),
compiled runner (`CompiledPad`), compile/plan helpers (`compile_pad`,
`plan_pad`), backend protocol methods (`build_pad`, `compile_pad`,
`plan_pad`), an executor branch (`interpreter.py`, pad group), and a session
kind (`"pad"`). One op therefore carries six parallel code paths, and the
executor branch duplicates the compile/bind/eval/release loop of the normal
group path.

**Evidence (measured before the change, 2026-11-11).**
`uv run pytest -q` → 568 passed. `bench/report.py` warm: `tiny-lm`
19.94 ms/step, 53 forward launches; `t1` 11.35 ms/step; `t2` 172.31 ms/step.
No test names `PadKernel`, `build_pad`, `compile_pad`, `plan_pad`,
`CompiledPad`, or `lower_pad`; the pad path is pinned only through behaviour
(`tests/test_narrow_grad.py`, `tests/test_planning_degradation.py`).

**Invariants.**
- PAD validation stays: same rank, `dim` in range, input fits `out_shape` on
  every other axis, slice fits at `start`, dtype preserved (today
  `build_pad`).
- The write zeroes the whole output before storing, so a reused slot cannot
  leak stale values.
- Byte accounting is unchanged: a write reads the input slice, not the output.
- Same launches and same results on every workload.

**Single sources of truth.** One kernel description (`Kernel`), one builder
(`build_kernel`), one emitter entry (`lower`), one compiled runner
(`CompiledKernel`), one compile/plan pair, one route, one session kind.

**Deletion rule.** `PadKernel`, `build_pad`, `lower_pad`, `CompiledPad`,
`compile_pad`, `plan_pad`, the executor pad branch, the session `"pad"` kind,
and the three protocol methods are deleted in the same change. Nothing is
kept behind a flag.

**Metric and proof.** `pytest -q` green with the same test count (plus new
write-kernel tests); `test_narrow_grad.py` and `test_planning_degradation.py`
unchanged and green; `bench/report.py` warm times and forward launches within
noise of the baseline above; `tiny-lm` backward still 0 interpreter groups
(`tests/test_compilation_coverage.py`).

**Implemented (measured 2026-11-11).** 571 tests pass (568 before, 3 new
write-stage tests). `ruff check`, `ruff format --check`, and `mypy` are clean.
`bench/report.py` warm: `tiny-lm` 18.46 ms/step with 53 forward launches (was
19.94, same launches, same loss trace); `t1` 11.35 (unchanged); `t2` 164.65
(was 172.31; noise, same 92 launches and peak). `tiny-lm` backward still reports
0 interpreter groups. Net: `mu/` source shrinks by 137 lines (160 added, 297
removed): `runtime.py` −55, `interpreter.py` −76, `plan.py` −21, `backend.py`
−9, `protocol.py` −6, `session.py` −2, and `kernel_ir.py` +17 net after
deleting `PadKernel`/`build_pad`; tests grow by 52 lines for the new write-stage
coverage.

**Non-goals.** No predicated-store IR, no masked writes, no new PAD
semantics; zero-fill + strided store stays the lowering until Stage 3.

### Stage 3: general fused-region IR with a composed fallback

The public contract — descriptor, mask surface, legality matrix, selection
policy, and gates — is [the fused-region IR contract](region-ir.md).

**Goal:** the first runtime win from a general fused region while keeping the
composed path.

- Keep composed attention as the correctness reference, the fallback for
  unsupported patterns, and the training path until a fused backward lands.
- Add a general fused-region IR: loops, indices, loads/stores, reductions,
  matmul stages, tile/thread axes, serial/parallel loop annotations, and buffer
  address spaces (global/scratchpad). Attention and fused LayerNorm are the
  first two region builders (LayerNorm lands first as the cheaper validation);
  there is no typed `Attention` stage.
- Build fused LayerNorm through the same region IR, so generality is proven
  rather than declared. Keep the existing `Kernel` stages until migration is
  measured.
- Lower the recognized region to one kernel at long sequence length, without
  materializing the score matrix.
- Dispatch to the fused path only when the pattern is supported and, after
  measurement, profitable.

**Acceptance:** the fused forward matches composed attention on short
sequences and within tolerance on long ones; causality still holds; the fused
backward matches the composed reference and gradcheck and uses the same IR as
forward; fused LayerNorm lowers through the same IR; unsupported patterns
still fall back. A forward-only checkpoint is not Stage 3 completion.

**Gate:** peak live bytes for attention at seq 1024 and seq 4096, forward and
training, measured against the composed path (scores alone are 256 MiB and
4 GiB at batch 8, 8 heads, float32). Stage 3 completes only when the fused
backward gate passes; this is the memory number that justifies the stage.
Measured on the 24 GiB host through S=2048 (6.0-45.2x lower peak, training time
crossover at S=2048); the ~29 GiB composed S=4096 training baseline is
predicted/unmeasured on this host and is not chased with swap — it needs a
larger-memory host.

### Stage 3.5: single lowering IR (accepted 2026-12-18)

The contract is [the single lowering IR contract](single-ir-contract.md).
Goal: fold the legacy `Kernel` stages onto the region IR so each backend has
one lowering surface; C-local schedule first, no speculative cross-backend
schedule descriptor. Slices:

1. **3.5a-1** — CPU-local region `Matmul` schedule (cache tiling + threaded
   work mapping including nested `parallel` axes); measure attention
   forward/training in isolation.
2. **3.5a-2** — region builders for legacy elementwise/reduce/matmul/write/copy
   groups, prologue/epilogue expressions, multi-output/`keep`; no switch.
3. **3.5b** — route composed groups through the region lowering under A/B.
4. **3.5c** — delete the `Kernel` lowering and legacy backend protocol/session
   surface; one lowering/runner remains. **Implemented 2026-12-19**: deleted
   `mu/kernel_ir.py`, `mu/backends/c/lower.py`, `group.py`, `plan.py`, and
   `tune.py`; `Region`/`region_groups` and `CompiledRegion` are the only
   lowering and runner surface; named-workload numbers unchanged from 3.5b
   (see `performance.md`).

**Gate:** numeric parity (bit-identical for order-preserving schedules; tight
rtol/atol vs the float64/interpreter oracle for named order-changing
variants), unchanged or better named-workload numbers and compiled coverage,
and one backend lowering entry. No Metal code in 3.5.

### Trace & interpretability Layer 1 (implemented 2026-12-22)

The contract is [the trace & interpretability contract](trace-interpretability.md).
After 3.5c and before Metal, Layer 1 adds `mu/trace.py` (`trace()`,
`TraceContext`, monitors, interventions), `Tensor.tap()` and
`Tensor.stop_grad()`, `Op.STOP_GRAD`, trace-aware realization/backward wiring
through `keep` and `extra_roots`, and standard tap names in `mu/nn/`. Inactive
taps add no graph nodes, groups, launches, or buffers; tapping an internal
fused-region node de-fuses only that region, while boundary taps stay boundaries.
`CompiledStep` explicitly refuses an active trace in v1, and full multi-output
monitor fusion and `CompiledStep` trace replay are deferred. `mu_interp/`
analysis tooling stays outside core.

**Gate:** differential capture/monitor/intervention tests against the
interpreter oracle, selective de-fusion and boundary-fusion coverage,
`stop_grad` and matcher-opacity tests, `CompiledStep` refusal, full suite + lint
+ mypy green, and a measured inactive-`.tap()` timing check on `tiny-lm` recorded
in [Performance](performance.md).

### Metal second-backend spike (approved 2026-12-18)

After 3.5c and trace Layer 1, before Stage 4, a thin static-shape Apple Silicon
Metal lowering on the Region IR (at least elementwise + matmul + one fused
region) proves the IR lowers twice and forces `Buffer`/memory-space/
`Program.replay` abstractions to face async command buffers before Stage 4.
Step 1a (generic float32 elementwise/reduction/matmul/PAD/copy + fused
LayerNorm forward over shared Metal buffers) is implemented on the Region IR;
Attention forward, trace parity/Program replay (1b), and multi-output
backward/benchmarks (1c) follow.

### Stage 4: symbolic and dynamic shapes

**Goal:** incremental decode without recompiling per step, designed across CPU
and Metal (so async buffers/command buffers are not retrofitted).

Stage 4 is split into two contracts/gates:

- **Stage 4a — symbolic shapes, persistent state, and KV-cache decode (CPU and
  Metal):** [the Stage 4a contract](stage4-symbolic-kv-contract.md).
  Support symbolic outer dimensions through the Region IR and kernel cache key,
  add in-place persistent state (`Op.SLICE_WRITE`/pinned state slots), and carry
  a standard KV cache with an appending sequence dimension across CPU and Metal.

  **Acceptance:** cached decode matches recompute within the recorded oracle
  tolerance; the kernel cache does not grow per decode step.

  **Gate:** decode launches and compile count per generated token on a named
  generation workload.
- **Stage 4b — open-weight dense LLM stack (separate contract, after 4a):**
  `GATHER`/`SCATTER_ADD`, RMSNorm/RoPE/SwiGLU/GQA, `fp16`/`bf16`, quantization,
  `safetensors` loader, `QuantizedKVCache`, and manual model benchmarks.

## Triggers

Stage order is fixed, but each stage matters when a workload pulls it:

| Trigger | Stage or change |
|---|---|
| An op or kind the session planner cannot model | Stage 0: degrade per group, never abandon the step |
| Vocab `N * V` one-hot memory dominates | gather / scatter-add kind |
| Attention score memory dominates at long sequence | Stage 3 |
| bf16 or mixed precision is requested | cast kind, explicit dtype promotion |
| KV-cache decode becomes a named workload | Stage 4a (symbolic shapes + KV cache) |
| Second backend (Apple Silicon Metal approved 2026-12-18) | prove the IR lowers twice: thin static-shape Metal spike after 3.5c and trace Layer 1, before Stage 4 |
| Need to inspect or intervene on intermediate activations | trace & interpretability Layer 1 (`docs/trace-interpretability.md`) |
| Dozens of distinct structural gaps appear | revisit the granularity of the IR |

## Non-goals

- Rewriting `Tensor`, `Stitch`, `Scheduler`, or the interpreter.
- Adopting another project's exact op taxonomy; the target is the smallest IR
  that lowers every current kind.
- Speculative second-backend scaffolding before a second lowering exists.
- Adding elementwise ops outside the existing new-op gate.
- Claiming a latency or memory result without a number on a named workload.

## Verification

Every stage keeps the same contract:

- differential tests against NumPy and against the interpreter oracle;
- interpreter-group counts recorded per workload;
- `uv run pytest -q`, `uv run ruff check .`, `uv run ruff format --check .`,
  and `uv run mypy` green;
- no new runtime dependencies, no unrelated refactors.

## References

- [Architecture](architecture.md): layers, the graph, the device seam.
- [Performance](performance.md): workloads, compilation coverage, recorded
  numbers.
- [Limitations](limitations.md): scope and current gaps.
