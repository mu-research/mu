# Fused-region IR contract

Status: **Stages 3A/3B implemented and 3C thresholds measured (2026-12-18).**
CPU region IR, C lowering, fused LayerNorm and attention builders, the
scheduler matchers, route, and policy are in place (both attention and
LayerNorm run through the region route); the composed path remains the
fallback. The CPU region schedule threads a top-level `parallel` axis on macOS
(GCD), composed elementwise/reduction groups are threaded too, and the
Matmul stage uses 4-wide j-block accumulators with hoisted base indices; the
C-local tiled matmul schedule is used for scratchpad fused stages and the
tile-buffer schedule for global composed stages. Stage 3.5c deleted the legacy
`Kernel` lowering: `Region` is the only execution IR for composed and fused
groups. Capture/replay records region calls and their view copies and replays
them through `CompiledRegion.run_into`. Stage 3B is wired: the attention backward
region (`attention_backward_region`: dq/dk/dv from q/k/v/dout and the forward
output, tiled softmax recompute, no S x S scratch, `n_outputs=3`) is selected by
the autograd seam, routed through a multi-output runner, and matches composed
gradients and gradcheck; multi-output region capture is refused
(`UnsupportedKernel`) for now, so `CompiledStep` stays composed. Stage 3C set
the thresholds from the measured crossover on the threaded composed path, and
Stage 3.5a-1's C-local tiled Matmul schedule + flattened parallel task mapping
(bit-identical tuned vs generic) moved the attention crossover to the tile
minimum: attention `seq >= 32` (tile-divisible sizes; region wins time and
memory at S=32-2048 measured: 1.23-2.12x forward, 1.42-3.75x training) and
LayerNorm `cols >= 128 and rows * cols >= 131072` (region wins 1.06-1.80x).
Training peak live is 6.0x/11.6x/22.8x/34.0x/45.2x below composed at
S=256/512/1024/1536/2048 (see
[Performance](performance.md#stage-3c-thresholds-and-cleanup-2026-12-18) and
[Performance](performance.md#stage-35a-1-cpu-local-region-matmul-schedule-2026-12-18)).
The S=4096 composed baseline still needs a host with >29 GiB memory; no
S=4096 number is claimed yet. No GPU work has started. This page is the public
contract for the lowering layer that [the roadmap](lowering-ir.md) calls
Stage 3. It follows [the contract template](design-contract-template.md).

## Problem

Attention materializes an `S x S` score and probability tensor per batch item
and head, because each stage is its own kernel. Measured on `(B, H, S, D) =
(8, 8, S, 64)`:

| Graph | live S×S buffers | peak @S=1024 | predicted @S=4096 |
|---|---|---|---|
| forward | 2.05 | 528 MiB | 8.22 GiB |
| forward + backward | 7.31 | 1.84 GiB | 29.27 GiB |

Before Stage 3, the `Kernel` held one stage (fused, reduce, matmul, or write)
and the scheduler never mixed matmul and reduction, so
`matmul -> softmax -> matmul` could not be expressed at all. This is a
capability ceiling, not just a cost.

## Decision

Add a **general fused-region IR**: loops, index expressions, loads and stores,
reductions, matmul stages, tile and thread axes, and intermediates. It is a
lowering layer, not a typed stage per pattern.

The IR is target-neutral but GPU-ready in shape: loop axes carry serial or
parallel annotations (and tile factors), and buffers carry an address space
(`global` or `scratchpad`). Nothing CPU-specific is baked in. The CPU backend
maps global buffers to pointers, scratchpad buffers to local arrays, and
parallel axes to GCD threads on macOS (serial elsewhere); tile factors remain
declarative. A GPU backend maps the same annotations to grid/threadgroup/
simdgroup and shared memory. Numeric policy is explicit too: the region stage's `acc_dtype` and the
region descriptor's `dtype`, `acc_dtype`, and `stat_dtype` select storage,
accumulation, and softmax-stat dtypes, so a backend never inherits a hardcoded
accumulator (for example `double`, which Metal does not have).

- Attention and fused LayerNorm are the first two
  **region builders**; there is no typed `Attention` stage. LayerNorm lands
  first as the cheaper validation, so generality is proven rather than
  declared.
- The existing composed stages were folded onto the region IR in 3.5 (measured
  in [Performance](performance.md)); no separate `Kernel` IR remains.
- The composed attention path stays as the correctness oracle and the fallback
  for unsupported patterns; the fused path is selected by the policy seam.
- Selection goes through one predicate, `should_fuse_region(desc, backend)`,
  applied by the scheduler for forward candidates and by the autograd backward
  seam with the active backend. Structural matching in `mu/region_match.py`
  is backend-neutral; there is no `if S > N` scattered through the matcher,
  scheduler, route, or emitter.

### IR node set

The region IR is deliberately small and target-neutral:

| Node | Fields | Notes |
|---|---|---|
| `Region` | ordered loop nest and statements | no attention- or pattern-specific fields |
| `Loop(axis)` | extent, kind (`serial` / `parallel` / `reduction`), tile factor | tile-first: tiling is a loop property, not an emitter constant |
| `Buffer` | dtype, shape, strides, offset, space (`global` / `scratchpad`) | scratchpad is region-scoped; registers stay implicit temps |
| `IndexExpr` | affine sum of `axis * stride` plus offset | zero stride expresses broadcast; no backend addresses |
| `Load`, `Store` | buffer, index expression, value | the only memory operations |
| `Elem` | op, args, dtype | the elementwise ops `stitch.Op` already defines |
| `Reduce` | kind (`sum` / `max`), axes, `acc_dtype` | accumulator dtype is explicit, never inherited |
| `Matmul` | `m, n, k`, operand refs, `acc_dtype` | kept a composite until scheduling; lowered by a schedule, not expanded into scalar ops in the IR |

`MaskSpec` and the attention descriptor feed **builders**; they never appear as
IR nodes. The CPU backend lowers `scratchpad` buffers to local arrays and
`parallel` axes to GCD threads on macOS; tile factors are declarative and a GPU
backend maps `parallel`/`tile` to threadgroups and `scratchpad` to shared
memory. No thread, pointer, or hardware intrinsic types appear in the IR.

## Backward seam (3B)

Status: implemented 2026-12-18; gradients match composed and gradcheck, and
training peak/time are recorded in [Performance](performance.md#wired-attention-backward-region-stage-3b-2026-12-18).

**Goal.** When a forward attention chain runs as a region, replace the per-op
VJPs of that chain with one fused backward region (`attention_backward_region`)
computing `dq`, `dk`, `dv` without materializing an S×S tensor.

**Seam.** `grad_expressions` keeps building VJP graphs as today. When the
backward walk reaches the terminal of a matched forward attention region, the
chain's ordinary VJPs are skipped and one fused backward is attached instead:
inputs are the boundary nodes (`q`, `k`, `v`, optional additive mask, the
forward output), plus the incoming gradient `dO`; outputs are gradients for
`q`, `k`, `v` that accumulate into the normal `grads` map. The semantic
`Op`/`FAMILY` vocabulary and the forward graph do not change, and there is no
typed `Attention` stage — the backward region is a seam in autograd, not a new
op taxonomy.

**Fallbacks.** Compose the ordinary VJP graph when the mask requires grad, the
dtype is not float32, `seq` is not tile-divisible, the forward chain was not
selected as a region, or the policy rejects. A fused backward is never swapped
in at runtime after selection.

**Runtime.** The backward region has three outputs (`dq`, `dk`, `dv`):
`Region.n_outputs` (default 1; backward sets 3) makes `compile_region` return a
multi-output runner that allocates every output and passes outputs then inputs
in the emitter's buffer order. The scheduler groups the marker output nodes of
one call; a graph that needs only a subset of the outputs (for example a
restricted `targets` list) still runs the kernel and stores the present ones.
Session kind is `region`, and `CompiledStep` remains on the composed path
because multi-output region capture is refused with `UnsupportedKernel` for
now; forward region capture/replay is unchanged.

**Numeric contract.** Standard softmax VJP using the saved forward output `O`
and `dO`; `D_i = dot(dO_i, O_i)` replaces the full-key row sum. No S×S
scratch; scratch is Br×Bc tiles plus per-row stats. Tolerances are recorded
for long sequences; short sequences match the analytic reference and
composed autograd within the tested tolerance.

**Gates.** Gradients match the composed attention backward and gradcheck;
training peak live bytes and step time are measured at S=256/512/1024/1536/2048
against the composed path (peak live 6.0-45.2x lower; training time first wins
at S=2048, 1.39x); the S=4096 composed baseline still needs a larger host;
`zero` interpreter fallback where it was zero; unsupported patterns stay on the
composed path.

## Evidence


From [Performance](performance.md#stage-30-attention-baseline-and-fused-probe),
all measured on the development host:

- Composed peak is `k·B·H·S²·4 + c` with `k = 2.05` forward and `7.31`
  training, linear in `B·H` and quadratic in `S`.
- A bench-only fused kernel matches the composed core to 1.2e-7, is 1.44-1.61x
  faster threaded at S=256-1024, and uses 2x/4x/8x less memory.
- Serial, the same fused kernel is 1.5-1.8x slower. Blocking query rows by
  1-64 changes time by under 7%, so the deficit is compute efficiency, not k/v
  traffic.
- The composed softmax tail is 28-49% of composed time and runs in serial
  elementwise/reduction kernels, because mu threads matmul only.

## Assumptions and falsifiers

- Assumption: the attention core is recognizable as one single-consumer chain
  from `QK` through softmax to `PV`.
  Falsified by: a shared score tensor, a different normalization, or a branch
  that must be materialized.
- Assumption: a tiled fused kernel removes the S×S term for every supported
  layout and mask.
  Falsified by: a measured peak that still grows as `S²`, or a required
  materialized intermediate in the supported matrix.
- Assumption: the fused backward can recompute probabilities from per-row
  statistics without exceeding the composed memory.
  Falsified by: saved state growing with `S²`, or a training peak at or above
  the composed path.
- Assumption: the composed path stays reachable and correct for every
  unsupported input.
  Falsified by: an unsupported mask or layout failing instead of falling back.
- Assumption: the CPU result generalizes to a GPU backend.
  Falsified by: a GPU measurement where fused does not win; the CPU numbers are
  not used as a GPU claim.

## Invariants

- The semantic graph (`Op`, `FAMILY`, `Stitch`, `Scheduler`) and public
  `Tensor` semantics do not change.
- Shape, broadcast, stride, and dtype logic stays in `dim`, `dtype`, `storage`,
  and `ShapeInference`; the descriptor reuses them.
- One bind order, one cache identity, one dispatch path remain single-sourced.
- The composed path remains the oracle and fallback; unsupported attention
  graphs never fail silently.
- No new dependencies, no GPU work, no dynamic shapes in Stage 3.
- A fused kernel is a schedule of the region IR, not a second IR.

## Single sources of truth

- **Region legality**: structural matchers return backend-neutral candidates
  with descriptors; they do not apply cost policy. Route and planner consume
  already-selected candidates.
- **Fusion policy**: one `should_fuse_region(desc, backend)` called by the
  scheduler and backward region seam with the active backend; no duplicated
  thresholds.
- **Mask semantics**: one `MaskSpec` normalizer (`none`, `additive`, `causal`);
  `Tensor.softmax` stays the composed definition.
- **Numeric policy**: the descriptor carries storage, accumulation, and
  softmax-stat dtypes; the emitter does not guess.
- **Lowering**: one region entry inside the existing `lower()`; no per-pattern
  emitter entry point.

## Deletion rule

- Do not delete the composed attention path, even after a fused backward lands;
  it is the oracle and fallback.
- Delete temporary routes, caches, or session kinds in the same change that
  makes the unified path pass the A/B checks.
- Do not add a typed macro stage when a region builder can express the pattern.
- A region lowerer that only fits attention is a special case with extra steps;
  it must also lower fused LayerNorm, or it is deleted.

## Metric and proof

Stage 3.0 records the baseline and fixes the contracts; it changes no behavior.

- Region spec, descriptor, legality predicate, and policy are tested.
- `stage3-lm-train` is defined before any number is claimed.
- The suite stays green.

Stages 3A and 3B are gated as recorded in
[the roadmap](lowering-ir.md#stage-3-general-fused-region-ir-with-a-composed-fallback):
peak live below the composed path at `S=1024` and `S=4096` with no S×S
intermediate, launches down, short sequences not regressed, and a fused
backward that matches the composed reference and gradcheck.

## Stages

1. **3.0** — baseline, region spec, descriptor, legality, policy, benchmark
   definition. Done (2026-12-04).
2. **3A** — region IR plus one lowering path; attention and fused LayerNorm as
   builders; forward only. Partially implemented (2026-12-17): IR, C lowering,
   both builders, matcher/route/policy; time not yet competitive, capture/replay
   pending.
3. **3B** — fused backward through the same IR; required for completion.
   Implemented (2026-12-18): builder, multi-output runner, autograd seam,
   composed fallbacks, differential/gradcheck tests, and measured training
   peak/time at S=256/512/1024.
4. **3C** — threshold from the measured crossover; cleanup. Done
   (2026-12-18): elementwise/reduction kernels threaded; attention threshold
   S=2048; LayerNorm thresholds cols>=128 and rows*cols>=131072; stale
   docstring/dead stub removed. S=4096 composed gate measurement still open
   (host memory).

## Non-goals

- Adding typed per-pattern stages; the composed stages were folded onto the one
  `Region` IR in Stage 3.5.
- A general compiler beyond the tested region scope.
- Bool/padding/window masks, cross-attention, GQA, dropout, RoPE, KV cache, or
  GPU.
- Dynamic or symbolic shapes (Stage 4).
- Removing the interpreter fallback.

## Accepted tradeoffs

- The region IR starts with two consumers and one backend. It is general by
  structure, not a full replacement.
- Two paths mean the composed path must stay tested and reachable; a silent
  fallback is a regression.
- Forward-only 3A does not reduce training memory; the training gate waits for
  3B.
- A short-sequence threshold is expected, because the fused kernel is
  compute-bound on CPU and its overhead does not amortize at small S.

## References

- [Lowering IR roadmap](lowering-ir.md)
- [Architecture](architecture.md)
- [Performance](performance.md)
- [Limitations](limitations.md)
