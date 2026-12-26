# Stage 4a Contract: Symbolic Shapes, Persistent State & Pluggable KV-Cache Decode (CPU & Metal)

Status: Accepted and implemented (Stage 4a-1), 2026-12-26. Base commit
`95076c5f01dc7292abf1ecb887799fb426830cb0` (`main`); evidence verified with
`uv run pytest -q` (`763 passed`); implementation gates pass (`785 passed`,
ruff/format/mypy clean).
Roadmap position: `Metal Spike (1a-1c)` -> **Stage 4a (this contract)** ->
`Stage 4b (open-weight dense LLM stack, separate contract)` ->
`Step 2 (Metal 4 TensorOps)` / `Stage 5 (sparse & modular ops)`.

## Problem

After Metal Steps 1a-1c (`95076c5`), `mu` lowers its unified `Region` IR to
both `"c"` and `"metal"` with concrete static shapes. Autoregressive LLM
inference exposes two structural bottlenecks that static-shape execution cannot
solve cleanly:

1. **Per-token recompilation and full recompute.** Every decode step advances
   `pos -> pos + 1` with active KV length `L_kv = pos + 1`, alternating prefill
   (`T = prompt_len`) and decode (`T = 1`). Concrete-shape gates force either
   full-prompt recomputation or a new compiled program/artifact for every
   sequence length: `mu/region_groups.py` rejects symbolic shapes in `_cshape`,
   `mu/region_ir.py` requires concrete ints for extents/shapes/strides/offsets,
   `mu/executor/fingerprint.py` hashes concrete shapes, `mu/executor/slots.py`
   sizes slots from concrete `n.shape`, and `mu/backends/metal/` emits every
   loop bound/stride as a literal.
2. **No backend-neutral persistent state primitive.** Updating a preallocated
   KV buffer in place across `Program.replay()` calls requires an explicit
   write op (`Op.SLICE_WRITE`), pinned state-slot semantics in `SlotPlan`
   (excluded from scratch workspace and liveness reuse), and Metal barriers
   around state reads/writes in a single command buffer.

Extending `mu/dim.py` (not adding a parallel symbolic module), carrying
symbolic extents/strides through the one `Region` IR, and adding a minimal
pluggable `KVCache` protocol in `mu/nn/kv_cache.py` solves incremental decode
on CPU and Metal while leaving room for `QuantizedKVCache` (Stage 4b) and
other caches outside core `mu`.

## Evidence

Verified on `main` at `95076c5f01dc7292abf1ecb887799fb426830cb0` (2026-12-26):

| Field | Source | Value |
|---|---|---|
| Base commit | `git rev-parse HEAD` | `95076c5f01dc7292abf1ecb887799fb426830cb0` |
| Test baseline | `uv run pytest -q` | `763 passed` (12.58 s) |
| Dimension system | `mu/dim.py` | `Dim = int \| Var \| Expr` (line 138). `Var(name, lo=0, hi=None)` stores `lo`/`hi` and structural eq/hash (lines 19-53); `Expr` is minimal canonical tree (lines 86-135); `make_expr` folds constants, canonicalizes commutative args (lines 166-193); `resolve`/`resolve_shape` resolve by name without bound checks (lines 202-222); `prod` (233-237); `broadcast_shapes` (240-259). Missing: `free_vars`, `validate_env`, `min_value`, `max_value`, shared `render_dim`. |
| Concrete-shape gates | `mu/region_groups.py` | `_cshape` raises `UnsupportedKernel` on symbolic shapes (lines 131-153); `_cdim` (156-162); call sites at 238-239, 269-270, 309, 313, 372-373, 456-457, 477-478, 644, 665, 753, 872-873, 875. |
| Concrete-shape gates | `mu/region_ir.py` | `_positive`/`_non_negative` validate concrete ints (103-110); `Axis.extent` positive int, `tile` positive int or None (123-147); `Buffer.shape`/`strides`/`offset` ints only (150-190); `Index` terms/offset ints (193-209); `Reduce` axes (279-318); `Matmul` `m/n/k` and strides positive/ints (328-388); `Region` has no `sym_params` (394-435). |
| Concrete-shape gates | `mu/storage.py`, `mu/tensor/core.py` | `View` already accepts `Dim` dims/strides/offset via `_check_dim` (28-30, 306-338); `narrow_view` requires int `dim/start/length` (392-396), rejects symbolic size (401-403); `materialize` resolves with bindings (411-425); `concrete` (428-432). `Tensor.zeros(*shape, dtype=None, requires_grad=False)` has no backend arg (184-188), `_full` builds CPU data/list (212+); `Tensor.narrow` requires ints and rejects symbolic sizes (519-545). |
| Concrete-shape gates | `mu/executor/fingerprint.py` | `_fingerprint_group` computes `tuple(concrete(n.shape))` (line 44) and `concrete` on external shape/strides/offset (lines 63-69); returns `None` on unresolved symbolic shape (74-75), making symbolic groups unreplayable. |
| Concrete-shape gates | `mu/executor/slots.py` | `SlotSpec` (29-33); `SlotPlan` has no state/workspace distinction (36-85); `SlotPlan.key` hashes `tuple(n.shape)` and slot `nbytes` (48-59); `_nbytes` multiplies concrete `node.shape` (129-133); `assign_slots` (136-243); `assign_from_calls` (246-314). |
| Concrete-shape gates | `mu/executor/program.py` | `Program.replay(bindings)` has no trace guard and no `sym_env` (57-67); `Program.value` returns the runner's raw `Buffer` for the slot (69-74); `__slots__` includes `calls/plan/input_slots/output_slots/key/runner` (33-40). |
| Runtime & counters | `mu/executor/interpreter.py`, `mu/executor/session.py`, `mu/backends/c/runtime.py`, `mu/backends/metal/` | `Executor.stats` exact 5 keys `launches/c_launches/bytes_read/bytes_written/allocs` (111-118); extra attrs `metal_launches`, `metal_fallbacks`, `staging_copies`, `host_to_metal_copies`, `interp_nodes` (125-129); `Executor.capture` records calls, builds `assign_from_calls`, calls `backend.create_program` (198-232). `CompileSession` compiles batches (21-63). `CompiledRegion` allocates outputs per `run` (114-128), has `run_into` (130-150), `compile_region` (160-165); `CProgramRunner` lazily allocates workspace bytearrays per slot on first replay (168-197). `CpuCompiler` compiles/loads cached libraries and bundles (47-188; `compile_source` 80-105, `bundle_and_load` 161-188); no `compile_count`. `MetalBackend` has `cmd_buffer_commits` (26), `_get_pipeline` caches `(source, function)` (130-138), `compile_region` (140-147), `alloc_buffer`/pool (159-211), `create_program` (213-215), no `compile_count`. `CompiledMetalRegion` allocates outputs per `run` (120-127), has `run_into` (129-149), `host_to_metal_copies`/`staging_copies` (59-60), increments `backend.cmd_buffer_commits` once per dispatch (116); `MetalProgram` single-command-buffer replay (152-256; workspace allocated in `_ensure_workspace` 167-180, promotions `_promoted_binding` 182-192, replay/barrier flags 194-242, `cmd_buffer_commits` property 163-165, `value` 244-256). |
| Symbolic lowering today | `mu/backends/c/region.py`, `mu/backends/metal/lower.py`, `mu/backends/metal/runtime.mm` | C emitter renders concrete loop bounds/strides/thread work from ints (`region.py:845,879,1014-1015,1075-1124,1280-1281`); `_index_expr` renders int strides/offset (63-91). Metal `MetalKernelSpec` stores concrete `work_items/groups/threads_per_threadgroup` (473-482); `lower_region` emits `int(extent)`, `int(ax.extent)`, `st.m/n/k` literals and signature has only region buffers + `mu_tid` (493-584); `_index_expr` int strides/offset (98-108). Runtime `run_pipeline`/`run_sequence` accept concrete groups/threads and buffer/offset lists only (runtime.mm:309-423, 444-620). |
| Reduction / Metal accumulation | `mu/region_groups.py`, `mu/backends/metal/__init__.py`, `mu/backends/metal/lower.py` | Composed float reductions hard-code `acc_dtype = float64` (`region_groups.py:598`); math reductions `matmul` uses `MU_ACC=double` opt-in only (827-831). Metal rejects any descriptor `acc_dtype != float32` (`metal/__init__.py:79-83,107-111`), any `Reduce`/`Matmul` `acc_dtype != float32` (`metal/lower.py:362-366,389-391`), and float64 output/scratch (443-451). There is **no** compensated float32 accumulation path at `95076c5`; composed float reductions currently fall back explicitly to the interpreter (documented/tested at `tests/test_metal_spike.py:233-250`). |
| Attention / LM call sites | `mu/nn/attention.py`, `mu/nn/block.py`, `mu/nn/positional.py`, `mu/nn/lm.py` | `MultiHeadAttention.__init__` (19-33); `forward(x, mask=None, *, prefix="attn")` (35-78), mask broadcast docs (44-46), no `cache`/`pos`. `TransformerBlock.forward(x, mask=None, *, prefix="block")` (25-44), no cache/pos. `PositionalEncoding.forward(x)` slices `self.table.narrow(0, 0, s)` (32-47). `TransformerLM.__init__` (`max_seq`, `_masks` at 20-44); `forward(ids)` checks `s > max_seq` (46-63), `_mask(s)` caches concrete `(s,s)` causal mask (65-69). `mu/nn/__init__.py` exports modules (1-30), no kv_cache. |
| Fused region policy | `mu/regions.py`, `mu/region_match.py` | `should_fuse_region` requires descriptor/backend support, `single_consumer`/`keep`, thresholds (162-201); `ATTENTION_MIN_SEQ=32`, `ATTENTION_TILE=32` (149-155), `LAYERNORM_MIN_ELEMS=131072`, `LAYERNORM_MIN_COLS=128` (156-159); `seq % ATTENTION_TILE == 0` (201). |
| Architecture / trace | `tests/test_architecture.py`, `mu/trace.py`, `mu/tensor/compiled_step.py` | Layer edges in `LAYERS` (14-52): `executor` currently has no `trace` edge; `tensor` has no `backends` edge. `active_trace()` (trace.py:25-27); `CompiledStep` refuses active trace (`compiled_step.py:37-41`, construction 55, step 74, capture 95) and returns `float` loss (160-211). |
| Stage 4a pre-implementation checks | `mu/backends/metal/lower.py`, `mu/storage.py`, `mu/tensor/core.py`, `mu/backends/metal/runtime.py` | Verified on `95076c5`: `Embedding` with int32 ids `(2,1)` compiles as one Metal `EQ`+`MATMUL` group with `interp_nodes == 0`, `metal_fallbacks == 0` (`metal/lower.py:51-74,326-342`); `Tensor.expand`/`storage.expand_view` compare dimensions structurally (`old == n` or `is_one(o)`) and accept `Var`/`Expr` (`tensor/core.py:504-517`, `storage.py:373-389`), so `scores.softmax(dim=3)` builds on symbolic `(B,H,1,pos+1)`; `MetalProgram._promoted_binding` caches `(buffer, promoted)` per slot by buffer identity (`metal/runtime.py:182-192`), so stable CPU parameter buffers promote once across replays. |
| `tiny-lm` CPU baseline | `docs/performance.md` | Workload: batch 4, seq 32, d_model 32, 4 heads, d_ff 64, 2 blocks, vocab 64, cross-entropy, 10 SGD steps (line 31). Latest public sample: warm `16.18 ms/step`, `45` forward launches, `114688 B` forward peak live, loss trace `4.1723 -> 3.8856` (lines 568-571). Trace-Layer-1 paired baseline: `17.79`/`17.81 ms/step`, `45` forward launches, `114688 B` peak live, same losses (lines 599-617). Compilation coverage: 252 scheduled/compiled groups, `0` interpreter nodes, 53/53 forward groups, warm training step ~0.017-0.019 s (lines 144-153). |
| `tiny-lm` Metal baseline | `docs/performance.md` | **Not yet recorded publicly at `95076c5`.** `docs/performance.md` records CPU baselines only through trace Layer 1 (line 620 end of file); there is no Metal section. Stage 4a's manual benchmark must add the Metal decode baseline to `docs/performance.md`; no Metal baseline is cited here as existing evidence. |

## Assumptions and falsifiers

| Assumption | Falsifier / trigger to revise |
|---|---|
| Preallocated fixed-capacity KV buffers `(B, H_kv, max_seq_len, D)` with runtime scalars (`sym_env`) avoid per-token reallocation/recompilation. | Memory waste at small `L_kv` with large `max_seq_len` dominates peak RSS; add paged/chunked allocation behind `KVCache` without changing core symbolic `Region` IR. |
| One compiled symbolic decode `Program` (`T = 1`, `L_kv = pos + 1`) replays across `pos = 0 .. max_seq_len - 1` with zero recompilations and one Metal command-buffer commit per token. | Shape-dependent specialization (e.g. reduction tiling across `L_kv` thresholds) causes unacceptable slowdown; add a finite explicit bucket table to `fingerprint.py` in a later slice (no bucketing in 4a-1). |
| De-fusing symbolic Attention/LayerNorm to compiled generic symbolic groups gives `compile_count == 1` and linear `(B, H, 1, L_kv)` decode scores with no fused-tile divisibility conflict. | Generic decode attention becomes a measurable memory/latency bottleneck at long `L_kv`; proceed to Stage 4a-2 tail-predicated symbolic fused Attention. |
| Explicit capture/planner `allow_f32_reduction_accum` opt-in (enabled by `CompiledDecode` and Metal G1 tests when `not backend.supports_float64_accum`) makes static-shape LayerNorm reductions inside decode graphs compile on Metal within `rtol=1e-4, atol=1e-4` (G1) and `rtol=1e-3, atol=1e-3` (G3 Metal) of the float64/interpreter oracle. | Error exceeds tolerance or grows with `L_kv`, or a symbolic/static reduction in the decode graph still triggers interpreter fallback; add Kahan/compensated float32 accumulation or revisit the G3 workload/policy. |
| Un-fused CPU cached decode matches full recompute bit-for-bit when CPU symbolic generic reductions keep float64 accumulation (same policy as static CPU). | CPU reduction order differs between `T = 1`/`L_kv = pos + 1` and recompute `T`; record exact worst-case drift and tolerance and update G3 accordingly. |

## Invariants

1. **Static-shape and training paths unchanged.** Static kernels (`sym_params == ()`)
   keep identical signatures/source hash behavior, `Executor.stats` stays the exact
   5-key dict, default backend remains `"c"`, static training/`CompiledStep` behavior
   and trace refusal stay unchanged, and concrete `seq % 32 == 0` fused
   Attention/fused LayerNorm paths stay unchanged.
2. **Zero recompilation and zero steady-state allocation during decode.** After
   one decode `Program` is captured/warmed, decoding tokens `pos = 1..N` performs
   zero kernel compilations (`compile_count` delta 0), zero new workspace/runner
   buffers (`replay_allocs` delta 0 on steady-state replays), and (Metal) one
   `cmd_buffer_commits` delta per decode token.
3. **One dimension system and one `Region` IR.** All symbolic dimension logic
   lives in `mu/dim.py` (no `mu/sym.py`). Symbolic regions lower through the
   existing `mu/backends/c/` and `mu/backends/metal/` pipelines; no separate
   inference IR and no per-backend dimension algebra.
4. **Core stays cache-agnostic, Metal-free, and dependency-clean.** Core never
   imports `mu.nn` or `KVCache`; `mu/nn/` never imports `mu.backends.metal`;
   `mu/tensor` does not import `mu.backends` (allocation goes through a thin
   `mu/executor/` helper). The implementation adds only lower-layer edges in
   `tests/test_architecture.py` and `docs/architecture.md`: `executor -> trace`,
   `executor -> dtype`, `region_ir -> dim`, and `backends -> dim`.
5. **Pinned in-place state safety.** State buffers updated via `Op.SLICE_WRITE`
   are external pinned `state_slots` in `SlotPlan`: never allocated in scratch
   `_workspace`, never liveness-freed or reused for temporaries, never promoted
   or copied host-to-device when backend-owned. On Metal, a `SLICE_WRITE` marks its
   state slot dirty so any later read in the same command buffer emits
   `memoryBarrierWithScope:MTLBarrierScopeBuffers`.
6. **Honest numerics and explicit fallback.** No silent `acc_dtype=float64`
   rejection/downgrade on Metal: default eager/static float reductions keep
   today's `float64` accumulation (including `tests/test_metal_spike.py:233-250`);
   an explicit capture/planner flag `allow_f32_reduction_accum=True` (set by
   `CompiledDecode` and Metal G1 tests when `not
   backend.supports_float64_accum`) opts float reductions—static or symbolic—into
   `float32` accumulation, recorded in `Region.acc_dtype` and cache keys.
   Unsupported symbolic expressions, unbounded workspace dims, unsupported dtypes,
   and non-matching state backends fail loudly; an interpreter fallback is explicit
   and counted (`metal_fallbacks`/`interp_nodes`), and captured symbolic decode
   refuses interpreter groups rather than silently falling back.
7. **Trace and CI compatibility.** Active `TraceContext` is rejected loudly by
   `CompiledStep`, `Program.replay`, and `CompiledDecode` (construction and step);
   eager cached decode under `mu/trace.py` preserves all tap names/prefixes and
   capture parity on CPU and Metal; Metal tests stay gated behind `has_metal()` and
   `MU_REQUIRE_METAL=1`.

## Single sources of truth

| Concern | Single owner | Rule |
|---|---|---|
| Symbolic dimensions, bounds, validation | `mu/dim.py` | `Dim = int \| Var \| Expr`; `Var.lo`/`Var.hi`; `free_vars`, `validate_env`, `min_value`, `max_value`, shared `render_dim` expression rendering. No second symbolic module. |
| Symbolic `Region` descriptor | `mu/region_ir.py` | Exact symbolic fields, canonical `Region.sym_params: tuple[Var, ...]`, equality/hash/cache-key structure includes var names/bounds/expr structure. |
| Symbolic group/reduction builder | `mu/region_groups.py` | One builder path for concrete and symbolic groups; `_cshape` static-only gate removed/replaced by `Dim`/bounds helpers; one reduction `acc_dtype` rule using the explicit `allow_f32_reduction_accum` flag and `backend.supports_float64_accum` capability. |
| Symbolic view validation | `mu/storage.py` (`narrow_view`, `View`, `materialize`) | Single static + runtime bound validation for `narrow` start/length/size; no duplicate in `Tensor`/executor. |
| Symbolic cache key | `mu/executor/fingerprint.py` | Explicitly separate `("static", ...)` and `("symbolic", var_domain, expr_structure, ...)` keys; never hash runtime `int` shape values for symbolic groups; no bucketing in 4a-1. |
| Dynamic workspace and pinned state | `mu/executor/slots.py` (`SlotPlan`) | `state_slots: frozenset[int]`; symbolic scratch sizes via `max_value(numel) * itemsize`; state slots pinned/excluded from `_workspace` and liveness reuse; `assign_slots` and `assign_from_calls` both set state slots. |
| Runtime binding / resolved values | `mu/executor/program.py` (`Program`) | Validates `sym_env` once at `replay`, trace guard, state-slot binding/backend validation, resolved `Program.value(node)` shape/strides over max-capacity slot, `replay_allocs`. |
| Persistent allocation | `mu/executor/` thin allocator helper + `mu/executor/interpreter.py` | `Tensor.zeros(..., backend=...)` routes through executor helper -> `get_backend(backend).alloc_buffer`; `Executor.run_candidates`/`Executor.run`/`Program.replay` validate `SLICE_WRITE` state backend tag. |
| `SLICE_WRITE` semantics | `mu/stitch.py` (`Op`, `FAMILY`, `ShapeInference`) + `mu/region_groups.py` + executor/runners | One op definition, one region builder (existing write group), one in-place update path for interpreter/eager/Program. |
| Fused-region selection | `mu/regions.py` (`should_fuse_region`) | Stage 4a-1 rejects symbolic fused Attention/LayerNorm descriptors; static policy/thresholds unchanged. |
| KV cache interface | `mu/nn/kv_cache.py` (`KVCache`, `StandardKVCache`, `make_kv_cache`) | Single protocol consumed by `MultiHeadAttention`/`TransformerBlock`/`TransformerLM`; no Metal imports. |
| Decode capture facade | `mu/tensor/compiled_decode.py` (`CompiledDecode`) | Parallel to `CompiledStep`; builds symbolic `(B,1)` graph once, captures one `Program`, replays with `sym_env={"pos": cache.seq_len}`, advances cache once per successful step. |
| Counters | `CpuCompiler` / `MetalBackend` (`compile_count`), `Program` (`replay_allocs`), `Executor`/runner (`staging_copies`), `MetalBackend`/runner (`cmd_buffer_commits`) | One owner per counter, documented semantics below. |

## Design and seams

### 1. Symbolic dimensions in `mu/dim.py`

Keep the existing `Var(name, lo=0, hi=None)` API and `Expr` canonicalization;
replace all `min_val`/`max_val` wording with `lo`/`hi` and the helpers below.

- **Bounds helpers:**
  - `min_value(dim: Dim) -> int`: exact interval lower bound; `int -> itself`,
    `Var -> var.lo`.
  - `max_value(dim: Dim) -> int`: exact interval upper bound; raises
    `ValueError` if any referenced `Var.hi is None` or the op has no interval
    rule. Used for workspace/slot sizing, static view/slice validation, and
    static `SLICE_WRITE` validation.
  - Interval rules (computed recursively):
    - `add`: `[sum(min_i), sum(max_i)]`.
    - `sub` (`a + (-1 * b)` / expr form): via `mul` with constant `-1` then
      `add`.
    - `mul`: pairwise 4-corner product of operand intervals (`min/max` of
      `{min_a*min_b, min_a*max_b, max_a*min_b, max_a*max_b}`), applied over
      canonical n-ary args.
    - `floordiv`: requires `min_value(denominator) > 0` and
      `min_value(numerator) >= 0`; then `[min(a_lo//b_hi, ...4 corners),
      max(...4 corners)]` using floor division. Otherwise `max_value`/
      `min_value` raises `ValueError` (avoid C truncation mismatch).
    - `mod`: requires concrete `denominator` int `> 0` and `min_value(a) >= 0`;
      interval `[0, min(max_value(a), b - 1)]` when `a` is bounded, else
      `[0, b - 1]`. Otherwise raises `ValueError`.
    - `min(...)`: `min = min(min_i)`, `max = min(max_i)`.
    - `max(...)`: `min = max(min_i)`, `max = max(max_i)`.
    - Any other op or unbounded var needed for `max_value`: raise `ValueError`.
- **Variable collection/validation/render:**
  - `free_vars(*dims_or_shapes: Dim | tuple[Dim, ...]) -> tuple[Var, ...]`:
    flatten shape tuples and expressions, deduplicate structurally, reject
    conflicting bounds for the same variable name in one call, return in
    deterministic sorted order by `(name, lo, hi)`.
  - `validate_env(vars: tuple[Var, ...], env: Mapping[str, int] | None) ->
    tuple[int, ...]`: requires every named var present, value is `int` (not
    `bool`), and `lo <= value <= hi` (when `hi is not None`); raises
    `ValueError` on missing/invalid/out-of-range values. Extra keys are ignored
    so one `sym_env` can be shared across artifacts with differing subsets.
  - `render_dim(dim: Dim, var_map: Mapping[str, str]) -> str`: one shared
    C/MSL expression renderer; `Var` maps to `var_map[name]`, constants fold,
    arithmetic renders with parentheses; C and Metal lowerings call this rather
    than duplicating expression rendering. C uses `int64_t` scalar expressions;
    Metal uses 32-bit `int` expressions and rejects resolved values outside
    signed 32-bit range before encoding.

### 2. Symbolic `Region` IR and runtime ABI

`mu/region_ir.py` stays the single execution IR:

- **Fields accepting `Dim` (`int | Var | Expr`):**
  - `Axis.extent` (outer `For` and reduction axes; validate `min_value(extent) >= 1`).
  - `Buffer.shape: tuple[Dim, ...]`, `Buffer.strides: tuple[Dim, ...]`,
    `Buffer.offset: Dim`.
  - `Index.terms: tuple[tuple[str, Dim], ...]`, `Index.offset: Dim`.
  - `Matmul.m`, `n`, `k`; `Matmul` `a_strides`/`b_strides`/`c_strides`
    (`tuple[Dim, Dim]`). Validate `min_value(m/n/k) >= 1`.
  - `Reduce` extents through its `Axis`s; `Store`/`Load` indices via `Index`.
  - `SLICE_WRITE` start/length appear through `Index.offset`/loop axes in its
    write region; no separate pattern-specific Region node is added.
- **Must stay concrete `int`:**
  - `Axis.tile` (positive int), ranks, dtypes, `Const.value`, and all
    `scratch` buffer shapes/strides/offsets (threadgroup memory size is static).
  - `Buffer.space == "scratchpad"` requires concrete int extent/stride/offset;
    `Region` rejects symbolic scratchpad layout at construction.
- **Canonical `sym_params` and identity:**
  - `Region` gains `sym_params: tuple[Var, ...]` computed once in
    `__post_init__` via `free_vars` over buffers, scratch (empty symbolic), and
    all statements. `sym_params == ()` for concrete regions; static kernels keep
    today's signatures.
  - `Region` equality/hash (and therefore lowering/cache keys) include
    `sym_params` and symbolic expressions structurally (variable names with
    bounds, expression tree). Runtime values never enter the key/source.
  - `Region.Buffer.numel` returns `Dim` (`prod(shape)`); runtime code uses
    `resolve(..., env)`; slot planning uses `max_value(...)`.
- **C codegen/runtime ABI:**
  - Static `Region` (`sym_params == ()`): generated source/signature/runtime
    call path unchanged.
  - Symbolic `Region`: generated C signature appends
    `const int64_t *sym_vals` after all buffer parameters, ordered by
    `region.sym_params`. Loop bounds, strides, offsets, dispatch/work counts are
    emitted via `render_dim` over `sym_vals[i]`; no concrete length literal
    appears in source, so source hash is identical across runtime lengths.
    `CompiledRegion` stores symbolic `out_shape`; `run(..., sym_env=...)` and
    `run_into(..., sym_env=...)` validate `sym_env` once via
    `validate_env(region.sym_params, sym_env)`, resolve `out_shape`, allocate
    exact resolved `prod(out_shape) * itemsize` bytes for `run` outputs (or
    validate caller `out_buffer` capacity/dtype for `run_into`). `sym_vals`
    array is passed as `int64_t[]` from the validated env order; arguments may
    be cached/filled per artifact to avoid per-replay parser work.
- **Metal codegen/runtime ABI:**
  - Static `Region`: unchanged MSL source/spec/signature/dispatch path.
  - Symbolic `Region`: MSL kernel signature appends
    `constant int *sym_vals [[buffer(k)]]` after region buffers (next buffer
    slot), populated at encode time via `setBytes:length:atIndex:` (or a small
    persistent Metal buffer); `int` values are validated to signed 32-bit range
    from `sym_env` before encode. MSL loop bounds/strides/offsets use
    `render_dim` over `sym_vals[i]`; source/pipeline key remains
    `(source, function)` independent of runtime lengths. `MetalKernelSpec`
    carries symbolic work-item structure (not concrete resolved extents) for
    `work_items`-derived dispatch; at launch `CompiledMetalRegion`/`MetalProgram`
    resolves work items from `sym_env` and computes groups/threads dynamically
    while threadgroup memory bytes and tile constants stay static. Extend
    `run_pipeline`/`run_sequence` in `runtime.mm` with the symbol-bytes binding
    and per-call resolved groups/threads (static calls keep existing path).
  - `CompiledMetalRegion.run(..., sym_env=...)` and
    `run_into(..., sym_env=...)` validate `sym_env` once, resolve `out_shape`
    and allocate exact resolved output bytes for `run`; `run_into` accepts
    max-capacity caller slots (>= resolved bytes) for workspace/state.
- **`SlotPlan` dynamic sizing and pinned state:**
  - `_nbytes(node)` and slot capacities for symbolic nodes use
    `max_value(prod(node.shape)) * dtype.itemsize`; unbounded/unsupported
    expressions raise `ValueError` loudly at plan/compile time.
  - `SlotPlan` gains `state_slots: frozenset[int]`; state slots appear in
    `slots`/`assignment` for stable slot ids (capacity = max-capacity bytes) but
    are excluded from runner `_workspace` allocation and liveness reuse.
    `assign_slots` and `assign_from_calls` both detect `SLICE_WRITE` state
    inputs, map the `SLICE_WRITE` output node to the same state slot, never
    allocate/reuse it for temporaries, and mark state slots retained/pinned.
  - `SlotPlan.key` uses symbolic structural shape/expr keys and max-capacity
    bytes; same key across runtime `pos` values (no runtime ints).

### 3. Dynamic views, positional encoding, and masks

- **`Tensor.narrow(dim, start, length)` and `storage.narrow_view`:**
  - Accept `Dim` for `start` and `length`; `dim` stays concrete int in range.
  - Static validation via `mu/dim.py`:
    `min_value(start) >= 0`, `min_value(length) >= 1`,
    `max_value(start + length) <= max_value(shape[dim])`; violations raise
    `ValueError` (includes unbounded shape dims when max cannot be proven, e.g.
    `narrow_view` on unbounded `Var("B")` still rejects).
  - Runtime validation whenever symbolic view is resolved (executor
    `_execute_view`, `storage.materialize`, region/Program binding): resolve
    `start`, `length`, and parent `shape[dim]` with the active `sym_env`;
    require `0 <= start`, `length >= 1`, `start + length <= parent_size`; raise
    `ValueError` before any kernel launch.
  - `Op.NARROW` arg remains `(dim, start, length)` with `Dim` start/length;
    `View` already stores symbolic shape/strides/offset
    (`offset = off + start * strides[dim]`). Existing static `narrow` forward
    and grad behavior/tests remain; symbolic narrow backward is not added in
    Stage 4a-1 (inference-only; attempting backward raises loudly).
  - `Tensor.expand`/`storage.expand_view` already compare dimensions
    structurally (`old == new` or `is_one(old)`) and accept `Dim`; keep that
    rule for symbolic `(B,H,1,pos+1)` so `_expand_reduced`/`softmax` broadcast a
    reduced `(B,H,1)` and `(B,H,1,1)` back to `(B,H,1,pos+1)` with zero stride
    on the expanded symbolic axis. Add direct symbolic softmax/expand
    differential coverage.
- **`PositionalEncoding.forward(x, pos: Dim = 0)`:**
  - Validate rank/dtype as today; slice positions with
    `self.table.narrow(0, pos, s)`; remove/concretize the old direct
    `s > max_seq` comparison for symbolic `s` so `narrow` bounds enforce the
    limit.
- **Mask policy (`TransformerLM`/`MultiHeadAttention`):**
  - `T == 1` (decode, including symbolic `pos`): `mask = None`; all cached
    positions `0..pos` are valid and attention scores broadcast over keys.
  - Concrete `T > 1, pos == 0`: existing cached `(T, T)` causal mask
    (`j <= i`), preserving `_mask(s)` cache behavior.
  - Concrete `T > 1, pos > 0` (chunked prefill/cache continuation): construct
    additive causal mask of shape `(T, pos + T)` with `0` where
    `j <= pos + i` else `-inf`; cache by concrete `(T, pos)` (or `(T, pos+T)`)
    without changing existing `(T,T)` cache.
  - Any `T > 1` with symbolic `T` or symbolic `pos` (mask shape not concrete):
    reject loudly with `ValueError` in Stage 4a-1. Symbolic decode is `T = 1`
    only; symbolic chunked prefill is deferred.
- **Model threading:**
  - `TransformerLM.forward(ids, *, cache: KVCache | None = None, pos: int | Dim | None = None)`:
    compute `start_pos = cache.seq_len if (pos is None and cache is not None)
    else (0 if pos is None else pos)`. Pass `cache=cache, layer_idx=i, pos=start_pos`
    to each `TransformerBlock`/`MultiHeadAttention`; pass `pos` to
    `PositionalEncoding`. If `cache is not None` and `T`/`start_pos` are
    concrete ints, call `cache.advance(T)` exactly once after all layers;
    if `start_pos` is symbolic (decode graph built by `CompiledDecode`), do
    **not** call `advance` at graph-build time—the caller (`CompiledDecode`)
    advances once per successful replay. With `cache is None`, masks, outputs,
    and `.tap()` names are unchanged.
  - `TransformerBlock.forward(x, mask=None, *, prefix="block", cache=None,
    layer_idx=None, pos=None)` and `MultiHeadAttention.forward(x, mask=None,
    *, prefix="attn", cache=None, layer_idx=None, pos=None)`: without cache
    behavior/taps unchanged. With cache, attention projects q/k/v as today,
    calls `cache.update(layer_idx, k_heads, v_heads, pos=pos)` to get active
    `K,V` views of shape `(B,H_kv,active_len,Dh)`, uses those for
    scores/softmax/out, and preserves tap names `{prefix}.scores`, `.probs`,
    `.out` (and block taps). Cache use requires `layer_idx` int and
    `cache is not None`; `pos` defaults to `cache.seq_len`.

### 4. Persistent state op: `Op.SLICE_WRITE`

- **Op definition and API:**
  - Add `Op.SLICE_WRITE = "slice_write"` to `mu/stitch.py`; add
    `FAMILY[Op.SLICE_WRITE] = "write"` alongside `Op.PAD`; add
    `ShapeInference` rule: output shape/dtype = `dst.shape`/`dst.dtype`.
  - Exposed as `Tensor.slice_write(self, src: Tensor, dim: int, start: Dim) ->
    Tensor` (or equivalent documented method) building
    `Node(op=Op.SLICE_WRITE, inputs=[dst.node, src.node], shape=dst.shape,
    dtype=dst.dtype, arg=(dim, start), requires_grad=False)`.
- **Validation / restrictions:**
  - `dst` must be an `Op.INPUT` leaf Tensor (`dst.node.op is Op.INPUT`)
    with `requires_grad is False`, contiguous (`strides ==
    strides_for_shape(shape)`), offset 0, and a buffer sized for its shape;
    `src` and `dst` same dtype and rank, `src.shape[i] == dst.shape[i]` for all
    `i != dim`; `dim` int in range; `0 <= start` and
    `start + src.shape[dim] <= dst.shape[dim]` checked statically via
    `min_value`/`max_value` when possible and at runtime via `sym_env`.
  - Inference-only: if `dst.requires_grad` or `src.requires_grad` is `True`,
    raise `RuntimeError` (callers including tests use `inference_mode()`/
    `no_grad()`; `CompiledDecode` builds under `inference_mode()`).
  - Graph validation (eager `Executor.run`/`run_candidates`, `Executor.capture`,
    region builder): `dst` has exactly one writer (`SLICE_WRITE`) in the graph;
    no other consumer reads the pre-write `dst` node directly in the same graph
    (downstream reads must consume the `SLICE_WRITE` output or views over it);
    reject violations with `ValueError`.
  - Backend validation: `dst`'s Buffer backend tag must match execution
    backend (`"c"`/`"interp"` accept CPU/`"c"` tag; `"metal"` requires
    `"metal"` tag); mismatch raises `ValueError` before running (no silent
    CPU-backed state on Metal).
- **Execution semantics:**
  - **Eager/interpreter:** writes only `src.numel` elements into `dst`'s
    backing `Buffer` at resolved `(dim, start)` (strided dst layout); does not
    allocate a full copy; returns a `Handle` over the same `dst` buffer with
    `dst.shape`/`dtype`. `SLICE_WRITE` output aliases `dst`; mutating `dst` is
    observable through both.
  - **Compiled eager:** write region `buffers=(out_dst_shape, src_input)`;
    execute via `run_into(dst_buffer, [src])` so no output allocation occurs;
    count launch/bytes but `stats["allocs"] += 0` for the aliased state output;
    output slot/handle aliases `dst` buffer.
  - **Captured `Program`:** `SlotPlan.state_slots` pins `dst`'s external slot;
    C/Metal runner writes directly into the bound external state buffer slot
    with zero full-cache copy; `Program.value` on the output/state slot
    resolves to the bound state buffer; liveness never frees/aliases it.
  - **Metal synchronization:** a `SLICE_WRITE` region marks its output state
    slot dirty; any subsequent kernel in the same command buffer reading that
    slot emits `memoryBarrierWithScope:MTLBarrierScopeBuffers` (extend
    `MetalProgram`'s dirty/read tracking; eager single-dispatch path remains
    barrier-safe).
- **Capture rollback:** `Executor.capture` snapshots every external state
  buffer's bytes before its capture execution run and restores them in a
  `finally` block after both success and failure. Capturing a graph containing
  `SLICE_WRITE` therefore never mutates persistent state; the first real
  mutation occurs on the first eager execution or `Program.replay` after
  capture.

### 5. `Program`, runners, counters, and `replay_allocs`

- **`Program` state/API:**
  - `Program` records `state_slots = plan.state_slots`, `sym_params` (canonical
    union sorted from all call artifacts' `region.sym_params`), and resolved
    layout metadata from the last successful replay.
  - `Program.replay(bindings, *, sym_env=None)`:
    1. If `mu.trace.active_trace() is not None`, raise `RuntimeError`
       ("Program.replay does not support trace contexts yet") before any work.
    2. Validate `sym_env` once via `validate_env(self.sym_params, sym_env)`.
    3. Require bindings for all `input_slots` values (including `state_slots`);
       missing raises `ValueError` as today; validate bound objects are Buffers
       and every state slot binding matches the runner backend tag
       (`ValueError` mismatch).
    4. Forward validated env/mapping and bindings to runner; runners allocate
       workspace only for non-state slots; state slots resolve directly from
       bindings.
    5. On success record last `sym_env` and bindings for `value` resolution;
       on failure leave cache advance metadata unchanged (caller does not
       advance `seq_len`).
  - `Program.value(node)`: after a successful replay, returns a
    Buffer-compatible value over the node's slot (workspace or bound state)
    sliced to the resolved runtime `prod(resolved_shape) * itemsize` bytes,
    and exposes resolved `shape` and `strides` (for view nodes, resolves
    shape/strides/offset over the base slot; `.to_list()`/`.data`/`.nbytes`/
    `.slice()`/`.copy_from()` remain supported). Static programs return
    unchanged concrete shapes/strides; before first replay raises `RuntimeError`
    as today.
  - **`replay_allocs`:** read-only monotonic cumulative counter exposed on
    `Program` (`program.replay_allocs`, delegating to `runner.replay_allocs`)
    counting every new Buffer/workspace/promotion allocation performed during
    `replay()` calls. First replay (warm-up) may allocate runner workspace and
    one-time promotions; steady-state replays after warm-up have delta `0`.
    State slots are never allocated by runner/replay.
- **Runners:**
  - `CProgramRunner.replay(bindings, *, sym_env=None)` stores last bindings;
    excludes state slots from workspace creation; fills/passes `sym_vals`;
    exposes `replay_allocs`, `staging_copies` (0 for CPU), `value(slot, dtype)`.
  - `MetalProgram.replay(bindings, *, sym_env=None)` excludes state slots from
    `_ensure_workspace`; requires state bindings Metal-backed (no promotion);
    resolves symbolic dispatch extents and passes `sym_vals` binding; keeps
    single-command-buffer `run_sequence` (one `cmd_buffer_commits` per replay);
    tracks dirty/read sets including state slots for buffer barriers; exposes
    `replay_allocs`, `staging_copies` (0 on unified-memory direct bindings),
    `cmd_buffer_commits` (delegates to backend cumulative counter), and
    `value(slot, dtype)` using last bindings/workspace. Existing
    `_promoted_binding` cache semantics are preserved: stable CPU parameter
    `Buffer` identities are promoted once per slot and reused on later replays,
    so `CompiledDecode` (stable model parameter buffers plus backend-owned state
    and token buffers) has zero steady-state promotion allocations; count only
    new promotions in `replay_allocs`.
- **Counter owners and exact semantics:**
  - `compile_count`:
    - `CpuCompiler.compile_count` (property, cumulative): increments once when
      `compile_source` or `bundle_and_load` misses the in-process `_libs`
      artifact cache and obtains a library (clang compile or first disk load);
      repeat calls for the same source/blob hit `_libs` and increment 0.
    - `MetalBackend.compile_count` (cumulative, per backend instance):
      increments once when `_get_pipeline(spec)` misses `_pipelines` and calls
      `module.compile_pipeline`; pipeline cache hits increment 0.
  - `replay_allocs`: `Program.replay_allocs` read-only, delegates to
    `runner.replay_allocs` (cumulative allocation count inside replay).
  - `staging_copies`: separate from `host_to_metal_copies`. `Executor.staging_copies`
    (eager) and `program.runner.staging_copies` (replay; add to
    `CProgramRunner`/`MetalProgram`) count explicit staging copies through a
    temporary staging buffer when a binding cannot be zero-copy through
    backend-owned shared memory (e.g. `run_into` with a host output buffer on
    Metal). Direct unified-memory shared-buffer binding/promotion continues to
    be counted by `host_to_metal_copies`; Stage 4a decode using backend-owned
    cache/workspace reports `staging_copies == 0`. `CProgramRunner.staging_copies`
    and CPU path stay 0.
  - `cmd_buffer_commits`: `MetalBackend.cmd_buffer_commits` cumulative count of
    committed command buffers (incremented once per `run_pipeline` and once per
    `run_sequence`); `program.runner.cmd_buffer_commits` exposes the backend
    cumulative value (existing behavior); `Program` itself has no
    `cmd_buffer_commits` attribute (existing test pins this).

### 6. Backend-neutral allocation and `KVCache`

- **Allocation helper (`mu/executor/`):**
  - Add a thin helper in `mu/executor/` (e.g. `alloc_zeros(shape, dtype,
    backend)`), importing `get_backend` from `mu.backends` (executor already may
    depend on backends). `Tensor.zeros(*shape, dtype=None, requires_grad=False,
    backend="c")` accepts concrete non-negative ints (existing shape rules) and
    routes through this helper; `mu/tensor` does not import `mu.backends`, so
    `tests/test_architecture.py` stays green.
  - Helper calls `get_backend(backend).alloc_buffer(nbytes, dtype)` and zero-fills
    the returned buffer (`buf.data[:] = bytes(nbytes)` or equivalent); applies to
    CPU and Metal-owned shared buffers. `Tensor.zeros` keeps existing default
    float32 dtype/requires_grad/input-node semantics.
  - `backend="metal"` on a non-Metal host raises `RuntimeError` loudly (catch
    `UnsupportedKernel`/availability failure and re-raise as `RuntimeError`);
    never silently returns CPU storage. Unknown backend raises `ValueError`.
  - **Buffer backend tag:** add a backend tag on `Buffer` (`"c"` default for
    Python bytearray buffers; `"metal"` for `_from_metal_owner`); `wrap`/`slice`
    preserve the tag. Backend allocation and `SLICE_WRITE` validation use this
    tag via one helper; mismatch raises `ValueError`.
- **`KVCache` protocol (`mu/nn/kv_cache.py`):**
  ```python
  class KVCache(Protocol):
      @property
      def seq_len(self) -> int: ...
      @property
      def max_seq_len(self) -> int: ...
      @property
      def batch_size(self) -> int: ...

      def update(
          self,
          layer_idx: int,
          k: Tensor,
          v: Tensor,
          *,
          pos: int | Dim | None = None,
      ) -> tuple[Tensor, Tensor]:
          """Write (B, H_kv, T, D) into layer_idx at offset `pos`
          (default: self.seq_len) and return lazy active (K, V) views with
          shape (B, H_kv, pos + T, D) over the updated state."""
          ...

      def advance(self, n: int) -> None: ...
      def reset(self) -> None: ...
  ```
  - `StandardKVCache(num_layers: int, batch_size: int, num_kv_heads: int,
    head_dim: int, max_seq_len: int, *, dtype=None, backend="c")`:
    validates positive dimensions and float32 dtype (Stage 4a), allocates
    `2 * num_layers` storage tensors of shape
    `(batch_size, num_kv_heads, max_seq_len, head_dim)` via
    `Tensor.zeros(..., dtype=dtype, backend=backend)`; keeps them as state
    leaves; starts `seq_len = 0`.
  - `update`: checks `0 <= layer_idx < num_layers`; checks `k`/`v` shape
    `(B, H_kv, T, D)` and dtype, `pos` (int or symbolic Dim; default
    `self.seq_len`); builds `k_written = state_k.slice_write(k, dim=2,
    start=start_pos)` and same for `v`, then returns
    `k_written.narrow(2, 0, start_pos + T)`,
    `v_written.narrow(2, 0, start_pos + T)` (views over `SLICE_WRITE` output,
    not pre-write state inputs). `update` does not change `seq_len`.
  - `advance(n)`: concrete non-negative int; validates
    `seq_len + n <= max_seq_len` (else `ValueError`) and adds to `seq_len`.
    `reset()` sets `seq_len = 0` without reallocating or zeroing buffers
    (stale bytes outside active length are never read because views bound
    lengths).
  - `make_kv_cache(mode="standard", **kwargs)`: returns `StandardKVCache` for
    `"standard"`; unknown mode raises `ValueError` (extensible later for
    `"q8"`/other caches).
- **`CompiledDecode` (`mu/tensor/compiled_decode.py`, parallel to
  `CompiledStep`):**
  - Construction: `CompiledDecode(model, cache: KVCache, *, batch_size: int,
    backend: str = "c")` (or equivalent documented signature); refuses active
    trace (`RuntimeError` same rule as `CompiledStep`), rejects
    `backend="interp"`/unsupported backend with `ValueError`/`UnsupportedKernel`.
    Builds graph once under `inference_mode()`:
    `pos = Var("pos", lo=0, hi=cache.max_seq_len - 1)`;
    `ids_placeholder = Tensor.zeros((batch_size, 1), dtype=int32,
    backend=backend)` (leaf `Op.INPUT`); `logits = model(ids_placeholder,
    cache=cache, pos=pos)`. Active KV length is `pos + 1` (`min_value == 1`,
    `max_value == cache.max_seq_len`). Calls `Executor.capture` (via
    `Scheduler` for `backend`) with initial capture env
    `sym_env={"pos": cache.seq_len}`; requires `0 <= cache.seq_len <
    cache.max_seq_len`; raises `UnsupportedKernel` if any interpreter group
    occurs (no eager fallback). Capture snapshot/restore leaves cache state
    unchanged. Stores the one `Program`, the model's parameter/state input
    bindings, and one persistent backend-owned token-id buffer
    `(batch_size, 1)` int32 allocated once; `captures` increments once.
  - `step(token_ids) -> Tensor`:
    1. Refuse active trace (`RuntimeError`).
    2. Validate `0 <= cache.seq_len < cache.max_seq_len` else `ValueError`.
    3. Accept a realized leaf `Tensor` or `Buffer` of integer token ids
       shaped `(batch_size, 1)` matching the persistent id buffer dtype;
       validate shape/dtype/bounds; copy/update values into the persistent
       token-id input buffer (no new allocation, no workspace allocation).
    4. Call `program.replay(bindings, sym_env={"pos": cache.seq_len})` with the
       program's parameter/state/id bindings; `Program.replay` validates env and
       state backends. Replay failure propagates and leaves `cache.seq_len`
       unchanged (caller may `cache.reset()` if a device error could have
       partially written state).
    5. On success call `cache.advance(1)` and return a realized `Tensor` over
       the logits root slot (`(batch_size, 1, vocab)`, model dtype) via
       `Program.value` resolved layout; the returned value aliases the program
       workspace and is valid until the next `step()` (no copy/allocation).
  - Replays across `pos = cache.seq_len .. max_seq_len - 1` reuse the same
    `Program` with `compile_count` delta 0 after capture; first replay may
    allocate runner workspace (`replay_allocs` warm-up), subsequent replays
    delta 0; Metal commits one command buffer per `step`.

### 7. Fused-region policy, symbolic reductions, and numeric policy

- **Fused regions in Stage 4a-1:**
  - `region_match`/`should_fuse_region` reject fused `AttentionRegion` and
    fused `LayerNormRegion` descriptors when any sequence/row/col/loop extent
    is symbolic (not a concrete `int`), in addition to existing legality,
    threshold, tile-divisibility, and backend checks. Static concrete fused
    paths/thresholds/tests stay unchanged.
  - Symbolic Attention/LayerNorm graphs therefore schedule as generic
    composed groups (Matmul + Softmax/Reduce + Elementwise) and compile through
    the symbolic Region path. Decode `T=1` scores are `(B,H,1,L_kv)` (linear
    in `L_kv`), avoiding `seq % 32` and fused tile constraints.
  - Stage 4a-2 (optional later slice): tail-predicated symbolic fused Attention
    if profiling justifies it.
- **Reduction accumulation policy (replaces the draft's “compensated path”
  assumption; none exists at `95076c5`):**
  - Backend capability: add an explicit read-only capability flag (e.g.
    `supports_float64_accum: bool`) to the backend protocol: `CBackend` exposes
    `True`, `MetalBackend` exposes `False` (reflects `Metal` float32-only
    lowering and descriptor checks).
  - Do **not** gate the float32 opt-in on "region has symbolic dims." In G3
    (`B=1, T=1, D=32`), `norm1`, `norm2`, and final `model.norm` are static
    `(1,1,32)` shapes below the fused LayerNorm thresholds; they emit
    `acc_dtype=float64` reductions today. A shape-based rule would leave those
    reductions on float64 and fail `CompiledDecode` capture on Metal.
  - Add an explicit boolean policy flag `allow_f32_reduction_accum` threaded
    from the planner/capture/executor into the single `build_region` path
    (e.g. `Executor(..., allow_f32_reduction_accum=False)`,
    `Planner.plan_into(..., allow_f32_reduction_accum=...)`,
    `build_region(..., allow_f32_reduction_accum=False)`), default `False`.
    `CompiledDecode` construction and Metal G1 tests enable
    `allow_f32_reduction_accum=True` when `not backend.supports_float64_accum`;
    `CompiledDecode` also enables it for CPU only as a no-op because CPU
    supports float64 accumulation.
  - One reduction `acc_dtype` rule in `mu/region_groups.py`:
    - `allow_f32_reduction_accum == False` (default eager/static behavior):
      float reductions use `float64` exactly as today
      (`region_groups.py:598`); `tests/test_metal_spike.py:233-250` and manual
      float64 Regions keep failing/falling back explicitly on Metal.
    - `allow_f32_reduction_accum == True` and `not
      backend.supports_float64_accum`: float reductions use `float32` (the
      reduction dtype) for both static and symbolic shapes; otherwise keep
      `float64`.
    - Store the chosen `acc_dtype` on `Region` `Reduce`/`Matmul` and include it
      in source/cache keys and `SlotPlan`/program keys so opt-in and default
      artifacts never collide.
  - This is the Stage 4a-1 explicit float32 accumulation opt-in; no silent
    float64 rejection/downgrade and no interpreter fallback for captured decode
    graphs. Manual Regions requesting float64 on Metal still fail loudly
    (`supports_region`/`supports_region_desc` False; capture raises
    `UnsupportedKernel`). Record worst-case error vs interpreter/float64 oracle
    in `docs/performance.md`.
  - `Executor`/`Planner` pass the active backend capability and policy flag into
    the single builder path; `region_groups`/`dtype` remain backend-neutral (no
    Metal import).

### 8. Symbolic cache keys (`mu/executor/fingerprint.py`)

- Define one Dim/expression structural encoder in `fingerprint.py`:
  `int -> ("int", v)`, `Var -> ("var", name, lo, hi)`,
  `Expr -> (op, tuple(encoded args))`; use it for node shapes, external buffer
  shapes/strides/offsets, and args.
- `_fingerprint_group` return shape:
  - concrete group (no symbolic dims in any node shape/external layout):
    `("static", kind, node_sigs, exts)` with node signatures/dtypes/args and
    external buffer/const signatures using the same fields as today but under
    an explicit `"static"` tag;
  - symbolic group: `("symbolic", var_domain, node_sigs, exts)` where
    `var_domain = tuple((name, lo, hi) for each free var sorted)` includes
    bounds/domain plus names, `node_sigs`/`exts` use structural encoders
    (never `concrete(n.shape)` runtime ints), and structural expression/name
    differences remain distinct keys. No bucket table/quantization in 4a-1.
- `SlotPlan.key`/session keys use the same structural shape representation and
  max-capacity bytes so one plan/cache entry serves all runtime lengths.

## Deletion rule

- Remove `_cshape`-based symbolic rejection and every static-only throw in
  `mu/region_groups.py` for shape/stride/offset handling; replace with the one
  `mu/dim.py` `Dim`/bounds/`free_vars`/`render_dim` path. Do not leave parallel
  static-only and symbolic-only lowering builders.
- Do not create `mu/sym.py` or a separate symbolic/inference IR; extend
  `mu/dim.py` and `mu/region_ir.py`.
- Do not add `mu/tensor -> mu/backends`; allocation goes through the executor
  helper. Do not add Metal imports to `mu/nn` or `mu/executor`.
- Replace `narrow`/`narrow_view` duplicate validation with shared
  `mu/dim.py`+`storage` helpers; remove the old concrete-only `s > max_seq`
  branch where symbolic bounds now own validation.
- Old tests that explicitly assert symbolic shapes are rejected (`_cshape`
  `UnsupportedKernel` tests and `tests/test_region_reduction_lowering.py:27-32`,
  `tests/test_region_group_contract.py` symbolic-shape rejection tests) are
  updated to assert the new symbolic differential contract—not skipped or
  weakened; static tests remain green.

## Metric and proof

### A. Automated pytest gates (`tests/test_symbolic_shapes.py`,
`tests/test_slice_write.py`, `tests/test_kv_cache.py`)

Metal assertions skip when `not has_metal()` and are enforced when
`MU_REQUIRE_METAL=1`. Metal baseline numbers are recorded in
`docs/performance.md` when the manual benchmark runs.

| Gate | Workload | Assertion / tolerance |
|---|---|---|
| **G1. Symbolic `Region` and cache reuse** | Elementwise, `MATMUL`, `Reduce`/`LayerNorm`, and generic symbolic Attention across 5 varying lengths (`T`/`L_kv`) on `"c"` and `"metal"` (fresh/unique symbolic regions so cold artifact counter is observable) | `compile_count` increases by exactly `1` per region across all 5 lengths (0 on subsequent replays); parity vs static oracle (`rtol=1e-5, atol=1e-5` elementwise; `rtol=1e-4, atol=1e-4` matmul/reduction/attention); on Metal reductions run with `allow_f32_reduction_accum=True` and report `metal_fallbacks == 0`, `interp_nodes == 0`; symbolic `expand`/`softmax` on `(B,H,1,pos+1)` is covered. |
| **G2. `Op.SLICE_WRITE` and pinned state** | Repeated `SLICE_WRITE` updates into a persistent state buffer inside `Program.replay`/eager on `"c"` and `"metal"`; repeated write-then-read in one Metal command buffer | `SlotPlan.state_slots` disjoint from `_workspace` slots and never aliased/reused with temporaries; eager/compiled/interpreter update writes only `src.numel` elements; `staging_copies == 0` on Metal; `Program.replay_allocs` delta `0` across steady-state replays after warm-up; state slots never liveness-freed; Metal barrier correctness verified under repeated write-then-read; state buffer backend mismatch raises `ValueError`; capture preserves state bytes. |
| **G3. `StandardKVCache` parity (`tiny-lm`)** | Fixture: `B=1, d_model=32, num_heads=4, d_ff=64, num_blocks=2, vocab_size=64, max_seq_len=32`; fixed deterministic model seed (test hard-codes the seed that yields top-1/top-2 logit margin `>1e-2` at every decode step) and fixed prompt; `T_prompt=8`, then `8` decode steps (`pos=8..15`), under `inference_mode()`; compare cached decode vs full recompute every step on `"c"` and `"metal"` | CPU un-fused schedule matches full recompute bit-for-bit (if any fused region is selected, document exact `rtol/atol` and worst drift instead); Metal logits `rtol=1e-3, atol=1e-3` vs CPU oracle and `100%` greedy token-ID parity (margin guard asserted `>1e-2`; `CompiledDecode` enables `allow_f32_reduction_accum=True` when `not backend.supports_float64_accum`); `compile_count` delta `0` across the 8 decode steps after capture; steady-state `Program.replay_allocs` delta `0`; `1` Metal `cmd_buffer_commits` per decode token; `staging_copies == 0`; state buffers per backend tag validated. |
| **G4. Trace and error parity** | Eager cached decode with `mu/trace.py` capture on `"c"` and `"metal"`; `CompiledStep`/`Program.replay`/`CompiledDecode` active-trace refusal; invalid `sym_env`, out-of-bounds pos, symbolic `T>1` mask, `requires_grad=True` on `SLICE_WRITE`, state backend mismatch, unbounded workspace/symbolic view bound, `CompiledDecode` on `backend="interp"` | Captured taps match recompute and tap names/prefixes preserved; active trace raises `RuntimeError` in all three paths; invalid env/bounds/state/autograd/mask raise cleanly (`ValueError`/`RuntimeError`) before state mutation; Metal non-host `Tensor.zeros(..., backend="metal")` raises `RuntimeError` loudly; no silent fallback. |

### B. Manual benchmark (`bench/`, recorded in `docs/performance.md`)

- `tiny-lm` decode throughput (tok/s), `cmd_buffer_commits`/token,
  `replay_allocs`, `compile_count`, and peak live/RSS bytes comparing full
  recompute vs `StandardKVCache`/`CompiledDecode` on CPU and Metal.
- Record the current CPU baseline and the first public Metal `tiny-lm` decode
  baseline in `docs/performance.md` (the file currently has no Metal `tiny-lm`
  section at `95076c5`).

## Stages

1. **Stage 4a-1 (core deliverable, this contract):**
   - Extend `mu/dim.py` (bounds/free_vars/validate_env/render_dim), symbolic
     `Region` fields/`sym_params`, symbolic C/Metal lowering + `sym_env`/
     `sym_vals` runtime ABI, symbolic cache keys, `Tensor.narrow`/`narrow_view`
     dynamic bounds, `PositionalEncoding`/`TransformerLM` mask/pos/cache
     threading, `Op.SLICE_WRITE` + pinned `state_slots` + capture rollback,
     `Program` trace guard/`value` resolution/`replay_allocs`, backend-neutral
     `Tensor.zeros(..., backend=...)`, `KVCache`/`StandardKVCache`/`make_kv_cache`,
     `CompiledDecode`, explicit `allow_f32_reduction_accum` reduction `acc_dtype`
     policy, and `tests/test_architecture.py`/`docs/architecture.md` update for
     the `executor -> trace` edge.
   - **Exit:** gates G1-G4 pass on CPU and Apple Silicon Metal; `./scripts/check.sh`
     and `uv run mypy --platform linux` green; `docs/lowering-ir.md` and
     `docs/single-ir-contract.md` aligned to the 4a/4b split; static `tiny-lm`
     baselines/metrics unchanged or better.
2. **Stage 4a-2 (optional follow-up slice, only if profiling warrants):**
   - Tail-predicated symbolic fused Attention (`AttentionRegion` supporting
     arbitrary `L_kv % tile != 0`); no Stage 4b scope.

## Follow-on (separate contract: Stage 4b)

After Stage 4a gates pass, a separate **Stage 4b** contract covers the
open-weight dense LLM stack:
- `GATHER`/`SCATTER_ADD` (replacing one-hot `N*V` in `Embedding`/`CrossEntropyLoss`)
- `RMSNorm`, `RoPE`, `SiLU`/SwiGLU, and GQA (`H_q > H_kv`)
- zero-dependency `safetensors` loader
- `fp16`/`bf16` storage, group-wise 4-bit/8-bit weights with fused
  dequant-in-matmul, and `QuantizedKVCache` (second built-in `KVCache`)
- manual head-to-head `bench/` comparisons (`Llama-3.2-1B`/`Qwen3-1.7B`)
  against `mlx-lm` and `llama.cpp` (not in automated CI)

## Accepted tradeoffs

- **Fixed `max_seq_len` preallocation in `StandardKVCache`:** trades unused
  tail capacity for zero-allocation, single-command-buffer replay; paged/chunked
  caches can implement `KVCache` later without changing core `Region` IR.
- **Un-fused generic symbolic attention in Stage 4a-1:** avoids fused tile
  divisibility complexity; `T=1` decode stays linear in `L_kv` with
  `compile_count == 1`; revisit if profiling justifies 4a-2.
- **Tolerances:** CPU un-fused decode targets bit-for-bit against recompute;
  Metal decode accepts `rtol=1e-3, atol=1e-3` and records worst-case drift;
  symbolic float32 reduction accumulation on Metal trades exact float64
  accumulation for supported compiled decode with recorded tolerance.
- **No shape bucketing in 4a-1:** symbolic keys are exact structural keys;
  bucketing is deliberately deferred until measured specialization demands it.

## Non-goals

- Stage 4b open-weight LLM ops, quantization, `safetensors`,
  `QuantizedKVCache`, external model downloads/benchmarks in pytest/CI.
- Symbolic chunked prefill masks (`T > 1` with symbolic `T`/`pos`), symbolic
  fused Attention/LayerNorm, or tail predication (4a-2).
- Experimental online-TTT/hybrid caches inside Stage 4 (optional post-4b
  plugin built against `KVCache`).
- Metal 4 `MTL4CommandQueue`/`MTLTensor`/`TensorOps` (Step 2).
- Continuous batching/PagedAttention schedulers, CNNs, or Stage 5 sparse/MoE
  ops.
- Symbolic narrow backward/autograd through persistent state in 4a-1
  (inference-only primitive; static narrow grad unchanged).

## References

- `docs/design-contract-template.md` — contract format/evidence discipline
- `docs/lowering-ir.md` — Stage 4 roadmap/gate (4a/4b split)
- `docs/region-ir.md` — `Region` IR descriptor and fused attention legality
- `docs/single-ir-contract.md` — single-IR invariants and numerical tolerances
- `docs/architecture.md` — layers and seams
- `docs/trace-interpretability.md` — `mu/trace.py` contract and `CompiledStep`
  refusal
- `docs/performance.md` — benchmark recording rules and current CPU `tiny-lm`
  baselines
