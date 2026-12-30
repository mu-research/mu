# Trace & interpretability contract

Status: **implemented for Layer 1 (2026-12-22).** This stage comes after Stage
3.5c (the Region IR is the only execution IR) and before the thin Metal
spike. It makes tracing, derived monitoring, and causal interventions part of
the core execution path while keeping interpretability analysis out of `mu/`.

## Purpose

A transformer passes a shared residual stream through layers. Tracing captures
intermediate tensors at named points; monitoring attaches a small derived
computation to a tap; intervening modifies or replaces an intermediate value to
test causal hypotheses.

- **Layer 1 (`mu/` core):** `mu/trace.py`, `Tensor.tap`, `Tensor.stop_grad`,
  `Op.STOP_GRAD`, trace-aware execution/capture, and standard tap names in
  `mu/nn/`.
- **Layer 2 (`mu_interp/`, outside core):** analysis scripts built on the
  public API (logit lens, patch scans, checkpoint diffs). `mu_interp/` may use
  NumPy as development/analysis tooling; `mu/` keeps zero runtime
  dependencies.

## Invariants

1. **Zero cost when off.** Without an active `TraceContext`, `Tensor.tap(name)`
   performs one `ContextVar.get()` and returns the same tensor. It adds no
   graph nodes, scheduler groups, launches, or buffers. Inactive timing is
   measured separately on a named workload; no latency claim is made without
   that number.
2. **Selective de-fusion only.** Tapping an internal node of a matched
   Attention or LayerNorm region rejects that region match only. Internal keep
   rejection stays in `mu/region_match.py` (the structural matchers);
   `should_fuse_region` remains the policy/cost seam.
3. **Boundary taps stay boundary taps.** Tapping an already-boundary value
   (e.g. `resid_pre`/`resid_post`) restricts what may fuse into it without
   splitting unrelated fused regions. Internal generic taps may split a group
   or fall back until full multi-output Region executor emission is wired.
4. **Monitors are derived side computations.** A monitor without `capture`
   adds only its derived metric node to `keep`, not the tapped activation.
   Because the scheduler is single-consumer, an activation used by both the
   main path and a monitor expression may still be materialized; the v1
   guarantee is lifetime/retention (the tap is freed after its consumers and
   `ctx.monitored` retains only the metric), not zero activation storage.
5. **No second IR.** Interventions and monitors compose ordinary `Tensor` ops
   into `Stitch`. `Op.STOP_GRAD` is a view-family identity op with no gradient
   rule of its own (empty VJP), and is opaque to fused-region matchers so it
   cannot silently be differentiated through by a fused backward kernel.
6. **Fail loud for unsupported capture.** `CompiledStep` raises an explicit
   error when a `TraceContext` is active during construction, capture, or
   replay in v1 rather than silently dropping taps. Full `CompiledStep` trace
   replay is deferred.
7. **Names are explicit.** A tap name that fires more than once in one
   `TraceContext` raises `ValueError` instead of overwriting the first node.
   Multiple monitors use named `(pattern, callable)` entries and are stored
   under `"<tap_name>.<monitor_name>"`.
8. **Views are sanitized on record.** `record_values` reuses a `View`'s backing
   buffer only when it is contiguous, offset zero, and covers the full buffer;
   otherwise it materializes a contiguous buffer before wrapping the captured
   `INPUT` tensor.

## Layer 1 API

### `mu/trace.py`

- `TraceContext(capture=(), monitors=None, interventions=None)`
  - `capture`: tap-name glob patterns (`fnmatch`).
  - `monitors`: `{monitor_name: callable}` or
    `{monitor_name: (pattern, callable)}`; callables receive the tapped
    `Tensor` and return a derived `Tensor` metric.
  - `interventions`: `{pattern: callable}` applied to the tapped `Tensor`
    before capture/monitor registration. Capture and monitors therefore
    observe the post-intervention tensor.
  - `captured[name]`, `monitored["<tap>.<monitor>"]` hold realized input
    tensors after realization.
- `with trace(...) as ctx:` activates a context for graph construction and
  realization/backward.
- `Tensor.tap(name)` returns `self` when inactive or registers the tap.
- `Tensor.stop_grad()` returns a view whose node has `requires_grad=False`;
  default backward targets prune leaves behind it and its VJP is empty.
  Explicitly targeting a leaf reachable only through `stop_grad()` produces no
  gradient instead of raising.

### Execution wiring

- `Tensor.realize`, `Tensor.detach`, `Tensor.detach_all`, and
  `autograd.backward` propagate `ctx.extra_roots()` and `ctx.keep_nodes()` into
  `Stitch`, `Scheduler.schedule(keep=...)`, `Planner.plan_into`, and
  `Executor.run_candidates`/`run`, then record retained handles on the context.
- `Op.STOP_GRAD` is a zero-cost pass-through in `Executor._execute_view`,
  `Planner._plan_view` and region matching; its matcher opacity prevents fused
  forward/backward regions from crossing a gradient barrier.
- `CompiledStep` rejects an active trace context explicitly in v1 during
  construction, capture, and `step()`.

### Standard tap names

| Tap | Location |
|---|---|
| `embed` | `TransformerLM` / `DecoderLM` token (+ positional) embedding output |
| `block{i}.resid_pre` | residual stream entering block `i` |
| `block{i}.attn.scores` | pre-softmax QK scores |
| `block{i}.attn.probs` | post-softmax attention weights |
| `block{i}.attn.out` | attention projection output |
| `block{i}.mlp.in` | post-norm input to `ff1` |
| `block{i}.mlp.out` | `ff2` output before the residual add |
| `block{i}.resid_post` | residual stream exiting block `i` |
| `logits` | final head output |

`TransformerLM` passes `prefix="block{i}"` to each block; standalone
`TransformerBlock`/`MultiHeadAttention` calls default to `block`/`attn`.

## Gates

`tests/test_trace.py` covers:

1. Inactive tracing adds identical node count, group count, and launches.
2. Captured boundary/intermediate tensors match the interpreter oracle.
3. Monitor-only taps keep only the derived metric and not the full activation
   for retention.
4. Internal capture de-fuses only the affected Attention region.
5. Boundary capture preserves fused Attention regions and compiled coverage.
6. Interventions ablate and patch outputs, matching the interpreter oracle.
7. `stop_grad` blocks upstream gradients while preserving downstream gradients
   and forward values.
8. `CompiledStep` refuses active traces loudly during construction/capture/step.
9. Duplicate tap names and multiple named monitors behave deterministically.
10. `STOP_GRAD` is opaque to the fused-attention and LayerNorm matchers,
    including fused-backward route selection.
11. Captured `View` handles that are not full-buffer contiguous are
    materialized before wrapping.
12. Capture and monitor-only taps record values during `backward()`.
13. Monitors attached during `backward()` leave parameter gradients unchanged.
14. `stop_grad` preserves gradients on mixed live/stopped paths; explicitly
    targeting a fully stopped leaf yields no gradient without raising.
15. Multi-realize partial capture skips not-yet-realized taps, interventions
    are observed post-intervention, context reset runs after errors, and full
    contiguous views reuse their backing buffer while partial views copy.

Plus static typing, lint/format, full pytest, and a measured inactive-`.tap()`
timing check recorded in [Performance](performance.md).

## Non-goals and deferred work

- No SAEs, transcoders, or attribution UIs in `mu/` core.
- No register-resident multi-output monitor fusion until multi-output Region
  executor emission is wired.
- No `CompiledStep` trace capture/replay in v1 (explicit refusal).
- `mu_interp/` scripts and checkpoint/load-save utilities are follow-up work
  outside core.
- `GATHER` and `SLICE_WRITE` exist for inference/state updates; `TOPK`,
  `WHERE`, `SCATTER_ADD`, and block-sparse skipping remain deferred.
