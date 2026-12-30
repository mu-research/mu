# Architecture

`mu` is a small compiler-and-runtime stack. A tensor operation builds a lazy
graph node; realizing a value fuses the graph, lowers it to C, compiles it with
the system compiler, and launches the result. A pure-Python interpreter can run
the same graph and acts as the correctness oracle.

```text
Tensor API
   │  builds
   ▼
Stitch graph (Node / Op)
   │  schedule
   ▼
Scheduler (fused groups)
   │  build
   ▼
Region IR (composed and fused)
   │  lower
   ▼
C backend  ──►  Device (compile / load / allocate)
                     │
                     ▼
              compiled region ──► buffers
```

## Layers

Everything importable lives under `mu/`. Lower layers never import higher
ones; [`tests/test_architecture.py`](../tests/test_architecture.py) enforces the
direction.

```text
dim              leaf
dtype            leaf
regions          -> backends
trace            leaf
storage          -> dim, dtype
stitch           -> dim, dtype
region_ir        -> dim, stitch
region_builders  -> dim, dtype, region_ir, regions, stitch
region_groups    -> dim, dtype, region_ir, stitch
region_match     -> regions, stitch
scheduler        -> stitch, dim, region_match, regions
backends         -> region_ir, storage, stitch, device, dtype, dim
executor         -> stitch, storage, region_ir, backends, scheduler, dim, dtype,
                    region_builders, region_groups, region_match, regions, trace
device           -> storage
tensor           -> dim, dtype, storage, stitch, scheduler, executor, backends,
                    region_match, regions, trace
io               -> dtype, storage
nn               -> tensor
llm              -> nn, io, tensor
```

Single-file layers stay flat (`dim.py`, `dtype.py`, `storage.py`, `stitch.py`,
`scheduler.py`, `region_ir.py`, `region_groups.py`, `region_match.py`,
`region_builders.py`, `regions.py`, `trace.py`). Multi-file layers are packages (`tensor/`,
`executor/`, `io/`, `nn/`, `llm/`, `backends/`, `device/`).

## The pieces

- **`mu/tensor/`** — the public `Tensor` API (`core.py`), autograd
  (`autograd.py`), whole-step capture (`compiled_step.py`), and symbolic
  single-token decode capture (`compiled_decode.py`).
- **`mu/stitch.py`** — the semantic graph: `Node`, `Op`, `ShapeInference`,
  `Stitch`, and the `FAMILY` map (view / elementwise / reduction / heavy).
- **`mu/trace.py`** — optional trace context: `trace()`, `Tensor.tap()`,
  derived monitors, interventions, and `Op.STOP_GRAD` support. Inactive taps
  are a single `ContextVar.get()` and add no graph nodes.
- **`mu/scheduler.py`** — fuses groups into `KernelCandidate`s. Views never
  schedule. Reductions absorb single-consumer producers. Matmuls absorb
  single-consumer epilogues. Groups never mix matmul and reduction; multi-stage
  fusion is expressed as an explicit fused region (see
  [Lowering IR](#lowering-ir)). It also selects
  structurally matched fused regions through `regions.should_fuse_region` for
  the active backend.
- **`mu/region_ir.py`** — the one execution IR: `Region` programs over loop
  nests, affine indices, loads/stores, elementwise ops, reductions, and matmul
  composites. It also owns the single bind-order helper
  (`bound_input_nodes`) and `UnsupportedKernel`. See
  [Lowering IR](#lowering-ir).
- **`mu/region_groups.py`** — direct builders from scheduled semantic groups to
  `Region` programs (elementwise, reductions, matmul with prologue/epilogue,
  write/`PAD`, copy), plus the matmul/reduction split helpers.
- **`mu/region_builders.py`** — fused-region builders for attention and
  LayerNorm; `mu/region_match.py` holds structural matching and `mu/regions.py`
  the selection descriptors and policy seam.
- **`mu/backends/c/`** — C implementation of the backend protocol:
  `render` (C type tables and dtype checks), `region` (Region IR to C, with C-local
  matmul schedules and threading), `runtime` (`CompiledRegion`,
  `plan_region`/`compile_region`, bundling, compile/load/allocate/launch), and
  `backend` (`CBackend`).
- **`mu/backends/metal/`** — experimental Apple Silicon Metal spike:
  `runtime.mm` (Objective-C++ CPython extension with shared-memory
  `MetalBufferOwner`, synchronous dispatch, and single-command-buffer sequence
  replay), `lower.py` (single `Region` -> MSL lowering entry), `runtime.py`
  (`CompiledMetalRegion` and `MetalProgram`), and `MetalBackend`
  (`backend="metal"` for static `float32` forward work, including fused
  LayerNorm and Attention forward and multi-output Attention backward).
  `backend="c"` remains the default.
- **`mu/device/`** — the device seam (`CpuAllocator`, `CpuCompiler`,
  `CpuDevice`, and lazy `metal.py` discovery/extension compiler). Backends lower
  code; the device compiles, loads, and allocates.
- **`mu/storage.py`** — CPU `bytearray`/`memoryview` buffers plus a minimal
  owner protocol that lets Metal-backed shared buffers expose writable
  `memoryview`s without importing Metal into storage.
- **`mu/executor/`** — the reference interpreter (`interpreter.py`), planning
  and slot assignment (`slots.py`, `plan.py`), replay cache (`replay.py`),
  compile sessions (`session.py`), and backend-neutral persistent allocation
  (`alloc.py`). This is the correctness oracle.
- **`mu/io/`** — zero-dependency safetensors reading: `safetensors.py` parses
  headers/indexes over read-only `mmap` and converts `F32`/`F16`/`BF16` to CPU
  `float32` `Buffer`s. Depends only on `dtype` and `storage`.
- **`mu/nn/`** — layers, losses, the optimizer, the pluggable KV cache
  (`kv_cache.py`), and dense decoder modules (`decoder.py`, `rope.py`) on top
  of `Tensor` only.
- **`mu/llm/`** — Hugging Face-facing layer: decoder config mapping/presets
  (`config.py`) and the safetensors model loader (`hf_map.py`) built on `nn`,
  `io`, and `Tensor`.

## Lazy values and views

Creating a `Tensor` from data creates an `INPUT` node with a buffer. Operations
create new nodes and do not run until realization. Views (`reshape`, `permute`,
`expand`, `narrow`, `transpose`, `T`) are metadata over a shared buffer; they
never schedule a kernel on their own.

## Realization

`realize()`, `tolist()`, `item()`, and `backward()` realize a graph. The
default backend is `"c"`; `backend="interp"` runs the reference interpreter
instead. The compiled path is the fast path; the interpreter is the oracle used
by the differential tests.

## Compilation and caching

The C backend emits deterministic C source. The CPU compiler hashes the source
and compiler flags, caches the shared library on disk (`MU_KERNEL_CACHE`,
defaulting to a temporary directory), and loads it with `ctypes`. A compile
session plans many groups first and bundles them into one translation unit, so
a training program pays one compile and one library load instead of one per
kernel.

## Whole-step capture

`CompiledStep` captures forward, backward, and the optimizer update as one
program, assigning stable input/output slots. Later iterations replay the
program with new data. Parameter buffers are updated in place so their identity
stays stable. `materialize_grads=True` optionally keeps a stable `.grad`
snapshot, and `grad_transform` can scale or clip gradients inside the captured
graph. Unsupported graphs fall back to the normal loop.

## Lowering IR

The semantic graph is uniform (one `Op`, `FAMILY`, `Stitch`, `Scheduler`) and
lowering has one execution IR: `Region` in `mu/region_ir.py`. Composed groups
lower to degenerate regions (simple loops, global buffers, one reduction or
matmul stage); fused attention and LayerNorm build multi-stage regions. Both
plan and execute through `plan_region`/`compile_region` and one
`CompiledRegion` runner. Matmul lowers through C-local schedule variants
(register-tiled for scratchpad fused stages, tile-buffer for global composed
stages) or a generic composite; the schedules stay backend-local inside the
one region lowering. The legacy `Kernel` IR and its lowering/runtime surface
were deleted in Stage 3.5c. The remaining ceiling is general cross-kind fusion
and symbolic shapes.

`Stitch` stays the semantic graph; the composed path stays the oracle and
fallback; new capability composes on the region IR instead of adding a
per-kind slice. See the [Lowering IR roadmap](lowering-ir.md) for the decision,
stages, and gates.

## Seams

These boundaries are intentionally stable and should not be changed casually:

- symbolic dimensions (`dim`)
- storage and views (`storage`)
- node identity (`stitch`)
- the lowering IR (`region_ir`) — one iteration-level `Region` IR (see
  [Lowering IR](#lowering-ir))
- the device boundary (`device`)
- realization policy (`executor`, `tensor`)
- the compiled-artifact cache key (`device/cpu.py`)

Changes here require updating the plan and measuring the effect.

## Reading order

1. `mu/tensor/core.py` — the public API.
2. `mu/stitch.py` — how ops are represented.
3. `mu/scheduler.py` — how groups form.
4. `mu/region_ir.py`, `mu/region_groups.py`, and `mu/backends/c/region.py` —
   how groups become regions and C.
5. `mu/device/cpu.py` and `mu/backends/c/runtime.py` — compile, load, launch.
6. `mu/executor/interpreter.py` — the oracle and the execution loop.
