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
Kernel IR
   │  lower
   ▼
C backend  ──►  Device (compile / load / allocate)
                     │
                     ▼
              compiled kernel ──► buffers
```

## Layers

Everything importable lives under `mu/`. Lower layers never import higher
ones; [`tests/test_architecture.py`](../tests/test_architecture.py) enforces the
direction.

```text
dim              leaf
dtype            leaf
regions          leaf
storage          -> dim, dtype
stitch           -> dim, dtype
region_ir        -> stitch
region_builders  -> dim, dtype, region_ir, regions, stitch
region_groups    -> dim, dtype, kernel_ir, region_ir, stitch
region_match     -> regions, stitch
scheduler        -> stitch, dim, region_match, regions
kernel_ir        -> stitch, dim
backends         -> kernel_ir, region_ir, storage, stitch, device
executor         -> stitch, storage, kernel_ir, backends, scheduler, dim,
                    region_builders, region_groups, region_match, regions
device           -> storage
tensor           -> dim, dtype, storage, stitch, scheduler, executor, backends,
                    region_match, regions
nn               -> tensor
```

Single-file layers stay flat (`dim.py`, `dtype.py`, `storage.py`, `stitch.py`,
`scheduler.py`, `kernel_ir.py`). Multi-file layers are packages (`tensor/`,
`executor/`, `nn/`, `backends/`, `device/`).

## The pieces

- **`mu/tensor/`** — the public `Tensor` API (`core.py`), autograd
  (`autograd.py`), and whole-step capture (`compiled_step.py`).
- **`mu/stitch.py`** — the semantic graph: `Node`, `Op`, `ShapeInference`,
  `Stitch`, and the `FAMILY` map (view / elementwise / reduction / heavy).
- **`mu/scheduler.py`** — fuses groups into `KernelCandidate`s. Views never
  schedule. Reductions absorb single-consumer producers. Matmuls absorb
  single-consumer epilogues. Groups never mix matmul and reduction; relaxing
  that is part of the [Lowering IR](#lowering-ir) migration. It also selects
  structurally matched fused regions through `regions.should_fuse_region` for
  the active backend.
- **`mu/kernel_ir.py`** — one typed kernel description: `Kernel` covers fused
  elementwise chains, reductions, matmul, and the `narrow` adjoint write. Built
  by `build_kernel`. See [Lowering IR](#lowering-ir).
- **`mu/backends/c/`** — C implementation of the backend protocol:
  `render` (C types and expressions), `lower` (IR to C), `plan` (lower without
  compiling, for bundling), `runtime` (compile/load/allocate/launch),
  `tune` (matmul tiles and threads), and `backend` (`CBackend`).
- **`mu/device/`** — the device seam (`CpuAllocator`, `CpuCompiler`,
  `CpuDevice`). Backends lower code; the device compiles, loads, and allocates.
- **`mu/executor/`** — the reference interpreter (`interpreter.py`), planning
  and slot assignment (`plan.py`, `slots.py`), replay cache (`replay.py`), and
  compile sessions (`session.py`). This is the correctness oracle.
- **`mu/nn/`** — layers, losses, and the optimizer on top of `Tensor`.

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

The semantic graph is uniform (one `Op`, `FAMILY`, `Stitch`, `Scheduler`).
Lowering has one `Kernel` covering fused elementwise chains, reductions,
matmul, and the `narrow` adjoint write. Matmul lowers through a tuned schedule
(default) or a generic composite. There is no per-kind kernel description or
per-kind compile/plan/route path left. The remaining ceiling is general
cross-kind fusion and symbolic shapes.

The target is a general fused-region / iteration-level IR: loop nests, index
expressions, loads and stores, reductions, and matmul as a composite. It is a
general IR, not a typed stage per pattern; specializations such as attention
are schedules or registered lowerings behind it, with the composed path as the
fallback. `Stitch` stays the semantic graph; new capability composes on the IR
instead of adding a per-kind slice. See the
[Lowering IR roadmap](lowering-ir.md) for the decision, stages, and gates.

## Seams

These boundaries are intentionally stable and should not be changed casually:

- symbolic dimensions (`dim`)
- storage and views (`storage`)
- node identity (`stitch`)
- the lowering IR (`kernel_ir`) — target: one iteration-level IR (see
  [Lowering IR](#lowering-ir))
- the device boundary (`device`)
- realization policy (`executor`, `tensor`)
- the compiled-artifact cache key (`device/cpu.py`)

Changes here require updating the plan and measuring the effect.

## Reading order

1. `mu/tensor/core.py` — the public API.
2. `mu/stitch.py` — how ops are represented.
3. `mu/scheduler.py` — how groups form.
4. `mu/kernel_ir.py` and `mu/backends/c/lower.py` — how groups become C.
5. `mu/device/cpu.py` and `mu/backends/c/runtime.py` — compile, load, launch.
6. `mu/executor/interpreter.py` — the oracle and the execution loop.
