# Limitations

`mu` is early-stage research code. This page lists the gaps that matter when
deciding whether to use it.

## Stage and stability

- Pre-1.0. The public API can change without a deprecation cycle.
- Versioning/release policy is not finalized; notable changes are tracked in
  `CHANGELOG.md`, and there are no release artifacts yet.
- The repository is CPU-only and training-first.

## Hardware and platform

- CPU (`backend="c"`) is the default and complete training path. An experimental
  Apple Silicon Metal spike (`backend="metal"`) implements static `float32`
  forward elementwise/reduction/matmul/PAD/copy regions, fused LayerNorm and
  Attention forward, tracing, and captured `Program` replay. Multi-output
  backward regions (fused Attention backward), symbolic shapes, and
  quantization are deferred. No CUDA backend.
- macOS and Linux only. Windows is not supported.
- A system C compiler (`cc`, `gcc`, or `clang`) is required at run time.
- Matmul, elementwise, and reduction threading (`MU_THREADS`,
  `MU_THREAD_MIN_WORK`, `MU_THREAD_MIN_ELEMS`) uses GCD row splitting on macOS
  only; other platforms run the portable serial kernel.

## Models and operations

- No convolution or dropout. Embeddings, positional encoding, and additive or
  causal attention masks exist; bool/padding/window masks are not supported.
- `MultiHeadAttention` accepts an optional additive mask, including the causal
  `-inf` mask; positional encoding is separate in `TransformerLM`.
- Losses cover MSE and cross-entropy; no L1 or other losses.
- Only SGD: no Adam, momentum, weight decay, or schedulers.
- No data loading, batching, or dataset utilities.
- No model persistence: no `save`/`load`, no checkpoints on disk.
- No distributed or multi-device execution.

## Numeric behavior

- `matmul` requires rank >= 2 and identical leading batch dims. Batch
  broadcasting and rank-1 operands are rejected, not silently handled.
- Reductions (`sum`, `max`, `mean`) drop the reduced dimension; there is no
  `keepdim`.
- CPU matmul accumulates in float32. The reference interpreter uses Python
  float64, so compiled and interpreted results can differ slightly; tests use a
  relative tolerance for gradients.
- `max` splits the gradient equally between tied maxima.

## Autograd

- Reverse-mode only; no higher-order gradient API is documented.
- Unsupported fused groups fall back to the reference interpreter.
- In-place `copy_` is an optimizer primitive, not a differentiable operation.

## Packaging and distribution

- Not published on PyPI. `pip install mu` does not install this project.
- Install from source or directly from the default branch.

## Cold start

The first run of a new graph compiles C kernels. Compiled artifacts are cached
on disk (`MU_KERNEL_CACHE`, defaulting to a temporary directory), but a fresh
cache still pays compilation and library-load cost. Cold start on macOS is
bimodal because of `dlopen` scanning.

## Documentation

- This documentation targets the default branch.
- Reference pages cover the public surface, not every internal helper.
- Benchmarks are measured on the development host and are not a guarantee for
  your machine.

## FAQ

### Is it a drop-in replacement for PyTorch?

No. The API is PyTorch-like (`Tensor`, `Module`, `backward`, `SGD`), but it is
a separate framework with a smaller op set, a lazy graph, and different
internals.

### Why generate C and call it through `ctypes`?

Emitting C and using the system compiler gives register allocation,
vectorization, and instruction selection without adding a runtime dependency.
The generated source comes from typed internal IR (ops, shapes, dtypes), not
from user strings; there is no `eval` or `exec` in the runtime. Artifacts are
cached by content hash, and compile sessions bundle kernels into one library.
When a GPU backend lands, the same pipeline will emit Metal or CUDA instead.

### Why zero runtime dependencies?

Portability and simplicity. Python’s standard library plus a C compiler is
enough to run generated kernels. NumPy is used only by tests and benchmarks as
a differential oracle.

### How do I add an operation?

Add a family entry and `Op` member in `mu/stitch.py`, a shape rule in
`ShapeInference`, a dtype rule through `mu/dtype.py`, a reference implementation
in `mu/executor/interpreter.py`, and a gradient rule in `Tensor._vjp` (or an
explicit deferral). Add differential and gradcheck tests. If it needs a compiled
kernel, add a region builder and C lowering support.

### How do I reproduce the benchmarks?

See [Performance](performance.md). Use the same workload, batch, cache state,
and host.
