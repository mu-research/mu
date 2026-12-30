# Limitations

`mu` is a small, focused framework. This page lists what is supported today
and the gaps that matter when deciding whether it fits your project.

## Status and stability

- Pre-1.0. The public API can change without a deprecation cycle.
- Versioning/release policy is not finalized; notable changes are tracked in
  [`CHANGELOG.md`](../CHANGELOG.md), and there are no published PyPI packages
  yet.
- Training is CPU-first. The optional Metal backend covers supported inference
  and backward regions; see below.

## Hardware and platforms

- CPU (`backend="c"`) is the default and complete training path on macOS and
  Linux.
- An optional Apple Silicon Metal backend (`backend="metal"`) lowers supported
  `Region` programs, including elementwise/reduction/matmul/PAD/copy/gather/
  slice-write regions, half and bfloat16 buffers, 4-bit `QMATMUL`, fused
  `float32` LayerNorm and Attention forward, and multi-output Attention
  backward. Fused symbolic Attention and some advanced paths are not covered;
  unsupported regions fall back where possible, and the CPU backend remains
  the reference.
- No CUDA backend. Windows is not supported.
- A system C compiler (`cc`, `gcc`, or `clang`) is required at run time.
- Matmul, elementwise, and reduction threading (`MU_THREADS`,
  `MU_THREAD_MIN_WORK`, `MU_THREAD_MIN_ELEMS`) uses GCD row splitting on macOS;
  other platforms run the portable serial kernel.

## Models and operations

- No convolution or dropout. Attention supports additive masks, including
  causal `-inf` masks; boolean/padding/window masks are not implemented.
- `MultiHeadAttention`, `GroupedQueryAttention`, `RoPE`, `RMSNorm`, `SwiGLU`,
  `DecoderConfig`, and `DecoderLM` are available for transformer and decoder
  models. `DecoderConfig` currently requires `attention_bias=False` and
  `mlp_bias=False`; non-standard `rope_scaling` is not implemented.
- Losses cover MSE and cross-entropy; no other loss functions.
- Only SGD is provided: no Adam, momentum, weight decay, or learning-rate
  schedules.
- No data loading, batching, tokenizers, or dataset utilities.
- Model loading supports safetensors checkpoints through `mu.io` and
  `load_hf_decoder`. Saving, checkpoint export, training resume, and arbitrary
  pickle/checkpoint formats are not implemented.
- No distributed or multi-device execution.
- Quantization supports 4-bit affine weights (`bits=4`, group sizes 32/64/128)
  for inference via `Op.QMATMUL` / `QuantizedLinear`, and unsigned 8-bit affine
  K/V cache storage via `QuantizedKVCache`. Other bit widths, GGUF/GPTQ/AWQ
  formats, quantized embeddings/lm_head, and quantized training are not
  supported.
- `Tensor.gather` supports axis 0 with int32 leaf indices for inference/frozen
  tables; `SCATTER_ADD` and gather backward are not implemented.

## Numeric behavior

- `matmul` requires rank >= 2 and identical leading batch dims. Batch
  broadcasting and rank-1 operands are rejected, not silently handled.
- Reductions (`sum`, `max`, `mean`) drop the reduced dimension; there is no
  `keepdim`.
- CPU matmul accumulates in float32 (or float64 when selected via `MU_ACC`);
  the reference interpreter uses Python float64, so compiled and interpreted
  results can differ slightly. Half-precision matmul and 4-bit `QMATMUL`
  accumulate in float32.
- `max` splits the gradient equally between tied maxima.
- Module dtypes are `float32`, `float16`, and `bfloat16`. Storage also supports
  `bool`, signed and unsigned integer dtypes (`int8`, `uint8`, `int16`, `int32`,
  `uint32`, `int64`), and `float64`. Unsigned tensors are storage/inference
  types and are rejected in arithmetic, reductions, and `matmul`.
- `float32 <-> uint8` casting follows fixed clamping and round-to-nearest-even
  rules; other integer/unsigned casts are not implemented.

## Autograd

- Reverse-mode only; higher-order gradient APIs are not documented.
- Quantized operations (`Op.QMATMUL`, `QuantizedLinear`, `QuantizedKVCache`)
  are inference-only.
- Unsupported fused groups fall back to the reference interpreter.
- In-place `copy_` is an optimizer primitive, not a differentiable operation.
- `Tensor.gather` and `Op.SLICE_WRITE` are inference/state primitives rather
  than differentiable graph operations.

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

No. The API is PyTorch-like (`Tensor`, `Module`, `backward`, `SGD`), but `mu`
is a separate framework with a smaller op set, a lazy graph, and different
internals.

### Why generate C and call it through `ctypes`?

Emitting C and using the system compiler gives register allocation, vectorization,
and instruction selection without adding a runtime dependency. The generated
source comes from typed internal IR (ops, shapes, dtypes), not from user
strings; there is no `eval` or `exec` in the runtime. Artifacts are cached by
content hash, and compile sessions bundle kernels into one library. The same
pipeline also emits Metal Shading Language for the optional Metal backend.

### Why zero runtime dependencies?

Portability and simplicity. Python's standard library plus a C compiler is
enough to run generated kernels. NumPy is used only by tests and benchmarks as
a differential oracle.

### Does `mu` support GPUs?

On Apple Silicon, an optional Metal backend (`backend="metal"`) accelerates
supported inference and backward regions. CPU remains the default and complete
training path. There is no CUDA or multi-GPU support.

### How do I add an operation?

Add a family entry and `Op` member in `mu/stitch.py`, a shape rule in
`ShapeInference`, a dtype rule through `mu/dtype.py`, a reference implementation
in `mu/executor/interpreter.py`, and a gradient rule in `Tensor._vjp` (or an
explicit deferral). Add differential and gradcheck tests. If it needs a compiled
kernel, extend the single `Region` IR and its C/Metal lowering support.

### How do I reproduce the benchmarks?

See [Performance](performance.md). Use the same workload, batch, cache state,
and host.
