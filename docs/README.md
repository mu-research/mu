# mu documentation

`mu` is an early-stage ML framework for CPU training: lazy tensors, reverse-mode
autograd, and a compiled C backend with zero runtime dependencies.

> **Status:** CPU only (macOS and Linux), pre-1.0, API still moving.

## Start here

- [Getting started](getting-started.md) — install, first tensor, first run.
- [Build and train an MLP](tutorial-mlp.md) — a complete training loop.
- [Limitations](limitations.md) — read this before planning anything serious.

## Understand the system

- [Architecture](architecture.md) — graph, scheduler, region IR, C backend,
  device seam.
- [Lowering IR roadmap](lowering-ir.md) — target IR, staged migration, gates.
- [Fused-region IR contract](region-ir.md) — Stage 3 descriptor, legality, and
  gates.
- [Single lowering IR contract](single-ir-contract.md) — completed migration of
  composed groups onto the one region IR (3.5a-1 through 3.5c).
- [Trace & interpretability contract](trace-interpretability.md) — Layer 1
  taps, derived monitors, interventions, `stop_grad`, and deferred work.
- [Stage 4a symbolic shapes & KV-cache contract](stage4-symbolic-kv-contract.md)
  — proposed symbolic shapes, persistent state, and KV-cache decode across CPU
  and Metal.
- [Duplication audit](duplication-audit.md) — where one decision is implemented
  more than once, which copies are deliberate, and the collapse order.
- [Performance](performance.md) — workloads, commands, measured numbers, and
  how to reproduce them.
- [Contributing](../CONTRIBUTING.md) — development setup, gates, and PR
  expectations.
- [Code of Conduct](../CODE_OF_CONDUCT.md) and
  [Security Policy](../SECURITY.md).
- [Changelog](../CHANGELOG.md) — notable changes and release notes.
- Roadmap notes live in the repository README.

## API reference

- [Tensor](api/tensor.md) — construction, elementwise ops, matmul, reductions,
  views, realization, autograd, tracing taps.
- [nn](api/nn.md) — `Module`, layers, losses, optimizer, parameters.
- [CompiledStep](api/compiled-step.md) — capture and replay a whole training
  iteration.

## API conventions

### Imports

```python
from mu import (
    CompiledStep,
    Tensor,
    TraceContext,
    enable_grad,
    inference_mode,
    no_grad,
    trace,
)
from mu.nn import (
    GELU,
    Linear,
    LayerNorm,
    MSELoss,
    Module,
    MultiHeadAttention,
    Parameter,
    SGD,
    TransformerBlock,
)
from mu.dtype import dtypes
```

`mu.tensor` re-exports `Tensor`, `CompiledStep`, and the gradient modes. The
stable entry points are `mu` and `mu.nn`; deeper modules are implementation
details.

### Laziness

A tensor operation builds a graph node; it does not compute. Values are produced
by `tolist()`, `item()`, `realize()`, or `backward()`.

### Backends

Realization takes `backend="c"` (default) or `backend="interp"`. The C backend
is the fast path. The interpreter is the reference implementation and the
correctness oracle; use it to isolate a lowering or codegen bug.

### Shapes and dtypes

Shapes are tuples of concrete integers at the public boundary. Elementwise
operations broadcast. `matmul` requires rank >= 2 and identical leading batch
dims; batch broadcasting is not implemented.

Python floats and `zeros`/`ones`/`randn` default to float32. `dtypes` defines
`bool`, `int8`, `int16`, `int32`, `int64`, `float16`, `bfloat16`, `float32`, and
`float64`. Float32 is the practical default for training.

### Errors

Shape, dtype, and rank errors raise `ValueError` or `TypeError` at graph-build
time. Unsupported compiled regions raise `mu.region_ir.UnsupportedKernel`; the
executor falls back to the interpreter where it can.

## Project layout

```text
mu/            importable package
tests/         test suite (NumPy as the differential oracle)
bench/         benchmark harness
examples/      runnable examples
docs/          this documentation
```

The runtime has no Python dependencies. NumPy is used only by tests and
benchmarks. A system C compiler (`cc`, `gcc`, or `clang`) is required at run
time because kernels are compiled from generated C.
