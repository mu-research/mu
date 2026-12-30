# mu documentation

`mu` is a lightweight machine learning framework for training and inference:
lazy tensors, reverse-mode autograd, a compiled C backend, neural-network and
decoder models, LLM inference utilities, and safetensors checkpoint loading —
with zero runtime dependencies.

> **Status:** CPU (`backend="c"`) is the default on macOS and Linux; an
> optional Apple Silicon Metal backend (`backend="metal"`) covers supported
> inference regions. Pre-1.0: the public API may change between releases. See
> [Limitations](limitations.md) for the current scope.

## Start here

- [Getting started](getting-started.md) — install, first tensor, first run.
- [Build and train an MLP](tutorial-mlp.md) — a complete training loop.
- [Limitations](limitations.md) — supported features and known gaps.

## API reference

- [Tensor](api/tensor.md) — construction, arithmetic, matmul, reductions,
  views, dtypes, casting, gather, pad, slice writes, realization, autograd,
  tracing taps.
- [nn](api/nn.md) — `Module`, layers, activations, transformer blocks,
  `DecoderLM`, KV caches, quantization, losses, optimizers, parameters.
- [LLM inference & checkpoints](api/llm.md) — `mu.io` safetensors reading,
  `mu.llm` config mapping and `load_hf_decoder`, and inference workflows.
- [CompiledStep](api/compiled-step.md) — capture and replay a whole training
  iteration.
- [CompiledDecode](api/compiled-decode.md) — capture and replay single-token
  decode over a KV cache.

## Understand the system

- [Architecture](architecture.md) — graph, scheduler, region IR, backends,
  device seam.
- [Trace & interpretability](trace-interpretability.md) — Layer 1 taps,
  derived monitors, interventions, `stop_grad`.
- [Performance](performance.md) — workloads, commands, measured numbers, and
  how to reproduce them.
- [Workflow](workflow.md) — change loop, gates, and contract triggers.

### Design notes and completed contracts

These documents record design decisions and stage-specific measurements.
They are historical context; the guides and API pages above describe the
current public surface.

- [Lowering IR roadmap](lowering-ir.md) — target IR and staged migration.
- [Region IR contract](region-ir.md) — fused-region descriptor, legality, and
  gates.
- [Single lowering IR contract](single-ir-contract.md) — migration of
  composed groups onto the one region IR.
- [Symbolic shapes & KV-cache contract](symbolic-kv-contract.md) — symbolic
  dimensions, persistent state, and KV-cache decode across CPU and Metal.
- [Duplication audit](duplication-audit.md) — where one decision is
  implemented more than once and which copies are deliberate.

## Community

- [Contributing](../CONTRIBUTING.md) — development setup, gates, PR
  expectations.
- [Code of Conduct](../CODE_OF_CONDUCT.md).
- [Security Policy](../SECURITY.md).
- [Changelog](../CHANGELOG.md) — notable changes and release notes.

## API conventions

### Imports

```python
from mu import (
    CompiledDecode,
    CompiledStep,
    Tensor,
    TraceContext,
    enable_grad,
    inference_mode,
    is_grad_enabled,
    no_grad,
    trace,
)
from mu.nn import (
    DecoderConfig,
    DecoderLM,
    GroupedQueryAttention,
    Linear,
    MSELoss,
    Module,
    QuantizedKVCache,
    QuantizedLinear,
    SGD,
    StandardKVCache,
    TransformerBlock,
    TransformerLM,
    make_kv_cache,
)
from mu.dtype import dtypes
from mu.io import SafeTensorsReader, load_safetensors
from mu.llm import decoder_config_from_hf, load_hf_decoder
```

`mu.tensor` re-exports `Tensor`, `CompiledStep`, `CompiledDecode`, and the
gradient modes. The stable entry points are `mu`, `mu.nn`, `mu.io`,
`mu.llm`, and `mu.dtype`; deeper modules are implementation details.

### Laziness

A tensor operation builds a graph node; it does not compute. Values are produced
by `tolist()`, `item()`, `realize()`, or `backward()`.

### Backends

`backend="c"` is the default compiled CPU backend. `backend="interp"` runs the
reference interpreter and is the correctness oracle; use it to isolate a
lowering or codegen bug. On Apple Silicon, `backend="metal"` enables the
optional Metal backend for supported inference regions. Some reduction-heavy
paths require explicitly passing `allow_f32_reduction_accum=True` to
`Executor` when driving the compiled backend directly; `CompiledDecode` enables
the appropriate accumulation policy itself.

### Shapes and dtypes

Shapes are tuples of dimensions. Most eager/public APIs use concrete integer
shapes; symbolic dimensions (`mu.dim.Var`) power compiled single-token decode
via `CompiledDecode`. Elementwise operations broadcast. `matmul` requires
rank >= 2 and identical leading batch dims; batch broadcasting is not
implemented.

Python floats and `zeros`/`ones`/`randn` default to `float32`. `dtypes` defines
`bool`, `int8`, `uint8`, `int16`, `int32`, `uint32`, `int64`, `float16`,
`bfloat16`, `float32`, and `float64`. Module layers accept `dtype` in
`{float32, float16, bfloat16}`. Unsigned tensors are storage/inference dtypes
and are rejected in arithmetic, reductions, and `matmul`.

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
