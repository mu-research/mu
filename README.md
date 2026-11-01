# mu

`mu` (by Mu Research) is an early-stage ML framework for CPU training: lazy
tensors, automatic differentiation, and a compiled C backend. It is research
code — suitable for small-batch training experiments, not a general-purpose
framework yet.

The API is PyTorch-inspired with lazy execution — **not** a drop-in PyTorch
replacement. See `docs/notes/FRONTEND.md` for the public contract and known
gaps.

> **Backend status:** CPU only today. The device seam (`Device` / `Allocator` /
> `Compiler`) is in place so GPU backends can be added later; none are
> implemented yet.

## What works

- Lazy `Tensor` graph (matmul, add/sub/mul/div, sum, views), autograd with
  checkpoint sharing, compiled C bundles (2 libraries per training program).
- Whole-step capture (`CompiledStep`): forward + backward + update replayed
  as one program; opt-in stable `.grad` snapshots and in-graph
  `grad_transform` for clipping/scaling.
- `nn` surface: `Module`, `Linear`, `LayerNorm`, `GELU`,
  `MultiHeadAttention`, `TransformerBlock`, `MSELoss`, `Parameter`, `SGD`.
- Reference workload: deep MLP at batch 32 — 0.43 s warm and 0.94 s cold for
  5 steps. See `docs/notes/BENCHMARKS.md` for the measured numbers and method.

## Install

`mu` is not published on PyPI yet, so `pip install mu` will not install this
project. Install from a checkout or from a built wheel:

```sh
pip install .                                # from the repo root
pip install dist/mu-0.1.0-py3-none-any.whl   # from a built wheel
```

Requires Python 3.12+ and a system C compiler (`cc`, `gcc`, or `clang`) on
macOS or Linux. Windows is not supported. The runtime has no Python
dependencies; NumPy is used only by tests and benchmarks.

## Run and develop

```sh
uv run python examples/train_mlp.py  # tiny MLP demo, trains and prints the loss
uv run pytest -q             # full suite (must stay green)
uv run ruff check .          # lint (must stay clean)
uv run ruff format --check . # formatting (must stay clean)
uv run mypy                  # type checking (must stay clean)
```

## Layout

Everything importable lives under `mu/`: `mu/tensor/` (public API) →
`mu/stitch/` (graph) → `mu/scheduler/` (fusion) → `mu/kernel_ir.py` →
`mu/backends/` (C lowering) → `mu/device/` (compile/load/allocate).
`mu/executor/` is the reference interpreter and correctness oracle. Lower
layers never import higher ones; `tests/test_architecture.py` enforces this.
`tests/`, `bench/`, `examples/` and `docs/notes/` stay outside the package and are
not shipped.

## Status and roadmap

`docs/notes/PLAN.md` is the source of truth for what to build next. The CPU
backend is the only one implemented today; GPU backends are planned behind the
existing device seam. Current limits: no convolution, no persistence, no data
loading.

Contributions welcome: pick an open item in `docs/notes/PLAN.md`, keep the suite
green, measure before optimizing.

License: MIT — see `LICENSE`.
