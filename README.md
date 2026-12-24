# mu

`mu` is an early-stage ML framework for training neural networks. It gives
you a PyTorch-like API (`Tensor`, `Module`, `backward`, `SGD`) backed by a lazy
graph and a compiled C backend, with zero runtime dependencies.

It is research code: a good fit for learning how a framework works, hacking on
the full stack, and small-batch training experiments. It is not yet a drop-in
replacement for a full framework.

## Why mu

- **Familiar API, lazy execution.** Define a `Module`, call `loss.backward()`,
  and step an optimizer using PyTorch-style names; operations build a graph and
  compile/run only when a value is realized.
- **Fused and compiled.** The scheduler fuses the graph and lowers it to C
  kernels. You get compiled execution without writing kernels.
- **Zero runtime dependencies.** Pure Python plus generated C and a system C
  compiler. Nothing extra to install at import time.
- **Compact and hackable.** The tensor frontend, graph, scheduler, executor, C
  backend, and device layer are in one readable package, with the dependency
  direction enforced by tests.
- **Whole-step capture.** `CompiledStep` captures forward, backward, and the
  optimizer update into one replayable program.
- **Traceable by design.** `Tensor.tap` names intermediate activations for
  capture, derived monitoring, and causal interventions, with `stop_grad` as a
  gradient barrier. Inactive taps are no-ops.
- **Practical speed.** The reference MLP at batch 32 runs 5 steps in about
  0.05 s warm and 0.7 s cold on the development host.
- **Built to grow.** A device seam already separates compilation, allocation,
  and execution, so GPU backends can be added without rewriting the stack.

> **Backend status:** CPU (`backend="c"`) is the default on macOS and Linux.
> An experimental Apple Silicon Metal spike (Steps 1a–1c) supports opt-in
> static `float32` forward lowering (elementwise/reduction/matmul/PAD/copy,
> fused LayerNorm and Attention), multi-output Attention backward, tracing,
> and captured `Program` replay; the full GPU backend remains planned.

## Documentation

- [Getting started](docs/getting-started.md)
- [Build and train an MLP](docs/tutorial-mlp.md)
- [Architecture](docs/architecture.md)
- [API reference](docs/api/)
- [Performance](docs/performance.md)
- [Trace & interpretability](docs/trace-interpretability.md)
- [Limitations](docs/limitations.md)
- [Contributing](CONTRIBUTING.md)
- [Workflow](docs/workflow.md)
- [Changelog](CHANGELOG.md)

## How to build a neural net with mu

```python
import random

from mu.nn import Linear, MSELoss, Module, SGD
from mu.tensor import Tensor


class MLP(Module):
    def __init__(self):
        super().__init__()
        self.l1 = Linear(2, 8)
        self.l2 = Linear(8, 1)

    def forward(self, x):
        h = self.l1(x)
        return self.l2(h * h)


data = [[random.uniform(-2, 2), random.uniform(-2, 2)] for _ in range(32)]
target = [[x * x - y] for x, y in data]

net, loss_fn = MLP(), MSELoss()
opt = SGD(net.parameters(), lr=0.02)

for step in range(20):
    opt.zero_grad()
    loss = loss_fn(net(Tensor(data)), Tensor(target))
    loss.backward()
    opt.step()

print(f"final loss: {loss.item():.4f}")
```

The standalone version lives in `examples/train_mlp.py`:

```sh
python examples/train_mlp.py
```

## Installation

Until there is a PyPI release, install from source.

### From source

```sh
git clone https://github.com/mu-research/mu.git
cd mu
python3 -m pip install -e .
```

### Direct (main)

```sh
python3 -m pip install git+https://github.com/mu-research/mu.git
```

Requires Python 3.12+ and a system C compiler (`cc`, `gcc`, or `clang`) on
macOS or Linux. Windows is not supported. The runtime has no Python
dependencies; NumPy is used only by tests and benchmarks.

## Project layout

Everything importable lives under `mu/`, split into layers that only depend
downward:

- `mu/tensor/` — public `Tensor` API and autograd
- `mu/stitch.py` — the semantic graph (`Node`, `Op`, `Stitch`)
- `mu/scheduler.py` — fusion into `KernelCandidate` groups and region selection
- `mu/region_ir.py` — the single `Region` execution IR
- `mu/region_groups.py` / `mu/region_builders.py` — composed-group and fused-region builders
- `mu/region_match.py` / `mu/regions.py` — structural matching and fusion policy
- `mu/backends/` — C lowering and compiled-region runtime
- `mu/executor/` — reference interpreter, planning, capture, and replay
- `mu/trace.py` — tracing taps, derived monitors, interventions, `stop_grad`
- `mu/device/` — compile, load, and allocate
- `mu/nn/` — layers, losses, and optimizers
- `docs/` — public documentation and API reference

## Development

```sh
uv sync                  # create/update the local environment
./scripts/check.sh       # all gates: ruff, format, mypy, pytest
```

Or run the gates individually:

```sh
uv run pytest -q             # full suite (must stay green)
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy                  # type checking
```

New contributors should start with [CONTRIBUTING.md](CONTRIBUTING.md),
[the workflow](docs/workflow.md), and [the architecture](docs/architecture.md).

## Roadmap

CPU-only today. Next areas, in no fixed order: release automation and PyPI
publishing; more examples and docs; wider op and model coverage (convolution,
attention masking, more optimizers); data loading and persistence; and the
first GPU backend behind the existing device seam. Performance work stays
measure-first: one lever at a time on a named workload. Distributed execution
and a full PyTorch-compatible API are not goals for now.

## Contributing

Contributions are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md) for setup,
gates, and PR expectations, and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for
community guidelines. Keep the suite green, add a test for every behavior
change, and measure before optimizing. Report security issues privately per
[SECURITY.md](SECURITY.md).

## License

MIT — see `LICENSE`.
