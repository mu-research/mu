# mu

`mu` is an early-stage ML framework for training neural networks on CPU. It
gives you a PyTorch-like API, a lazy graph, and a compiled C backend, with zero
runtime dependencies.

It is research code: a good fit for learning how a framework works, hacking on
the full stack, and small-batch training experiments. It is not yet a drop-in
replacement for a full framework.

## Why mu

- **Familiar training.** Define a `Module`, call `loss.backward()`, and step an
  optimizer — the loop looks like PyTorch.
- **Lazy, fused, compiled.** Ops build a graph; the scheduler fuses it and
  compiles C kernels. You get compiled execution without writing kernels.
- **Zero runtime dependencies.** Pure Python plus generated C and a system C
  compiler. Nothing extra to install at import time.
- **Compact and hackable.** The tensor frontend, graph, scheduler, executor, C
  backend, and device layer are in one readable package, with the dependency
  direction enforced by tests.
- **Whole-step capture.** `CompiledStep` captures forward, backward, and the
  optimizer update into one replayable program.
- **Practical speed.** The reference MLP at batch 32 runs 5 steps in 0.43 s
  warm and 0.94 s cold on a laptop CPU.
- **Built to grow.** A device seam already separates compilation, allocation,
  and execution, so GPU backends can be added without rewriting the stack.

> **Backend status:** CPU only today (macOS and Linux). GPU backends are
> planned but not implemented yet.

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

### Direct (master)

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
- `mu/stitch/` — the semantic graph
- `mu/scheduler/` — fusion into kernel groups
- `mu/kernel_ir.py` and `mu/backends/` — kernel IR, C lowering, and runtime
- `mu/executor/` — reference interpreter and replay
- `mu/device/` — compile, load, and allocate
- `mu/nn/` — layers, losses, and optimizers

## Development

```sh
uv run pytest -q             # full suite (must stay green)
uv run ruff check .          # lint
uv run ruff format --check . # formatting
uv run mypy                  # type checking
```

## Contributing

Contributions are welcome. Keep the suite green, add a test for every behavior
change, and measure before optimizing.

## License

MIT — see `LICENSE`.
