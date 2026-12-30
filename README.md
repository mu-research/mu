# mu

[![CI](https://github.com/mu-research/mu/actions/workflows/ci.yml/badge.svg)](https://github.com/mu-research/mu/actions/workflows/ci.yml)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

`mu` is a lightweight machine learning framework for Python with a familiar
PyTorch-style API for building, training, and running models.

## Design philosophy

Optimize at each stage with the information available at that stage — not too
early and not too late.

## Installation

**Requirements:** Python 3.12+, macOS or Linux, and a C compiler (`cc`, `gcc`,
or `clang`). Windows is not supported yet.

`mu` is not yet published on PyPI, so install from source:

```sh
git clone https://github.com/mu-research/mu.git
cd mu
python3 -m pip install -e .
```

Or install directly from the default branch:

```sh
python3 -m pip install git+https://github.com/mu-research/mu.git
```

## Quick start

```python
from mu import Tensor

x = Tensor([[1.0, 2.0], [3.0, 4.0]])
print((x + 1.0).tolist())
print((x @ x).tolist())
```

Train a small model with [`examples/train_mlp.py`](examples/train_mlp.py):

```python
import random

from mu import Tensor
from mu.nn import Linear, MSELoss, Module, SGD


class MLP(Module):
    def __init__(self):
        super().__init__()
        self.l1 = Linear(2, 8)
        self.l2 = Linear(8, 1)

    def forward(self, x):
        h = self.l1(x)
        return self.l2(h * h)


def main():
    random.seed(1)
    data = [[random.uniform(-2, 2), random.uniform(-2, 2)] for _ in range(32)]
    target = [[x * x - y] for x, y in data]

    net = MLP()
    loss_fn = MSELoss()
    opt = SGD(net.parameters(), lr=0.02)

    for step in range(20):
        opt.zero_grad()
        loss = loss_fn(net(Tensor(data)), Tensor(target))
        loss.backward()
        val = loss.item()
        opt.step()
        if step % 5 == 0:
            print(f"step {step}: loss {val:.4f}")

    print(f"done: loss {val:.4f}")


if __name__ == "__main__":
    main()
```

Run the examples:

```sh
python examples/train_mlp.py
python examples/train_tiny_lm.py
```

## Documentation

- [Getting started](docs/getting-started.md)
- [Build and train an MLP](docs/tutorial-mlp.md)
- API reference:
  - [Tensor](docs/api/tensor.md)
  - [nn](docs/api/nn.md)
  - [LLM inference & checkpoints](docs/api/llm.md)
  - [CompiledStep](docs/api/compiled-step.md)
  - [CompiledDecode](docs/api/compiled-decode.md)
- [Architecture](docs/architecture.md)
- [Performance](docs/performance.md)
- [Limitations](docs/limitations.md)
- [Contributing](CONTRIBUTING.md) · [Workflow](docs/workflow.md) ·
  [Changelog](CHANGELOG.md)

## Project status

- **Version:** pre-1.0. The public API may change between releases.
- **Platforms:** macOS and Linux.
- **Backends:** CPU (`backend="c"`) is the default and complete training path;
  an optional Apple Silicon Metal backend (`backend="metal"`) accelerates
  supported forward/inference regions; `backend="interp"` runs the reference
  interpreter.
- **Scope:** `mu` is not a drop-in replacement for PyTorch. See
  [Limitations](docs/limitations.md) for the supported surface and known gaps.

## Development

```sh
uv sync                  # create/update the development environment
./scripts/check.sh       # lint, format, type-check, and test
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidelines,
[CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) for community expectations, and
[SECURITY.md](SECURITY.md) for reporting security issues.

## License

MIT — see [LICENSE](LICENSE).
