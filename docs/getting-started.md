# Getting started

## Requirements

- Python 3.12 or newer
- macOS or Linux
- A system C compiler: `cc`, `gcc`, or `clang`

Windows is not supported yet. The runtime has no Python dependencies; kernels
are generated as C and compiled with the system compiler on first use.

`mu` is not published on PyPI, so `pip install mu` will not install this
project.

## Install from source

```sh
git clone https://github.com/mu-research/mu.git
cd mu
python3 -m pip install -e .
```

Or install directly from the default branch:

```sh
python3 -m pip install git+https://github.com/mu-research/mu.git
```

If you develop with [`uv`](https://docs.astral.sh/uv/):

```sh
uv sync
```

## First tensor

```python
from mu import Tensor

a = Tensor([[1.0, 2.0]])
b = Tensor([[3.0], [4.0]])

print((a @ b).tolist())  # [[11.0]]
```

Tensors are lazy. Operations build a graph; values are produced when you ask
for them (`tolist`, `item`, `realize`, `backward`) or when an operation needs a
result.

```python
x = Tensor([1.0, 2.0])
y = x + 1.0

print(y)  # Tensor(lazy, shape=(2,), dtype=float32)
print(y.tolist())  # [2.0, 3.0]
```

## Train a model

The shortest complete example is [`examples/train_mlp.py`](../examples/train_mlp.py):

```sh
python examples/train_mlp.py
```

It builds a two-layer MLP with `mu.nn`, trains it with SGD, and prints a loss
that falls from about 7.2 to about 0.77 over 20 steps. The
[MLP tutorial](tutorial-mlp.md) walks through the same code line by line.

## Run the test suite

```sh
uv run pytest -q
```

Other gates used by CI:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

## Next steps

- [Build and train an MLP](tutorial-mlp.md)
- [Tensor API](api/tensor.md)
- [nn API](api/nn.md)
- [CompiledStep](api/compiled-step.md)
- [Architecture](architecture.md)
- [Limitations](limitations.md)
