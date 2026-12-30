# Build and train an MLP

This tutorial matches [`examples/train_mlp.py`](../examples/train_mlp.py). It
trains a small MLP to fit `y = x0 * x0 - x1` on random inputs.

## The full program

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


def main():
    random.seed(1)
    data = [[random.uniform(-2, 2), random.uniform(-2, 2)] for _ in range(32)]
    target = [[x * x - y] for x, y in data]

    net, loss_fn = MLP(), MSELoss()
    opt = SGD(net.parameters(), lr=0.02)
    first = None

    for step in range(20):
        opt.zero_grad()
        loss = loss_fn(net(Tensor(data)), Tensor(target))
        loss.backward()
        val = loss.item()
        opt.step()
        first = val if first is None else first
        if step % 5 == 0:
            print(f"step {step}: loss {val:.4f}")

    print(f"done: {first:.4f} -> {val:.4f}")


if __name__ == "__main__":
    main()
```

Run it with:

```sh
python examples/train_mlp.py
```

With the fixed seed the demo prints a loss that falls from about `7.2218` at
step 0 to about `0.7653` after the final step.

## What each part does

- `Module` tracks the `Linear` submodules and their `Parameter` tensors that
  you assign as attributes. `net.parameters()` returns all of them.
- `Linear(2, 8)` is a dense layer with weight shape `(2, 8)` and bias shape
  `(8,)`. It computes `x @ weight + bias`. Initialization is `N(0, 1) * 0.5 /
  sqrt(fan_in)` with zero bias.
- `MSELoss()` computes the mean squared error over all elements. Input and
  target shapes must match.
- `SGD(net.parameters(), lr=0.02)` validates that every parameter requires
  gradients and reuses one compile session across steps.

The loop is the standard four steps:

1. `opt.zero_grad()` clears the previous gradients.
2. `net(...)` and `loss_fn(...)` build a lazy graph.
3. `loss.item()` realizes the loss; `loss.backward()` differentiates it.
4. `opt.step()` realizes the updates and copies them into the parameter buffers
   in place.

`loss.item()` realizes the graph on the first step; later steps reuse compiled
kernels from the on-disk cache.

## Compile the whole training step

For repeated training you can capture forward, backward, and the optimizer
update into one replayable program:

```python
import random

from mu.nn import Linear, MSELoss, SGD
from mu.tensor import CompiledStep, Tensor

random.seed(0)
l1, l2 = Linear(2, 4), Linear(4, 1)
opt = SGD(l1.parameters() + l2.parameters(), lr=0.05)
loss_fn = MSELoss()
step = CompiledStep(lambda x, t: loss_fn(l2(l1(x)), t), opt)

x = Tensor([[1.0, 2.0], [3.0, 4.0]])
t = Tensor([[1.0], [0.0]])
for _ in range(5):
    loss = step(x, t)

print(loss, step.captures)  # loss is a float; captures == 1 after the first call
```

The first call captures the program; later calls replay it with new input
buffers. If the graph is unsupported, `CompiledStep` falls back to the normal
loop. See [CompiledStep](api/compiled-step.md) for the full contract.

## Next steps

- [Tensor API](api/tensor.md)
- [nn API](api/nn.md)
- [LLM inference & checkpoints](api/llm.md)
- [CompiledStep](api/compiled-step.md)
- [CompiledDecode](api/compiled-decode.md)
- [Architecture](architecture.md)
