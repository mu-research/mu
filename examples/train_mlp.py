"""mu demo: train a tiny MLP with the nn surface.

Usage: uv run python examples/train_mlp.py
"""

import random

from mu.nn import MSELoss, Linear, Module, SGD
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
