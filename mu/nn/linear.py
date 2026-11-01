"""Linear layer: y = x @ weight + bias."""

import math
import random

from mu.nn.module import Module
from mu.nn.parameter import Parameter
from mu.tensor import Tensor


class Linear(Module):
    """Dense layer with Gaussian init matching the reference workload.

    Weights are `N(0, 1) * 0.5 / sqrt(fan_in)`, biases are zero — the same
    recipe `bench/compare.py` uses, so module training matches it exactly.
    """

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        if in_features <= 0 or out_features <= 0:
            raise ValueError(
                f"Linear needs positive features, got {(in_features, out_features)}"
            )
        scale = 0.5 / math.sqrt(in_features)
        weight = [
            [random.gauss(0.0, 1.0) * scale for _ in range(out_features)]
            for _ in range(in_features)
        ]
        self.weight = Parameter(weight)
        self.bias = Parameter([0.0] * out_features) if bias else None

    def forward(self, x: Tensor) -> Tensor:
        """y = x @ weight (+ bias); leading dims pass through unchanged."""
        in_features, out_features = self.weight.shape
        if not x.shape or x.shape[-1] != in_features:
            raise ValueError(
                f"Linear({in_features}, {out_features}) got shape {x.shape}"
            )
        if len(x.shape) == 2:
            out = x.matmul(self.weight)
            return out + self.bias if self.bias is not None else out
        lead = tuple(x.shape[:-1])
        flat = x.reshape(-1, in_features)
        out = flat.matmul(self.weight)
        if self.bias is not None:
            out = out + self.bias
        return out.reshape(*lead, out_features)
