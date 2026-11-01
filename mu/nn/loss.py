"""Mean-squared-error loss over all elements."""

from mu.nn.module import Module
from mu.tensor import Tensor


class MSELoss(Module):
    """`((y - t) * (y - t)).sum() / numel`, matching the reference workload."""

    def forward(self, y: Tensor, t: Tensor) -> Tensor:
        """Mean of squared elementwise errors."""
        if y.shape != t.shape:
            raise ValueError(
                f"MSELoss needs matching shapes, got {y.shape} vs {t.shape}"
            )
        n = 1
        for dim in y.shape:
            n *= dim
        return ((y - t) * (y - t)).sum() / float(n)
