"""Learned positional encoding: add a trainable per-position offset."""

import random

from mu.nn.module import Module
from mu.nn.parameter import Parameter
from mu.tensor import Tensor


class PositionalEncoding(Module):
    """Additive learned positions for `(..., seq, d_model)` inputs.

    Holds one `Parameter` table `(max_seq, d_model)`; forward adds the first
    `S` rows, broadcast over any leading dims. Standalone so `t1` (which has
    no positions) is unaffected.
    """

    def __init__(self, max_seq: int, d_model: int) -> None:
        super().__init__()
        if max_seq <= 0 or d_model <= 0:
            raise ValueError(
                f"PositionalEncoding needs positive sizes, got {(max_seq, d_model)}"
            )
        self.max_seq = max_seq
        self.d_model = d_model
        table = [
            [random.gauss(0.0, 1.0) * 0.02 for _ in range(d_model)]
            for _ in range(max_seq)
        ]
        self.table = Parameter(table)

    def forward(self, x: Tensor, pos=0) -> Tensor:
        """Add positional offsets to `x` starting at `pos`."""
        if not isinstance(x, Tensor):
            raise TypeError(
                f"PositionalEncoding needs a Tensor, got {type(x).__name__}"
            )
        if len(x.shape) < 2:
            raise ValueError(f"PositionalEncoding needs rank >= 2, got {x.shape}")
        s, d = x.shape[-2], x.shape[-1]
        if d != self.d_model:
            raise ValueError(
                f"PositionalEncoding({self.max_seq}, {self.d_model}) got d_model {d}"
            )
        if isinstance(s, int) and isinstance(pos, int) and pos + s > self.max_seq:
            raise ValueError(f"seq len {s} exceeds max_seq {self.max_seq}")
        return x + self.table.narrow(0, pos, s)
