"""Rotary position embedding (split-half, precomputed float32 tables)."""

from __future__ import annotations

import math

from mu.nn.module import Module
from mu.tensor import Tensor, dtypes

__all__ = ["RoPE"]


class RoPE(Module):
    """Rotate-half RoPE with precomputed `cos`/`sin` tables.

    Tables are `float32` `(max_seq_len, head_dim // 2)` `Op.INPUT` leaves
    allocated on `backend` and kept out of `Module._tensors`.
    """

    def __init__(
        self,
        head_dim: int,
        max_seq_len: int,
        theta: float = 10000.0,
        *,
        interleaved: bool = False,
        backend: str = "c",
    ) -> None:
        super().__init__()
        if interleaved:
            raise NotImplementedError("interleaved RoPE is not implemented in 4b-1")
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError(f"RoPE needs a positive head_dim, got {head_dim!r}")
        if head_dim % 2:
            raise ValueError(f"RoPE needs an even head_dim, got {head_dim}")
        if (
            isinstance(max_seq_len, bool)
            or not isinstance(max_seq_len, int)
            or max_seq_len <= 0
        ):
            raise ValueError(f"RoPE needs a positive max_seq_len, got {max_seq_len!r}")
        if (
            isinstance(theta, bool)
            or not isinstance(theta, (int, float))
            or not math.isfinite(theta)
            or theta <= 0
        ):
            raise ValueError(f"RoPE needs positive finite theta, got {theta!r}")
        self.head_dim = head_dim
        self.max_seq_len = max_seq_len
        self.theta = float(theta)
        half = head_dim // 2
        inv_freq = [self.theta ** (-2.0 * i / head_dim) for i in range(half)]
        cos_rows = []
        sin_rows = []
        for t in range(max_seq_len):
            angles = [float(t) * freq for freq in inv_freq]
            cos_rows.append([math.cos(angle) for angle in angles])
            sin_rows.append([math.sin(angle) for angle in angles])
        cpu_cos = Tensor(cos_rows)
        cpu_sin = Tensor(sin_rows)
        cos = Tensor.zeros(
            max_seq_len,
            half,
            requires_grad=False,
            backend=backend,
        )
        sin = Tensor.zeros(
            max_seq_len,
            half,
            requires_grad=False,
            backend=backend,
        )
        cos.copy_(cpu_cos)
        sin.copy_(cpu_sin)
        self._tables = (cos, sin)

    def forward(self, x: Tensor, pos=0) -> Tensor:
        """Apply split-half RoPE to `x[..., T, head_dim]` starting at `pos`."""
        if not isinstance(x, Tensor):
            raise TypeError(f"RoPE needs a Tensor, got {type(x).__name__}")
        rank = len(x.shape)
        if rank < 2 or x.shape[-1] != self.head_dim:
            raise ValueError(f"RoPE(head_dim={self.head_dim}) got shape {x.shape}")
        t = x.shape[-2]
        half = self.head_dim // 2
        x32 = x.cast(dtypes.float32)
        cos = self._tables[0].narrow(0, pos, t)
        sin = self._tables[1].narrow(0, pos, t)
        cos_b = cos.expand(*x32.shape[:-2], t, half)
        sin_b = sin.expand(*x32.shape[:-2], t, half)
        x1 = x32.narrow(rank - 1, 0, half)
        x2 = x32.narrow(rank - 1, half, half)
        y1 = x1 * cos_b - x2 * sin_b
        y2 = x2 * cos_b + x1 * sin_b
        out = y1.pad(rank - 1, 0, self.head_dim) + y2.pad(rank - 1, half, self.head_dim)
        return out.cast(x.dtype)
