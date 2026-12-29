"""SwiGLU gated MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`."""

from mu.nn.activation import silu
from mu.nn.linear import Linear
from mu.nn.module import Module
from mu.tensor import Tensor

__all__ = ["SwiGLU"]


class SwiGLU(Module):
    """Gated MLP block with SiLU activation and optional linear biases."""

    def __init__(
        self, d_model: int, d_ff: int, *, bias: bool = False, backend: str = "c"
    ) -> None:
        super().__init__()
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"SwiGLU needs positive sizes, got {(d_model, d_ff)}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj = Linear(d_model, d_ff, bias=bias, backend=backend)
        self.up_proj = Linear(d_model, d_ff, bias=bias, backend=backend)
        self.down_proj = Linear(d_ff, d_model, bias=bias, backend=backend)

    def forward(self, x: Tensor) -> Tensor:
        """Apply gated SiLU MLP over the trailing feature dim."""
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
