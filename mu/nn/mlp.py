"""SwiGLU gated MLP: `down_proj(silu(gate_proj(x)) * up_proj(x))`."""

from mu.nn.activation import silu
from mu.nn.linear import Linear
from mu.nn.module import Module, _check_module_dtype
from mu.nn.quant import QuantizedLinear, _check_group_size
from mu.tensor import DType, Tensor, dtypes

__all__ = ["SwiGLU"]


class SwiGLU(Module):
    """Gated MLP block with SiLU activation and optional linear biases."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        *,
        bias: bool = False,
        backend: str = "c",
        dtype: DType = dtypes.float32,
        quant_group_size: int | None = None,
    ) -> None:
        super().__init__()
        _check_module_dtype(dtype, "SwiGLU")
        if quant_group_size is not None:
            _check_group_size(quant_group_size)
        self.dtype = dtype
        self.quant_group_size = quant_group_size
        if d_model <= 0 or d_ff <= 0:
            raise ValueError(f"SwiGLU needs positive sizes, got {(d_model, d_ff)}")
        self.d_model = d_model
        self.d_ff = d_ff
        self.gate_proj: Linear | QuantizedLinear
        self.up_proj: Linear | QuantizedLinear
        self.down_proj: Linear | QuantizedLinear
        if quant_group_size is None:
            self.gate_proj = Linear(
                d_model, d_ff, bias=bias, backend=backend, dtype=dtype
            )
            self.up_proj = Linear(
                d_model, d_ff, bias=bias, backend=backend, dtype=dtype
            )
            self.down_proj = Linear(
                d_ff, d_model, bias=bias, backend=backend, dtype=dtype
            )
        else:
            self.gate_proj = QuantizedLinear(
                d_model,
                d_ff,
                group_size=quant_group_size,
                bias=bias,
                dtype=dtype,
                backend=backend,
            )
            self.up_proj = QuantizedLinear(
                d_model,
                d_ff,
                group_size=quant_group_size,
                bias=bias,
                dtype=dtype,
                backend=backend,
            )
            self.down_proj = QuantizedLinear(
                d_ff,
                d_model,
                group_size=quant_group_size,
                bias=bias,
                dtype=dtype,
                backend=backend,
            )

    def forward(self, x: Tensor) -> Tensor:
        """Apply gated SiLU MLP over the trailing feature dim."""
        return self.down_proj(silu(self.gate_proj(x)) * self.up_proj(x))
