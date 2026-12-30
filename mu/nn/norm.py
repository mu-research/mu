"""LayerNorm and RMSNorm over trailing dims."""

import math

from mu.nn.module import Module, _check_module_dtype
from mu.nn.parameter import Parameter
from mu.tensor import DType, Tensor, dtypes


class LayerNorm(Module):
    """Pre-norm layer norm over the trailing `normalized_shape` dims.

    Uses the centered form `mean((x - mean)^2)` for the biased (population)
    variance: it stays non-negative where `mean(x^2) - mean(x)^2` can round
    below zero, and it needs no clamp (there is no pairwise max yet).
    """

    weight: "Tensor | None"
    bias: "Tensor | None"

    def __init__(
        self,
        normalized_shape,
        eps: float = 1e-5,
        elementwise_affine: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        normalized_shape = tuple(normalized_shape)
        if not normalized_shape or any(d <= 0 for d in normalized_shape):
            raise ValueError(f"LayerNorm needs positive dims, got {normalized_shape}")
        self.normalized_shape = normalized_shape
        self.eps = float(eps)
        if elementwise_affine:
            self.weight = Parameter(Tensor.ones(*normalized_shape))
            self.bias = Parameter(Tensor.zeros(*normalized_shape))
        else:
            self.weight = None
            self.bias = None

    def forward(self, x: Tensor) -> Tensor:
        """Normalize `x` over its trailing dims: `(x - mu) / sqrt(var + eps)`."""
        rank = len(x.shape)
        k = len(self.normalized_shape)
        if k > rank or tuple(x.shape[rank - k :]) != self.normalized_shape:
            raise ValueError(f"LayerNorm{self.normalized_shape} got shape {x.shape}")
        dims = tuple(range(rank - k, rank))
        centered = x - Tensor._expand_reduced(x.mean(dim=dims), x.shape, dims)
        var = (centered * centered).mean(dim=dims)
        out = centered / Tensor._expand_reduced((var + self.eps).sqrt(), x.shape, dims)
        if self.weight is None or self.bias is None:
            return out
        return out * self.weight + self.bias


class RMSNorm(Module):
    """Root-mean-square layer norm over the last dim: `x / rms(x) * weight`."""

    def __init__(
        self,
        dim: int,
        eps: float = 1e-6,
        *,
        backend: str = "c",
        dtype: DType = dtypes.float32,
    ) -> None:
        super().__init__()
        _check_module_dtype(dtype, "RMSNorm")
        self.dtype = dtype
        if isinstance(dim, bool) or not isinstance(dim, int) or dim <= 0:
            raise ValueError(f"RMSNorm needs a positive int dim, got {dim!r}")
        if (
            isinstance(eps, bool)
            or not isinstance(eps, (int, float))
            or not math.isfinite(eps)
            or eps <= 0
        ):
            raise ValueError(f"RMSNorm needs positive finite eps, got {eps!r}")
        self.dim = dim
        self.eps = float(eps)
        weight = Tensor.zeros(dim, dtype=dtype, backend=backend)
        weight.copy_(Tensor.ones(dim, dtype=dtype))
        self.weight = Parameter(weight)

    def forward(self, x: Tensor) -> Tensor:
        """Normalize the last dim with `mean(x^2) + eps` and scale by weight."""
        if not isinstance(x, Tensor):
            raise TypeError(f"RMSNorm needs a Tensor, got {type(x).__name__}")
        if len(x.shape) < 1 or x.shape[-1] != self.dim:
            raise ValueError(f"RMSNorm({self.dim}) got shape {x.shape}")
        rank = len(x.shape)
        x32 = x.cast(dtypes.float32)
        mean_sq = (x32 * x32).mean(dim=rank - 1)
        normed = x32 / (mean_sq + self.eps).sqrt().reshape(*x.shape[:-1], 1).expand(
            *x.shape
        )
        return normed.cast(x.dtype) * self.weight
