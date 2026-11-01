"""LayerNorm: normalize over trailing dims, then scale and shift."""

from mu.nn.module import Module
from mu.nn.parameter import Parameter
from mu.tensor import Tensor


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
