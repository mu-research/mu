"""GELU with the tanh approximation."""

from mu.nn.module import Module
from mu.tensor import Tensor

_SQRT_2_OVER_PI = 0.7978845608028654
_CUBIC = 0.044715


class GELU(Module):
    """`0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`.

    The tanh form, not the erf form: it is built from ops the framework
    already lowers (`tanh`, `mul`, `add`), so it compiles end to end.
    """

    def forward(self, x: Tensor) -> Tensor:
        """GELU (tanh approximation) elementwise."""
        inner = (x + x * x * x * _CUBIC) * _SQRT_2_OVER_PI
        return 0.5 * x * (1.0 + inner.tanh())
