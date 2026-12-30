"""Minimal neural-network surface over lazy Tensors.

Stays dependency-free (stdlib only): parameter init uses `random.gauss`.
Covers exactly what the reference workload needs — no more until a second
workload demands it.
"""

from mu.tensor import DType, Tensor, dtypes

_MODULE_DTYPES = (dtypes.float32, dtypes.float16, dtypes.bfloat16)


def _check_module_dtype(dtype, owner: str) -> DType:
    if not isinstance(dtype, DType):
        raise TypeError(f"{owner} dtype must be a DType, got {dtype!r}")
    if dtype not in _MODULE_DTYPES:
        raise ValueError(
            f"{owner} dtype must be float32, float16, or bfloat16, got {dtype!r}"
        )
    return dtype


class Module:
    """A container of Tensors and submodules with a forward pass."""

    _tensors: dict
    _modules: dict

    def __init__(self) -> None:
        object.__setattr__(self, "_tensors", {})
        object.__setattr__(self, "_modules", {})

    def __setattr__(self, name: str, value) -> None:
        known = self.__dict__.get("_modules") is not None
        if known and isinstance(value, Module):
            self._modules[name] = value
        elif known and isinstance(value, Tensor):
            self._tensors[name] = value
        object.__setattr__(self, name, value)

    def forward(self, *args, **kwargs):
        """Compute the module output; override in subclasses."""
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        return self.forward(*args, **kwargs)

    def parameters(self) -> list:
        """All Tensors in this module and its submodules."""
        params = list(self._tensors.values())
        for module in self._modules.values():
            params += module.parameters()
        return params

    def named_parameters(self) -> list:
        """(dotted name, Tensor) pairs, submodules prefixed like `l1.weight`."""
        named = [(name, t) for name, t in self._tensors.items()]
        for prefix, module in self._modules.items():
            named += [(f"{prefix}.{name}", t) for name, t in module.named_parameters()]
        return named

    def zero_grad(self) -> None:
        """Clear gradients on all parameters."""
        for param in self.parameters():
            param.zero_grad()
