"""Minimal neural-network surface over lazy Tensors.

Stays dependency-free (stdlib only): parameter init uses `random.gauss`.
Covers exactly what the reference workload needs — no more until a second
workload demands it.
"""

from mu.tensor import Tensor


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
