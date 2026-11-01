"""Trainable leaf parameter."""

from mu.tensor import Tensor


class Parameter(Tensor):
    """A Tensor whose `requires_grad` is True.

    Accepts nested data/scalars, or an existing leaf Tensor (whose
    `requires_grad` is switched on in place).
    """

    def __init__(self, data=None, **kwargs):
        if isinstance(data, Tensor):
            # requires_grad_ raises for non-leaves, so no Op import is needed.
            data.requires_grad_(True)
            super().__init__(
                node=data.node,
                shape=data.shape,
                dtype=data.dtype,
                buffer=data.buffer,
                strides=data.strides,
            )
        else:
            kwargs["requires_grad"] = True
            super().__init__(data, **kwargs)
