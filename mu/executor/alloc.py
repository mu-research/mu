"""Backend-neutral persistent buffer allocation for `Tensor.zeros`."""

from __future__ import annotations

from typing import Any

from mu.backends import get_backend
from mu.dtype import dtypes
from mu.region_ir import UnsupportedKernel
from mu.storage import Buffer

__all__ = ["alloc_zeros"]


def alloc_zeros(shape, dtype: Any = None, backend: str = "c") -> Buffer:
    """Allocate a zero-filled buffer owned by `backend`."""
    if not isinstance(backend, str):
        raise TypeError(f"backend must be a string, got {type(backend).__name__}")
    dtype = dtype or dtypes.float32
    nbytes = dtype.itemsize
    for dim in shape:
        if isinstance(dim, bool) or not isinstance(dim, int) or dim < 0:
            raise TypeError(f"zeros needs concrete non-negative int dims, got {dim!r}")
        nbytes *= dim
    backend_obj = get_backend(backend)
    try:
        buf = backend_obj.alloc_buffer(nbytes, dtype)
    except UnsupportedKernel as exc:
        raise RuntimeError(
            f"backend {backend!r} cannot allocate buffers: {exc}"
        ) from exc
    if not isinstance(buf, Buffer):
        raise TypeError(
            f"backend {backend!r} returned {type(buf).__name__}, not Buffer"
        )
    if nbytes:
        buf.data[:] = bytes(nbytes)
    return buf
