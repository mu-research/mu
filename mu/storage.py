"""Buffers and views.

A `Buffer` owns bytes plus a dtype (`bytearray`, native little-endian,
`struct`-packed; bfloat16 truncates via float32). A `View` is an address
recipe `(base, shape, strides, offset)` over a buffer and never copies.
All dims may be symbolic; indexing requires them resolved (see `concrete`).
"""

from __future__ import annotations

import itertools
import struct

from mu.dim import (
    Expr,
    Var,
    is_contiguous,
    is_one,
    prod,
    resolve,
    resolve_shape,
    strides_for_shape,
)
from mu.dtype import DType, infer_dtype


def _check_dim(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, Var, Expr)):
        raise TypeError(f"{what} must be int or symbolic Dim, got {value!r}")


def _pack_bf16(values):
    out = bytearray()
    for v in values:
        out += struct.pack("<f", float(v))[2:]
    return out


def _unpack_bf16(data, n):
    return [
        struct.unpack("<f", b"\x00\x00" + bytes(data[i * 2 : (i + 1) * 2]))[0]
        for i in range(n)
    ]


def pack(values, dtype):
    values = list(values)
    fmt = dtype.struct_format
    if fmt is None:
        return _pack_bf16(values)
    if not values:
        return bytearray()
    return bytearray(struct.pack(f"<{len(values)}{fmt}", *values))


def unpack(buffer):
    n = buffer.numel
    if n == 0:
        return []
    fmt = buffer.dtype.struct_format
    if fmt is None:
        return _unpack_bf16(buffer.data, n)
    return list(struct.unpack(f"<{n}{fmt}", buffer.data))


class Buffer:
    __slots__ = ("data", "dtype")
    data: bytearray | memoryview
    dtype: DType

    def __init__(self, data, dtype):
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytearray(data)
            if len(raw) % dtype.itemsize:
                raise ValueError(
                    f"{len(raw)} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
                )
            self.data = raw
        else:
            self.data = pack(data, dtype)
        self.dtype = dtype

    @classmethod
    def wrap(cls, data, dtype) -> "Buffer":
        """Share an existing byte buffer under a dtype (no copy)."""
        if not isinstance(data, (bytearray, memoryview)):
            raise TypeError(f"wrap needs writable bytes, got {type(data).__name__}")
        if len(data) % dtype.itemsize:
            raise ValueError(
                f"{len(data)} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
            )
        buffer = cls.__new__(cls)
        buffer.data = data
        buffer.dtype = dtype
        return buffer

    def slice(self, nbytes: int) -> "Buffer":
        """A Buffer over the first `nbytes` bytes (shares memory, no copy)."""
        if nbytes > self.nbytes:
            raise ValueError(f"cannot slice {nbytes} bytes from {self.nbytes}")
        return Buffer.wrap(memoryview(self.data)[:nbytes], self.dtype)

    @property
    def numel(self):
        return len(self.data) // self.dtype.itemsize

    @property
    def nbytes(self):
        return len(self.data)

    def to_list(self):
        return unpack(self)

    def copy_from(self, other: "Buffer") -> None:
        """Overwrite these bytes with `other`'s (same dtype and length)."""
        if self.dtype is not other.dtype:
            raise TypeError(f"cannot copy {other.dtype} into {self.dtype}")
        if self.nbytes != other.nbytes:
            raise ValueError(
                f"cannot copy {other.nbytes} bytes into {self.nbytes} bytes"
            )
        self.data[:] = other.data

    @classmethod
    def from_values(cls, values, dtype=None):
        """Buffer from a flat value list.

        Dtype is inferred unless given. This mirrors leaf Tensor construction,
        so the executor preserves today's observable dtypes. Per-op dtype
        rules are separate work.
        """
        values = list(values)
        return cls(values, dtype if dtype is not None else infer_dtype(values))

    def __repr__(self):
        return f"Buffer(numel={self.numel}, dtype={self.dtype})"

    def __len__(self):
        return self.numel


class Handle:
    """Execution result: semantic node plus realized buffer.

    Passive container shared by the executor and the Tensor frontend
    (Tensor subclasses this). Never builds graph nodes.
    """

    __slots__ = ("node", "shape", "dtype", "buffer", "strides")

    def __init__(self, node, shape, dtype, buffer, strides=None):
        self.node = node
        self.shape = shape
        self.dtype = dtype
        self.buffer = buffer
        self.strides = strides if strides is not None else strides_for_shape(shape)

    @property
    def data(self):
        if self.buffer is None:
            raise RuntimeError(f"{type(self).__name__} is lazy (no buffer yet)")
        if isinstance(self.buffer, View):
            return materialize(self.buffer)
        return self.buffer.to_list()

    def __repr__(self):
        if self.buffer is None:
            return (
                f"{type(self).__name__}(lazy, shape={self.shape}, dtype={self.dtype})"
            )
        return f"{type(self).__name__}({self.data})"


class View:
    __slots__ = ("base", "shape", "strides", "offset")

    def __init__(self, base, shape, strides, offset=0):
        if base is None:
            raise RuntimeError("cannot address an unrealized buffer")
        for d in (*shape, *strides):
            _check_dim(d, "view dims and strides")
        _check_dim(offset, "view offset")
        self.base = base
        self.shape = tuple(shape)
        self.strides = tuple(strides)
        self.offset = offset

    @property
    def numel(self):
        return prod(self.shape)

    @property
    def dtype(self):
        return self.base.dtype

    def __eq__(self, other):
        return (
            isinstance(other, View)
            and self.base is other.base
            and self.shape == other.shape
            and self.strides == other.strides
            and self.offset == other.offset
        )

    def __repr__(self):
        return f"View(shape={self.shape}, strides={self.strides}, offset={self.offset})"


def _parts(source, shape, strides, offset):
    if isinstance(source, View):
        return source.base, source.shape, source.strides, source.offset
    return source, tuple(shape), tuple(strides), offset


def reshape_view(source, shape, strides, offset, new_shape):
    new_shape = tuple(new_shape)
    base, shp, strd, off = _parts(source, shape, strides, offset)
    if prod(shp) != prod(new_shape):
        raise ValueError(f"reshape {shp} -> {new_shape}: element count differs")
    if is_contiguous(shp, strd):
        return View(base, new_shape, strides_for_shape(new_shape), off)
    materialized = Buffer(materialize(View(base, shp, strd, off)), base.dtype)
    return View(materialized, new_shape, strides_for_shape(new_shape), 0)


def permute_view(source, shape, strides, offset, axes):
    axes = tuple(axes)
    if sorted(axes) != list(range(len(shape))):
        raise ValueError(
            f"permute axes {axes} are not a permutation of rank {len(shape)}"
        )
    base, shp, strd, off = _parts(source, shape, strides, offset)
    return View(
        base,
        tuple(shp[a] for a in axes),
        tuple(strd[a] for a in axes),
        off,
    )


def expand_view(source, shape, strides, offset, new_shape):
    new_shape = tuple(new_shape)
    base, shp, strd, off = _parts(source, shape, strides, offset)
    if len(new_shape) < len(shp):
        raise ValueError(f"cannot expand {shp} to smaller rank {new_shape}")
    pad = len(new_shape) - len(shp)
    old = (1,) * pad + shp
    old_strides = (0,) * pad + strd
    out_strides = []
    for o, n, s in zip(old, new_shape, old_strides):
        if o == n:
            out_strides.append(s)
        elif is_one(o):
            out_strides.append(0)
        else:
            raise ValueError(f"cannot expand dim {o!r} to {n!r}")
    return View(base, new_shape, tuple(out_strides), off)


def narrow_view(source, shape, strides, offset, dim, start, length):
    base, shp, strd, off = _parts(source, shape, strides, offset)
    for name, value in (("dim", dim), ("start", start), ("length", length)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise TypeError(f"narrow {name} must be an int, got {value!r}")
    if not 0 <= dim < len(shp):
        raise ValueError(f"narrow dim {dim} out of range for shape {shp}")
    if not (0 <= start and 0 <= length):
        raise ValueError(f"narrow start={start} length={length} must be non-negative")
    size = shp[dim]
    if isinstance(size, bool) or not isinstance(size, int):
        raise ValueError(f"cannot narrow symbolic dim of size {size!r}")
    if start + length > size:
        raise ValueError(f"narrow [{start}:{start + length}] exceeds dim size {size}")
    new_shape = list(shp)
    new_shape[dim] = length
    return View(base, tuple(new_shape), tuple(strd), off + start * strd[dim])


def materialize(view, bindings=None):
    """Gather a view into a flat list. All dims must resolve to ints."""
    bindings = {} if bindings is None else bindings
    if view.base is None:
        raise RuntimeError("cannot materialize a view over an unrealized buffer")
    shape = resolve_shape(view.shape, bindings)
    strides = resolve_shape(view.strides, bindings)
    offset = (
        view.offset if isinstance(view.offset, int) else resolve(view.offset, bindings)
    )
    data = view.base.to_list()
    return [
        data[offset + sum(i * s for i, s in zip(index, strides))]
        for index in itertools.product(*(range(s) for s in shape))
    ]


def concrete(value, bindings=None):
    """Resolve a Dim or shape tuple to concrete ints for execution."""
    bindings = {} if bindings is None else bindings
    if isinstance(value, tuple):
        return resolve_shape(value, bindings)
    return resolve(value, bindings)
