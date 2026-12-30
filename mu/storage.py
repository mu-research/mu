"""Buffers and views.

A `Buffer` owns bytes plus a dtype (`bytearray`, native little-endian,
`struct`-packed; half dtypes use the `mu/dtype.py` RNE helpers). A `View` is
an address recipe `(base, shape, strides, offset)` over a buffer and never
copies. All dims may be symbolic; indexing requires them resolved (see
`concrete`).
"""

from __future__ import annotations

import itertools
import struct
from typing import Any

from mu.dim import (
    Expr,
    Var,
    is_contiguous,
    is_one,
    max_value,
    min_value,
    prod,
    resolve,
    resolve_shape,
    strides_for_shape,
)
from mu.dtype import (
    DType,
    bf16_bits_to_f32,
    f16_bits_to_f32,
    f32_to_bf16_bits,
    f32_to_f16_bits,
    infer_dtype,
)


def _check_dim(value, what):
    if isinstance(value, bool) or not isinstance(value, (int, Var, Expr)):
        raise TypeError(f"{what} must be int or symbolic Dim, got {value!r}")


def _pack_bf16(values):
    out = bytearray()
    for v in values:
        out += struct.pack("<H", f32_to_bf16_bits(v))
    return out


def _unpack_bf16(data, n):
    if n == 0:
        return []
    words = struct.unpack(f"<{n}H", data)
    return [bf16_bits_to_f32(w) for w in words]


def _pack_f16(values):
    out = bytearray()
    for v in values:
        out += struct.pack("<H", f32_to_f16_bits(v))
    return out


def _unpack_f16(data, n):
    if n == 0:
        return []
    words = struct.unpack(f"<{n}H", data)
    return [f16_bits_to_f32(w) for w in words]


def pack(values, dtype):
    values = list(values)
    if dtype.name == "float16":
        return _pack_f16(values)
    if dtype.name == "bfloat16":
        return _pack_bf16(values)
    fmt = dtype.struct_format
    if not values:
        return bytearray()
    return bytearray(struct.pack(f"<{len(values)}{fmt}", *values))


def unpack(buffer):
    n = buffer.numel
    if n == 0:
        return []
    if buffer.dtype.name == "float16":
        return _unpack_f16(buffer.data, n)
    if buffer.dtype.name == "bfloat16":
        return _unpack_bf16(buffer.data, n)
    fmt = buffer.dtype.struct_format
    return list(struct.unpack(f"<{n}{fmt}", buffer.data))


class Buffer:
    __slots__ = (
        "_data",
        "dtype",
        "_metal_owner",
        "_metal_backed",
        "_byte_offset",
        "_nbytes",
        "_backend",
        "_shape",
        "_strides",
    )
    _data: bytearray | memoryview | None
    dtype: DType
    _metal_owner: Any
    _metal_backed: bool
    _byte_offset: int
    _nbytes: int
    _backend: str
    _shape: tuple[int, ...] | None
    _strides: tuple[int, ...] | None

    def __init__(self, data, dtype):
        self._metal_owner = None
        self._metal_backed = False
        self._backend = "c"
        self._shape = None
        self._strides = None
        self._byte_offset = 0
        if isinstance(data, (bytes, bytearray, memoryview)):
            raw = bytearray(data)
            if len(raw) % dtype.itemsize:
                raise ValueError(
                    f"{len(raw)} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
                )
            self._data = raw
        else:
            self._data = pack(data, dtype)
        self._nbytes = len(self._data)
        self.dtype = dtype

    @property
    def data(self) -> bytearray | memoryview:
        if self._metal_backed:
            if self._metal_owner is None:
                return memoryview(b"")
            self._metal_owner.sync()
            view = memoryview(self._metal_owner)
            if view.format != "B":
                view = view.cast("B")
            end = self._byte_offset + self._nbytes
            return view[self._byte_offset : end]
        assert self._data is not None
        return self._data

    @data.setter
    def data(self, value):
        if self._metal_backed:
            raise AttributeError("cannot replace data on a Metal-backed Buffer")
        self._data = value
        self._nbytes = len(value)

    @classmethod
    def _from_metal_owner(
        cls, owner, nbytes: int, dtype, byte_offset: int = 0
    ) -> "Buffer":
        if nbytes < 0 or byte_offset < 0:
            raise ValueError("Metal buffer length/offset must be non-negative")
        if nbytes % dtype.itemsize:
            raise ValueError(
                f"{nbytes} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
            )
        buffer = cls.__new__(cls)
        buffer._data = None
        buffer._metal_owner = owner
        buffer._metal_backed = True
        buffer._backend = "metal"
        buffer._shape = None
        buffer._strides = None
        buffer._byte_offset = byte_offset
        buffer._nbytes = nbytes
        buffer.dtype = dtype
        return buffer

    @classmethod
    def wrap(cls, data, dtype) -> "Buffer":
        """Share an existing byte buffer under a dtype (no copy)."""
        if isinstance(data, Buffer):
            if data.dtype is not dtype:
                if data.nbytes % dtype.itemsize:
                    raise ValueError(
                        f"{data.nbytes} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
                    )
            if data._metal_backed:
                if data.nbytes % dtype.itemsize:
                    raise ValueError(
                        f"{data.nbytes} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
                    )
                return cls._from_metal_owner(
                    data._metal_owner,
                    data.nbytes,
                    dtype,
                    data._byte_offset,
                )
            return cls.wrap(memoryview(data.data), dtype)
        if (
            not isinstance(data, (bytearray, memoryview))
            and hasattr(data, "sync")
            and hasattr(data, "contents_addr")
        ):
            return cls._from_metal_owner(data, len(memoryview(data)), dtype)
        if (
            isinstance(data, memoryview)
            and hasattr(data, "obj")
            and hasattr(data.obj, "sync")
        ):
            owner = data.obj
            if len(data) % dtype.itemsize:
                raise ValueError(
                    f"{len(data)} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
                )
            if not hasattr(owner, "contents_addr"):
                raise TypeError("invalid Metal buffer owner")
            base = memoryview(owner)
            if base.format != "B":
                base = base.cast("B")
            import ctypes

            base_addr = ctypes.addressof((ctypes.c_char * len(base)).from_buffer(base))
            view_addr = ctypes.addressof((ctypes.c_char * len(data)).from_buffer(data))
            offset = view_addr - base_addr
            return cls._from_metal_owner(owner, len(data), dtype, offset)
        if not isinstance(data, (bytearray, memoryview)):
            raise TypeError(f"wrap needs writable bytes, got {type(data).__name__}")
        if len(data) % dtype.itemsize:
            raise ValueError(
                f"{len(data)} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
            )
        buffer = cls.__new__(cls)
        buffer._data = data
        buffer._metal_owner = None
        buffer._metal_backed = False
        buffer._backend = "c"
        buffer._shape = None
        buffer._strides = None
        buffer._byte_offset = 0
        buffer._nbytes = len(data)
        buffer.dtype = dtype
        return buffer

    def slice(self, nbytes: int, offset: int = 0) -> "Buffer":
        """A Buffer over `[offset:offset+nbytes)` bytes (shares memory, no copy)."""
        if isinstance(nbytes, bool) or not isinstance(nbytes, int) or nbytes < 0:
            raise ValueError(f"slice length must be a non-negative int, got {nbytes!r}")
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError(f"slice offset must be a non-negative int, got {offset!r}")
        if offset + nbytes > self.nbytes:
            raise ValueError(
                f"cannot slice [{offset}:{offset + nbytes}] from {self.nbytes} bytes"
            )
        if self._metal_backed:
            return Buffer._from_metal_owner(
                self._metal_owner,
                nbytes,
                self.dtype,
                self._byte_offset + offset,
            )
        assert self._data is not None
        return Buffer.wrap(memoryview(self._data)[offset : offset + nbytes], self.dtype)

    @property
    def numel(self):
        return self.nbytes // self.dtype.itemsize

    @property
    def nbytes(self):
        return self._nbytes

    @property
    def byte_offset(self) -> int:
        return self._byte_offset

    @property
    def backend(self) -> str:
        return self._backend

    @property
    def shape(self) -> tuple[int, ...] | None:
        return self._shape

    @property
    def strides(self) -> tuple[int, ...] | None:
        return self._strides

    def with_layout(self, shape, strides) -> "Buffer":
        """A same-storage Buffer carrying resolved logical shape/strides."""
        out = self.slice(self.nbytes, 0)
        out._shape = tuple(shape)
        out._strides = tuple(strides)
        return out

    @property
    def _metal_backed_storage(self) -> bool:
        return self._metal_backed

    def _metal_contents_addr(self) -> int:
        if not self._metal_backed or self._metal_owner is None:
            raise ValueError("buffer is not Metal-backed")
        return int(self._metal_owner.contents_addr())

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


def _concrete_product(dims) -> int | None:
    total = 1
    for dim in dims:
        if isinstance(dim, bool) or not isinstance(dim, int):
            return None
        total *= dim
    return total


def reshape_view_strides(shape, strides, new_shape):
    """View strides for a reshape, or None when a copy is required.

    Contiguous reshapes use row-major strides. Concrete trailing dimensions may
    be merged or split under equal symbolic outer dims when both the old and new
    trailing segments are contiguous. Other non-contiguous reshapes are a
    zero-copy view when deleting size-1 axes from both shapes gives the same
    ordered dimensions; inserted size-1 axes get stride 0.
    """
    shp = tuple(shape)
    strd = tuple(strides)
    new_shape = tuple(new_shape)
    if prod(shp) != prod(new_shape):
        raise ValueError(f"reshape {shp} -> {new_shape}: element count differs")
    if is_contiguous(shp, strd):
        return strides_for_shape(new_shape)
    prefix = 0
    for old_dim, new_dim in zip(shp, new_shape):
        if old_dim != new_dim:
            break
        prefix += 1
    old_tail = shp[prefix:]
    new_tail = new_shape[prefix:]
    old_tail_prod = _concrete_product(old_tail)
    new_tail_prod = _concrete_product(new_tail)
    if (
        old_tail_prod is not None
        and old_tail_prod == new_tail_prod
        and all(not is_one(d) for d in (*old_tail, *new_tail))
        and strd[prefix:] == strides_for_shape(old_tail)
    ):
        return strd[:prefix] + strides_for_shape(new_tail)
    old_non1 = [(d, s) for d, s in zip(shp, strd) if not is_one(d)]
    new_non1 = [d for d in new_shape if not is_one(d)]
    if [d for d, _ in old_non1] != new_non1:
        return None
    old_strides = iter(s for _, s in old_non1)
    return tuple(0 if is_one(d) else next(old_strides) for d in new_shape)


def reshape_view(source, shape, strides, offset, new_shape):
    new_shape = tuple(new_shape)
    base, shp, strd, off = _parts(source, shape, strides, offset)
    view_strides = reshape_view_strides(shp, strd, new_shape)
    if view_strides is not None:
        return View(base, new_shape, view_strides, off)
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


def check_narrow_bounds(dim, start, length, size) -> None:
    """Static checks for narrow start/length against a parent dim size."""
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"narrow dim must be an int, got {dim!r}")
    for name, value in (("start", start), ("length", length)):
        if isinstance(value, bool) or not isinstance(value, (int, Var, Expr)):
            raise TypeError(f"narrow {name} must be int or symbolic Dim, got {value!r}")
    if isinstance(size, bool) or not isinstance(size, (int, Var, Expr)):
        raise ValueError(f"narrow parent dim must be int or symbolic Dim, got {size!r}")
    if min_value(start) < 0:
        raise ValueError(f"narrow start={start!r} must be non-negative")
    if min_value(length) < 1:
        raise ValueError(f"narrow length={length!r} must be at least 1")
    try:
        end_max = max_value(start + length)
        size_max = max_value(size)
    except ValueError as exc:
        raise ValueError(f"cannot narrow symbolic dim of size {size!r}: {exc}") from exc
    if end_max > size_max:
        raise ValueError(f"narrow [{start}:{start + length}] exceeds dim size {size}")


def resolve_narrow_bounds(
    start, length, size, bindings: dict[str, int] | None = None
) -> tuple[int, int, int]:
    """Runtime bound validation for a symbolic narrow view."""
    bindings = {} if bindings is None else bindings
    s = resolve(start, bindings)
    n = resolve(length, bindings)
    z = resolve(size, bindings)
    if s < 0 or n < 1 or s + n > z:
        raise ValueError(f"narrow [{s}:{s + n}] is out of bounds for dim size {z}")
    return s, n, z


def narrow_view(source, shape, strides, offset, dim, start, length):
    base, shp, strd, off = _parts(source, shape, strides, offset)
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"narrow dim must be an int, got {dim!r}")
    if not 0 <= dim < len(shp):
        raise ValueError(f"narrow dim {dim} out of range for shape {shp}")
    check_narrow_bounds(dim, start, length, shp[dim])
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
