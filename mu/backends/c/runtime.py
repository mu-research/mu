"""C runtime: compile/load through the device, allocate, launch via ctypes."""

import ctypes
from typing import Any

from mu.device import CpuAllocator, CpuDevice
from mu.kernel_ir import (
    UnsupportedKernel,
    bound_input_nodes as _bound_input_nodes,
    build_kernel,
    build_max,
    build_pad,
    build_sum,
)
from mu.storage import Buffer, View

from .lower import (
    _reduction_inputs,
    lower,
    lower_copy,
    lower_max,
    lower_pad,
    lower_sum,
)
from .render import _CTYPES

_DEVICE = CpuDevice()


def cache_dir():
    return _DEVICE.compiler.cache_dir()


def compile_source(source):
    return _DEVICE.compiler.compile_source(source)


def bundle_and_load(sources):
    return _DEVICE.compiler.bundle_and_load(sources)


def bound_input_nodes(compute):
    """External inputs in bind order; the single source is `kernel_ir`.

    Both the compiler and `Executor._bind_buffers` call this, so lowering and
    runtime binding cannot drift.
    """
    return _bound_input_nodes(compute)


def _bound_input_dtypes(compute, resolve_input):
    """Dtype (kind, bits) per bound buffer, in `bound_input_nodes` order.

    Lets `CompiledMatmul` type its C params exactly as `_bind_buffers`
    will bind them — including epilogue inputs that coincide with (a, b),
    which bind once. CONST nodes are skipped on both sides.
    """
    dts = []
    for n in bound_input_nodes(compute):
        r = resolve_input(n)
        if r[0] != "buf":
            raise UnsupportedKernel(f"cannot bind non-buffer input {n!r}")
        dts.append((r[1].dtype.kind, r[1].dtype.bits))
    return dts


def _run_into(label, fn, out_t, in_ts, out_buffer, out_numel, out_dtype, buffers):
    """Launch into a caller-provided output buffer (no allocation).

    Validates arity, output slot size/dtype, and binds inputs zero-copy.
    Step replay calls this with a slot buffer; `run` allocates and calls it.
    """
    if len(buffers) != len(in_ts):
        raise RuntimeError(
            f"{label} expects {len(in_ts)} input buffers, got {len(buffers)}"
        )
    expected = out_numel * out_dtype.itemsize
    if out_buffer.nbytes < expected:
        raise RuntimeError(
            f"{label} output slot is {out_buffer.nbytes} bytes, "
            f"needs at least {expected}"
        )
    if out_buffer.dtype is not out_dtype:
        raise RuntimeError(
            f"{label} output slot dtype {out_buffer.dtype} != {out_dtype}"
        )
    in_arrays = [(t * b.numel).from_buffer(b.data) for t, b in zip(in_ts, buffers)]
    out = (out_t * out_numel).from_buffer(out_buffer.data)
    fn(out, *in_arrays)
    return out_buffer


def _run_compiled(label, fn, out_t, in_ts, buffers, out_numel, out_dtype, allocator):
    """Launch into a freshly allocated buffer (the normal, uncaptured path)."""
    out_buffer = Buffer(allocator.alloc(out_numel * out_dtype.itemsize), out_dtype)
    return _run_into(label, fn, out_t, in_ts, out_buffer, out_numel, out_dtype, buffers)


class CompiledKernel:
    def __init__(
        self, kernel, lib, func="kernel", allocator: CpuAllocator | None = None
    ):
        self.kernel = kernel
        self.lib = lib
        self._allocator = allocator or _DEVICE.allocator
        out_t: Any = _CTYPES[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        in_ts: list[Any] = [
            _CTYPES[(b.buffer.dtype.kind, b.buffer.dtype.bits)] for b in kernel.inputs
        ]
        self._out_t = out_t
        self._in_ts = in_ts
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(out_t)] + [ctypes.POINTER(t) for t in in_ts]
        self._fn.restype = None

    def _out_numel(self):
        numel = 1
        for d in self.kernel.out_shape:
            numel *= d
        return numel

    def run(self, buffers):
        return _run_compiled(
            "kernel",
            self._fn,
            self._out_t,
            self._in_ts,
            buffers,
            self._out_numel(),
            self.kernel.out_dtype,
            self._allocator,
        )

    def run_into(self, out_buffer, buffers):
        """Write into `out_buffer` (a slot) instead of allocating."""
        return _run_into(
            "kernel",
            self._fn,
            self._out_t,
            self._in_ts,
            out_buffer,
            self._out_numel(),
            self.kernel.out_dtype,
            buffers,
        )


def compile_group(
    nodes, terminal, resolve_input, allocator: CpuAllocator | None = None
):
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    return CompiledKernel(kernel, compile_source(lower(kernel)), allocator=allocator)


def compile_reduction(
    nodes, terminal, resolve_input, allocator: CpuAllocator | None = None
):
    """Compile a sum/max group through the unified kernel and runtime class."""
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    return CompiledKernel(kernel, compile_source(lower(kernel)), allocator=allocator)


class CompiledCopy:
    """Runs one `lower_copy` kernel: strided read, contiguous write."""

    def __init__(
        self,
        out_shape,
        out_dtype,
        in_dtype,
        lib,
        allocator: CpuAllocator | None = None,
        func="kernel",
    ):
        self.out_shape = tuple(out_shape)
        self.out_dtype = out_dtype
        self._allocator = allocator or _DEVICE.allocator
        out_t: Any = _CTYPES[(out_dtype.kind, out_dtype.bits)]
        in_t: Any = _CTYPES[(in_dtype.kind, in_dtype.bits)]
        self._out_t = out_t
        self._in_t = in_t
        numel = 1
        for d in self.out_shape:
            numel *= d
        self._numel = numel
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(out_t), ctypes.POINTER(in_t)]
        self._fn.restype = None

    def run(self, buffer):
        out_buf = Buffer(
            self._allocator.alloc(self._numel * self.out_dtype.itemsize),
            self.out_dtype,
        )
        return self.run_into(out_buf, buffer)

    def run_into(self, out_buffer, buffer):
        """Copy into `out_buffer` (a slot) instead of allocating."""
        expected = self._numel * self.out_dtype.itemsize
        if out_buffer.nbytes < expected:
            raise RuntimeError(
                f"copy output slot is {out_buffer.nbytes} bytes, "
                f"needs at least {expected}"
            )
        if out_buffer.dtype is not self.out_dtype:
            raise RuntimeError(
                f"copy output slot dtype {out_buffer.dtype} != {self.out_dtype}"
            )
        src = (self._in_t * buffer.numel).from_buffer(buffer.data)
        out = (self._out_t * self._numel).from_buffer(out_buffer.data)
        self._fn(out, src)
        return out_buffer


_COPY_CACHE: dict = {}


class CompiledPad:
    """Runs one `lower_pad` kernel: zero-fill, then a strided write at `start`."""

    def __init__(
        self, kernel, lib, func="kernel", allocator: CpuAllocator | None = None
    ):
        self.kernel = kernel
        self.lib = lib
        self._allocator = allocator or _DEVICE.allocator
        out_t: Any = _CTYPES[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        in_t: Any = _CTYPES[(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)]
        self._out_t = out_t
        self._in_ts = [in_t]
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(out_t), ctypes.POINTER(in_t)]
        self._fn.restype = None

    def _out_numel(self):
        numel = 1
        for d in self.kernel.out_shape:
            numel *= d
        return numel

    def run(self, buffers):
        return _run_compiled(
            "pad",
            self._fn,
            self._out_t,
            self._in_ts,
            buffers,
            self._out_numel(),
            self.kernel.out_dtype,
            self._allocator,
        )

    def run_into(self, out_buffer, buffers):
        """Write into `out_buffer` (a slot) instead of allocating."""
        return _run_into(
            "pad",
            self._fn,
            self._out_t,
            self._in_ts,
            out_buffer,
            self._out_numel(),
            self.kernel.out_dtype,
            buffers,
        )


def compile_pad(nodes, terminal, resolve_input, allocator: CpuAllocator | None = None):
    kernel = build_pad(list(nodes), terminal, resolve_input)
    return CompiledPad(kernel, compile_source(lower_pad(kernel)), allocator=allocator)


def compile_copy(view, allocator: CpuAllocator | None = None):
    """Compiled contiguous copy of `view` (cached by shape/strides/dtypes)."""
    if not isinstance(view, View):
        raise TypeError(f"compile_copy needs a View, got {type(view).__name__}")
    in_shape = tuple(view.shape)
    in_strides = tuple(view.strides)
    offset = view.offset
    in_dtype = view.base.dtype
    key = (in_shape, in_strides, offset, in_dtype.kind, in_dtype.bits)
    hit = _COPY_CACHE.get(key)
    if hit is not None:
        return hit
    source = lower_copy(in_shape, in_strides, offset, in_dtype, in_dtype)
    cc = CompiledCopy(in_shape, in_dtype, in_dtype, compile_source(source), allocator)
    _COPY_CACHE[key] = cc
    return cc


class CompiledMatmul:
    def __init__(
        self,
        kernel,
        lib,
        tiles,
        func="kernel",
        allocator: CpuAllocator | None = None,
        in_dtypes=None,
    ):
        self.kernel = kernel
        self.lib = lib
        self.tiles = tuple(tiles)
        self._allocator = allocator or _DEVICE.allocator
        out_t: Any = _CTYPES[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        if in_dtypes is None:
            in_dtypes = [
                (kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits),
                (kernel.b.buffer.dtype.kind, kernel.b.buffer.dtype.bits),
            ]
        in_ts: list[Any] = [_CTYPES[d] for d in in_dtypes]
        self._out_t = out_t
        self._in_ts = in_ts
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(out_t)] + [ctypes.POINTER(t) for t in in_ts]
        self._fn.restype = None

    def run(self, buffers):
        return _run_compiled(
            "matmul",
            self._fn,
            self._out_t,
            self._in_ts,
            buffers,
            self.kernel.out_numel,
            self.kernel.out_dtype,
            self._allocator,
        )

    def run_into(self, out_buffer, buffers):
        """Write into `out_buffer` (a slot) instead of allocating."""
        return _run_into(
            "matmul",
            self._fn,
            self._out_t,
            self._in_ts,
            out_buffer,
            self.kernel.out_numel,
            self.kernel.out_dtype,
            buffers,
        )


class CompiledSum:
    def __init__(
        self, kernel, lib, func="kernel", allocator: CpuAllocator | None = None
    ):
        self.kernel = kernel
        self.lib = lib
        self._allocator = allocator or _DEVICE.allocator
        out_t: Any = _CTYPES[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        in_ts: list[Any] = [
            _CTYPES[(b.buffer.dtype.kind, b.buffer.dtype.bits)]
            for b in _reduction_inputs(kernel)
        ]
        self._out_t = out_t
        self._in_ts = in_ts
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(out_t)] + [ctypes.POINTER(t) for t in in_ts]
        self._fn.restype = None

    def _out_numel(self):
        numel = 1
        for d in self.kernel.out_shape:
            numel *= d
        return numel

    def run(self, buffers):
        return _run_compiled(
            "sum",
            self._fn,
            self._out_t,
            self._in_ts,
            buffers,
            self._out_numel(),
            self.kernel.out_dtype,
            self._allocator,
        )

    def run_into(self, out_buffer, buffers):
        """Write into `out_buffer` (a slot) instead of allocating."""
        return _run_into(
            "sum",
            self._fn,
            self._out_t,
            self._in_ts,
            out_buffer,
            self._out_numel(),
            self.kernel.out_dtype,
            buffers,
        )


# Max reductions run on the same machinery (conditional update instead of


CompiledMax = CompiledSum


def compile_sum(nodes, terminal, resolve_input, allocator: CpuAllocator | None = None):
    kernel = build_sum(list(nodes), terminal, resolve_input)
    return CompiledSum(kernel, compile_source(lower_sum(kernel)), allocator=allocator)


def compile_max(nodes, terminal, resolve_input, allocator: CpuAllocator | None = None):
    kernel = build_max(list(nodes), terminal, resolve_input)
    return CompiledMax(kernel, compile_source(lower_max(kernel)), allocator=allocator)
