"""C runtime: compile/load through the device, allocate, launch via ctypes."""

import ctypes
from typing import Any

from mu.device import CpuAllocator, CpuDevice
from types import SimpleNamespace

from mu.kernel_ir import (
    KernelBuffer,
    UnsupportedKernel,
    bound_input_nodes as _bound_input_nodes,
)
from mu.region_ir import For as RegionFor
from mu.region_ir import Matmul as RegionMatmul
from mu.region_ir import Reduce as RegionReduce
from mu.storage import Buffer, View

from .group import lower_group
from .lower import lower, lower_copy
from .region import lower_region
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


def compile_kernel(kernel, allocator: CpuAllocator | None = None):
    """Compile one planned kernel into a `CompiledKernel`."""
    return CompiledKernel(kernel, compile_source(lower(kernel)), allocator=allocator)


def compile_group(
    nodes, terminal, resolve_input, allocator: CpuAllocator | None = None
):
    """Compile a fused, reduction, matmul, or write group through one kernel."""
    kernel, source = lower_group(nodes, terminal, resolve_input)
    if source is None:
        from . import tune

        return tune.compile_matmul_kernel(kernel, allocator=allocator)
    return CompiledKernel(kernel, compile_source(source), allocator=allocator)


def _region_stats_info(stmts):
    matmul_k = None
    has_reduce = False
    for st in stmts:
        if isinstance(st, RegionMatmul) and matmul_k is None:
            matmul_k = st.k
        elif isinstance(st, RegionReduce):
            has_reduce = True
        elif isinstance(st, RegionFor):
            sub_k, sub_red = _region_stats_info(st.body)
            if matmul_k is None:
                matmul_k = sub_k
            has_reduce = has_reduce or sub_red
    return matmul_k, has_reduce


class _RegionKernel:
    """Kernel-shaped shim so a Region reuses CompiledKernel.

    The region convention is buffers[0] = output, buffers[1:] = inputs in
    bind order; the C emitter emits the same parameter order. Legacy stats
    fields (`write`, `matmul`, `reduce`) are shims so executor byte accounting
    stays identical to the Kernel path during the A/B slice.
    """

    def __init__(self, region):
        out = region.buffers[0]
        self.region = region
        self.out_shape = out.shape
        self.out_dtype = out.dtype
        self.inputs = [
            KernelBuffer(buf, buf.shape, buf.strides, 0) for buf in region.buffers[1:]
        ]
        self.write: Any
        self.matmul: Any
        self.reduce: Any
        if region.name == "write":
            self.write = True
            self.matmul = None
            self.reduce = None
            return
        if region.name == "reduction":
            self.write = None
            self.matmul = None
            self.reduce = True
            return
        if region.name == "matmul":
            stmts = region.body
            while len(stmts) == 1 and isinstance(stmts[0], RegionFor):
                stmts = stmts[0].body
            if stmts and isinstance(stmts[0], RegionMatmul):
                matmul_k = stmts[0].k
            else:
                matmul_k, _ = _region_stats_info(region.body)
            self.write = None
            self.matmul = SimpleNamespace(k=matmul_k) if matmul_k is not None else None
            self.reduce = None
            return
        matmul_k, has_reduce = _region_stats_info(region.body)
        self.write = None
        self.matmul = SimpleNamespace(k=matmul_k) if matmul_k is not None else None
        self.reduce = True if has_reduce and self.matmul is None else None


def plan_region(region, *, matmul_schedule: str = "tuned"):
    """Lower one single-output region without compiling, for session bundling."""
    if region.n_outputs != 1:
        raise UnsupportedKernel("multi-output region cannot be session-planned yet")
    return _RegionKernel(region), lower_region(region, matmul_schedule=matmul_schedule)


def compile_region(
    region, allocator: CpuAllocator | None = None, *, matmul_schedule: str = "tuned"
):
    """Compile one region IR program into a runner.

    Single-output regions reuse `CompiledKernel`; multi-output regions get a
    runner that allocates one buffer per output and passes outputs then inputs
    in the emitter's buffer order. `matmul_schedule` is a C-local schedule
    knob (`tuned` or `generic`).
    """
    lib = compile_source(lower_region(region, matmul_schedule=matmul_schedule))
    if region.n_outputs == 1:
        return CompiledKernel(_RegionKernel(region), lib, allocator=allocator)
    return CompiledMultiKernel(region, lib, allocator=allocator)


class CompiledMultiKernel:
    """Runs a multi-output region: N freshly allocated outputs, then inputs."""

    def __init__(
        self, region, lib, func="kernel", allocator: CpuAllocator | None = None
    ):
        self.region = region
        self.lib = lib
        self._allocator = allocator or _DEVICE.allocator
        self._outputs = region.buffers[: region.n_outputs]
        self._inputs = region.buffers[region.n_outputs :]
        self._out_ts: list[Any] = [
            _CTYPES[(buf.dtype.kind, buf.dtype.bits)] for buf in self._outputs
        ]
        self._in_ts: list[Any] = [
            _CTYPES[(buf.dtype.kind, buf.dtype.bits)] for buf in self._inputs
        ]
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(t) for t in self._out_ts] + [
            ctypes.POINTER(t) for t in self._in_ts
        ]
        self._fn.restype = None

    def run(self, buffers):
        if len(buffers) != len(self._in_ts):
            raise RuntimeError(
                f"region expects {len(self._in_ts)} input buffers, got {len(buffers)}"
            )
        outs = [
            Buffer(self._allocator.alloc(buf.numel * buf.dtype.itemsize), buf.dtype)
            for buf in self._outputs
        ]
        in_arrays = [
            (t * b.numel).from_buffer(b.data) for t, b in zip(self._in_ts, buffers)
        ]
        out_arrays = [
            (t * out.numel).from_buffer(out.data) for t, out in zip(self._out_ts, outs)
        ]
        self._fn(*out_arrays, *in_arrays)
        return outs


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


def compile_copy(view, allocator: CpuAllocator | None = None):
    """Compiled contiguous copy of `view`.

    No private cache: `compile_source` already keys the compiled library by the
    emitted source, so the artifact identity has one source. The wrapper is
    rebuilt per call, which costs a few attribute sets and keeps `allocator`
    honest.
    """
    if not isinstance(view, View):
        raise TypeError(f"compile_copy needs a View, got {type(view).__name__}")
    in_shape = tuple(view.shape)
    in_strides = tuple(view.strides)
    offset = view.offset
    in_dtype = view.base.dtype
    source = lower_copy(in_shape, in_strides, offset, in_dtype, in_dtype)
    return CompiledCopy(in_shape, in_dtype, in_dtype, compile_source(source), allocator)
