"""C runtime: compile/load through the device, allocate, launch via ctypes."""

import ctypes
from types import SimpleNamespace
from typing import Any

from mu.device import CpuAllocator, CpuDevice
from mu.region_ir import For as RegionFor
from mu.region_ir import Matmul as RegionMatmul
from mu.region_ir import Reduce as RegionReduce
from mu.region_ir import UnsupportedKernel
from mu.storage import Buffer

from .region import lower_region
from .render import _CTYPES

_DEVICE = CpuDevice()


def cache_dir():
    return _DEVICE.compiler.cache_dir()


def compile_source(source):
    return _DEVICE.compiler.compile_source(source)


def bundle_and_load(sources):
    return _DEVICE.compiler.bundle_and_load(sources)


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


class CompiledRegion:
    """One compiled Region runner: N outputs then inputs in buffer order.

    The region buffer convention is `buffers[:n_outputs]` outputs followed by
    inputs in bind order; the C emitter uses the same parameter order. Single
    output `run` returns one Buffer, multi-output returns a list. `run_into`
    writes into one caller-owned slot for single-output replay.
    """

    def __init__(self, region, lib, func="kernel", allocator=None):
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
        self._out_numels = [buf.numel for buf in self._outputs]
        self._fn = getattr(lib, func)
        self._fn.argtypes = [ctypes.POINTER(t) for t in self._out_ts] + [
            ctypes.POINTER(t) for t in self._in_ts
        ]
        self._fn.restype = None
        first = self._outputs[0]
        self.out_shape = first.shape
        self.out_dtype = first.dtype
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

    def _check_inputs(self, buffers):
        if len(buffers) != len(self._in_ts):
            raise RuntimeError(
                f"region expects {len(self._in_ts)} input buffers, got {len(buffers)}"
            )

    def run(self, buffers):
        self._check_inputs(buffers)
        outs = [
            Buffer(self._allocator.alloc(numel * buf.dtype.itemsize), buf.dtype)
            for buf, numel in zip(self._outputs, self._out_numels)
        ]
        in_arrays = [
            (t * b.numel).from_buffer(b.data) for t, b in zip(self._in_ts, buffers)
        ]
        out_arrays = [
            (t * numel).from_buffer(out.data)
            for t, numel, out in zip(self._out_ts, self._out_numels, outs)
        ]
        self._fn(*out_arrays, *in_arrays)
        return outs[0] if len(outs) == 1 else outs

    def run_into(self, out_buffer, buffers):
        """Write a single-output region into `out_buffer` (a slot)."""
        if len(self._outputs) != 1:
            raise RuntimeError("multi-output region cannot run_into one slot")
        self._check_inputs(buffers)
        expected = self._out_numels[0] * self.out_dtype.itemsize
        if out_buffer.nbytes < expected:
            raise RuntimeError(
                f"region output slot is {out_buffer.nbytes} bytes, "
                f"needs at least {expected}"
            )
        if out_buffer.dtype is not self.out_dtype:
            raise RuntimeError(
                f"region output slot dtype {out_buffer.dtype} != {self.out_dtype}"
            )
        in_arrays = [
            (t * b.numel).from_buffer(b.data) for t, b in zip(self._in_ts, buffers)
        ]
        out = (self._out_ts[0] * self._out_numels[0]).from_buffer(out_buffer.data)
        self._fn(out, *in_arrays)
        return out_buffer


def plan_region(region, *, matmul_schedule: str = "tuned"):
    """Lower one single-output region without compiling, for session bundling."""
    if region.n_outputs != 1:
        raise UnsupportedKernel("multi-output region cannot be session-planned yet")
    return region, lower_region(region, matmul_schedule=matmul_schedule)


def compile_region(
    region, allocator: CpuAllocator | None = None, *, matmul_schedule: str = "tuned"
):
    """Compile one region IR program into a `CompiledRegion` runner."""
    lib = compile_source(lower_region(region, matmul_schedule=matmul_schedule))
    return CompiledRegion(region, lib, allocator=allocator)


class CProgramRunner:
    """Synchronous CPU workspace runner for captured `Program` calls."""

    def __init__(self, calls, slots):
        self.calls = tuple(calls)
        self.slots = slots
        self._workspace = None

    def replay(self, bindings):
        if self._workspace is None:
            self._workspace = {
                index: bytearray(spec.nbytes)
                for index, spec in enumerate(self.slots.slots)
            }
        workspace = self._workspace
        for call in self.calls:
            ins = []
            for slot, dtype in zip(call.in_slots, call.in_dtypes):
                bound = bindings.get(slot)
                ins.append(
                    bound if bound is not None else Buffer.wrap(workspace[slot], dtype)
                )
            out = Buffer.wrap(workspace[call.out_slot], call.out_dtype)
            call.artifact.run_into(out, ins)

    def value(self, slot, dtype):
        if self._workspace is None:
            raise RuntimeError("program has not been replayed yet")
        return Buffer.wrap(self._workspace[slot], dtype)
