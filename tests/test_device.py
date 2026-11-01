"""Phase 11: the Device/Allocator/Compiler seam, CPU implemented.

Allocation and compilation live on `device.cpu`; `backends/c.py` only lowers
C text and calls the device. These tests pin the seam: allocation sizes,
compile/load behavior, routing (backends delegates to the device), and
injected allocators flowing into compiled runs. Numbers and behavior are
unchanged by construction — the full suite pins that.
"""

import ctypes

import pytest

from mu.backends.c.lower import lower
from mu.backends.c.runtime import CompiledKernel, compile_source
from mu.device import CpuAllocator, CpuCompiler, CpuDevice
from mu.executor.interpreter import Executor
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _values_for(ex, stitch):
    values = {}
    for n in stitch.topo_sort():
        if n.op in (Op.INPUT, Op.CONST):
            values[n] = n.value if n.op is Op.CONST else ex._execute_node(n, values)
    return values


def test_allocator_exact_zeroed_bytes():
    a = CpuAllocator().alloc(16)
    assert isinstance(a, bytearray) and len(a) == 16
    assert bytes(a) == bytes(16)
    assert len(CpuAllocator().alloc(0)) == 0
    with pytest.raises(ValueError, match="cannot allocate"):
        CpuAllocator().alloc(-1)


def test_allocator_output_feeds_buffer():
    from mu.dtype import dtypes

    buf = Buffer(CpuAllocator().alloc(2 * dtypes.float32.itemsize), dtypes.float32)
    assert buf.numel == 2 and buf.nbytes == 8


def test_compiler_builds_and_loads_one_library(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    dev = CpuDevice()
    src = "void kernel(float *out, float *in0) { out[0] = in0[0] + 1.0f; }\n"
    lib, funcs = dev.build([src, src.replace("+ 1.0f", "* 2.0f")])
    assert funcs == ["mu_k0", "mu_k1"]
    libs = list((tmp_path / "bundles").glob("*.dylib")) + list(
        (tmp_path / "bundles").glob("*.so")
    )
    assert len(libs) == 1
    for i, want in enumerate((2.0, 6.0)):
        fn = getattr(lib, funcs[i])
        fn.argtypes = [ctypes.POINTER(ctypes.c_float)] * 2
        fn.restype = None
        out = (ctypes.c_float * 1)()
        fn(out, (ctypes.c_float * 1)(1.0 if i == 0 else 3.0))
        assert out[0] == pytest.approx(want)


def test_compile_source_cached_identity(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    dev = CpuDevice()
    src = "void kernel(float *out) { out[0] = 0.0f; }\n"
    assert dev.compiler.compile_source(src) is dev.compiler.compile_source(src)


def test_backends_delegate_compilation_to_device(monkeypatch):
    calls = []
    orig = CpuCompiler.bundle_and_load

    def wrapped(self, sources):
        calls.append(len(sources))
        return orig(self, sources)

    monkeypatch.setattr(CpuCompiler, "bundle_and_load", wrapped)
    a = Tensor([1.0, 2.0])
    out = (a + a * a).sum()
    stitch = Stitch(out.node)
    res = Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert res.data == pytest.approx([8.0])
    assert len(calls) == 1 and calls[0] > 0


def test_injected_allocator_routes_output_allocation():
    seen = []

    class Counting(CpuAllocator):
        def alloc(self, nbytes):
            seen.append(nbytes)
            return super().alloc(nbytes)

    alloc = Counting()
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    out = a + a
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    ex = Executor(stitch)
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    values = _values_for(ex, stitch)
    from mu.kernel_ir import build_kernel

    kernel = build_kernel(
        list(groups[0].nodes), out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    cc = CompiledKernel(kernel, compile_source(lower(kernel)), allocator=alloc)
    assert cc._allocator is alloc
    buf = cc.run(ex._bind_buffers(compute, values))
    assert seen == [buf.nbytes]
    assert buf.to_list() == pytest.approx([2.0, 4.0, 6.0, 8.0])


def test_device_composition():
    dev = CpuDevice()
    assert isinstance(dev.allocator, CpuAllocator)
    assert isinstance(dev.compiler, CpuCompiler)
    assert len(dev.allocate(4)) == 4
