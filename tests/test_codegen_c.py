"""Phase 3: KernelIR -> C vertical slice (PLAN Phase 3 exit)."""

import numpy as np
import pytest

from mu.backends import c as c_backend
from mu.backends.c import compile_group
from mu.executor.executor import Executor
from mu.kernel_ir import UnsupportedKernel, build_kernel
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Op, Stitch
from mu.dtype import dtypes
from mu.tensor.tensor import Tensor


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def test_kernel_ir_structure():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    c = Tensor([5.0, 6.0])
    out = a + b * c
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    values = {}
    ex = Executor(stitch)
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    kernel = build_kernel(
        groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
    )
    assert len(kernel.inputs) == 3
    assert kernel.out_shape == (2,)
    assert kernel.out_ref == ("tmp", 1)
    assert [op for op, _, _ in kernel.ops] == [Op.MUL, Op.ADD]


def test_lowered_c_shape():
    a = Tensor([1.0, 2.0])
    out = a + a
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    values = {}
    ex = Executor(stitch)
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    src = c_backend.lower(
        build_kernel(
            groups[0].nodes, out.node, lambda n: ex._resolve_for_kernel(n, values)
        )
    )
    assert "for (int64_t i0 = 0; i0 < 2; ++i0)" in src
    assert "out[" in src and "t0" in src


def test_compiled_matches_reference():
    n = 1024
    a = Tensor([float(i) for i in range(n)])
    b = Tensor([float(i + 1) for i in range(n)])
    c = Tensor([float(i + 2) for i in range(n)])
    d = Tensor([float(i + 3) for i in range(n)])
    out = a + b * c + d

    result, ex = realize_c(out)
    na = np.arange(n, dtype=np.float64)
    want = na + (na + 1) * (na + 2) + (na + 3)
    assert np.allclose(np.asarray(result.data, dtype=np.float64), want)

    interp = Executor(Stitch(out.node)).run()
    assert np.allclose(
        np.asarray(result.data, dtype=np.float64),
        np.asarray(interp.data, dtype=np.float64),
    )
    assert ex.stats["c_launches"] == 1
    assert ex.stats["launches"] == 1
    assert ex.stats["bytes_read"] == 4 * n * 4
    assert ex.stats["bytes_written"] == n * 4


def test_compiled_broadcast():
    a = Tensor([[1.0], [2.0]])
    b = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    result, ex = realize_c(a + b)
    assert result.data == [2.0, 3.0, 4.0, 6.0, 7.0, 8.0]
    assert ex.stats["c_launches"] == 1


def test_compiled_view_input():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]])
    result, ex = realize_c(a.permute(1, 0) + b)
    assert result.data == [11.0, 24.0, 32.0, 45.0, 53.0, 66.0]
    assert ex.stats["c_launches"] == 1


def test_compiled_int_add_mul():
    a = Tensor([1, 2, 3, 4])
    b = Tensor([5, 6, 7, 8])
    result, ex = realize_c(a + b * a)
    assert result.data == [6, 14, 24, 36]
    assert ex.stats["c_launches"] == 1


def test_compiled_scalar_tensors():
    result, ex = realize_c(Tensor(2) + Tensor(3))
    assert result.data == [5]
    assert result.shape == ()
    assert ex.stats["c_launches"] == 1


def test_int_div_falls_back_to_interp():
    a = Tensor([1, 2, 4])
    b = Tensor([2, 4, 8])
    stitch = Stitch((a / b).node)
    ex = Executor(stitch)
    result = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert ex.stats["c_launches"] == 0
    assert result.data == pytest.approx([0.5, 0.5, 0.5])


def test_unsupported_dtype_raises():
    a = Tensor([1.0, 2.0], dtype=dtypes.float16)
    stitch = Stitch((a + a).node)
    groups = Scheduler(stitch).schedule()
    values = {}
    ex = Executor(stitch)
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    with pytest.raises(UnsupportedKernel, match="no C type"):
        compile_group(
            groups[0].nodes,
            groups[0].nodes[-1],
            lambda n: ex._resolve_for_kernel(n, values),
        )
