"""Compiled runners can write into a caller-provided (slot) buffer."""

import numpy as np
import pytest

from mu.backends.c.runtime import compile_copy, compile_group, compile_reduction
from mu.backends.c.tune import compile_matmul_auto
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.storage import Buffer, View
from mu.tensor import Tensor


def _values(ex, stitch):
    values = {}
    for node in stitch.topo_sort():
        values[node] = (
            node.value if node.op is Op.CONST else ex._execute_node(node, values)
        )
    return values


def _compute(groups):
    return [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]


def test_fused_run_into_matches_run():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = a + b * 2.0
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    compute = _compute(groups)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    cc = compile_group(compute, out.node, resolve)
    ins = ex._bind_buffers(compute, values)

    expected = cc.run(ins)
    slot = Buffer(bytearray(2 * 4), dtypes.float32)
    cc.run_into(slot, ins)
    assert slot.to_list() == pytest.approx(expected.to_list())
    assert slot.to_list() == pytest.approx([7.0, 10.0])


def test_matmul_run_into_matches_run():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    out = a.matmul(b)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    compute = _compute(groups)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    cc = compile_matmul_auto(groups[0].nodes, out.node, resolve)
    ins = ex._bind_buffers(compute, values)

    slot = Buffer(bytearray(4 * 4), dtypes.float32)
    cc.run_into(slot, ins)
    got = np.asarray(slot.to_list(), dtype=np.float64).reshape(2, 2)
    assert got == pytest.approx(
        np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([[5.0, 6.0], [7.0, 8.0]])
    )


def test_sum_run_into_matches_run():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    out = a.sum()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    compute = _compute(groups)
    resolve = lambda n: ex._resolve_for_kernel(n, values)  # noqa: E731
    cc = compile_reduction(compute, out.node, resolve)
    ins = ex._bind_buffers(compute, values)

    slot = Buffer(bytearray(4), dtypes.float32)
    cc.run_into(slot, ins)
    assert slot.to_list() == pytest.approx([10.0])


def test_copy_run_into_matches_run():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    view = View(a.buffer, (2, 2), (1, 2), 0)  # transpose-ish strided view
    cc = compile_copy(view)
    expected = cc.run(a.buffer)
    slot = Buffer(bytearray(4 * 4), dtypes.float32)
    cc.run_into(slot, a.buffer)
    assert slot.to_list() == pytest.approx(expected.to_list())


def test_run_into_rejects_wrong_slot_size():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = a + b
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    compute = _compute(groups)
    cc = compile_group(compute, out.node, lambda n: ex._resolve_for_kernel(n, values))
    with pytest.raises(RuntimeError, match="output slot"):
        cc.run_into(
            Buffer(bytearray(4), dtypes.float32), ex._bind_buffers(compute, values)
        )


def test_run_into_rejects_wrong_arity():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    out = a + b
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = _values(ex, stitch)
    compute = _compute(groups)
    cc = compile_group(compute, out.node, lambda n: ex._resolve_for_kernel(n, values))
    slot = Buffer(bytearray(2 * 4), dtypes.float32)
    with pytest.raises(RuntimeError, match="input buffers"):
        cc.run_into(slot, [])
