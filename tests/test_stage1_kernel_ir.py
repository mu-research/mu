"""Stage 1: the unified `Kernel` for fused, sum, and max."""

import pytest

from mu import dim
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.kernel_ir import (
    Chain,
    Kernel,
    Reduce,
    UnsupportedKernel,
    bound_input_nodes,
    build_kernel,
)
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _group(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return list(groups[0].nodes)


def _resolve(n):
    if n.op is Op.CONST:
        return ("lit", n.value, n.dtype.kind, n.dtype.bits)
    return ("buf", n.value, tuple(n.shape), dim.strides_for_shape(tuple(n.shape)), 0)


def test_reduce_metadata():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1) * 2.0 + 1.0
    nodes = _group(t)
    k = build_kernel(nodes, t.node, _resolve)
    assert k.loop_shape == (2, 3)
    assert k.out_shape == (2,)
    assert k.reduce is not None
    assert k.reduce.kind is Op.SUM
    assert k.reduce.axes == (1,)
    assert k.epilogue is not None
    refs = [ref for _, left, right in k.epilogue.ops for ref in (left, right)]
    assert ("acc",) in refs


def test_runtime_bind_order_delegates_to_kernel_ir():
    from mu.backends.c import runtime

    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    nodes = _group((a * 2.0).sum(dim=1))
    assert runtime.bound_input_nodes(nodes) == bound_input_nodes(nodes)


def test_bool_reduce_falls_back():
    a = Tensor([[True, False], [False, True]])
    t = a.sum(dim=1)
    with pytest.raises(UnsupportedKernel, match="bool"):
        build_kernel(_group(t), t.node, _resolve)


def test_axes_mismatch_is_value_error():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    node = t.node
    node.arg = (0, 1, 2)
    with pytest.raises(ValueError, match="axes"):
        build_kernel([node], node, _resolve)


def test_max_empty_axis_is_unsupported():
    t = Tensor([]).max()
    with pytest.raises(UnsupportedKernel, match="empty"):
        build_kernel([t.node], t.node, _resolve)


def test_dtype_changing_epilogue_is_rejected_and_falls_back():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.sum(dim=1).eq(0.0)
    nodes = _group(t)
    with pytest.raises(UnsupportedKernel, match="preserve dtype"):
        build_kernel(nodes, t.node, _resolve)

    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert ex.stats["c_launches"] == 0
    assert out.data == [False, False]


def test_integer_division_prologue_is_rejected():
    a = Tensor([[4, 6], [8, 10]])
    b = Tensor([[2, 3], [4, 5]])
    t = (a / b).sum(dim=1)
    with pytest.raises(UnsupportedKernel, match="division"):
        build_kernel(_group(t), t.node, _resolve)


def test_kernel_rejects_invalid_combinations():
    with pytest.raises(ValueError, match="loop_shape"):
        Kernel(
            (1,),
            (1,),
            dtypes.float32,
            [],
            [],
            [],
            ("tmp", 0),
            reduce=Reduce((0,), Op.SUM),
        )
    with pytest.raises(ValueError, match="epilogue"):
        Kernel(
            (1,),
            (1,),
            dtypes.float32,
            [],
            [],
            [],
            ("tmp", 0),
            epilogue=Chain([], ("tmp", 0)),
        )
