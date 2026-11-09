"""Stage 1: the unified `Kernel` for fused, sum, and max."""

import pytest

from mu import dim
from mu.kernel_ir import UnsupportedKernel, bound_input_nodes, build_kernel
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
