"""Stage 1: unified `Kernel` metadata for fused, sum, and max.

The unified builder must reproduce the per-kind builder's shapes, dtypes,
inputs, and reduce descriptor; execution still uses the old path until S1.2.
"""

import pytest

from mu import dim
from mu.backends.c.lower import _reduction_inputs
from mu.kernel_ir import (
    UnsupportedKernel,
    bound_input_nodes,
    build_kernel,
    build_max,
    build_sum,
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


def _assert_inputs_match(old, new):
    old_buffers = _reduction_inputs(old)
    assert len(new.inputs) == len(old_buffers)
    for got, want in zip(new.inputs, old_buffers):
        assert got.shape == want.shape
        assert got.strides == want.strides
        assert got.offset == want.offset
        assert got.buffer.dtype is want.buffer.dtype


CASES = [
    ("sum", lambda a, b: a.sum(dim=1), build_sum, Op.SUM),
    ("sum_prologue", lambda a, b: (a - b).sum(dim=1), build_sum, Op.SUM),
    (
        "sum_epilogue",
        lambda a, b: (a - b).sum(dim=1) * 2.0 + 1.0,
        build_sum,
        Op.SUM,
    ),
    ("max", lambda a, b: a.max(dim=1), build_max, Op.MAX),
    ("max_prologue", lambda a, b: (a * b).max(dim=1), build_max, Op.MAX),
    (
        "max_epilogue",
        lambda a, b: (a * b).max(dim=1) * 2.0 + 1.0,
        build_max,
        Op.MAX,
    ),
]


@pytest.mark.parametrize("name,make,builder,kind", CASES)
def test_unified_matches_per_kind_metadata(name, make, builder, kind):
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[0.5, 1.5, 2.5], [1.0, 2.0, 3.0]])
    t = make(a, b)
    nodes = _group(t)
    old = builder(nodes, t.node, _resolve)
    new = build_kernel(nodes, t.node, _resolve)

    assert new.out_shape == old.out_shape
    assert new.out_dtype is old.out_dtype
    assert new.loop_shape == tuple(old.a.shape)
    assert new.reduce is not None
    assert new.reduce.kind is kind
    assert new.reduce.axes == tuple(old.axes)
    _assert_inputs_match(old, new)

    if "epilogue" in name:
        assert new.epilogue is not None
        refs = [ref for _, left, right in new.epilogue.ops for ref in (left, right)]
        assert ("acc",) in refs
    else:
        assert new.epilogue is None


def test_input_order_is_the_shared_function():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1)
    nodes = _group(t)
    new = build_kernel(nodes, t.node, _resolve)
    assert new.input_nodes == tuple(bound_input_nodes(nodes))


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
