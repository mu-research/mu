"""Reduction region builders and bind order."""

import pytest

from mu import dim
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.region_ir import Elem, For, Ref, Store, UnsupportedKernel, bound_input_nodes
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


def _find(stmts, kind):
    for st in stmts:
        if isinstance(st, kind):
            return st
        if isinstance(st, For):
            found = _find(st.body, kind)
            if found is not None:
                return found
    return None


def test_reduce_metadata():
    from mu.region_ir import Reduce

    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1) * 2.0 + 1.0
    nodes = _group(t)
    region = build_region(nodes, t.node, _resolve)
    assert region.buffers[0].shape == (2,)
    red = _find(region.body, Reduce)
    assert red is not None
    assert red.kind is Op.SUM
    assert red.axis.extent == 3 and red.axis.kind == "reduction"
    store = _find(region.body, Store)
    assert store is not None and isinstance(store.value, Elem)

    def has_red(value):
        if isinstance(value, Ref):
            return value.name == "red"
        if isinstance(value, Elem):
            return any(has_red(arg) for arg in value.args)
        return False

    assert has_red(store.value)


def test_runtime_bind_order_uses_one_helper():
    from mu.backends.c import runtime

    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1)
    nodes = _group(t)
    bound = bound_input_nodes(nodes)
    assert bound == [a.node]
    region = build_region(nodes, t.node, _resolve)
    assert len(region.buffers) - 1 == len(bound)
    assert not hasattr(runtime, "bound_input_nodes")


def test_bool_reduce_falls_back():
    a = Tensor([[True, False], [False, True]])
    t = a.sum(dim=1)
    with pytest.raises(UnsupportedKernel, match="bool"):
        build_region(_group(t), t.node, _resolve)
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert ex.stats["c_launches"] == 0
    assert out.data == [1, 1]


def test_axes_mismatch_is_value_error():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    node = t.node
    node.arg = (0, 1, 2)
    with pytest.raises(ValueError, match="axes"):
        build_region([node], node, _resolve)


def test_max_empty_axis_is_unsupported():
    t = Tensor([]).max()
    with pytest.raises(UnsupportedKernel, match="empty"):
        build_region([t.node], t.node, _resolve)


def test_dtype_changing_epilogue_is_rejected_and_falls_back():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.sum(dim=1).eq(0.0)
    nodes = _group(t)
    with pytest.raises(UnsupportedKernel, match="preserve dtype"):
        build_region(nodes, t.node, _resolve)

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
        build_region(_group(t), t.node, _resolve)


def test_reduction_region_has_single_reduce():
    from mu.region_ir import Reduce

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.sum(dim=0)
    region = build_region(_group(t), t.node, _resolve)
    assert _find(region.body, Reduce) is not None
    assert _find(region.body, Reduce).kind is Op.SUM
