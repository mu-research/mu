"""Region group-builder contract: shape handling and builder rejections."""

import pytest

from mu import dim
from mu.dim import Var
from mu.dtype import dtypes
from mu.region_groups import build_region
from mu.region_ir import For, Matmul, Reduce, UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.tensor.core import Tensor


def _group(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return list(groups[0].nodes)


def _buf(n):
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


def test_symbolic_shape_accepted_by_build_region():
    b = Tensor([1.0])
    bv = Var("B", lo=1, hi=8)
    node = b.expand(bv).sum().node
    region = build_region([node], node, lambda n: ("buf", b.buffer, (bv,), (0,), 0))
    assert region.sym_params == (bv,)
    red = _find(region.body, Reduce)
    assert red is not None and red.axis.extent == bv


def test_symbolic_stride_accepted_by_build_region():
    b = Tensor([[1.0, 2.0]])
    sv = Var("S")
    node = b.sum(dim=1).node
    region = build_region(
        [node],
        node,
        lambda n: ("buf", b.buffer, (1, 2), (sv, 1), 0),
    )
    assert region.sym_params == (sv,)
    assert region.buffers[1].strides[0] == sv


def test_build_region_builds_reduce():
    node = Tensor([1.0, 2.0]).sum().node
    region = build_region([node], node, _buf)
    red = _find(region.body, Reduce)
    assert red is not None
    assert red.kind is Op.SUM
    assert red.axis.extent == 2
    assert region.buffers[0].shape == ()


def test_build_region_rejects_div():
    a = Tensor([4, 6])
    b = Tensor([2, 3])
    node = (a / b).node
    with pytest.raises(UnsupportedKernel, match="division"):
        build_region([node], node, _buf)


def test_build_region_basic():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    t = a + b * a
    region = build_region(_group(t), t.node, _buf)
    assert region.name == "elementwise"
    assert region.buffers[0].shape == (2,)
    assert region.buffers[0].dtype is dtypes.float32
    assert len(region.buffers) == 3


def test_build_region_matmul_rejects_non_buffer_operand():
    node = Tensor([[1.0]]).matmul(Tensor([[1.0]])).node
    with pytest.raises(UnsupportedKernel, match="buffer"):
        build_region([node], node, lambda n: ("lit", 2.0, "float", 32))


def test_build_region_matmul_aliased_operand():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.matmul(a)
    region = build_region(_group(t), t.node, _buf)
    mm = _find(region.body, Matmul)
    assert mm is not None and mm.a is mm.b


def test_build_region_axes_mismatch_is_value_error():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    node = t.node
    node.arg = (0, 1, 2)
    with pytest.raises(ValueError, match="axes"):
        build_region([node], node, _buf)


def test_stitch_family_covers_ir_kinds():
    for op in (Op.ADD, Op.SUM, Op.MAX, Op.MATMUL, Op.PAD):
        assert FAMILY.get(op) is not None


def _pad_node(dim_idx=1, start=1, out_shape=(2, 3)):
    from mu.tensor.autograd import _pad_grad

    src = Tensor([[1.0, 2.0], [3.0, 4.0]])
    padded = _pad_grad(src, dim_idx, start, out_shape)
    return padded.node, src


def test_build_region_builds_write_stage():
    from mu.backends.c.runtime import compile_region

    node, src = _pad_node()
    region = build_region([node], node, _buf)
    assert region.name == "write"
    assert region.buffers[0].shape == (2, 3)
    assert len(region.buffers) == 2
    assert compile_region(region).write is not None


def test_write_group_routes_as_write():
    from mu.executor.routing import WriteRoute, route_group, terminal_route

    node, _src = _pad_node()
    route = route_group([node])
    assert isinstance(route, WriteRoute)
    sub, kind, _key = terminal_route(route, [node], node, {node: 0}, {})
    assert kind == "write"
    assert sub == [node]
