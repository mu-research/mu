"""Kernel IR building blocks (leaf of the planning chain).

Pins the single-sourced stride helper, the concrete-shape gate that makes
unbound symbols fall back to the interpreter, and the builders' rejection
rules. Group splitting lives in `test_group_split.py`.
"""

import pytest

from mu import dim
from mu.dim import Var
from mu.dtype import dtypes
from mu.kernel_ir import (
    KernelBuffer,
    MatmulKernel,
    UnsupportedKernel,
    build_kernel,
    build_matmul,
    contiguous_strides,
)
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.tensor.core import Tensor


def _group(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return list(groups[0].nodes)


def _buf(n):
    """resolve_input for INPUT nodes: their Buffer plus contiguous strides."""
    return ("buf", n.value, tuple(n.shape), dim.strides_for_shape(tuple(n.shape)), 0)


def test_contiguous_strides_matches_dim():
    for shape in [(), (5,), (2, 3), (2, 3, 4), (4, 1, 3, 2)]:
        assert contiguous_strides(shape) == dim.strides_for_shape(shape)


def test_contiguous_strides_values():
    assert contiguous_strides((2, 3, 4)) == (12, 4, 1)
    assert contiguous_strides((5,)) == (1,)
    assert contiguous_strides(()) == ()


def test_contiguous_strides_zero_dim():
    # Zero-sized dims contribute stride 1 (dim's rule), not 0.
    assert contiguous_strides((0, 3)) == (3, 1)


def test_kernel_buffer_dtype_property():
    from mu.storage import Buffer

    kb = KernelBuffer(Buffer(bytearray(8), dtypes.float32), (2,), (1,), 0)
    assert kb.dtype is dtypes.float32


def test_matmul_kernel_shape_properties():
    from mu.storage import Buffer

    kb = KernelBuffer(Buffer(bytearray(16), dtypes.float32), (2, 2), (2, 1), 0)
    k = MatmulKernel(4, 5, 3, kb, kb, dtypes.float32, batch_shape=(2, 7))
    assert k.out_shape == (2, 7, 4, 5)
    assert k.out_numel == 2 * 7 * 4 * 5


def test_symbolic_shape_rejected_by_build_kernel():
    b = Tensor([1.0]).expand(Var("B"))
    node = b.sum().node
    with pytest.raises(UnsupportedKernel, match="symbolic shape"):
        build_kernel([node], node, lambda n: ("buf", b.buffer, (Var("B"),), (1,), 0))


def test_symbolic_stride_rejected_by_build_kernel():
    b = Tensor([[1.0, 2.0]])
    node = b.sum(dim=1).node
    with pytest.raises(UnsupportedKernel, match="symbolic shape"):
        build_kernel(
            [node],
            node,
            lambda n: ("buf", b.buffer, (1, 2), (Var("S"), 1), 0),
        )


def test_build_kernel_builds_reduce():
    node = Tensor([1.0, 2.0]).sum().node
    k = build_kernel([node], node, _buf)
    assert k.reduce is not None
    assert k.reduce.kind is Op.SUM
    assert k.reduce.axes == (0,)
    assert k.loop_shape == (2,)
    assert k.out_shape == ()


def test_build_kernel_rejects_div():
    # Integer division has no defined lowering.
    a = Tensor([4, 6])
    b = Tensor([2, 3])
    node = (a / b).node
    with pytest.raises(UnsupportedKernel, match="division"):
        build_kernel([node], node, _buf)


def test_build_kernel_basic():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    t = a + b * a
    k = build_kernel(_group(t), t.node, _buf)
    assert k.out_shape == (2,)
    assert k.out_dtype is dtypes.float32
    assert len(k.ops) == 2


def test_build_matmul_rejects_rank_lt_2():
    a = Tensor([1.0, 2.0])
    b = Tensor([[1.0], [2.0]])
    with pytest.raises(ValueError, match="rank"):
        a.matmul(b)


def test_build_matmul_rejects_scalar_operand():
    node = Tensor([[1.0]]).matmul(Tensor([[1.0]])).node
    with pytest.raises(UnsupportedKernel, match="scalar"):
        build_matmul([node], node, lambda n: ("lit", 2.0, "float", 32))


def test_build_matmul_aliased_operand():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = a.matmul(a)
    k = build_matmul(_group(t), t.node, _buf)
    assert k.a is k.b


def test_build_kernel_axes_mismatch_is_value_error():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum()
    node = t.node
    node.arg = (0, 1, 2)  # more axes than rank
    with pytest.raises(ValueError, match="axes"):
        build_kernel([node], node, _buf)


def test_stitch_family_covers_ir_kinds():
    # Guard: every op the builders accept must be classified.
    for op in (Op.ADD, Op.SUM, Op.MAX, Op.MATMUL):
        assert FAMILY.get(op) is not None
