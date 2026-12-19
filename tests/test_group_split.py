"""Unit tests for group splitting (the scheduler/kernel-ir contract).

These pin the classification both sides rely on: prologue feeds the
reduction input / one matmul operand, epilogue consumes the matmul /
reduction output, both-sides stays split. The direction bugs caught during
step 5 (reachability walked the wrong way) are exactly what these guard.
"""

import pytest

from mu.region_groups import split_matmul_group, split_reduction_group
from mu.region_ir import UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import FAMILY, Op, Stitch
from mu.tensor.core import Tensor


def _group_of(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    return list(groups[0].nodes)


def test_matmul_prologue_a_side():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 0.0], [0.0, 1.0]])
    compute = _group_of((a * 2.0).matmul(b))
    (node,) = [n for n in compute if n.op is Op.MATMUL]
    pro_a, pro_b, epi = split_matmul_group(compute, node)
    assert [n.op for n in pro_a] == [Op.MUL]
    assert pro_b == []
    assert epi == []


def test_matmul_prologue_b_side():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 0.0], [0.0, 1.0]])
    compute = _group_of(a.matmul(b + 1.0))
    (node,) = [n for n in compute if n.op is Op.MATMUL]
    pro_a, pro_b, epi = split_matmul_group(compute, node)
    assert pro_a == []
    assert [n.op for n in pro_b] == [Op.ADD]
    assert epi == []


def test_matmul_epilogue_side():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 0.0], [0.0, 1.0]])
    compute = _group_of((a.matmul(b)) * 2.0)
    (node,) = [n for n in compute if n.op is Op.MATMUL]
    pro_a, pro_b, epi = split_matmul_group(compute, node)
    assert pro_a == [] and pro_b == []
    assert [n.op for n in epi] == [Op.MUL]


def test_matmul_both_sides_rejected():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 0.0], [0.0, 1.0]])
    t = (a * 2.0).matmul(b + 1.0)
    stitch = Stitch(t.node)
    compute = list(stitch.topo_sort())
    (node,) = [n for n in compute if n.op is Op.MATMUL]
    from mu.region_groups import build_region

    with pytest.raises(UnsupportedKernel):
        build_region(
            compute,
            node,
            lambda n: (_ for _ in ()).throw(AssertionError("must not resolve")),
        )


def test_split_matmul_group_owns_both_side_rule():
    # One predicate: independent prologues on each side stay split, and the
    # split is where the rule lives rather than in the builder or route.
    from mu.executor.routing import route_group

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[1.0, 0.0], [0.0, 1.0]])
    compute = Stitch(((a * 2.0).matmul(b + 1.0)).node).topo_sort()
    (node,) = [n for n in compute if n.op is Op.MATMUL]
    with pytest.raises(UnsupportedKernel, match="both operands"):
        split_matmul_group(compute, node)
    assert route_group([n for n in compute if n.op is not Op.MATMUL] + [node]) is None


def test_reduction_prologue_and_epilogue():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    compute = _group_of((a * 2.0).sum() / 4.0)
    (node,) = [n for n in compute if FAMILY.get(n.op) == "reduction"]
    prologue, epilogue = split_reduction_group(compute, node)
    assert [n.op for n in prologue] == [Op.MUL]
    assert [n.op for n in epilogue] == [Op.DIV]


def test_reduction_consumer_beats_producer_on_skip():
    # ADD consumes the sum AND the sum's input (skip): it is still an
    # epilogue node, never a prologue temp.
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    compute = _group_of(a.sum() + a)
    (node,) = [n for n in compute if FAMILY.get(n.op) == "reduction"]
    prologue, epilogue = split_reduction_group(compute, node)
    assert prologue == []
    assert [n.op for n in epilogue] == [Op.ADD]
