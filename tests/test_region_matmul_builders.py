"""Matmul region metadata: prologue/epilogue sides, strides, alias, batch."""

import pytest

from mu.executor.interpreter import Executor
from mu.executor.plan import Planner
from mu.region_groups import build_region
from mu.region_ir import For, Matmul, UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _case(t):
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 1
    compute = [n for n in groups[0].nodes if n.op not in (Op.INPUT, Op.CONST)]
    return stitch, compute


def _resolve(stitch):
    ex = Executor(stitch)
    planned = Planner(ex)._plan_values(stitch.topo_sort())

    def resolve(n):
        return ex._resolve_for_kernel(n, planned)

    return resolve


def _find(stmts, kind):
    for st in stmts:
        if isinstance(st, kind):
            return st
        if isinstance(st, For):
            found = _find(st.body, kind)
            if found is not None:
                return found
    return None


CASES = [
    ("plain", lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2)), None, False),
    (
        "batched",
        lambda: Tensor.randn(2, 3, 4).matmul(Tensor.randn(2, 4, 5)),
        None,
        False,
    ),
    ("alias", lambda: (lambda x: x.matmul(x))(Tensor.randn(2, 2)), None, False),
    (
        "int",
        lambda: Tensor([[1, 2], [3, 4]]).matmul(Tensor([[5, 6], [7, 8]])),
        None,
        False,
    ),
    (
        "prologue_a",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)),
        "a",
        False,
    ),
    (
        "prologue_b",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2) + 1.0),
        "b",
        False,
    ),
    (
        "epilogue",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2)) * 2.0 + 1.0,
        None,
        True,
    ),
    (
        "prologue_epilogue",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)) * 3.0,
        "a",
        True,
    ),
    (
        "transposed_a",
        lambda: Tensor.randn(2, 3).permute(1, 0).matmul(Tensor.randn(2, 4)),
        None,
        False,
    ),
]


@pytest.mark.parametrize("name,make,side,has_epilogue", CASES)
def test_matmul_region_metadata(name, make, side, has_epilogue):
    t = make()
    stitch, compute = _case(t)
    region = build_region(compute, t.node, _resolve(stitch))
    mm = _find(region.body, Matmul)
    assert mm is not None
    assert (mm.a_expr is not None) == (side == "a")
    assert (mm.b_expr is not None) == (side == "b")
    assert (mm.epilogue is not None) == has_epilogue
    assert mm.m == 2 or name in ("batched", "transposed_a")
    assert region.buffers[0].dtype is t.node.dtype
    assert region.buffers[0].shape == tuple(t.node.shape)
    if name == "alias":
        assert mm.a is mm.b
    if name == "batched":
        assert region.body[0].axis.kind == "parallel"
        assert mm.m == 3 and mm.n == 5 and mm.k == 4


def test_both_side_prologues_stay_split():
    a = Tensor.randn(2, 2)
    b = Tensor.randn(2, 2)
    t = (a * 2.0).matmul(b + 1.0)
    stitch = Stitch(t.node)
    compute = [n for n in stitch.topo_sort() if n.op not in (Op.INPUT, Op.CONST)]
    with pytest.raises(UnsupportedKernel, match="both operands"):
        build_region(
            compute,
            t.node,
            lambda n: (_ for _ in ()).throw(AssertionError("unreachable")),
        )
