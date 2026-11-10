"""Stage 2: unified matmul stage metadata and invariants."""

import pytest

from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.executor.plan import Planner
from mu.kernel_ir import (
    Kernel,
    MatmulSchedule,
    Reduce,
    UnsupportedKernel,
    build_kernel,
)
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
def test_unified_matmul_metadata(name, make, side, has_epilogue):
    t = make()
    stitch, compute = _case(t)
    kernel = build_kernel(compute, t.node, _resolve(stitch))
    mm = kernel.matmul
    assert mm is not None

    assert mm.prologue_side == side
    assert (mm.prologue is not None) == (side is not None)
    assert (kernel.epilogue is not None) == has_epilogue
    assert mm.a.shape[-1] == mm.b.shape[-2] == mm.k
    assert mm.m == mm.a.shape[-2]
    assert mm.n == mm.b.shape[-1]
    assert mm.batch_shape == mm.a.shape[:-2] == mm.b.shape[:-2]
    assert kernel.out_shape == tuple(mm.batch_shape) + (mm.m, mm.n)
    assert kernel.out_dtype is t.node.dtype
    assert (mm.a_index is None) == (side == "a")
    assert (mm.b_index is None) == (side == "b")
    assert (mm.a is mm.b) == (name == "alias")
    if name == "alias":
        assert mm.a_index == mm.b_index
    assert kernel.inputs
    assert kernel.schedule.variant == "tuned"
    assert kernel.schedule.tiles == (16, 16, 16)
    assert kernel.schedule.nthreads == 1


def test_both_side_prologues_stay_split():
    a = Tensor.randn(2, 2)
    b = Tensor.randn(2, 2)
    t = (a * 2.0).matmul(b + 1.0)
    stitch = Stitch(t.node)
    compute = [n for n in stitch.topo_sort() if n.op not in (Op.INPUT, Op.CONST)]
    with pytest.raises(UnsupportedKernel, match="both operands"):
        build_kernel(compute, t.node, lambda n: None)


def test_kernel_stage_invariants():
    base = ((1,), (1,), dtypes.float32, [], [], [], ("tmp", 0))
    with pytest.raises(ValueError, match="schedule"):
        Kernel(*base, matmul=object())
    with pytest.raises(ValueError, match="schedule"):
        Kernel(*base, schedule=MatmulSchedule())
    with pytest.raises(ValueError, match="reduction and a matmul"):
        Kernel(
            *base,
            reduce=Reduce((0,), Op.SUM),
            matmul=object(),
            schedule=MatmulSchedule(),
        )
