"""Stage 2 S2.1: unified matmul metadata matches the per-kind builder."""

import pytest

from mu.backends.c.lower import _kernel_inputs
from mu.dtype import dtypes
from mu.executor.interpreter import Executor
from mu.executor.plan import Planner
from mu.kernel_ir import (
    Kernel,
    MatmulSchedule,
    Reduce,
    UnsupportedKernel,
    build_kernel,
    build_matmul,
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


def _assert_operand(got, want):
    assert got.shape == want.shape
    assert got.strides == want.strides
    assert got.offset == want.offset
    assert got.buffer.dtype is want.buffer.dtype


def _assert_inputs(new, old):
    old_inputs = _kernel_inputs(old)
    assert len(new.inputs) == len(old_inputs)
    for got, want in zip(new.inputs, old_inputs):
        _assert_operand(got, want)


CASES = [
    ("plain", lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2))),
    ("batched", lambda: Tensor.randn(2, 3, 4).matmul(Tensor.randn(2, 4, 5))),
    ("alias", lambda: (lambda x: x.matmul(x))(Tensor.randn(2, 2))),
    (
        "int",
        lambda: Tensor([[1, 2], [3, 4]]).matmul(Tensor([[5, 6], [7, 8]])),
    ),
    (
        "prologue_a",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)),
    ),
    (
        "prologue_b",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2) + 1.0),
    ),
    (
        "epilogue",
        lambda: Tensor.randn(2, 2).matmul(Tensor.randn(2, 2)) * 2.0 + 1.0,
    ),
    (
        "prologue_epilogue",
        lambda: (Tensor.randn(2, 2) * 2.0).matmul(Tensor.randn(2, 2)) * 3.0,
    ),
    (
        "transposed_a",
        lambda: Tensor.randn(2, 3).permute(1, 0).matmul(Tensor.randn(2, 4)),
    ),
]


@pytest.mark.parametrize("name,make", CASES)
def test_unified_matmul_matches_per_kind_builder(name, make):
    t = make()
    stitch, compute = _case(t)
    resolve = _resolve(stitch)
    old = build_matmul(compute, t.node, resolve)
    new = build_kernel(compute, t.node, resolve)

    mm = new.matmul
    assert mm is not None
    assert (mm.m, mm.n, mm.k) == (old.m, old.n, old.k)
    assert mm.batch_shape == tuple(old.batch_shape)
    assert new.out_shape == old.out_shape
    assert new.out_dtype is old.out_dtype
    assert mm.a_index == old.a_param
    assert mm.b_index == old.b_param
    assert mm.prologue_side == old.prologue_side
    _assert_operand(mm.a, old.a)
    _assert_operand(mm.b, old.b)
    assert (mm.a is mm.b) == (old.a is old.b)

    if old.prologue is None:
        assert mm.prologue is None
    else:
        assert mm.prologue.ops == old.prologue.ops
        assert mm.prologue.out_ref == old.prologue.out_ref

    if old.epilogue is None:
        assert new.epilogue is None
    else:
        assert new.epilogue.ops == old.epilogue.ops
        assert new.epilogue.out_ref == old.epilogue.out_ref

    _assert_inputs(new, old)
    assert new.schedule.variant == "tuned"
    assert new.schedule.tiles == (16, 16, 16)
    assert new.schedule.nthreads == 1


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
