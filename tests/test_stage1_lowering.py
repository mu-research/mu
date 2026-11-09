"""Stage 1 S1.2: the unified lowering and runtime match the old reduce path."""

import pytest

from mu import dim
from mu.backends.c.lower import lower, lower_max, lower_sum
from mu.executor.interpreter import Executor
from mu.kernel_ir import UnsupportedKernel, build_kernel, build_max, build_sum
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


CASES = [
    ("sum", lambda a, b: a.sum(dim=1), build_sum, lower_sum),
    ("sum_prologue", lambda a, b: (a - b).sum(dim=1), build_sum, lower_sum),
    (
        "sum_epilogue",
        lambda a, b: (a - b).sum(dim=1) * 2.0 + 1.0,
        build_sum,
        lower_sum,
    ),
    ("max", lambda a, b: a.max(dim=1), build_max, lower_max),
    ("max_prologue", lambda a, b: (a * b).max(dim=1), build_max, lower_max),
    (
        "max_epilogue",
        lambda a, b: (a * b).max(dim=1) * 2.0 + 1.0,
        build_max,
        lower_max,
    ),
]


@pytest.mark.parametrize("name,make,builder,old_lower", CASES)
def test_unified_lowering_matches_old_source(name, make, builder, old_lower):
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    b = Tensor([[0.5, 1.5, 2.5], [1.0, 2.0, 3.0]])
    t = make(a, b)
    nodes = _group(t)
    old = builder(nodes, t.node, _resolve)
    new = build_kernel(nodes, t.node, _resolve)
    assert lower(new) == old_lower(old)


def test_capture_and_replay_a_reduction():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1)
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    program = ex.capture(Scheduler(stitch).schedule())
    bindings = {slot: node.value for node, slot in program.input_slots.items()}
    program.replay(bindings)
    got = program.value(t.node)
    ref = Executor(Stitch(t.node)).run()
    assert got.to_list() == ref.data


def test_unified_reduction_rejects_symbolic_shape():
    builder = build_kernel
    from mu.dim import Var

    b = Tensor([1.0]).expand(Var("B"))
    node = b.sum().node
    with pytest.raises(UnsupportedKernel, match="symbolic"):
        builder([node], node, lambda n: ("buf", b.buffer, (Var("B"),), (1,), 0))
