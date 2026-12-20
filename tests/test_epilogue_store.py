"""Epilogue-before-store: one pass, one store, no second read of `out`.

Debt #2 from the lowering roadmap. The emitter applies the epilogue chain to
the register accumulator and stores once; these tests pin both the structure
(no `out` read in the emitted C) and numerical agreement with the interpreter.
"""

import numpy as np
import pytest

from mu.backends.c.region import lower_region
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor


def _lower_for(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    values = {}
    for node in stitch.topo_sort():
        if node.op in (Op.INPUT, Op.CONST):
            values[node] = ex._execute_node(node, values)
    groups = Scheduler(stitch).schedule()
    cand = next(g for g in groups if t.node in g.nodes)
    compute = [n for n in cand.nodes if n.op not in (Op.INPUT, Op.CONST)]
    region = build_region(compute, t.node, lambda n: ex._resolve_for_kernel(n, values))
    return region, lower_region(region)


def _run_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    return ex.run_candidates(Scheduler(stitch).schedule(), backend="c").data


def _run_ref(t):
    return Executor(Stitch(t.node)).run().data


def _no_out_read(src):
    # Stores are fine (`out[...] = ...`); the old second pass read `out` on
    # the right-hand side and accumulated into out cell by cell.
    assert "= out[" not in src
    assert "+= out[" not in src
    assert "out[" in src


def _matmul_epilogue():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    return (a.matmul(b)) * 2.0 + 1.0


@pytest.mark.parametrize(
    "make",
    [
        _matmul_epilogue,
        lambda: Tensor([[1.0, 2.0], [3.0, 4.0]]).sum(dim=1) / 3.0,
        lambda: Tensor([[1.0, 2.0], [3.0, 4.0]]).max(dim=1) * 2.0,
        lambda: Tensor([[1.0, 2.0], [3.0, 4.0]]).sum(dim=1) + 5.0,
    ],
    ids=["matmul-epilogue", "sum-div", "max-mul", "sum-add"],
)
def test_no_second_pass_and_matches_interpreter(make):
    t = make()
    _, src = _lower_for(t)
    _no_out_read(src)
    got = np.asarray(_run_c(t), dtype=np.float64)
    want = np.asarray(_run_ref(t), dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_reduction_epilogue_broadcast_operand():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    bias = Tensor([10.0, 20.0])
    t = a.sum(dim=1) * bias
    _, src = _lower_for(t)
    _no_out_read(src)
    got = np.asarray(_run_c(t), dtype=np.float64)
    want = np.asarray(_run_ref(t), dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


def test_reduction_epilogue_scalar_output():
    t = Tensor([[1.0, 2.0], [3.0, 4.0]]).sum() / 2.0
    _, src = _lower_for(t)
    _no_out_read(src)
    np.testing.assert_allclose(_run_c(t), _run_ref(t), rtol=1e-5, atol=1e-6)


def test_matmul_epilogue_with_broadcast_operand():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    bias = Tensor([10.0, 20.0])
    t = a.matmul(b) * bias
    _, src = _lower_for(t)
    _no_out_read(src)
    got = np.asarray(_run_c(t), dtype=np.float64)
    want = np.asarray(_run_ref(t), dtype=np.float64)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)
