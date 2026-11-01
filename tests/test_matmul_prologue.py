"""Matmul prologue: a matmul absorbs single-consumer elementwise producers.

Mirrors the reduce-epilogue slice: one kernel per group, no recompute,
legality-only. At most one side fuses; both-sides stays split exactly as
before (no regression, still correct).
"""

import os

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.kernel_ir import UnsupportedKernel
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Op, Stitch
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck


def realize(t, backend="c", **kw):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend=backend, **kw)
    return out, ex


def check(t, expected, backend="c", **kw):
    out, ex = realize(t, backend, **kw)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


def test_prologue_a_side_fuses():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((8, 16))
    b = rng.standard_normal((16, 8))
    ex = check((Tensor(a.tolist()) * 2.0).matmul(Tensor(b.tolist())), (a * 2.0) @ b)
    assert ex.stats["c_launches"] == 1


def test_prologue_b_side_fuses():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((8, 16))
    b = rng.standard_normal((16, 8))
    ex = check(Tensor(a.tolist()).matmul(Tensor(b.tolist()) + 1.0), a @ (b + 1.0))
    assert ex.stats["c_launches"] == 1


def test_prologue_batched():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((2, 4, 8))
    b = rng.standard_normal((2, 8, 4))
    t = (Tensor(a.tolist()) * 0.5).matmul(Tensor(b.tolist()))
    ex = check(t, (a * 0.5) @ b)
    assert ex.stats["c_launches"] == 1


def test_prologue_and_epilogue():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((8, 16))
    b = rng.standard_normal((16, 8))
    t = ((Tensor(a.tolist()) * 2.0).matmul(Tensor(b.tolist()))) * 3.0
    ex = check(t, ((a * 2.0) @ b) * 3.0)
    assert ex.stats["c_launches"] == 1


def test_prologue_gradcheck():
    rng = np.random.default_rng(4)
    a = (rng.standard_normal((3, 4))).tolist()
    b = (rng.standard_normal((4, 2))).tolist()
    gradcheck(lambda x, y: ((x * 2.0).matmul(y)).sum(), a, b)


def test_both_sides_stays_split():
    # Each operand has its own chain: single-side rule refuses, and the
    # scheduler keeps today's split groups — still correct.
    rng = np.random.default_rng(5)
    a = rng.standard_normal((4, 8))
    b = rng.standard_normal((8, 4))
    ta = Tensor(a.tolist()) * 2.0
    tb = Tensor(b.tolist()) + 1.0
    t = ta.matmul(tb)
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert not any(
        any(n.op is Op.MATMUL for n in g.nodes) and len(g.nodes) > 1 for g in groups
    )
    check(t, (a * 2.0) @ (b + 1.0))


def test_prologue_keep_terminal():
    # A kept prologue node is a second terminal: the fused kernel serves the
    # matmul output while the keep compiles separately. Both correct.
    rng = np.random.default_rng(6)
    a = rng.standard_normal((4, 8))
    b = rng.standard_normal((8, 4))
    ta = Tensor(a.tolist())
    scaled = ta * 2.0
    t = scaled.matmul(Tensor(b.tolist()))
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    assert any(
        any(n.op is Op.MATMUL for n in g.nodes) and len(g.nodes) > 1 for g in groups
    )
    ex = Executor(stitch)
    out = ex.run_candidates(groups, backend="c", keep=frozenset({scaled.node}))
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    assert np.allclose(got, (a * 2.0) @ b, rtol=1e-4, atol=1e-5)
    assert scaled.node in ex.retained


def test_prologue_threaded_matches_serial():
    rng = np.random.default_rng(7)
    a = rng.standard_normal((256, 128))
    b = rng.standard_normal((128, 256))
    ta, tb = Tensor(a.tolist()), Tensor(b.tolist())
    ta2, tb2 = Tensor(a.tolist()), Tensor(b.tolist())

    old = os.environ.get("MU_THREADS")
    from mu.backends import c as bc

    try:
        os.environ["MU_THREADS"] = "1"
        bc._MATMUL_CACHE.clear()
        g1 = check((ta * 0.5).matmul(tb), (a * 0.5) @ b)
        os.environ["MU_THREADS"] = "4"
        bc._MATMUL_CACHE.clear()
        g2 = check((ta2 * 0.5).matmul(tb2), (a * 0.5) @ b)
    finally:
        if old is None:
            os.environ.pop("MU_THREADS", None)
        else:
            os.environ["MU_THREADS"] = old
        bc._MATMUL_CACHE.clear()
    assert g1.stats["c_launches"] == 1
    assert g2.stats["c_launches"] == 1


def test_both_sides_build_rejected():
    from mu.kernel_ir import build_matmul as bm

    rng = np.random.default_rng(8)
    a = rng.standard_normal((2, 2))
    b = rng.standard_normal((2, 2))
    ta = (Tensor(a.tolist()) * 2.0).matmul(Tensor(b.tolist()) + 1.0)
    stitch = Stitch(ta.node)
    compute = list(stitch.topo_sort())
    with pytest.raises(UnsupportedKernel):
        bm(
            compute,
            ta.node,
            lambda n: (_ for _ in ()).throw(AssertionError("unreachable")),
        )
