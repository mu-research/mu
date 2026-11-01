"""Reduce epilogues: a SUM/MAX absorbs single-consumer elementwise consumers.

Mirrors the matmul-epilogue slice (op segregation step 3): one kernel per
group, no recompute, legality-only. Multi-consumer reductions stay split.
"""

import numpy as np

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck


def realize(t, backend="c"):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend=backend)
    return out, ex


def check(t, expected, backend="c"):
    out, ex = realize(t, backend)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


def test_sum_div_epilogue_fuses():
    a = (np.arange(24, dtype=float).reshape(4, 6) + 2.0) / 7.0
    ex = check(Tensor(a.tolist()).sum(dim=1) / 4.0, a.sum(axis=1) / 4.0)
    assert ex.stats["c_launches"] == 1


def test_sum_epilogue_chain():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((3, 2, 8)) + 2.0
    t = Tensor(a.tolist()).sum(dim=(0, 2)) * 0.5 + 1.0
    ex = check(t, a.sum(axis=(0, 2)) * 0.5 + 1.0)
    assert ex.stats["c_launches"] == 1


def test_sum_prologue_and_epilogue():
    rng = np.random.default_rng(1)
    a = rng.standard_normal((4, 32)) + 2.0
    t = (Tensor(a.tolist()) * 2.0).sum(dim=1) / 4.0
    ex = check(t, (a * 2.0).sum(axis=1) / 4.0)
    assert ex.stats["c_launches"] == 1


def test_max_epilogue_fuses():
    rng = np.random.default_rng(2)
    a = rng.standard_normal((5, 9))
    ex = check(Tensor(a.tolist()).max(dim=1) + 1.0, a.max(axis=1) + 1.0)
    assert ex.stats["c_launches"] == 1


def test_sum_epilogue_broadcast_operand():
    rng = np.random.default_rng(3)
    a = rng.standard_normal((6, 4)) + 2.0
    s = rng.standard_normal((4,)) * 0.1
    t = Tensor(a.tolist()).sum(dim=0) * Tensor(s.tolist())
    ex = check(t, a.sum(axis=0) * s)
    assert ex.stats["c_launches"] == 1


def test_sum_epilogue_gradcheck():
    rng = np.random.default_rng(4)
    a = (rng.standard_normal((3, 5)) + 2.0).tolist()
    gradcheck(lambda t: (t.sum(dim=1) / 2.0).sum(), a)


def test_max_epilogue_gradcheck():
    rng = np.random.default_rng(5)
    a = (rng.standard_normal((3, 5)) + 2.0).tolist()
    gradcheck(lambda t: (t.max(dim=1) + 1.0).sum(), a)


def test_multi_consumer_sum_stays_split():
    a = (np.arange(12, dtype=float).reshape(3, 4) + 1.0).tolist()
    base = Tensor(a).sum(dim=1)
    t = base * base
    stitch = Stitch(t.node)
    groups = Scheduler(stitch).schedule()
    kinds = [[n.op.name for n in g.nodes] for g in groups]
    assert ["SUM"] in kinds  # the shared sum keeps its own group


def test_shared_prologue_epilogue_input_fuses_once():
    # `c` feeds the prologue MUL and the epilogue MUL: prebinding shares one
    # buffer slot (matmul-epilogue style), so the inner group fuses.
    a = (np.arange(24, dtype=float).reshape(4, 6) + 1.0).tolist()
    c = (np.arange(6, dtype=float) + 1.0).tolist()
    ta, tc = Tensor(a), Tensor(c)
    t = (((ta * tc).sum(dim=0)) * tc).sum()
    ex = check(
        t,
        ((np.asarray(a) * np.asarray(c)).sum(axis=0) * np.asarray(c)).sum(),
    )
    assert ex.stats["c_launches"] == 2  # inner fused group + outer sum


def test_shape_changing_epilogue_falls_back():
    # Scalar sum divided by a vector broadcasts to a new shape: not an
    # in-place epilogue, so the inner build is rejected and that group runs
    # through the interpreter. Only the outer scalar sum compiles.
    a = (np.arange(8, dtype=float) + 1.0).tolist()
    x = Tensor(a)
    t = ((x * 2.0).sum() / x).sum()
    out, ex = realize(t)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = ((np.asarray(a) * 2.0).sum() / np.asarray(a)).sum()
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    assert ex.stats["c_launches"] == 1  # outer sum only; inner is interp
