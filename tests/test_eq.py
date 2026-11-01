"""EQ: elementwise == with bool output (mask source for MAX's VJP)."""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def check(t, expected):
    from mu.dtype import dtypes

    assert t.dtype is dtypes.bool
    out, ex = realize_c(t)
    got = np.asarray(out.data, dtype=bool).reshape(out.shape)
    want = np.asarray(expected, dtype=bool).reshape(out.shape)
    assert got.shape == want.shape
    assert np.array_equal(got, want)
    return ex


def test_eq_matches_numpy():
    a = [[1.0, 2.0, 3.0], [4.0, 2.0, 6.0]]
    ex = check(Tensor(a).eq(2.0), np.asarray(a) == 2.0)
    assert ex.stats["c_launches"] == 1


def test_eq_tensor_tensor_broadcast():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([2.0, 4.0])
    ex = check(a.eq(b), np.array([[1.0, 2.0], [3.0, 4.0]]) == np.array([2.0, 4.0]))
    assert ex.stats["c_launches"] == 1


def test_eq_int_inputs():
    ex = check(Tensor([1, 2, 3]).eq(2), np.array([1, 2, 3]) == 2)
    assert ex.stats["c_launches"] == 1


def test_eq_fuses_in_chain():
    a = Tensor([[1.0, 2.0], [2.0, 5.0]])
    t = (a * 2.0).eq(4.0)
    base = np.array([[1.0, 2.0], [2.0, 5.0]])
    ex = check(t, base * 2.0 == 4.0)
    assert ex.stats["c_launches"] == 1


def test_eq_has_no_grad_rule():
    with pytest.raises(NotImplementedError, match="not differentiable"):
        Tensor([1.0, 2.0], requires_grad=True).eq(1.0).sum().backward()


def test_eq_matmul_epilogue_falls_back():
    """Dtype-changing epilogues do not compile; interp fallback stays correct."""
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[0.5, 1.0], [1.5, 2.0]])
    t = (a.matmul(b)).eq(4.0)
    out, ex = realize_c(t)
    base = np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([[0.5, 1.0], [1.5, 2.0]])
    got = np.asarray(out.data, dtype=bool).reshape(out.shape)
    assert np.array_equal(got, base == 4.0)
    assert ex.stats["c_launches"] == 0
