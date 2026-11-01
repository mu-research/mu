"""EXP: unary elementwise op (first of the transformer slice)."""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def check(t, expected):
    out, ex = realize_c(t)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


def test_exp_matches_numpy():
    data = [[1.0, 2.0, -0.5], [0.0, 0.25, -2.0]]
    ex = check(Tensor(data).exp(), np.exp(np.asarray(data)))
    assert ex.stats["c_launches"] == 1


def test_exp_1d_f64():
    from mu.dtype import dtypes

    t = Tensor([0.5, -1.5, 3.0], dtype=dtypes.float64).exp()
    assert t.dtype is dtypes.float64
    check(t, np.exp(np.array([0.5, -1.5, 3.0])))


def test_exp_view_input():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    ex = check(
        a.permute(1, 0).exp(), np.exp(np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).T)
    )
    assert ex.stats["c_launches"] == 1


def test_exp_fuses_in_chain():
    a = Tensor([[0.5, -0.5], [1.0, 2.0]])
    b = Tensor([[1.0, 1.0], [0.5, 0.5]])
    t = (a * b).exp() + a
    base = np.array([[0.5, -0.5], [1.0, 2.0]])
    other = np.array([[1.0, 1.0], [0.5, 0.5]])
    ex = check(t, np.exp(base * other) + base)
    assert ex.stats["c_launches"] == 1


def test_exp_int_rejected():
    with pytest.raises(TypeError, match="float"):
        Tensor([1, 2, 3]).exp()


def test_exp_matmul_epilogue():
    a = Tensor([[0.5, -0.5], [1.0, 0.0]])
    b = Tensor([[1.0, 0.5], [0.5, 1.0]])
    base = np.array([[0.5, -0.5], [1.0, 0.0]])
    other = np.array([[1.0, 0.5], [0.5, 1.0]])
    check(a.matmul(b).exp(), np.exp(base @ other))


def test_exp_sum_prologue():
    data = [[0.5, 1.0], [0.0, -0.5]]
    check(Tensor(data).exp().sum(1), np.exp(np.asarray(data)).sum(1))


def test_exp_gradcheck():
    gradcheck(lambda a: (a.exp()).sum(), [[0.5, -0.5, 1.0]])
