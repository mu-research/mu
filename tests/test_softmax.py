"""Stable softmax: max-subtract, exp, normalize (`Tensor.softmax`).

The composition lives in `tensor/tensor.py`; attention is its second
caller, which promoted it out of this test. These tests are the oracle
for it.
"""

import numpy as np

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck


def run_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def stable_np(base, axis):
    m = base.max(axis=axis, keepdims=True)
    e = np.exp(base - m)
    return e / e.sum(axis=axis, keepdims=True)


def check(t, expected):
    out, ex = run_c(t)
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(out.shape)
    assert got.shape == want.shape
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)
    return ex


def test_softmax_2d():
    base = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]])
    check(Tensor(base.tolist()).softmax(dim=1), stable_np(base, 1))


def test_softmax_large_values_stable():
    base = np.array([[1000.0, 1001.0, 999.0]])
    check(Tensor(base.tolist()).softmax(dim=1), stable_np(base, 1))


def test_softmax_dim0_and_neg():
    base = np.array([[1.0, 2.0], [3.0, 0.5], [-1.0, 4.0]])
    check(Tensor(base.tolist()).softmax(dim=0), stable_np(base, 0))
    check(Tensor(base.tolist()).softmax(dim=-1), stable_np(base, 1))


def test_softmax_rows_sum_to_one():
    out, _ = run_c(Tensor([[1.0, 2.0, 3.0]]).softmax(dim=1))
    got = np.asarray(out.data, dtype=np.float64).reshape(out.shape)
    assert np.allclose(got.sum(axis=1), 1.0)


def test_softmax_rejects_bad_dim_and_int():
    try:
        Tensor([[1.0, 2.0]]).softmax(dim=2)
    except ValueError as e:
        assert "out of range" in str(e)
    else:
        raise AssertionError("expected ValueError")
    try:
        Tensor([1, 2]).softmax()
    except TypeError as e:
        assert "float" in str(e)
    else:
        raise AssertionError("expected TypeError")


def test_softmax_gradcheck():
    gradcheck(
        lambda a: a.softmax(dim=1).sum(),
        [[1.0, 2.0, 3.0], [0.5, -1.0, 0.0]],
    )
