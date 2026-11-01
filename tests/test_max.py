"""MAX: max reduction (stable-softmax needs it; grads split ties equally)."""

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


CASES = [
    ([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], None),
    ([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], 0),
    ([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], 1),
    ([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]], -1),
    ([[[1.0, 7.0], [3.0, 4.0]], [[5.0, 6.0], [2.0, 8.0]]], (0, 2)),
    ([1.0, -2.0, 3.0, -4.0], None),
]


@pytest.mark.parametrize("data,axis", CASES)
def test_max_matches_numpy(data, axis):
    expected = np.asarray(data, dtype=np.float64).max(axis=axis)
    ex = check(Tensor(data).max(axis), expected)
    assert ex.stats["c_launches"] == 1


def test_max_int_dtype():
    t = Tensor([[3, 1], [2, 5]]).max()
    out, ex = realize_c(t)
    assert np.asarray(out.data).reshape(out.shape).tolist() == 5
    assert ex.stats["c_launches"] == 1


def test_max_view_input():
    a = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    ex = check(
        a.permute(1, 0).max(0), np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]]).T.max(0)
    )
    assert ex.stats["c_launches"] == 1


def test_max_prologue():
    a = Tensor([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    base = np.array([[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])
    ex = check((a * 2.0).max(0), (base * 2.0).max(0))
    assert ex.stats["c_launches"] == 1


def test_max_empty_axis_raises():
    t = Tensor([]).max()
    with pytest.raises(ValueError, match="empty"):
        Executor(Stitch(t.node)).run()


def test_max_gradcheck():
    gradcheck(lambda a: (a.max(1)).sum(), [[1.0, 5.0, 3.0], [4.0, 2.0, 6.0]])


def test_max_ties_split_equally():
    a = Tensor([[2.0, 2.0, 1.0]], requires_grad=True)
    a.max().sum().backward(backend="c")
    got = np.asarray(a.grad.data, dtype=np.float64).reshape(a.grad.shape)
    assert np.allclose(got, [[0.5, 0.5, 0.0]])
