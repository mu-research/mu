"""TANH: unary elementwise op (GELU's tanh approximation)."""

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


def test_tanh_matches_numpy():
    data = [[-2.0, -0.5, 0.0], [0.5, 1.0, 3.0]]
    ex = check(Tensor(data).tanh(), np.tanh(np.asarray(data)))
    assert ex.stats["c_launches"] == 1


def test_tanh_view_input():
    a = Tensor([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]])
    ex = check(
        a.permute(1, 0).tanh(), np.tanh(np.array([[0.1, 0.2, 0.3], [1.0, 2.0, 3.0]]).T)
    )
    assert ex.stats["c_launches"] == 1


def test_tanh_fuses_in_chain():
    a = Tensor([[0.5, -0.5], [1.0, 2.0]])
    b = Tensor([[2.0, 2.0], [1.0, 1.0]])
    base = np.array([[0.5, -0.5], [1.0, 2.0]])
    other = np.array([[2.0, 2.0], [1.0, 1.0]])
    ex = check((a * b).tanh() + a, np.tanh(base * other) + base)
    assert ex.stats["c_launches"] == 1


def test_tanh_int_rejected():
    with pytest.raises(TypeError, match="float"):
        Tensor([1, 2, 3]).tanh()


def test_tanh_gradcheck():
    gradcheck(lambda a: a.tanh().sum(), [[-1.0, 0.0, 1.5]])
