"""LOG: unary elementwise op (mirrors EXP)."""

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


def test_log_matches_numpy():
    data = [[1.0, 2.0, 0.5], [0.1, 3.0, 10.0]]
    ex = check(Tensor(data).log(), np.log(np.asarray(data)))
    assert ex.stats["c_launches"] == 1


def test_log_view_input():
    a = Tensor([[1.0, 2.0, 4.0], [0.5, 8.0, 0.25]])
    ex = check(
        a.permute(1, 0).log(), np.log(np.array([[1.0, 2.0, 4.0], [0.5, 8.0, 0.25]]).T)
    )
    assert ex.stats["c_launches"] == 1


def test_log_fuses_in_chain():
    a = Tensor([[1.0, 2.0], [0.5, 4.0]])
    b = Tensor([[2.0, 0.5], [3.0, 1.0]])
    t = (a * b).log() + a
    base = np.array([[1.0, 2.0], [0.5, 4.0]])
    other = np.array([[2.0, 0.5], [3.0, 1.0]])
    ex = check(t, np.log(base * other) + base)
    assert ex.stats["c_launches"] == 1


def test_log_int_rejected():
    with pytest.raises(TypeError, match="float"):
        Tensor([1, 2, 3]).log()


def test_log_gradcheck():
    gradcheck(lambda a: (a.log()).sum(), [[0.5, 1.5, 2.0]])
