"""SQRT: unary elementwise op (LayerNorm's normalizer)."""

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


def test_sqrt_matches_numpy():
    data = [[1.0, 4.0, 9.0], [0.25, 2.0, 16.0]]
    ex = check(Tensor(data).sqrt(), np.sqrt(np.asarray(data)))
    assert ex.stats["c_launches"] == 1


def test_sqrt_view_input():
    a = Tensor([[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]])
    ex = check(
        a.permute(1, 0).sqrt(),
        np.sqrt(np.array([[1.0, 4.0, 9.0], [16.0, 25.0, 36.0]]).T),
    )
    assert ex.stats["c_launches"] == 1


def test_sqrt_fuses_in_chain():
    a = Tensor([[1.0, 4.0], [9.0, 16.0]])
    b = Tensor([[2.0, 2.0], [2.0, 2.0]])
    base = np.array([[1.0, 4.0], [9.0, 16.0]])
    other = np.array([[2.0, 2.0], [2.0, 2.0]])
    ex = check((a * b).sqrt() + a, np.sqrt(base * other) + base)
    assert ex.stats["c_launches"] == 1


def test_sqrt_int_rejected():
    with pytest.raises(TypeError, match="float"):
        Tensor([1, 2, 3]).sqrt()


def test_sqrt_gradcheck():
    gradcheck(lambda a: a.sqrt().sum(), [[0.5, 1.5, 2.5]])
