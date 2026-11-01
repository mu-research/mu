"""`Tensor.realize`: explicit + implicit realization (tinygrad-shaped API)."""

import numpy as np
import pytest

from mu.tensor.tensor import Tensor


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def test_realize_is_lazy_then_cached():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    w = leaf([[5.0, 6.0], [7.0, 8.0]])
    y = a.matmul(w)
    assert y.buffer is None
    assert y.realize() is y
    assert y.buffer is not None
    buf = y.buffer
    assert y.realize() is y
    assert y.buffer is buf


def test_realize_matches_numpy():
    a = np.arange(6, dtype=np.float64).reshape(2, 3)
    w = np.arange(12, dtype=np.float64).reshape(3, 4) + 1
    y = leaf(a.tolist()).matmul(leaf(w.tolist())).realize()
    assert np.allclose(np.asarray(y.data).reshape(y.shape), a @ w)


def test_realize_several_tensors_in_one_graph():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    r1 = (a * 2.0).sum()
    r2 = (a + 1.0).sum()
    assert r1.buffer is None and r2.buffer is None
    assert r1.realize(r2) is r1
    assert r1.buffer is not None and r2.buffer is not None
    assert r1.item() == pytest.approx(20.0)
    assert r2.item() == pytest.approx(14.0)


def test_realize_interp_backend():
    a = leaf([[1.0, 2.0]])
    y = a * 3.0
    y.realize(backend="interp")
    assert np.allclose(np.asarray(y.data), [3.0, 6.0])


def test_tolist_and_item_realize_implicitly():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    lazy = a.matmul(a)
    assert lazy.buffer is None
    assert lazy.tolist() == [[7.0, 10.0], [15.0, 22.0]]
    assert lazy.buffer is not None
    scalar = (a * 2.0).sum()
    assert scalar.buffer is None
    assert scalar.item() == pytest.approx(20.0)


def test_realize_does_not_change_backward_loss_caching():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    loss = (a * a).sum()
    loss.backward(backend="c")
    assert loss.buffer is not None
    assert loss.item() == pytest.approx(30.0)
