"""`nn.CrossEntropyLoss`: stable log-softmax over one-hot targets."""

import math

import numpy as np
import pytest

from mu.nn import CrossEntropyLoss
from mu.tensor.core import Tensor
from tests.gradcheck import gradcheck


def _numpy_ce(logits, targets):
    shifted = logits - logits.max(axis=-1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))
    idx = tuple(np.indices(targets.shape)) + (targets,)
    return float(-log_probs[idx].mean())


def test_cross_entropy_matches_numpy():
    loss_fn = CrossEntropyLoss()
    logits = [
        [[1.0, -1.0, 0.5], [0.0, 2.0, -0.5]],
        [[-1.0, 0.0, 1.0], [2.0, 1.0, -2.0]],
    ]
    targets = [[0, 1], [2, 0]]
    got = loss_fn(Tensor(logits), Tensor(targets))
    assert got.shape == ()
    assert got.item() == pytest.approx(
        _numpy_ce(np.asarray(logits), np.asarray(targets)), rel=1e-5
    )


def test_cross_entropy_known_value():
    loss_fn = CrossEntropyLoss()
    got = loss_fn(Tensor([[0.0, 0.0]]), Tensor([0]))
    assert got.item() == pytest.approx(math.log(2), rel=1e-6)


def test_cross_entropy_stable_large_logits():
    loss_fn = CrossEntropyLoss()
    logits = [[[1000.0, 1001.0, 999.0]], [[-1000.0, -999.0, -1001.0]]]
    targets = [[1], [1]]
    got = loss_fn(Tensor(logits), Tensor(targets))
    want = _numpy_ce(np.asarray(logits), np.asarray(targets))
    assert np.isfinite(got.item())
    assert got.item() == pytest.approx(want, rel=1e-5)


def test_cross_entropy_scalar_target():
    loss_fn = CrossEntropyLoss()
    got = loss_fn(Tensor([1.0, 2.0, 0.5, -1.0]), Tensor(2))
    want = _numpy_ce(np.asarray([1.0, 2.0, 0.5, -1.0]), np.asarray(2))
    assert got.shape == ()
    assert got.item() == pytest.approx(want, rel=1e-5)


def test_cross_entropy_weight_gradcheck():
    targets = Tensor([[0, 1]])
    gradcheck(
        lambda logits: CrossEntropyLoss()(logits, targets),
        [[[1.0, 2.0, -1.0], [0.5, -0.5, 1.5]]],
    )


def test_cross_entropy_grads_are_finite():
    loss_fn = CrossEntropyLoss()
    logits = Tensor.randn(2, 3, 5)
    logits.requires_grad_(True)
    loss_fn(logits, Tensor([[0, 1, 2], [4, 3, 2]])).backward()
    assert logits.grad is not None
    assert np.all(np.isfinite(np.asarray(logits.grad.tolist())))


def test_cross_entropy_rejects_bad_inputs():
    loss_fn = CrossEntropyLoss()
    with pytest.raises(TypeError, match="Tensors"):
        loss_fn([[1.0]], Tensor([[0]]))
    with pytest.raises(TypeError, match="float"):
        loss_fn(Tensor([[1, 2]]), Tensor([[0]]))
    with pytest.raises(TypeError, match="integer"):
        loss_fn(Tensor([[1.0, 2.0]]), Tensor([[0.5]]))
    with pytest.raises(ValueError, match="match"):
        loss_fn(Tensor.randn(2, 2, 3), Tensor([[0, 1, 2]]))
    with pytest.raises(ValueError, match="out of"):
        loss_fn(Tensor.randn(1, 1, 3), Tensor([[3]]))
    with pytest.raises(ValueError, match="out of"):
        loss_fn(Tensor.randn(1, 1, 3), Tensor([[-1]]))
