"""`nn.Embedding`: one-hot matmul parity, weight grads, id validation."""

import random

import numpy as np
import pytest

from mu.nn import Embedding
from mu.tensor.core import Tensor
from tests.gradcheck import gradcheck


def test_embedding_forward_matches_numpy():
    random.seed(0)
    module = Embedding(4, 3)
    ids = Tensor([[0, 1], [3, 2]])
    out = module(ids)

    w = np.asarray(module.weight.data, dtype=np.float64).reshape(4, 3)
    x = np.asarray(ids.data, dtype=np.int64).reshape(2, 2)
    onehot = np.eye(4)[x]
    assert out.shape == (2, 2, 3)
    assert np.allclose(np.asarray(out.tolist(), dtype=np.float64), onehot @ w)


def test_embedding_repeated_ids_and_rank():
    random.seed(1)
    module = Embedding(3, 2)
    one_d = module(Tensor([2, 0, 2, 1]))
    assert one_d.shape == (4, 2)
    w = np.asarray(module.weight.data, dtype=np.float64).reshape(3, 2)
    assert np.allclose(
        np.asarray(one_d.tolist(), dtype=np.float64).reshape(4, 2),
        np.eye(3)[[2, 0, 2, 1]] @ w,
    )
    three_d = module(Tensor([[[1]]]))
    assert three_d.shape == (1, 1, 1, 2)


def test_embedding_weight_grad_accumulates_per_token():
    random.seed(2)
    module = Embedding(3, 2)
    ids = Tensor([[0, 1], [1, 0]])
    module(ids).sum().backward()

    grad = np.asarray(module.weight.grad.data, dtype=np.float64).reshape(3, 2)
    assert np.allclose(grad, [[2.0, 2.0], [2.0, 2.0], [0.0, 0.0]])
    assert module.weight.grad.shape == (3, 2)


def test_embedding_weight_gradcheck():
    onehot = Tensor([[0, 1], [1, 0]]).reshape(4, 1).eq(Tensor([0, 1, 2]).reshape(1, 3))
    assert onehot.shape == (4, 3)
    gradcheck(
        lambda w: onehot.matmul(w).reshape(2, 2, 2).sum(),
        [[0.5, -0.5], [1.5, 0.25], [-1.0, 2.0]],
    )


def test_embedding_rejects_bad_ids():
    module = Embedding(4, 3)
    with pytest.raises(TypeError, match="integer"):
        module(Tensor([1.0, 2.0]))
    with pytest.raises(TypeError, match="Tensor"):
        module([[0, 1]])
    with pytest.raises(ValueError, match="out of"):
        module(Tensor([[0, 4]]))
    with pytest.raises(ValueError, match="out of"):
        module(Tensor([[-1, 0]]))


def test_embedding_rejects_bad_sizes():
    with pytest.raises(ValueError, match="positive"):
        Embedding(0, 3)
    with pytest.raises(ValueError, match="positive"):
        Embedding(4, 0)


def test_embedding_parameters_registered():
    module = Embedding(5, 4)
    assert [name for name, _ in module.named_parameters()] == ["weight"]
    assert len(module.parameters()) == 1
