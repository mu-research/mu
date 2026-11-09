"""Tiny decoder-only LM: shapes, causality, and a copy-task training loop."""

import random

import numpy as np
import pytest

from mu.nn import CrossEntropyLoss, SGD, TransformerLM
from mu.tensor.core import Tensor


def tiny_model():
    return TransformerLM(vocab_size=8, d_model=8, heads=2, d_ff=16, blocks=1, max_seq=8)


def test_lm_forward_shapes_and_vocab_axis():
    random.seed(0)
    model = tiny_model()
    out = model(Tensor([[0, 1, 2, 3], [4, 5, 6, 7]]))
    assert out.shape == (2, 4, 8)


def test_lm_training_decreases_loss_on_copy():
    random.seed(1)
    model = tiny_model()
    opt = SGD(model.parameters(), lr=0.1)
    loss_fn = CrossEntropyLoss()
    ids = [[0, 1, 2, 3, 0, 1, 2, 3], [3, 2, 1, 0, 3, 2, 1, 0]]
    targets = [row[1:] + row[:1] for row in ids]
    losses = []
    for _ in range(30):
        opt.zero_grad()
        loss = loss_fn(model(Tensor(ids)), Tensor(targets))
        value = loss.item()
        losses.append(value)
        loss.backward()
        opt.step()
    assert all(np.isfinite(losses))
    assert losses[-1] < losses[0]
    assert losses[-1] < 1.0


def test_lm_causal_invariance():
    random.seed(2)
    model = tiny_model()
    out = model(Tensor([[0, 1, 2, 3, 4, 5]])).tolist()[0]
    altered = model(Tensor([[0, 1, 2, 3, 0, 5]])).tolist()[0]
    assert out[0] == altered[0]
    assert out[1] == altered[1]
    assert out[2] == altered[2]
    assert out[3] == altered[3]
    assert out[4] != altered[4]


def test_lm_grads_finite_and_present():
    random.seed(3)
    model = tiny_model()
    x = Tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
    t = Tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    CrossEntropyLoss()(model(x), t).backward()
    named = model.named_parameters()
    assert named
    for name, param in named:
        assert param.grad is not None, name
        assert np.all(np.isfinite(np.asarray(param.grad.tolist()))), name


def test_lm_deterministic_init():
    random.seed(4)
    first = TransformerLM(8, 8, 2, 16, 1, 8)
    x = Tensor([[0, 1, 2, 3]])
    loss_fn = CrossEntropyLoss()
    t = Tensor([[1, 2, 3, 0]])
    first_loss = loss_fn(first(x), t).item()
    random.seed(4)
    second = TransformerLM(8, 8, 2, 16, 1, 8)
    assert loss_fn(second(x), t).item() == first_loss


def test_lm_rejects_bad_inputs():
    model = tiny_model()
    with pytest.raises(TypeError, match="Tensor"):
        model([[0, 1]])
    with pytest.raises(TypeError, match="integer"):
        model(Tensor([[0.0, 1.0]]))
    with pytest.raises(ValueError, match="batch, seq"):
        model(Tensor([0, 1, 2]))
    with pytest.raises(ValueError, match="batch, seq"):
        model(Tensor([[[0, 1]]]))
    with pytest.raises(ValueError, match="max_seq"):
        model(Tensor([[0] * 9]))
