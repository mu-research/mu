"""Opt-in gradient tracking: requires_grad, Parameter, targets, no_grad."""

import pytest

from mu.nn import Linear, Parameter, SGD
from mu.tensor import Tensor, enable_grad, inference_mode, no_grad


def test_default_leaf_does_not_track():
    x = Tensor([1.0, 2.0])
    assert x.requires_grad is False
    (x * 2.0).sum().backward()
    assert x.grad is None


def test_requires_grad_opt_in():
    x = Tensor([1.0, 2.0]).requires_grad_()
    assert x.requires_grad is True
    (x * 2.0).sum().backward()
    assert x.grad.data == pytest.approx([2.0, 2.0])


def test_parameter_tracks_and_nn_uses_it():
    p = Parameter([1.0, 2.0])
    assert p.requires_grad is True
    layer = Linear(3, 2)
    assert all(q.requires_grad for _, q in layer.named_parameters())


def test_parameter_from_tensor():
    p = Parameter(Tensor.ones(2))
    assert p.requires_grad is True
    (p * 2.0).sum().backward()
    assert p.grad.data == pytest.approx([2.0, 2.0])


def test_backward_targets_prune_other_leaves():
    a = Tensor([1.0], requires_grad=True)
    b = Tensor([2.0], requires_grad=True)
    (a * 2.0 + b * 3.0).sum().backward(targets=[a])
    assert a.grad.data == pytest.approx([2.0])
    assert b.grad is None


def test_targets_accept_tensor_or_node():
    a = Tensor([1.0], requires_grad=True)
    (a * 2.0).sum().backward(targets=[a.node])
    assert a.grad.data == pytest.approx([2.0])


def test_target_must_be_leaf():
    a = Tensor([1.0], requires_grad=True)
    y = a * 2.0
    with pytest.raises(ValueError, match="leaf"):
        y.sum().backward(targets=[y])


def test_target_must_require_grad():
    a = Tensor([1.0])
    with pytest.raises(ValueError, match="require grad"):
        (a * 2.0).sum().backward(targets=[a])


def test_target_must_be_in_graph():
    a = Tensor([1.0], requires_grad=True)
    other = Tensor([2.0], requires_grad=True)
    with pytest.raises(ValueError, match="not in this graph"):
        (a * 2.0).sum().backward(targets=[other])


def test_no_grad_disables_tracking_and_nests():
    a = Tensor([1.0], requires_grad=True)
    with no_grad():
        assert (a * 2.0).requires_grad is False
        with enable_grad():
            assert (a * 3.0).requires_grad is True
    assert (a * 4.0).requires_grad is True


def test_inference_mode_is_no_grad():
    a = Tensor([1.0], requires_grad=True)
    with inference_mode():
        assert (a * 2.0).requires_grad is False


def test_requires_grad_setter_rejects_non_leaf():
    a = Tensor([1.0], requires_grad=True)
    y = a * 2.0
    with pytest.raises(RuntimeError, match="leaf"):
        y.requires_grad = True


def test_sgd_rejects_non_tracking_param():
    with pytest.raises(ValueError, match="require grad"):
        SGD([Tensor([1.0])], lr=0.1)


def test_optimizer_step_preserves_trainability():
    p = Parameter([1.0, 2.0])
    opt = SGD([p], lr=0.1)
    opt.zero_grad()
    (p * 2.0).sum().backward()
    opt.step()
    assert p.requires_grad is True
    p.zero_grad()
    (p * 3.0).sum().backward()
    assert p.grad is not None
