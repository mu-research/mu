"""SGD updates parameters in place: stable node/buffer identity."""

import pytest

from mu.dtype import dtypes
from mu.nn import Parameter, SGD
from mu.storage import View
from mu.tensor import Tensor


def test_step_preserves_node_and_buffer_identity():
    p = Parameter([1.0, 2.0])
    node, buf = p.node, p.buffer
    opt = SGD([p], lr=0.1)
    (p * 2.0).sum().backward()
    opt.step()
    assert p.node is node
    assert p.buffer is buf
    assert p.requires_grad is True
    assert p.grad is not None
    assert p.data == pytest.approx([0.8, 1.8])


def test_step_updates_values_in_place():
    p = Parameter([1.0])
    opt = SGD([p], lr=0.5)
    (p * 2.0).sum().backward()
    opt.step()
    assert p.data == pytest.approx([0.0])


def test_repeated_steps_keep_identity():
    p = Parameter([1.0])
    opt = SGD([p], lr=0.1)
    node, buf = p.node, p.buffer
    for _ in range(3):
        opt.zero_grad()
        (p * p).sum().backward()
        opt.step()
        assert p.node is node
        assert p.buffer is buf


def test_copy_requires_matching_shape():
    a = Tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="mismatch"):
        a.copy_(Tensor([1.0]))


def test_copy_requires_matching_dtype():
    a = Tensor([1.0, 2.0])
    with pytest.raises(ValueError, match="mismatch"):
        a.copy_(Tensor([1.0, 2.0], dtype=dtypes.float64))


def test_copy_requires_a_tensor():
    a = Tensor([1.0, 2.0])
    with pytest.raises(TypeError, match="Tensor"):
        a.copy_([1.0, 2.0])


def test_copy_rejects_views():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    a.buffer = View(a.buffer, (2, 2), (1, 2), 0)
    with pytest.raises(RuntimeError, match="view"):
        a.copy_(Tensor([[1.0, 2.0], [3.0, 4.0]]))


def test_copy_realizes_lazy_target():
    a = Tensor([1.0, 2.0])
    y = a * 2.0
    y.copy_(Tensor([5.0, 6.0]))
    assert y.data == pytest.approx([5.0, 6.0])
