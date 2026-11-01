import pytest

from mu.dim import Var
from mu.executor.executor import Executor
from mu.stitch.stitch import Stitch
from mu.storage import View
from mu.tensor.tensor import Tensor


def realize(t):
    return Executor(Stitch(t.node)).run()


def test_reshape_end_to_end():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    out = realize(a.reshape(3, 2))
    assert out.data == [1, 2, 3, 4, 5, 6]
    assert out.shape == (3, 2)
    assert isinstance(out.buffer, View) and out.buffer.base is a.buffer


def test_permute_end_to_end():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    out = realize(a.permute(1, 0))
    assert out.data == [1, 4, 2, 5, 3, 6]
    assert out.shape == (3, 2)
    assert out.strides == (1, 3)


def test_expand_end_to_end():
    a = Tensor([1, 2, 3])
    out = realize(a.expand(2, 3))
    assert out.data == [1, 2, 3, 1, 2, 3]
    assert out.shape == (2, 3)


def test_narrow_end_to_end():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    out = realize(a.narrow(0, 1, 1))
    assert out.data == [4, 5, 6]
    assert out.shape == (1, 3)


def test_view_over_compute_is_lazy_then_correct():
    a = Tensor([[1, 2], [3, 4]])
    b = Tensor([[10, 20], [30, 40]])
    lazy = (a + b).reshape(
        4,
    )
    assert lazy.buffer is None
    out = realize(lazy)
    assert out.data == [11, 22, 33, 44]
    assert isinstance(out.buffer, View)


def test_reshape_of_permute_materializes_correctly():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    out = realize(
        a.permute(1, 0).reshape(
            6,
        )
    )
    assert out.data == [1, 4, 2, 5, 3, 6]


def test_view_operand_in_arithmetic():
    a = Tensor([[1, 2, 3], [4, 5, 6]])
    out = realize(a.permute(1, 0) + Tensor([[10, 20], [30, 40], [50, 60]]))
    assert out.data == [11, 24, 32, 45, 53, 66]


def test_reshape_validates_count():
    with pytest.raises(ValueError, match="element count"):
        Tensor([1, 2, 3]).reshape(2, 2)


def test_permute_validates_axes():
    with pytest.raises(ValueError, match="permutation"):
        Tensor([1, 2]).permute(0, 0)


def test_expand_validates():
    with pytest.raises(ValueError, match="cannot expand"):
        Tensor([1, 2, 3]).expand(4)


def test_lazy_view_has_no_data():
    b = Tensor([1, 2]).reshape(1, 2)
    assert b.buffer is None
    with pytest.raises(RuntimeError, match="lazy"):
        b.data
    assert "lazy" in repr(b)


def test_symbolic_view_defers_binding():
    b = Var("B")
    out = realize(Tensor([5]).expand(b))
    assert out.shape == (b,)
    with pytest.raises(KeyError, match="not bound"):
        out.data
