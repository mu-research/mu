import pytest

from mu.dim import (
    Expr,
    Var,
    broadcast_shapes,
    is_contiguous,
    is_one,
    prod,
    resolve,
    resolve_shape,
    strides_for_shape,
)
from mu.stitch.stitch import Op, ShapeInference


def test_var_arithmetic_folds_identities():
    b = Var("B")
    assert (b + 0) is b
    assert (b * 1) is b
    assert (b * 0) == 0
    assert (b // 1) is b
    assert (b % 1) == 0


def test_canonical_order_gives_structural_equality():
    b = Var("B")
    assert (b + 1) == (1 + b)
    assert hash(b + 1) == hash(1 + b)
    assert (b * 2) == (2 * b)
    assert (b - 1) == (b + -1)


def test_int_only_folds_to_int():
    b = Var("B")
    assert (b + 1) != 2
    assert isinstance((b + 1) + 2 - 3, Expr)


def test_prod_and_broadcast_symbolic():
    b = Var("B")
    assert prod((b, 128)) == prod((128, b))
    assert broadcast_shapes((b, 128), (128,)) == (b, 128)
    assert broadcast_shapes((b,), (b,)) == (b,)


def test_broadcast_rejects_mismatched_vars():
    with pytest.raises(ValueError, match="cannot broadcast"):
        broadcast_shapes((Var("B"),), (4,))
    with pytest.raises(ValueError, match="cannot broadcast"):
        broadcast_shapes((2, 3), (4,))


def test_strides_and_contiguity():
    b = Var("B")
    assert strides_for_shape((b, 128)) == (128, 1)
    assert strides_for_shape(()) == ()
    assert is_contiguous((b, 128), (128, 1))
    assert not is_contiguous((2, 3), (1, 3))
    assert not is_contiguous((b, 128), (1, b))


def test_resolve_and_unbound():
    b = Var("B")
    assert resolve_shape((b * 2 + 1, 4), {"B": 3}) == (7, 4)
    assert resolve(5, {}) == 5
    with pytest.raises(KeyError, match="not bound"):
        resolve(b, {})


def test_rejects_non_dims():
    b = Var("B")
    with pytest.raises(TypeError):
        b + True
    with pytest.raises(TypeError):
        broadcast_shapes((True,), (True,))
    with pytest.raises(ValueError):
        Var("")


def test_shape_inference_accepts_symbolic():
    b = Var("B")
    out = ShapeInference([(b, 128), (128,)], Op.ADD).infer_out_shape()
    assert out == (b, 128)
    with pytest.raises(ValueError, match="cannot broadcast"):
        ShapeInference([(b,), (4,)], Op.MUL).infer_out_shape()


def test_is_one():
    assert is_one(1)
    assert not is_one(Var("B"))
    assert not is_one(0)
