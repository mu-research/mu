"""Phase 0b: differential tests against NumPy.

NumPy is the value oracle only. Dtype expectations follow our own promotion
rules (`least_upper_dtype`), not NumPy's (NumPy defaults integer math to
int64 and division to float64).

Deferred to Phase 1: bool arithmetic dtypes, division-by-zero semantics,
and non-contiguous view inputs.
"""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.stitch.stitch import Stitch
from mu.dtype import dtypes, least_upper_dtype
from mu.tensor.tensor import Tensor


def realize(t):
    return Executor(Stitch(t.node)).run()


def same_values(result, expected, ctx):
    got = np.asarray(result.data, dtype=np.float64).reshape(result.shape)
    want = np.asarray(expected, dtype=np.float64).reshape(result.shape)
    assert got.shape == want.shape, f"{ctx}: shape {got.shape} != {want.shape}"
    both_nan = np.isnan(got) & np.isnan(want)
    close = np.isclose(got, want, rtol=1e-5, atol=1e-8)
    assert np.all(both_nan | (got == want) | close), (
        f"{ctx}:\n got  {got.ravel().tolist()}\n want {want.ravel().tolist()}"
    )


def np_dtype_of(values):
    if isinstance(values, bool):
        return np.bool_
    if isinstance(values, int):
        return np.int32
    if isinstance(values, float):
        return np.float32
    flat = np.asarray(values).ravel()
    if flat.dtype == np.bool_:
        return np.bool_
    if np.issubdtype(flat.dtype, np.integer):
        return np.int32
    return np.float32


def to_tensor(values):
    if isinstance(values, (int, float, bool)) and not isinstance(values, list):
        return values, np.asarray(values, dtype=np_dtype_of(values))
    return Tensor(values), np.asarray(values, dtype=np_dtype_of(values))


CASES_1D = [
    ([1, 2, 3, 4], [5, 6, 7, 8]),
    ([1.5, -2.5, 0.0, 4.25], [3.0, 4.5, -1.0, 2.0]),
    ([1, 2, 3, 4], [0.5, 1.5, 2.5, 3.5]),
]

# Bool arithmetic (add/sub/div) is deferred: Python bool math and NumPy bool
# math disagree (True + True == 2 vs True), and NumPy 2.x refuses bool
# subtract. Phase 1 dtype rules decide this. Bool mul agrees numerically.
BOOL_CASE = ([True, False, True, False], [True, True, False, False])

CASES_ND = [
    ([[1, 2, 3], [4, 5, 6]], [[7, 8, 9], [10, 11, 12]]),
    ([[1.5, 2.5], [3.5, 4.5]], [[0.5, 1.5], [2.5, 3.5]]),
    ([[[1, 2], [3, 4]], [[5, 6], [7, 8]]], [[[9, 10], [11, 12]], [[13, 14], [15, 16]]]),
]

BROADCAST_CASES = [
    ([[1], [2]], [[1, 2, 3], [4, 5, 6]]),
    ([[1, 2, 3]], [[10], [20]]),
    ([1, 2, 3], [[10], [20]]),
    ([[5]], [1, 2, 3]),
]

SCALAR_CASES = [5, 2.5]

OPS = {
    "add": ("+", lambda a, b: a + b, np.add),
    "sub": ("-", lambda a, b: a - b, np.subtract),
    "mul": ("*", lambda a, b: a * b, np.multiply),
    "div": ("/", lambda a, b: a / b, np.divide),
}


@pytest.mark.parametrize("a_list,b_list", CASES_1D)
@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_1d(a_list, b_list, op_name):
    _, _, np_op = OPS[op_name]
    _, mu_op, _ = OPS[op_name]
    out = realize(mu_op(Tensor(a_list), Tensor(b_list)))
    same_values(out, np_op(np.asarray(a_list), np.asarray(b_list)), f"1d {op_name}")


def test_bool_mul_and_dtype():
    a_list, b_list = BOOL_CASE
    assert Tensor(a_list).dtype is dtypes.bool
    out = realize(Tensor(a_list) * Tensor(b_list))
    same_values(out, np.multiply(np.asarray(a_list), np.asarray(b_list)), "bool mul")


@pytest.mark.parametrize("a_list,b_list", CASES_ND)
@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_nd_same_shape(a_list, b_list, op_name):
    _, mu_op, np_op = OPS[op_name]
    out = realize(mu_op(Tensor(a_list), Tensor(b_list)))
    same_values(
        out,
        np_op(
            np.asarray(a_list, dtype=np.float64), np.asarray(b_list, dtype=np.float64)
        ),
        f"nd {op_name}",
    )


@pytest.mark.parametrize("a_list,b_list", BROADCAST_CASES)
@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_broadcast(a_list, b_list, op_name):
    _, mu_op, np_op = OPS[op_name]
    out = realize(mu_op(Tensor(a_list), Tensor(b_list)))
    same_values(
        out,
        np_op(
            np.asarray(a_list, dtype=np.float64), np.asarray(b_list, dtype=np.float64)
        ),
        f"broadcast {op_name} {np.asarray(a_list).shape}x{np.asarray(b_list).shape}",
    )


@pytest.mark.parametrize("scalar", SCALAR_CASES)
@pytest.mark.parametrize("op_name", ["add", "sub", "mul", "div"])
def test_scalar_both_orders(scalar, op_name):
    _, mu_op, np_op = OPS[op_name]
    vec = [1.0, 2.0, 3.0, 4.0]

    out = realize(mu_op(scalar, Tensor(vec)))
    same_values(out, np_op(scalar, np.asarray(vec)), f"{op_name} scalar-left")

    out = realize(mu_op(Tensor(vec), scalar))
    same_values(out, np_op(np.asarray(vec), scalar), f"{op_name} scalar-right")


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        Tensor([1, 2, 3]) + Tensor([[1, 2], [3, 4]])


def test_ragged_raises():
    with pytest.raises(ValueError, match="ragged or inconsistent"):
        Tensor([[1, 2], [3]])


def test_empty():
    t = Tensor([])
    assert t.shape == (0,)
    out = realize(t + t)
    assert out.shape == (0,)
    assert out.data == []


def test_result_shape_and_strides():
    out = realize(Tensor([[1, 2, 3], [4, 5, 6]]) + Tensor([[1], [2]]))
    assert out.shape == (2, 3)
    assert out.strides == (3, 1)
    assert out.data == [2, 3, 4, 6, 7, 8]


ALL_DTYPES = [
    dtypes.bool,
    dtypes.int8,
    dtypes.int16,
    dtypes.int32,
    dtypes.int64,
    dtypes.float16,
    dtypes.bfloat16,
    dtypes.float32,
    dtypes.float64,
]


def test_dtype_promotion_is_total():
    for a in ALL_DTYPES:
        assert least_upper_dtype(a, a) is a
        for b in ALL_DTYPES:
            ab = least_upper_dtype(a, b)
            ba = least_upper_dtype(b, a)
            assert ab is ba, f"promotion not commutative: {a} vs {b}"


@pytest.mark.parametrize("op_name", ["add", "sub", "mul"])
def test_result_dtype_matches_promotion(op_name):
    _, mu_op, _ = OPS[op_name]
    int_t = Tensor([1, 2, 3, 4])
    float_t = Tensor([0.5, 1.5, 2.5, 3.5])
    out = realize(mu_op(int_t, float_t))
    assert out.dtype is least_upper_dtype(int_t.dtype, float_t.dtype)
    assert out.dtype is dtypes.float32


def test_div_result_dtype_is_float():
    out = realize(Tensor([1, 2, 4]) / Tensor([2, 4, 8]))
    assert out.dtype.kind == "float"
