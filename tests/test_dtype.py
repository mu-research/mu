"""Unit tests for the dtype lattice (leaf helpers everything else uses)."""

from mu.dtype import (
    bfloat16,
    bool_dtype,
    dtypes,
    float16,
    float32,
    float64,
    infer_dtype,
    int8,
    int16,
    int32,
    least_upper_dtype,
    upper_dtypes,
)


def test_infer_scalar():
    assert infer_dtype(1) is int32
    assert infer_dtype(1.0) is float32
    assert infer_dtype(True) is bool_dtype


def test_infer_empty_is_float32():
    assert infer_dtype([]) is float32


def test_infer_nested_promotes_to_highest():
    assert infer_dtype([[1, 2], [3.0, 4]]) is float32
    assert infer_dtype([[True, False], [1, 2]]) is int32


def test_least_upper_dtype_basics():
    assert least_upper_dtype(int32, int32) is int32
    assert least_upper_dtype(int32, float32) is float32
    assert least_upper_dtype(bool_dtype, float64) is float64
    assert least_upper_dtype(float32, float64) is float64
    # Commutative: operand order must not change promotion.
    assert least_upper_dtype(float32, int32) is float32
    assert least_upper_dtype(int8, int16) is int16


def test_upper_dtypes_nesting():
    assert upper_dtypes(float64) == {float64}
    assert upper_dtypes(float32) == {float32, float64}
    assert float32 in upper_dtypes(int32)
    assert bfloat16 not in upper_dtypes(float16)
    assert least_upper_dtype(float16, bfloat16) is float32


def test_itemsize_and_struct_format():
    assert dtypes.float32.itemsize == 4
    assert dtypes.float64.itemsize == 8
    assert dtypes.int8.itemsize == 1
    assert dtypes.bool.itemsize == 1
    assert dtypes.float32.struct_format == "f"
    assert dtypes.bfloat16.struct_format is None
