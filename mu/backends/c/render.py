"""C emission primitives: C type tables and dtype validation.

Leaf of the backend package: it imports no sibling module, so lowering and
runtime can both use it without cycles.
"""

import ctypes

from mu.region_ir import UnsupportedKernel

_C_TYPES = {
    ("bool", 1): "_Bool",
    ("int", 8): "int8_t",
    ("int", 16): "int16_t",
    ("int", 32): "int32_t",
    ("int", 64): "int64_t",
    ("uint", 8): "uint8_t",
    ("uint", 32): "uint32_t",
    ("float", 16): "uint16_t",
    ("float", 32): "float",
    ("float", 64): "double",
}

_CTYPES = {
    ("bool", 1): ctypes.c_bool,
    ("int", 8): ctypes.c_int8,
    ("int", 16): ctypes.c_int16,
    ("int", 32): ctypes.c_int32,
    ("int", 64): ctypes.c_int64,
    ("uint", 8): ctypes.c_uint8,
    ("uint", 32): ctypes.c_uint32,
    ("float", 16): ctypes.c_uint16,
    ("float", 32): ctypes.c_float,
    ("float", 64): ctypes.c_double,
}

# Registered half names; both store in uint16_t bit patterns.
_HALF_NAMES = ("float16", "bfloat16")

# Lowest value per dtype: max-reduction identity. Bool has none (rejected in
# a reduction group); half types accumulate in float and use -INFINITY.
_MINIMUM = {
    ("float", 16): "-INFINITY",
    ("float", 32): "-INFINITY",
    ("float", 64): "-INFINITY",
    ("int", 8): "INT8_MIN",
    ("int", 16): "INT16_MIN",
    ("int", 32): "INT32_MIN",
    ("int", 64): "INT64_MIN",
}


def _validate_dtype(dtype):
    kind = getattr(dtype, "kind", None)
    bits = getattr(dtype, "bits", None)
    key = (kind, bits)
    if key not in _C_TYPES:
        raise UnsupportedKernel(f"no C type for dtype {kind}{bits}")
    if key == ("float", 16) and getattr(dtype, "name", None) not in _HALF_NAMES:
        raise UnsupportedKernel(f"no C type for dtype {dtype}")


def _c_type(dtype):
    """Storage C type for a dtype-like object."""
    _validate_dtype(dtype)
    return _C_TYPES[(dtype.kind, dtype.bits)]


def _ctypes_type(dtype):
    """ctypes scalar type for a dtype-like object."""
    _validate_dtype(dtype)
    return _CTYPES[(dtype.kind, dtype.bits)]


def _is_uint8(dtype) -> bool:
    return (
        getattr(dtype, "kind", None) == "uint"
        and getattr(dtype, "bits", None) == 8
        and getattr(dtype, "name", None) == "uint8"
    )


def _is_half(dtype) -> bool:
    return (
        getattr(dtype, "kind", None) == "float"
        and getattr(dtype, "bits", None) == 16
        and getattr(dtype, "name", None) in _HALF_NAMES
    )


def _arith_type(dtype) -> str:
    """Arithmetic C type: half storage widens to float for compute."""
    _validate_dtype(dtype)
    if _is_half(dtype):
        return "float"
    return _C_TYPES[(dtype.kind, dtype.bits)]


def _half_suffix(dtype) -> str:
    name = getattr(dtype, "name", None)
    if name == "bfloat16":
        return "bf16"
    if name == "float16":
        return "f16"
    raise UnsupportedKernel(f"no C half conversion for dtype {dtype}")
