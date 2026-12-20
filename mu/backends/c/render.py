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
    ("float", 32): "float",
    ("float", 64): "double",
}

_CTYPES = {
    ("bool", 1): ctypes.c_bool,
    ("int", 8): ctypes.c_int8,
    ("int", 16): ctypes.c_int16,
    ("int", 32): ctypes.c_int32,
    ("int", 64): ctypes.c_int64,
    ("float", 32): ctypes.c_float,
    ("float", 64): ctypes.c_double,
}

# Lowest value per dtype: max-reduction identity. Bool has none (rejected in
# a reduction group); f16/bf16 fail earlier in _c_type.
_MINIMUM = {
    ("float", 32): "-INFINITY",
    ("float", 64): "-INFINITY",
    ("int", 8): "INT8_MIN",
    ("int", 16): "INT16_MIN",
    ("int", 32): "INT32_MIN",
    ("int", 64): "INT64_MIN",
}


def _c_type(kind, bits):
    try:
        return _C_TYPES[(kind, bits)]
    except KeyError:
        raise UnsupportedKernel(f"no C type for dtype {kind}{bits}") from None
