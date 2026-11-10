"""C emission primitives: C type tables, literals, and op rendering.

Leaf of the backend package: it imports no sibling module, so lowering,
runtime, and tuning can all use it without cycles.
"""

import ctypes
import math

from mu.kernel_ir import UnsupportedKernel
from mu.stitch import Op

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

_OP_SYMBOLS = {Op.ADD: "+", Op.SUB: "-", Op.MUL: "*", Op.DIV: "/", Op.EQ: "=="}
_OP_FUNCTIONS = {Op.EXP: "exp", Op.LOG: "log", Op.SQRT: "sqrt", Op.TANH: "tanh"}

# Lowest value per dtype: max-reduction identity. Bool has none (rejected in
# build_kernel); f16/bf16 fail earlier in _c_type.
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


def _literal(value, kind, bits):
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if not math.isfinite(value):
            raise UnsupportedKernel(f"non-finite literal {value!r}")
        return repr(value)
    raise UnsupportedKernel(f"cannot render literal {value!r}")


def _render_ref(ref, kernel, inputs_c, acc_name="acc"):
    tag = ref[0]
    if tag == "tmp":
        return f"t{ref[1]}"
    if tag == "buf":
        i = ref[1]
        return f"in{i}[{inputs_c[i]}]"
    if tag == "acc":
        return acc_name
    _, value, kind, bits = ref
    return _literal(value, kind, bits)


def _render_op(op, left, right, kernel, index_exprs, acc_name="acc"):
    """Render one elementwise op: infix symbol or unary math call."""
    if op in _OP_FUNCTIONS:
        return (
            f"{_OP_FUNCTIONS[op]}({_render_ref(left, kernel, index_exprs, acc_name)})"
        )
    return (
        f"({_render_ref(left, kernel, index_exprs, acc_name)} {_OP_SYMBOLS[op]} "
        f"{_render_ref(right, kernel, index_exprs, acc_name)})"
    )
