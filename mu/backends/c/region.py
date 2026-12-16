"""C lowering for the region IR (Stage 3A, slice 1).

Walks the region's loop nest and emits one C function. The CPU schedule is the
degenerate one: every buffer maps to a global pointer or a local scratchpad
array, every axis runs serially, and tile factors are ignored. The annotations
stay in the IR for a later GPU schedule.
"""

from typing import Any

from mu.kernel_ir import UnsupportedKernel
from mu.region_ir import (
    For,
    Const,
    Elem,
    Let,
    Load,
    Matmul,
    Reduce,
    Ref,
    Region,
    Store,
    UNARY_ELEM_OPS,
)
from mu.stitch import Op

from .render import _MINIMUM, _c_type

_INFIX = {
    Op.ADD: "+",
    Op.SUB: "-",
    Op.MUL: "*",
    Op.DIV: "/",
    Op.EQ: "==",
}
_FUNCS = {
    Op.EXP: "exp",
    Op.LOG: "log",
    Op.SQRT: "sqrt",
    Op.TANH: "tanh",
}

Value = Const | Load | Ref | Elem


def _c_cast(dtype: Any) -> str:
    return _c_type(dtype.kind, dtype.bits)


def _index_expr(index, axes: set[str]) -> str:
    terms: list[str] = []
    for axis, stride in index.terms:
        if axis not in axes:
            raise ValueError(f"index axis {axis!r} is not in scope")
        if stride == 0:
            continue
        terms.append(f"({axis}*{stride})")
    if index.offset:
        terms.append(str(index.offset))
    return " + ".join(terms) if terms else "0"


def _literal(value: float | int, dtype: Any) -> str:
    text = repr(float(value)) if isinstance(value, float) else str(int(value))
    return f"({_c_cast(dtype)})({text})"


def lower_region(region: Region) -> str:
    """Emit C for one region. Names must be unique across buffers, axes, temps."""
    if not isinstance(region, Region):
        raise TypeError(f"lower_region needs a Region, got {type(region).__name__}")
    buffer_names = {b.name for b in region.buffers} | {b.name for b in region.scratch}
    buffer_by_name = {b.name: b for b in (*region.buffers, *region.scratch)}
    taken: set[str] = set(buffer_names)
    lines = ["#include <stdint.h>", "#include <math.h>", ""]

    params = ", ".join(f"{_c_cast(b.dtype)} *restrict {b.name}" for b in region.buffers)
    lines.append(f"void kernel({params or 'void'}) {{")
    for b in region.scratch:
        if b.numel <= 0:
            raise UnsupportedKernel(f"scratchpad {b.name!r} needs a positive size")
        lines.append(f"  {_c_cast(b.dtype)} {b.name}[{b.numel}];")

    def take(name: str, what: str) -> None:
        if name in taken:
            raise ValueError(f"{what} name {name!r} collides with another name")
        taken.add(name)

    def dtype_of(value: Value, env: dict[str, Any]) -> Any:
        if isinstance(value, Const):
            return value.dtype
        if isinstance(value, Load):
            if value.buffer.name not in buffer_names:
                raise ValueError(f"load from undeclared buffer {value.buffer.name!r}")
            return value.buffer.dtype
        if isinstance(value, Ref):
            if value.name not in env:
                raise ValueError(f"ref {value.name!r} is not in scope")
            return env[value.name]
        if isinstance(value, Elem):
            return value.dtype
        raise TypeError(f"unsupported region value {type(value).__name__}")

    def expr(value: Value, env: dict[str, Any], axes: set[str]) -> str:
        if isinstance(value, Const):
            return _literal(value.value, value.dtype)
        if isinstance(value, Load):
            if value.buffer.name not in buffer_names:
                raise ValueError(f"load from undeclared buffer {value.buffer.name!r}")
            return f"{value.buffer.name}[{_index_expr(value.index, axes)}]"
        if isinstance(value, Ref):
            if value.name not in env:
                raise ValueError(f"ref {value.name!r} is not in scope")
            return value.name
        if isinstance(value, Elem):
            rendered = [expr(arg, env, axes) for arg in value.args]
            if value.op in UNARY_ELEM_OPS:
                return f"{_FUNCS[value.op]}({rendered[0]})"
            return f"({rendered[0]} {_INFIX[value.op]} {rendered[1]})"
        raise TypeError(f"unsupported region value {type(value).__name__}")

    def emit(stmts, depth: int, env: dict[str, Any], axes: set[str]) -> None:
        pad = "  " * depth
        for st in stmts:
            if isinstance(st, Let):
                take(st.name, "let")
                lines.append(
                    f"{pad}{_c_cast(dtype_of(st.value, env))} {st.name} = "
                    f"{expr(st.value, env, axes)};"
                )
                env[st.name] = dtype_of(st.value, env)
            elif isinstance(st, For):
                take(st.axis.name, "axis")
                lines.append(
                    f"{pad}for (int64_t {st.axis.name} = 0; "
                    f"{st.axis.name} < {st.axis.extent}; ++{st.axis.name}) {{"
                )
                emit(st.body, depth + 1, dict(env), axes | {st.axis.name})
                lines.append(f"{pad}}}")
            elif isinstance(st, Reduce):
                take(st.name, "reduce")
                take(st.axis.name, "axis")
                acc_c = _c_cast(st.acc_dtype)
                out_c = _c_cast(st.dtype)
                if st.kind is Op.SUM:
                    init = "0"
                else:
                    try:
                        init = _MINIMUM[(st.dtype.kind, st.dtype.bits)]
                    except KeyError:
                        raise UnsupportedKernel(
                            f"max has no minimum for dtype {st.dtype}"
                        ) from None
                inner = "  " * (depth + 1)
                inner_scope = axes | {st.axis.name}
                of = expr(st.of, env, inner_scope)
                lines.append(f"{pad}{acc_c} {st.name}_acc = {init};")
                lines.append(
                    f"{pad}for (int64_t {st.axis.name} = 0; "
                    f"{st.axis.name} < {st.axis.extent}; ++{st.axis.name}) {{"
                )
                if st.kind is Op.SUM:
                    lines.append(f"{inner}{st.name}_acc += ({acc_c})({of});")
                else:
                    lines.append(f"{inner}{acc_c} {st.name}_v = ({acc_c})({of});")
                    lines.append(
                        f"{inner}if ({st.name}_v > {st.name}_acc) "
                        f"{st.name}_acc = {st.name}_v;"
                    )
                lines.append(f"{pad}}}")
                lines.append(f"{pad}{out_c} {st.name} = ({out_c}){st.name}_acc;")
                env[st.name] = st.dtype
            elif isinstance(st, Store):
                if st.buffer.name not in buffer_names:
                    raise ValueError(f"store to undeclared buffer {st.buffer.name!r}")
                buf = buffer_by_name[st.buffer.name]
                value = expr(st.value, env, axes)
                lines.append(
                    f"{pad}{st.buffer.name}[{_index_expr(st.index, axes)}] = "
                    f"({_c_cast(buf.dtype)})({value});"
                )
            elif isinstance(st, Matmul):
                raise UnsupportedKernel(
                    "Matmul region stages are not lowered yet (Stage 3A slice 3)"
                )
            else:
                raise TypeError(f"unsupported region statement {type(st).__name__}")

    emit(region.body, 1, {}, set())
    lines.append("}")
    return "\n".join(lines) + "\n"
