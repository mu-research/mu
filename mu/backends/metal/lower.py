"""Single Region IR -> Metal Shading Language lowering entry (Step 1a)."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, fields, is_dataclass
from typing import Any

from mu.dim import render_dim
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
    Gather,
    Index,
    Let,
    Load,
    Matmul,
    MM_ACCUM,
    MM_COL_AXIS,
    MM_K_AXIS,
    MM_ROW_AXIS,
    Reduce,
    Ref,
    Region,
    Store,
    UNARY_ELEM_OPS,
    UnsupportedKernel,
)
from mu.stitch import Op

__all__ = ["MetalKernelSpec", "lower_region", "supports_region"]

_F32 = ("float", 32)
_INFIX = {
    Op.ADD: "+",
    Op.SUB: "-",
    Op.MUL: "*",
    Op.DIV: "/",
}
_FUNCS = {
    Op.EXP: "exp",
    Op.LOG: "log",
    Op.SQRT: "sqrt",
    Op.TANH: "tanh",
}
_IDENT_RE = re.compile(r"[^A-Za-z0-9_]")


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnsupportedKernel(f"expected concrete int, got {value!r}")
    return value


_RAW_COPY_REGIONS = ("copy", "gather", "write")
_HALF_TYPES = ("float16", "bfloat16")


def _is_f32(dtype: Any) -> bool:
    return (
        getattr(dtype, "kind", None) == "float" and getattr(dtype, "bits", None) == 32
    )


def _is_half(dtype: Any) -> bool:
    return (
        getattr(dtype, "kind", None) == "float"
        and getattr(dtype, "bits", None) == 16
        and getattr(dtype, "name", None) in _HALF_TYPES
    )


def _is_float_compute_dtype(dtype: Any) -> bool:
    return _is_f32(dtype) or _is_half(dtype)


def _is_uint8(dtype: Any) -> bool:
    return (
        getattr(dtype, "kind", None) == "uint"
        and getattr(dtype, "bits", None) == 8
        and getattr(dtype, "name", None) == "uint8"
    )


def _is_uint32(dtype: Any) -> bool:
    return (
        getattr(dtype, "kind", None) == "uint"
        and getattr(dtype, "bits", None) == 32
        and getattr(dtype, "name", None) == "uint32"
    )


def _is_supported_buffer_dtype(dtype: Any) -> bool:
    return (
        _is_f32(dtype)
        or _is_half(dtype)
        or _is_uint8(dtype)
        or _is_uint32(dtype)
        or (
            getattr(dtype, "kind", None) == "int" and getattr(dtype, "bits", None) == 32
        )
        or getattr(dtype, "kind", None) == "bool"
    )


def _msl_type(dtype: Any) -> str:
    if _is_f32(dtype):
        return "float"
    if _is_half(dtype):
        return "half" if getattr(dtype, "name", None) == "float16" else "bfloat"
    if _is_uint8(dtype):
        return "uchar"
    if _is_uint32(dtype):
        return "uint"
    if getattr(dtype, "kind", None) == "int" and getattr(dtype, "bits", None) == 32:
        return "int"
    if getattr(dtype, "kind", None) == "bool":
        return "uchar"
    raise UnsupportedKernel(f"unsupported Metal dtype {dtype}")


def _param_msl_type(dtype: Any, raw_half: bool) -> str:
    if raw_half and _is_half(dtype):
        return "ushort"
    return _msl_type(dtype)


def _scan_bfloat16(value: Any, seen: set[int] | None = None) -> bool:
    if (
        getattr(value, "kind", None) == "float"
        and getattr(value, "bits", None) == 16
        and getattr(value, "name", None) == "bfloat16"
    ):
        return True
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return False
    if seen is None:
        seen = set()
    ident = id(value)
    if ident in seen:
        return False
    seen.add(ident)
    dtype = getattr(value, "dtype", None)
    if (
        dtype is not None
        and getattr(dtype, "kind", None) == "float"
        and getattr(dtype, "bits", None) == 16
        and getattr(dtype, "name", None) == "bfloat16"
    ):
        return True
    if is_dataclass(value):
        for field in fields(value):
            if field.name == "sym_params":
                continue
            if _scan_bfloat16(getattr(value, field.name), seen):
                return True
        return False
    if isinstance(value, (tuple, list)):
        return any(_scan_bfloat16(item, seen) for item in value)
    return False


def uses_bfloat16(region: Region) -> bool:
    return _scan_bfloat16(region)


def _scan_uint8(value: Any, seen: set[int] | None = None) -> bool:
    if _is_uint8(value):
        return True
    if value is None or isinstance(value, (str, bytes, int, float, bool)):
        return False
    if seen is None:
        seen = set()
    ident = id(value)
    if ident in seen:
        return False
    seen.add(ident)
    dtype = getattr(value, "dtype", None)
    if dtype is not None and _is_uint8(dtype):
        return True
    if is_dataclass(value):
        for field in fields(value):
            if field.name == "sym_params":
                continue
            if _scan_uint8(getattr(value, field.name), seen):
                return True
        return False
    if isinstance(value, (tuple, list)):
        return any(_scan_uint8(item, seen) for item in value)
    return False


def _uses_uint8(region: Region) -> bool:
    return _scan_uint8(region)


def _helper_lines(region: Region) -> list[str]:
    if not _uses_uint8(region):
        return []
    return [
        "static inline uchar mu_f32_to_u8(float v) {",
        "  if (isnan(v) || v <= 0.0f) return uchar(0);",
        "  if (v >= 255.0f) return uchar(255);",
        "  return uchar(rint(v));",
        "}",
    ]


def _load_expr(buffer_expr: str, dtype: Any) -> str:
    if _is_half(dtype):
        return f"((float)({buffer_expr}))"
    return buffer_expr


def _store_expr(dtype: Any, value: str) -> str:
    if _is_half(dtype):
        return f"({_msl_type(dtype)})({value})"
    return f"({_msl_type(dtype)})({value})"


def _cast_expr(dtype: Any, arg: str) -> str:
    if _is_uint8(dtype):
        return f"mu_f32_to_u8((float)({arg}))"
    if _is_half(dtype):
        return f"((float)(({_msl_type(dtype)})((float)({arg}))))"
    if _is_f32(dtype):
        return f"((float)({arg}))"
    return f"({_msl_type(dtype)})({arg})"


def _ident(name: str) -> str:
    cleaned = _IDENT_RE.sub("_", name)
    if not cleaned or cleaned[0].isdigit():
        cleaned = "x_" + cleaned
    return cleaned


def _literal(value: float | int, dtype: Any) -> str:
    if getattr(dtype, "kind", None) == "bool":
        return "1" if bool(value) else "0"
    if getattr(dtype, "kind", None) in ("int", "uint"):
        return str(int(value))
    numeric = float(value)
    if not math.isfinite(numeric):
        raise UnsupportedKernel(f"non-finite MSL literal {value!r}")
    text = repr(numeric)
    if "e" not in text and "." not in text:
        text += ".0"
    return text + "f"


def _index_expr(index: Index, axes: dict[str, str], buffers: dict[str, str]) -> str:
    terms: list[str] = []
    for axis, stride in index.terms:
        if axis not in axes:
            raise UnsupportedKernel(f"index axis {axis!r} is not in scope")
        if stride == 0:
            continue
        terms.append(f"(({axes[axis]})*{stride})")
    if index.offset:
        terms.append(str(index.offset))
    return " + ".join(terms) if terms else "0"


def _buffer_ident(buffers: dict[str, str], name: str) -> str:
    if name not in buffers:
        raise UnsupportedKernel(f"undeclared region buffer {name!r}")
    return buffers[name]


class _Emitter:
    def __init__(self, region: Region, limits: dict[str, Any] | None) -> None:
        self.region = region
        self.limits = limits or {}
        self.buffer_ids = {b.name: f"b_{_ident(b.name)}" for b in region.buffers}
        self.scratch_ids = {b.name: f"s_{_ident(b.name)}" for b in region.scratch}
        self.buffer_map = {**self.buffer_ids, **self.scratch_ids}
        self.counter = 0
        self.raw_half = region.name in _RAW_COPY_REGIONS
        self.scratch_bytes = sum(b.numel * b.dtype.itemsize for b in region.scratch)

    def fresh(self, prefix: str, name: str) -> str:
        self.counter += 1
        return f"{prefix}_{_ident(name)}_{self.counter}"

    def expr(
        self,
        value: Any,
        axes: dict[str, str],
        refs: dict[str, str],
    ) -> str:
        if isinstance(value, Const):
            return _literal(value.value, value.dtype)
        if isinstance(value, Load):
            name = _buffer_ident(self.buffer_map, value.buffer.name)
            access = f"{name}[{_index_expr(value.index, axes, self.buffer_map)}]"
            if self.raw_half and _is_half(value.buffer.dtype):
                return access
            return _load_expr(access, value.buffer.dtype)
        if isinstance(value, Ref):
            if value.name not in refs:
                raise UnsupportedKernel(f"ref {value.name!r} is not in scope")
            return refs[value.name]
        if isinstance(value, Elem):
            if value.op is Op.CAST:
                arg = self.expr(value.args[0], axes, refs)
                return _cast_expr(value.dtype, arg)
            if value.op is Op.EQ:
                left = self.expr(value.args[0], axes, refs)
                right = self.expr(value.args[1], axes, refs)
                return f"(({left}) == ({right}))"
            if value.op in UNARY_ELEM_OPS:
                arg = self.expr(value.args[0], axes, refs)
                fn = _FUNCS[value.op]
                return f"((float)({fn}((float)({arg}))))"
            if value.op not in _INFIX:
                raise UnsupportedKernel(f"unsupported Metal elementwise op {value.op}")
            left = self.expr(value.args[0], axes, refs)
            right = self.expr(value.args[1], axes, refs)
            return f"((float)(((float)({left})) {_INFIX[value.op]} ((float)({right}))))"
        raise UnsupportedKernel(f"unsupported Metal expression {type(value).__name__}")

    def stmt(
        self,
        stmt: Any,
        lines: list[str],
        pad: str,
        axes: dict[str, str],
        refs: dict[str, str],
    ) -> None:
        if isinstance(stmt, For):
            av = self.fresh("i", stmt.axis.name)
            child_axes = dict(axes)
            child_axes[stmt.axis.name] = av
            lines.append(
                f"{pad}for (int {av} = 0; {av} < {_as_int(stmt.axis.extent)}; ++{av}) {{"
            )
            for child in stmt.body:
                self.stmt(child, lines, pad + "  ", child_axes, refs)
            lines.append(f"{pad}}}")
            return
        if isinstance(stmt, Let):
            name = self.fresh("v", stmt.name)
            value = self.expr(stmt.value, axes, refs)
            lines.append(f"{pad}float {name} = {value};")
            child_refs = dict(refs)
            child_refs[stmt.name] = name
            refs[stmt.name] = name
            return
        if isinstance(stmt, Reduce):
            name = self.fresh("v", stmt.name)
            red_axes = stmt.axis if isinstance(stmt.axis, tuple) else (stmt.axis,)
            init = "0.0f" if stmt.kind is Op.SUM else "-INFINITY"
            lines.append(f"{pad}float {name} = {init};")
            child_axes = dict(axes)
            for ax in red_axes:
                av = self.fresh("i", ax.name)
                child_axes[ax.name] = av
                lines.append(
                    f"{pad}for (int {av} = 0; {av} < {_as_int(ax.extent)}; ++{av}) {{"
                )
            of = self.expr(stmt.of, child_axes, refs)
            tmp = self.fresh("t", "red")
            if stmt.kind is Op.SUM:
                lines.append(f"{pad}  {name} += {of};")
            else:
                lines.append(f"{pad}  float {tmp} = {of};")
                lines.append(f"{pad}  if ({tmp} > {name}) {name} = {tmp};")
            for _ in range(len(red_axes)):
                lines.append(f"{pad}}}")
            refs[stmt.name] = name
            return
        if isinstance(stmt, Store):
            bname = _buffer_ident(self.buffer_map, stmt.buffer.name)
            idx = _index_expr(stmt.index, axes, self.buffer_map)
            dtype = stmt.buffer.dtype
            if _is_half(dtype) and self.raw_half:
                if isinstance(stmt.value, Const) and stmt.value.value == 0:
                    lines.append(f"{pad}{bname}[{idx}] = ushort(0);")
                    return
                if isinstance(stmt.value, Load) and _is_half(stmt.value.buffer.dtype):
                    value = self.expr(stmt.value, axes, refs)
                    lines.append(f"{pad}{bname}[{idx}] = {value};")
                    return
                value = self.expr(stmt.value, axes, refs)
                lines.append(f"{pad}{bname}[{idx}] = (ushort)({value});")
                return
            value = self.expr(stmt.value, axes, refs)
            lines.append(f"{pad}{bname}[{idx}] = {_store_expr(dtype, value)};")
            return
        if isinstance(stmt, Gather):
            out_name = _buffer_ident(self.buffer_map, stmt.out.name)
            table_name = _buffer_ident(self.buffer_map, stmt.table.name)
            idx_name = _buffer_ident(self.buffer_map, stmt.indices.name)
            out_idx = _index_expr(stmt.out_index, axes, self.buffer_map)
            tab_idx = _index_expr(stmt.table_index, axes, self.buffer_map)
            idx_idx = _index_expr(stmt.indices_index, axes, self.buffer_map)
            idx_var = self.fresh("gidx", "idx")
            off_var = self.fresh("goff", "off")
            stride0 = stmt.table.strides[0]
            lines.append(f"{pad}{{")
            lines.append(f"{pad}  long {idx_var} = (long)({idx_name}[{idx_idx}]);")
            lines.append(
                f"{pad}  long {off_var} = (long)({tab_idx}) + "
                f"{idx_var} * (long)({stride0});"
            )
            if _is_half(stmt.out.dtype):
                lines.append(f"{pad}  {out_name}[{out_idx}] = {table_name}[{off_var}];")
            else:
                lines.append(
                    f"{pad}  {out_name}[{out_idx}] = "
                    f"({_msl_type(stmt.out.dtype)})({table_name}[{off_var}]);"
                )
            lines.append(f"{pad}}}")
            return
        if isinstance(stmt, Matmul):
            self.matmul_stmt(stmt, lines, pad, axes, refs)
            return
        raise UnsupportedKernel(f"unsupported Metal statement {type(stmt).__name__}")

    def matmul_stmt(
        self,
        st: Matmul,
        lines: list[str],
        pad: str,
        axes: dict[str, str],
        refs: dict[str, str],
        *,
        row_expr: str | None = None,
        col_expr: str | None = None,
    ) -> None:
        c_name = _buffer_ident(self.buffer_map, st.c.name)
        a_base = _index_expr(st.a_index, axes, self.buffer_map)
        b_base = _index_expr(st.b_index, axes, self.buffer_map)
        c_base = _index_expr(st.c_index, axes, self.buffer_map)
        a0, a1 = st.a_strides
        b0, b1 = st.b_strides
        c0, c1 = st.c_strides
        lines.append(f"{pad}{{")
        lines.append(f"{pad}  int mu_a_base = ({a_base});")
        lines.append(f"{pad}  int mu_b_base = ({b_base});")
        lines.append(f"{pad}  int mu_c_base = ({c_base});")
        row = row_expr or self.fresh("mm_i", "row")
        if row_expr is None:
            lines.append(f"{pad}  for (int {row} = 0; {row} < {st.m}; ++{row}) {{")
        col = col_expr or self.fresh("mm_j", "col")
        inner_pad = pad + ("    " if row_expr is None else "  ")
        if col_expr is None:
            lines.append(f"{inner_pad}for (int {col} = 0; {col} < {st.n}; ++{col}) {{")
        body_pad = inner_pad + ("  " if col_expr is None else "")
        acc = self.fresh("mm_acc", "acc")
        kdim = self.fresh("mm_k", "dim")
        lines.append(f"{body_pad}float {acc} = 0.0f;")
        mm_axes = dict(axes)
        mm_axes[MM_ROW_AXIS] = row
        mm_axes[MM_COL_AXIS] = col
        mm_axes[MM_K_AXIS] = kdim
        if st.a_expr is not None:
            a_val = self.expr(st.a_expr, mm_axes, refs)
        else:
            a_buf = _buffer_ident(self.buffer_map, st.a.name)
            a_access = f"{a_buf}[mu_a_base + ({row})*{a0} + ({kdim})*{a1}]"
            a_val = _load_expr(a_access, st.a.dtype)
        if st.b_expr is not None:
            b_val = self.expr(st.b_expr, mm_axes, refs)
        else:
            b_buf = _buffer_ident(self.buffer_map, st.b.name)
            b_access = f"{b_buf}[mu_b_base + ({kdim})*{b0} + ({col})*{b1}]"
            b_val = _load_expr(b_access, st.b.dtype)
        lines.append(f"{body_pad}for (int {kdim} = 0; {kdim} < {st.k}; ++{kdim}) {{")
        lines.append(f"{body_pad}  {acc} += (float)({a_val}) * (float)({b_val});")
        lines.append(f"{body_pad}}}")
        if st.epilogue is not None:
            epi_axes = dict(axes)
            epi_axes[MM_ROW_AXIS] = row
            epi_axes[MM_COL_AXIS] = col
            epi_refs = dict(refs)
            epi_refs[MM_ACCUM] = acc
            value = self.expr(st.epilogue, epi_axes, epi_refs)
        else:
            value = acc
        c_idx = f"mu_c_base + ({row})*{c0} + ({col})*{c1}"
        if _is_half(st.c.dtype):
            if st.accumulate:
                lines.append(
                    f"{body_pad}{c_name}[{c_idx}] = "
                    f"{_store_expr(st.c.dtype, f'(float)({c_name}[{c_idx}]) + (float)({value})')};"
                )
            else:
                lines.append(
                    f"{body_pad}{c_name}[{c_idx}] = {_store_expr(st.c.dtype, value)};"
                )
        else:
            op = "+=" if st.accumulate else "="
            lines.append(f"{body_pad}{c_name}[{c_idx}] {op} (float)({value});")
        if col_expr is None:
            lines.append(f"{inner_pad}}}")
        if row_expr is None:
            lines.append(f"{pad}  }}")
        lines.append(f"{pad}}}")


def _leading_axes(region: Region) -> tuple[list[Axis], list[Any]]:
    mapped: list[Axis] = []
    stmts = list(region.body)
    while len(stmts) == 1 and isinstance(stmts[0], For):
        mapped.append(stmts[0].axis)
        stmts = list(stmts[0].body)
    return mapped, stmts


def _check_value(
    value: Any,
    buffers: dict[str, Buffer],
    axes: set[str],
    refs: set[str],
) -> None:
    if isinstance(value, Const):
        if not _is_supported_buffer_dtype(value.dtype):
            raise UnsupportedKernel(f"unsupported Metal dtype {value.dtype}")
        return
    if isinstance(value, Load):
        if value.buffer.name not in buffers:
            raise UnsupportedKernel(f"undeclared region buffer {value.buffer.name!r}")
        if not _is_supported_buffer_dtype(value.buffer.dtype):
            raise UnsupportedKernel(f"unsupported Metal dtype {value.buffer.dtype}")
        for axis, _stride in value.index.terms:
            if axis not in axes:
                raise UnsupportedKernel(f"index axis {axis!r} is not in scope")
        return
    if isinstance(value, Ref):
        if value.name not in refs:
            raise UnsupportedKernel(f"ref {value.name!r} is not in scope")
        return
    if isinstance(value, Elem):
        if value.op is Op.CAST:
            if not (_is_float_compute_dtype(value.dtype) or _is_uint8(value.dtype)):
                raise UnsupportedKernel(
                    "Metal cast target must be float16/bfloat16/float32/uint8, "
                    f"got {value.dtype}"
                )
            for arg in value.args:
                _check_value(arg, buffers, axes, refs)
            return
        if value.op is Op.EQ:
            if getattr(value.dtype, "kind", None) != "bool":
                raise UnsupportedKernel("Metal EQ must have bool dtype")
            for arg in value.args:
                _check_value(arg, buffers, axes, refs)
            return
        if not _is_float_compute_dtype(value.dtype):
            raise UnsupportedKernel(
                f"Metal supports float32 arithmetic only, got {value.dtype}"
            )
        if value.op not in UNARY_ELEM_OPS and value.op not in _INFIX:
            raise UnsupportedKernel(f"unsupported Metal elementwise op {value.op}")
        for arg in value.args:
            _check_value(arg, buffers, axes, refs)
        return
    raise UnsupportedKernel(f"unsupported Metal value {type(value).__name__}")


def _check_stmts(
    stmts: tuple[Any, ...] | list[Any],
    buffers: dict[str, Buffer],
    axes: set[str],
    refs: set[str],
) -> None:
    local_refs = set(refs)
    for stmt in stmts:
        if isinstance(stmt, For):
            if stmt.axis.kind not in ("serial", "parallel"):
                raise UnsupportedKernel("For axis must be serial or parallel")
            child_axes = set(axes)
            child_axes.add(stmt.axis.name)
            _check_stmts(stmt.body, buffers, child_axes, local_refs)
        elif isinstance(stmt, Let):
            _check_value(stmt.value, buffers, axes, local_refs)
            local_refs.add(stmt.name)
        elif isinstance(stmt, Reduce):
            if not _is_float_compute_dtype(stmt.dtype) or not _is_f32(stmt.acc_dtype):
                raise UnsupportedKernel(
                    f"Metal supports float32 accumulation only, got {stmt.acc_dtype}"
                )
            if stmt.kind not in (Op.SUM, Op.MAX):
                raise UnsupportedKernel(f"unsupported Metal reduction {stmt.kind}")
            red_axes = stmt.axis if isinstance(stmt.axis, tuple) else (stmt.axis,)
            child_axes = set(axes)
            for ax in red_axes:
                if ax.kind != "reduction":
                    raise UnsupportedKernel("Reduce axis must have kind reduction")
                child_axes.add(ax.name)
            _check_value(stmt.of, buffers, child_axes, local_refs)
            local_refs.add(stmt.name)
        elif isinstance(stmt, Store):
            if stmt.buffer.name not in buffers:
                raise UnsupportedKernel(f"undeclared store buffer {stmt.buffer.name!r}")
            if not (
                _is_float_compute_dtype(stmt.buffer.dtype)
                or _is_uint8(stmt.buffer.dtype)
            ):
                raise UnsupportedKernel(
                    "Metal supports float16/bfloat16/float32/uint8 only, "
                    f"got {stmt.buffer.dtype}"
                )
            for axis, _stride in stmt.index.terms:
                if axis not in axes:
                    raise UnsupportedKernel(f"store axis {axis!r} is not in scope")
            _check_value(stmt.value, buffers, axes, local_refs)
        elif isinstance(stmt, Gather):
            for label, buf in (
                ("out", stmt.out),
                ("table", stmt.table),
                ("indices", stmt.indices),
            ):
                if buf.name not in buffers:
                    raise UnsupportedKernel(
                        f"undeclared gather {label} buffer {buf.name!r}"
                    )
                if buf.space != "global":
                    raise UnsupportedKernel("Metal gather buffers must be global")
            if stmt.axis != 0:
                raise UnsupportedKernel("Metal gather supports axis 0 only")
            if (
                not _is_float_compute_dtype(stmt.out.dtype)
                or not _is_float_compute_dtype(stmt.table.dtype)
                or (
                    stmt.out.dtype.kind,
                    stmt.out.dtype.bits,
                    getattr(stmt.out.dtype, "name", None),
                )
                != (
                    stmt.table.dtype.kind,
                    stmt.table.dtype.bits,
                    getattr(stmt.table.dtype, "name", None),
                )
            ):
                raise UnsupportedKernel(
                    "Metal gather requires matching float16/bfloat16/float32 out/table"
                )
            if (
                getattr(stmt.indices.dtype, "kind", None) != "int"
                or getattr(stmt.indices.dtype, "bits", None) != 32
            ):
                raise UnsupportedKernel("Metal gather requires int32 indices")
            for index in (stmt.out_index, stmt.table_index, stmt.indices_index):
                for axis, _stride in index.terms:
                    if axis not in axes:
                        raise UnsupportedKernel(f"gather axis {axis!r} is not in scope")
        elif isinstance(stmt, Matmul):
            if not _is_f32(stmt.acc_dtype):
                raise UnsupportedKernel(
                    f"Metal supports float32 accumulation only, got {stmt.acc_dtype}"
                )
            if stmt.c.name not in buffers:
                raise UnsupportedKernel(f"undeclared matmul output {stmt.c.name!r}")
            if not _is_float_compute_dtype(stmt.c.dtype):
                raise UnsupportedKernel("Metal matmul must be float16/bfloat16/float32")
            if stmt.a_expr is not None:
                if not _is_supported_buffer_dtype(stmt.a.dtype):
                    raise UnsupportedKernel("unsupported Metal matmul operand")
                if stmt.b_expr is not None:
                    raise UnsupportedKernel("both matmul operands have prologues")
                if stmt.b.name not in buffers:
                    raise UnsupportedKernel(
                        f"undeclared matmul operand {stmt.b.name!r}"
                    )
                if not _is_float_compute_dtype(stmt.b.dtype):
                    raise UnsupportedKernel(
                        "Metal matmul must be float16/bfloat16/float32"
                    )
                expr_axes = set(axes) | {MM_ROW_AXIS, MM_K_AXIS, MM_COL_AXIS}
                _check_value(stmt.a_expr, buffers, expr_axes, local_refs)
            elif stmt.b_expr is not None:
                if stmt.a.name not in buffers:
                    raise UnsupportedKernel(
                        f"undeclared matmul operand {stmt.a.name!r}"
                    )
                if not _is_float_compute_dtype(stmt.a.dtype):
                    raise UnsupportedKernel(
                        "Metal matmul operand must be float16/bfloat16/float32"
                    )
                expr_axes = set(axes) | {MM_ROW_AXIS, MM_K_AXIS, MM_COL_AXIS}
                _check_value(stmt.b_expr, buffers, expr_axes, local_refs)
            else:
                for b in (stmt.a, stmt.b):
                    if b.name not in buffers:
                        raise UnsupportedKernel(f"undeclared matmul operand {b.name!r}")
                    if not _is_float_compute_dtype(b.dtype):
                        raise UnsupportedKernel(
                            "Metal matmul must be float16/bfloat16/float32"
                        )
            for axis, _stride in stmt.a_index.terms:
                if axis not in axes:
                    raise UnsupportedKernel(f"matmul axis {axis!r} is not in scope")
            for axis, _stride in stmt.b_index.terms:
                if axis not in axes:
                    raise UnsupportedKernel(f"matmul axis {axis!r} is not in scope")
            for axis, _stride in stmt.c_index.terms:
                if axis not in axes:
                    raise UnsupportedKernel(f"matmul axis {axis!r} is not in scope")
            if stmt.epilogue is not None:
                epi_refs = set(local_refs) | {MM_ACCUM}
                epi_axes = set(axes) | {MM_ROW_AXIS, MM_COL_AXIS}
                _check_value(stmt.epilogue, buffers, epi_axes, epi_refs)
        else:
            raise UnsupportedKernel(f"unsupported Metal stmt {type(stmt).__name__}")


def _validate(region: Region, limits: dict[str, Any] | None) -> None:
    for buf in region.buffers[: region.n_outputs]:
        if not (_is_float_compute_dtype(buf.dtype) or _is_uint8(buf.dtype)):
            raise UnsupportedKernel(
                f"Metal outputs must be float16/bfloat16/float32/uint8, got {buf.dtype}"
            )
    for buf in region.buffers[region.n_outputs :]:
        if not _is_supported_buffer_dtype(buf.dtype):
            raise UnsupportedKernel(f"unsupported Metal dtype {buf.dtype}")
    for buf in region.scratch:
        if not _is_f32(buf.dtype):
            raise UnsupportedKernel(f"Metal scratch must be float32, got {buf.dtype}")
    scratch_bytes = sum(b.numel * b.dtype.itemsize for b in region.scratch)
    max_tg = (limits or {}).get("max_threadgroup_memory_length")
    if max_tg is not None and scratch_bytes > int(max_tg):
        raise UnsupportedKernel(
            f"scratchpad {scratch_bytes} bytes exceeds Metal threadgroup limit {max_tg}"
        )
    buffers = {b.name: b for b in (*region.buffers, *region.scratch)}
    _check_stmts(region.body, buffers, set(), set())


def supports_region(
    region: Region, limits: dict[str, Any] | None = None
) -> tuple[bool, str]:
    try:
        _validate(region, limits)
    except UnsupportedKernel as exc:
        return False, str(exc)
    return True, ""


@dataclass(frozen=True)
class MetalKernelSpec:
    source: str
    function: str
    work_items: int
    groups: int
    threads_per_threadgroup: int
    label: str
    scratch_bytes: int
    empty: bool = False
    symbolic: bool = False


def _label(region: Region) -> str:
    dims = (
        "_".join(str(d) for d in region.buffers[0].shape)
        if region.buffers
        else "scalar"
    )
    return f"region.{region.name}[{dims}]"


def _lower_symbolic_region(region: Region) -> MetalKernelSpec:
    """Serial generic Metal lowering for symbolic Regions (static path unchanged)."""
    emitter = _Emitter(region, None)
    raw_half = region.name in _RAW_COPY_REGIONS
    sym_map = {var.name: f"sym_vals[{i}]" for i, var in enumerate(region.sym_params)}
    buffer_ids = emitter.buffer_ids
    scratch_ids = emitter.scratch_ids
    counter = [0]

    def fresh(prefix: str) -> str:
        counter[0] += 1
        return f"mu_{prefix}_{counter[0]}"

    def dim_expr(value) -> str:
        return render_dim(value, sym_map)

    def index_expr(index, axes: dict[str, str]) -> str:
        terms: list[str] = []
        for axis, stride in index.terms:
            if axis not in axes:
                raise UnsupportedKernel(f"index axis {axis!r} is not in scope")
            if stride == 0:
                continue
            terms.append(f"(({axes[axis]})*({dim_expr(stride)}))")
        if index.offset != 0:
            terms.append(dim_expr(index.offset))
        return " + ".join(terms) if terms else "0"

    def value_expr(value, axes: dict[str, str], refs: dict[str, str]) -> str:
        if isinstance(value, Const):
            return _literal(value.value, value.dtype)
        if isinstance(value, Load):
            if (
                value.buffer.name not in buffer_ids
                and value.buffer.name not in scratch_ids
            ):
                raise UnsupportedKernel(f"undeclared buffer {value.buffer.name!r}")
            ident = buffer_ids.get(
                value.buffer.name, scratch_ids.get(value.buffer.name)
            )
            access = f"{ident}[{index_expr(value.index, axes)}]"
            if raw_half and _is_half(value.buffer.dtype):
                return access
            return _load_expr(access, value.buffer.dtype)
        if isinstance(value, Ref):
            if value.name not in refs:
                raise UnsupportedKernel(f"ref {value.name!r} is not in scope")
            return refs[value.name]
        if isinstance(value, Elem):
            if value.op is Op.CAST:
                arg = value_expr(value.args[0], axes, refs)
                return _cast_expr(value.dtype, arg)
            if value.op is Op.EQ:
                left = value_expr(value.args[0], axes, refs)
                right = value_expr(value.args[1], axes, refs)
                return f"(({left}) == ({right}))"
            if value.op in UNARY_ELEM_OPS:
                arg = value_expr(value.args[0], axes, refs)
                return f"((float)({_FUNCS[value.op]}((float)({arg}))))"
            if value.op not in _INFIX:
                raise UnsupportedKernel(f"unsupported Metal op {value.op}")
            left = value_expr(value.args[0], axes, refs)
            right = value_expr(value.args[1], axes, refs)
            return f"((float)(((float)({left})) {_INFIX[value.op]} ((float)({right}))))"
        raise UnsupportedKernel(f"unsupported Metal value {type(value).__name__}")

    def emit(
        stmts, lines: list[str], pad: str, axes: dict[str, str], refs: dict[str, str]
    ) -> None:
        for stmt in stmts:
            if isinstance(stmt, For):
                if stmt.axis.kind == "reduction":
                    raise UnsupportedKernel("reduction axis in For")
                av = fresh("i")
                child_axes = dict(axes)
                child_axes[stmt.axis.name] = av
                lines.append(
                    f"{pad}for (int {av} = 0; {av} < ({dim_expr(stmt.axis.extent)}); ++{av}) {{"
                )
                emit(stmt.body, lines, pad + "  ", child_axes, refs)
                lines.append(f"{pad}}}")
                continue
            if isinstance(stmt, Let):
                name = fresh("v")
                value = value_expr(stmt.value, axes, refs)
                lines.append(f"{pad}float {name} = {value};")
                refs[stmt.name] = name
                continue
            if isinstance(stmt, Reduce):
                name = fresh("red")
                red_axes = stmt.axis if isinstance(stmt.axis, tuple) else (stmt.axis,)
                init = "0.0f" if stmt.kind is Op.SUM else "-INFINITY"
                lines.append(f"{pad}float {name} = {init};")
                child_axes = dict(axes)
                for ax in red_axes:
                    av = fresh("i")
                    child_axes[ax.name] = av
                    lines.append(
                        f"{pad}for (int {av} = 0; {av} < ({dim_expr(ax.extent)}); ++{av}) {{"
                    )
                    pad += "  "
                of = value_expr(stmt.of, child_axes, refs)
                if stmt.kind is Op.SUM:
                    lines.append(f"{pad}{name} += {of};")
                else:
                    tmp = fresh("maxv")
                    lines.append(f"{pad}float {tmp} = {of};")
                    lines.append(f"{pad}if ({tmp} > {name}) {name} = {tmp};")
                for _ in red_axes:
                    pad = pad[:-2]
                    lines.append(f"{pad}}}")
                refs[stmt.name] = name
                continue
            if isinstance(stmt, Store):
                ident = buffer_ids.get(
                    stmt.buffer.name, scratch_ids.get(stmt.buffer.name)
                )
                if ident is None:
                    raise UnsupportedKernel(f"undeclared buffer {stmt.buffer.name!r}")
                idx = index_expr(stmt.index, axes)
                dtype = stmt.buffer.dtype
                if _is_half(dtype) and raw_half:
                    if isinstance(stmt.value, Const) and stmt.value.value == 0:
                        lines.append(f"{pad}{ident}[{idx}] = ushort(0);")
                        continue
                    if isinstance(stmt.value, Load) and _is_half(
                        stmt.value.buffer.dtype
                    ):
                        value = value_expr(stmt.value, axes, refs)
                        lines.append(f"{pad}{ident}[{idx}] = {value};")
                        continue
                    value = value_expr(stmt.value, axes, refs)
                    lines.append(f"{pad}{ident}[{idx}] = (ushort)({value});")
                    continue
                value = value_expr(stmt.value, axes, refs)
                lines.append(f"{pad}{ident}[{idx}] = {_store_expr(dtype, value)};")
                continue
            if isinstance(stmt, Gather):
                for label, buf in (
                    ("out", stmt.out),
                    ("table", stmt.table),
                    ("indices", stmt.indices),
                ):
                    if buf.name not in buffer_ids and buf.name not in scratch_ids:
                        raise UnsupportedKernel(
                            f"gather {label} buffer {buf.name!r} is undeclared"
                        )
                out_ident = buffer_ids.get(
                    stmt.out.name, scratch_ids.get(stmt.out.name)
                )
                table_ident = buffer_ids.get(
                    stmt.table.name, scratch_ids.get(stmt.table.name)
                )
                indices_ident = buffer_ids.get(
                    stmt.indices.name, scratch_ids.get(stmt.indices.name)
                )
                idx_var = fresh("gidx")
                off_var = fresh("goff")
                out_i = index_expr(stmt.out_index, axes)
                tab_i = index_expr(stmt.table_index, axes)
                idx_i = index_expr(stmt.indices_index, axes)
                stride0 = dim_expr(stmt.table.strides[0])
                lines.append(f"{pad}{{")
                lines.append(
                    f"{pad}  long {idx_var} = (long)({indices_ident}[{idx_i}]);"
                )
                lines.append(
                    f"{pad}  long {off_var} = (long)({tab_i}) + "
                    f"{idx_var} * (long)({stride0});"
                )
                if _is_half(stmt.out.dtype):
                    lines.append(
                        f"{pad}  {out_ident}[{out_i}] = {table_ident}[{off_var}];"
                    )
                else:
                    lines.append(
                        f"{pad}  {out_ident}[{out_i}] = "
                        f"({_msl_type(stmt.out.dtype)})({table_ident}[{off_var}]);"
                    )
                lines.append(f"{pad}}}")
                continue
            if isinstance(stmt, Matmul):
                for label, buf, needed in (
                    ("a", stmt.a, stmt.a_expr is None),
                    ("b", stmt.b, stmt.b_expr is None),
                    ("c", stmt.c, True),
                ):
                    if (
                        needed
                        and buf.name not in buffer_ids
                        and buf.name not in scratch_ids
                    ):
                        raise UnsupportedKernel(
                            f"matmul {label} buffer {buf.name!r} is undeclared"
                        )
                a_ident = buffer_ids.get(stmt.a.name, scratch_ids.get(stmt.a.name))
                b_ident = buffer_ids.get(stmt.b.name, scratch_ids.get(stmt.b.name))
                c_ident = buffer_ids.get(stmt.c.name, scratch_ids.get(stmt.c.name))
                row = fresh("mm_i")
                col = fresh("mm_j")
                kdim = fresh("mm_k")
                acc = fresh("mm_acc")
                lines.append(f"{pad}{{")
                lines.append(
                    f"{pad}  int mu_abase = ({index_expr(stmt.a_index, axes)});"
                )
                lines.append(
                    f"{pad}  int mu_bbase = ({index_expr(stmt.b_index, axes)});"
                )
                lines.append(
                    f"{pad}  int mu_cbase = ({index_expr(stmt.c_index, axes)});"
                )
                lines.append(
                    f"{pad}  for (int {row} = 0; {row} < ({dim_expr(stmt.m)}); ++{row}) {{"
                )
                lines.append(
                    f"{pad}    for (int {col} = 0; {col} < ({dim_expr(stmt.n)}); ++{col}) {{"
                )
                lines.append(f"{pad}      float {acc} = 0.0f;")
                lines.append(
                    f"{pad}      for (int {kdim} = 0; {kdim} < ({dim_expr(stmt.k)}); ++{kdim}) {{"
                )
                mm_axes = dict(axes)
                mm_axes[MM_ROW_AXIS] = row
                mm_axes[MM_COL_AXIS] = col
                mm_axes[MM_K_AXIS] = kdim
                if stmt.a_expr is not None:
                    a_val = value_expr(stmt.a_expr, mm_axes, refs)
                else:
                    a_access = (
                        f"{a_ident}[mu_abase + ({row})*({dim_expr(stmt.a_strides[0])})"
                        f" + ({kdim})*({dim_expr(stmt.a_strides[1])})]"
                    )
                    a_val = _load_expr(a_access, stmt.a.dtype)
                if stmt.b_expr is not None:
                    b_val = value_expr(stmt.b_expr, mm_axes, refs)
                else:
                    b_access = (
                        f"{b_ident}[mu_bbase + ({kdim})*({dim_expr(stmt.b_strides[0])})"
                        f" + ({col})*({dim_expr(stmt.b_strides[1])})]"
                    )
                    b_val = _load_expr(b_access, stmt.b.dtype)
                lines.append(
                    f"{pad}        {acc} += (float)({a_val}) * (float)({b_val});"
                )
                lines.append(f"{pad}      }}")
                if stmt.epilogue is not None:
                    epi_axes = dict(axes)
                    epi_axes[MM_ROW_AXIS] = row
                    epi_axes[MM_COL_AXIS] = col
                    epi_refs = dict(refs)
                    epi_refs[MM_ACCUM] = acc
                    out_val = value_expr(stmt.epilogue, epi_axes, epi_refs)
                else:
                    out_val = acc
                c_idx = (
                    f"mu_cbase + ({row})*({dim_expr(stmt.c_strides[0])})"
                    f" + ({col})*({dim_expr(stmt.c_strides[1])})"
                )
                if _is_half(stmt.c.dtype):
                    if stmt.accumulate:
                        lines.append(
                            f"{pad}      {c_ident}[{c_idx}] = "
                            f"{_store_expr(stmt.c.dtype, f'(float)({c_ident}[{c_idx}]) + (float)({out_val})')};"
                        )
                    else:
                        lines.append(
                            f"{pad}      {c_ident}[{c_idx}] = "
                            f"{_store_expr(stmt.c.dtype, out_val)};"
                        )
                else:
                    op = "+=" if stmt.accumulate else "="
                    lines.append(
                        f"{pad}      {c_ident}[{c_idx}] {op} (float)({out_val});"
                    )
                lines.append(f"{pad}    }}")
                lines.append(f"{pad}  }}")
                lines.append(f"{pad}}}")
                continue
            raise UnsupportedKernel(f"unsupported Metal stmt {type(stmt).__name__}")

    params: list[str] = []
    for index, buf in enumerate(region.buffers):
        params.append(
            f"device {_param_msl_type(buf.dtype, raw_half)}* "
            f"{buffer_ids[buf.name]} [[buffer({index})]]"
        )
    sym_index = len(region.buffers)
    params.append(f"constant int* sym_vals [[buffer({sym_index})]]")
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        *_helper_lines(region),
        f"kernel void mu_kernel({', '.join(params)}) {{",
    ]
    for buf in region.scratch:
        lines.append(
            f"  threadgroup float {scratch_ids[buf.name]}[{_as_int(buf.numel)}];"
        )
    emit(region.body, lines, "  ", {}, {})
    lines.append("}")
    return MetalKernelSpec(
        source="\n".join(lines) + "\n",
        function="mu_kernel",
        work_items=1,
        groups=1,
        threads_per_threadgroup=1,
        label=_label(region),
        scratch_bytes=emitter.scratch_bytes,
        empty=not region.body,
        symbolic=True,
    )


def lower_region(
    region: Region, device_limits: dict[str, Any] | None = None
) -> MetalKernelSpec:
    _validate(region, device_limits)
    if region.sym_params:
        return _lower_symbolic_region(region)
    emitter = _Emitter(region, device_limits)
    mapped, leaf = _leading_axes(region)
    special_matmul = False
    matmul: Matmul | None = None
    if len(leaf) == 1 and isinstance(leaf[0], Matmul):
        matmul = leaf[0]
        special_matmul = True

    params: list[str] = []
    for index, buf in enumerate(region.buffers):
        params.append(
            f"device {_param_msl_type(buf.dtype, emitter.raw_half)}* "
            f"{emitter.buffer_ids[buf.name]} [[buffer({index})]]"
        )
    params.append("uint mu_tid [[thread_position_in_grid]]")
    lines = [
        "#include <metal_stdlib>",
        "using namespace metal;",
        *_helper_lines(region),
        f"kernel void mu_kernel({', '.join(params)}) {{",
    ]
    for buf in region.scratch:
        lines.append(
            f"  threadgroup float {emitter.scratch_ids[buf.name]}[{_as_int(buf.numel)}];"
        )

    if special_matmul and matmul is not None:
        work_items = 1
        for ax in mapped:
            work_items *= _as_int(ax.extent)
        work_items *= _as_int(matmul.m) * _as_int(matmul.n)
        lines.append("  uint mu_tid_v = mu_tid;")
        lines.append(f"  if (mu_tid_v >= {work_items}u) return;")
        lines.append("  int mu_rem = (int)mu_tid_v;")
        lines.append(
            f"  int mu_mm_col = mu_rem % {_as_int(matmul.n)}; "
            f"mu_rem /= {_as_int(matmul.n)};"
        )
        lines.append(
            f"  int mu_mm_row = mu_rem % {_as_int(matmul.m)}; "
            f"mu_rem /= {_as_int(matmul.m)};"
        )
        axes: dict[str, str] = {}
        for ax in mapped:
            av = emitter.fresh("i", ax.name)
            lines.append(
                f"  int {av} = mu_rem % {_as_int(ax.extent)}; "
                f"mu_rem /= {_as_int(ax.extent)};"
            )
            axes[ax.name] = av
        axes[MM_ROW_AXIS] = "mu_mm_row"
        axes[MM_COL_AXIS] = "mu_mm_col"
        emitter.matmul_stmt(
            matmul,
            lines,
            "  ",
            axes,
            {},
            row_expr="mu_mm_row",
            col_expr="mu_mm_col",
        )
    else:
        work_items = 1
        for ax in mapped:
            work_items *= _as_int(ax.extent)
        lines.append("  uint mu_tid_v = mu_tid;")
        lines.append(f"  if (mu_tid_v >= {work_items}u) return;")
        axes = {}
        if mapped:
            lines.append("  int mu_rem = (int)mu_tid_v;")
            for ax in reversed(mapped):
                av = emitter.fresh("i", ax.name)
                lines.append(
                    f"  int {av} = mu_rem % {_as_int(ax.extent)}; "
                    f"mu_rem /= {_as_int(ax.extent)};"
                )
                axes[ax.name] = av
        refs: dict[str, str] = {}
        for stmt in leaf:
            emitter.stmt(stmt, lines, "  ", axes, refs)

    lines.append("}")
    if region.scratch:
        threads = 1
        groups = max(1, work_items)
    else:
        threads = 64 if work_items >= 64 else max(1, work_items)
        groups = max(1, (work_items + threads - 1) // threads)
    return MetalKernelSpec(
        source="\n".join(lines) + "\n",
        function="mu_kernel",
        work_items=work_items,
        groups=groups,
        threads_per_threadgroup=threads,
        label=_label(region),
        scratch_bytes=emitter.scratch_bytes,
        empty=not region.body,
    )
