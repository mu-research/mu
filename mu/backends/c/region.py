"""C lowering for the region IR (Stage 3A; CPU-local Matmul schedule 3.5a-1).

Walks the region's loop nest and emits C. Every buffer maps to a global pointer
or a local scratchpad array. The C backend's schedule is local to this emitter:
a chain of nested `parallel` loops (when it forms the whole parallel region) is
dispatched across GCD threads on macOS with one private local scratch per
task, and `Matmul` stages are cache/register tiled while preserving per-output
k accumulation order. Other backends choose their own schedule from the
declarative Region IR.
"""

import hashlib
import os
import sys
from typing import Any

from mu.kernel_ir import UnsupportedKernel
from mu.region_ir import (
    Axis,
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


def _thread_count(extent: int) -> int:
    default = min(max(1, os.cpu_count() or 1), 16)
    try:
        want = int(os.environ.get("MU_THREADS", str(default)))
    except ValueError:
        want = 1
    return max(1, min(extent, want))


_MM_CACHE_TILE = 16
_MM_REGISTER_TILE = 4


def lower_region(region: Region, *, matmul_schedule: str = "tuned") -> str:
    """Emit C for one region. Names must be unique across buffers, axes, temps.

    `matmul_schedule` is a C-backend-local knobs pair: `tuned` uses cache and
    register tiling; `generic` is the scalar reference schedule. Both preserve
    per-output k accumulation order and must be bit-identical.
    """
    if not isinstance(region, Region):
        raise TypeError(f"lower_region needs a Region, got {type(region).__name__}")
    if matmul_schedule not in ("tuned", "generic"):
        raise ValueError(f"unknown region matmul schedule {matmul_schedule!r}")
    buffer_names = {b.name for b in region.buffers} | {b.name for b in region.scratch}
    buffer_by_name = {b.name: b for b in (*region.buffers, *region.scratch)}
    if any(name.startswith("mu_") for name in buffer_names):
        raise ValueError(
            "names starting with 'mu_' are reserved for lowering temporaries"
        )
    for b in region.scratch:
        if b.numel <= 0:
            raise UnsupportedKernel(f"scratchpad {b.name!r} needs a positive size")
    taken: set[str] = set(buffer_names)

    def take(name: str, what: str) -> None:
        if name.startswith("mu_"):
            raise ValueError(f"{what} name {name!r} uses the reserved 'mu_' prefix")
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

    def emit_matmul_tuned(
        st: Matmul, out: list[str], pad: str, depth: int, axes: set[str]
    ):
        for label, buf in (("a", st.a), ("b", st.b), ("c", st.c)):
            if buf.name not in buffer_names:
                raise ValueError(f"matmul {label} buffer {buf.name!r} is undeclared")
        a = st.a.name
        b = st.b.name
        c = st.c.name
        a_base = _index_expr(st.a_index, axes)
        b_base = _index_expr(st.b_index, axes)
        c_base = _index_expr(st.c_index, axes)
        acc_c = _c_cast(st.acc_dtype)
        c_c = _c_cast(st.c.dtype)
        a0, a1 = st.a_strides
        b0, b1 = st.b_strides
        c0, c1 = st.c_strides
        mt = _MM_CACHE_TILE
        rt = _MM_REGISTER_TILE
        assert rt == 4
        m, n, k = st.m, st.n, st.k

        def ind(level: int) -> str:
            return pad + "  " * level

        d1, d2, d3, d4, d5, d6, d7 = (ind(i) for i in range(1, 8))
        out.append(f"{pad}{{")
        out.append(f"{d1}const int64_t mu_mm_abase = ({a_base});")
        out.append(f"{d1}const int64_t mu_mm_bbase = ({b_base});")
        out.append(f"{d1}const int64_t mu_mm_cbase = ({c_base});")
        out.append(
            f"{d1}for (int64_t mu_mm_nc = 0; mu_mm_nc < {n}; mu_mm_nc += {mt}) {{"
        )
        out.append(
            f"{d2}const int64_t mu_mm_nend = (mu_mm_nc + {mt} < {n}) ? "
            f"(mu_mm_nc + {mt}) : {n};"
        )
        out.append(
            f"{d2}const int64_t mu_mm_jt_start = "
            f"mu_mm_nend - ((mu_mm_nend - mu_mm_nc) % {rt});"
        )
        out.append(
            f"{d2}for (int64_t mu_mm_mc = 0; mu_mm_mc < {m}; mu_mm_mc += {mt}) {{"
        )
        out.append(
            f"{d3}const int64_t mu_mm_mend = (mu_mm_mc + {mt} < {m}) ? "
            f"(mu_mm_mc + {mt}) : {m};"
        )
        out.append(
            f"{d3}const int64_t mu_mm_ib_end = "
            f"mu_mm_mend - ((mu_mm_mend - mu_mm_mc) % {rt});"
        )
        # Full 4-column blocks: 4x4 register tile across all k.
        out.append(
            f"{d3}for (int64_t mu_mm_jb = mu_mm_nc; "
            f"mu_mm_jb + {rt} <= mu_mm_nend; mu_mm_jb += {rt}) {{"
        )
        out.append(
            f"{d4}for (int64_t mu_mm_ib = mu_mm_mc; "
            f"mu_mm_ib < mu_mm_ib_end; mu_mm_ib += {rt}) {{"
        )
        for r in range(rt):
            for col in range(rt):
                out.append(f"{d5}{acc_c} mu_mm_acc{r}{col} = 0;")
        out.append(f"{d5}for (int64_t mu_mm_k = 0; mu_mm_k < {k}; ++mu_mm_k) {{")
        for r in range(rt):
            row = "mu_mm_ib" if r == 0 else f"(mu_mm_ib + {r})"
            out.append(
                f"{d6}{acc_c} mu_mm_a{r} = ({acc_c})"
                f"({a}[mu_mm_abase + {row}*{a0} + mu_mm_k*{a1}]);"
            )
        for col in range(rt):
            jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
            out.append(
                f"{d6}{acc_c} mu_mm_b{col} = ({acc_c})"
                f"({b}[mu_mm_bbase + mu_mm_k*{b0} + {jcol}*{b1}]);"
            )
        for r in range(rt):
            for col in range(rt):
                out.append(f"{d6}mu_mm_acc{r}{col} += mu_mm_a{r} * mu_mm_b{col};")
        out.append(f"{d5}}}")
        for r in range(rt):
            row = "mu_mm_ib" if r == 0 else f"(mu_mm_ib + {r})"
            for col in range(rt):
                jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
                out.append(
                    f"{d5}{c}[mu_mm_cbase + {row}*{c0} + {jcol}*{c1}] += "
                    f"({c_c})mu_mm_acc{r}{col};"
                )
        out.append(f"{d4}}}")
        # Row tail inside this 4-column block.
        out.append(
            f"{d4}for (int64_t mu_mm_it = mu_mm_ib_end; "
            f"mu_mm_it < mu_mm_mend; ++mu_mm_it) {{"
        )
        for col in range(rt):
            out.append(f"{d5}{acc_c} mu_mm_at{col} = 0;")
        out.append(f"{d5}for (int64_t mu_mm_kt = 0; mu_mm_kt < {k}; ++mu_mm_kt) {{")
        out.append(
            f"{d6}{acc_c} mu_mm_av = ({acc_c})"
            f"({a}[mu_mm_abase + mu_mm_it*{a0} + mu_mm_kt*{a1}]);"
        )
        for col in range(rt):
            jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
            out.append(
                f"{d6}mu_mm_at{col} += mu_mm_av * ({acc_c})"
                f"({b}[mu_mm_bbase + mu_mm_kt*{b0} + {jcol}*{b1}]);"
            )
        out.append(f"{d5}}}")
        for col in range(rt):
            jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
            out.append(
                f"{d5}{c}[mu_mm_cbase + mu_mm_it*{c0} + {jcol}*{c1}] += "
                f"({c_c})mu_mm_at{col};"
            )
        out.append(f"{d4}}}")
        out.append(f"{d3}}}")
        # Column tail inside the cache block.
        out.append(
            f"{d3}for (int64_t mu_mm_jt = mu_mm_jt_start; "
            f"mu_mm_jt < mu_mm_nend; ++mu_mm_jt) {{"
        )
        out.append(
            f"{d4}for (int64_t mu_mm_ir = mu_mm_mc; "
            f"mu_mm_ir < mu_mm_mend; ++mu_mm_ir) {{"
        )
        out.append(f"{d5}{acc_c} mu_mm_acc = 0;")
        out.append(f"{d5}for (int64_t mu_mm_kc = 0; mu_mm_kc < {k}; ++mu_mm_kc) {{")
        out.append(
            f"{d6}{acc_c} mu_mm_avt = ({acc_c})"
            f"({a}[mu_mm_abase + mu_mm_ir*{a0} + mu_mm_kc*{a1}]);"
        )
        out.append(
            f"{d6}mu_mm_acc += mu_mm_avt * ({acc_c})"
            f"({b}[mu_mm_bbase + mu_mm_kc*{b0} + mu_mm_jt*{b1}]);"
        )
        out.append(f"{d5}}}")
        out.append(
            f"{d5}{c}[mu_mm_cbase + mu_mm_ir*{c0} + mu_mm_jt*{c1}] += ({c_c})mu_mm_acc;"
        )
        out.append(f"{d4}}}")
        out.append(f"{d3}}}")
        out.append(f"{d2}}}")
        out.append(f"{d1}}}")
        out.append(f"{pad}}}")

    def emit(out: list[str], stmts, depth: int, env: dict[str, Any], axes: set[str]):
        pad = "  " * depth
        for st in stmts:
            if isinstance(st, Let):
                take(st.name, "let")
                out.append(
                    f"{pad}{_c_cast(dtype_of(st.value, env))} {st.name} = "
                    f"{expr(st.value, env, axes)};"
                )
                env[st.name] = dtype_of(st.value, env)
            elif isinstance(st, For):
                take(st.axis.name, "axis")
                out.append(
                    f"{pad}for (int64_t {st.axis.name} = 0; "
                    f"{st.axis.name} < {st.axis.extent}; ++{st.axis.name}) {{"
                )
                emit(out, st.body, depth + 1, dict(env), axes | {st.axis.name})
                out.append(f"{pad}}}")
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
                out.append(f"{pad}{acc_c} {st.name}_acc = {init};")
                out.append(
                    f"{pad}for (int64_t {st.axis.name} = 0; "
                    f"{st.axis.name} < {st.axis.extent}; ++{st.axis.name}) {{"
                )
                if st.kind is Op.SUM:
                    out.append(f"{inner}{st.name}_acc += ({acc_c})({of});")
                else:
                    out.append(f"{inner}{acc_c} {st.name}_v = ({acc_c})({of});")
                    out.append(
                        f"{inner}if ({st.name}_v > {st.name}_acc) "
                        f"{st.name}_acc = {st.name}_v;"
                    )
                out.append(f"{pad}}}")
                out.append(f"{pad}{out_c} {st.name} = ({out_c}){st.name}_acc;")
                env[st.name] = st.dtype
            elif isinstance(st, Store):
                if st.buffer.name not in buffer_names:
                    raise ValueError(f"store to undeclared buffer {st.buffer.name!r}")
                buf = buffer_by_name[st.buffer.name]
                value = expr(st.value, env, axes)
                out.append(
                    f"{pad}{st.buffer.name}[{_index_expr(st.index, axes)}] = "
                    f"({_c_cast(buf.dtype)})({value});"
                )
            elif isinstance(st, Matmul):
                if matmul_schedule != "generic":
                    emit_matmul_tuned(st, out, pad, depth, axes)
                    continue
                for label, buf in (("a", st.a), ("b", st.b), ("c", st.c)):
                    if buf.name not in buffer_names:
                        raise ValueError(
                            f"matmul {label} buffer {buf.name!r} is undeclared"
                        )
                a_base = _index_expr(st.a_index, axes)
                b_base = _index_expr(st.b_index, axes)
                c_base = _index_expr(st.c_index, axes)
                acc_c = _c_cast(st.acc_dtype)
                c_c = _c_cast(st.c.dtype)
                a0, a1 = st.a_strides
                b0, b1 = st.b_strides
                c0, c1 = st.c_strides
                inner = "  " * (depth + 1)
                inner2 = "  " * (depth + 2)
                inner3 = "  " * (depth + 3)
                out.append(f"{pad}{{")
                out.append(f"{pad}  const int64_t mu_mm_abase = ({a_base});")
                out.append(f"{pad}const int64_t mu_mm_bbase = ({b_base});")
                out.append(f"{pad}const int64_t mu_mm_cbase = ({c_base});")
                out.append(
                    f"{pad}for (int64_t mu_mm_i = 0; mu_mm_i < {st.m}; ++mu_mm_i) {{"
                )
                out.append(
                    f"{inner}for (int64_t mu_mm_jb = 0; mu_mm_jb + 4 <= {st.n}; "
                    f"mu_mm_jb += 4) {{"
                )
                for lane in range(4):
                    out.append(f"{inner2}{acc_c} mu_mm_acc{lane} = 0;")
                out.append(
                    f"{inner2}for (int64_t mu_mm_k = 0; mu_mm_k < {st.k}; ++mu_mm_k) {{"
                )
                a_expr = f"{st.a.name}[mu_mm_abase + mu_mm_i*{a0} + mu_mm_k*{a1}]"
                out.append(f"{inner3}{acc_c} mu_mm_av = ({acc_c})({a_expr});")
                for lane in range(4):
                    b_expr = (
                        f"{st.b.name}[mu_mm_bbase + mu_mm_k*{b0} + "
                        f"(mu_mm_jb + {lane})*{b1}]"
                    )
                    out.append(
                        f"{inner3}mu_mm_acc{lane} += mu_mm_av * ({acc_c})({b_expr});"
                    )
                out.append(f"{inner2}}}")
                for lane in range(4):
                    c_expr = (
                        f"{st.c.name}[mu_mm_cbase + mu_mm_i*{c0} + "
                        f"(mu_mm_jb + {lane})*{c1}]"
                    )
                    out.append(f"{inner2}{c_expr} += ({c_c})mu_mm_acc{lane};")
                out.append(f"{inner}}}")
                tail_start = st.n - st.n % 4
                out.append(
                    f"{inner}for (int64_t mu_mm_j = {tail_start}; "
                    f"mu_mm_j < {st.n}; ++mu_mm_j) {{"
                )
                out.append(f"{inner2}{acc_c} mu_mm_acc = 0;")
                out.append(
                    f"{inner2}for (int64_t mu_mm_k = 0; mu_mm_k < {st.k}; ++mu_mm_k) {{"
                )
                a_expr2 = f"{st.a.name}[mu_mm_abase + mu_mm_i*{a0} + mu_mm_k*{a1}]"
                b_expr2 = f"{st.b.name}[mu_mm_bbase + mu_mm_k*{b0} + mu_mm_j*{b1}]"
                out.append(
                    f"{inner3}mu_mm_acc += ({acc_c})({a_expr2}) * ({acc_c})({b_expr2});"
                )
                out.append(f"{inner2}}}")
                c_expr2 = f"{st.c.name}[mu_mm_cbase + mu_mm_i*{c0} + mu_mm_j*{c1}]"
                out.append(f"{inner2}{c_expr2} += ({c_c})mu_mm_acc;")
                out.append(f"{inner}}}")
                out.append(f"{pad}}}")
                out.append(f"{pad}}}")
            else:
                raise TypeError(f"unsupported region statement {type(st).__name__}")

    def scratch_decls(indent: str) -> list[str]:
        return [
            f"{indent}{_c_cast(b.dtype)} {b.name}[{b.numel}];" for b in region.scratch
        ]

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    params = ", ".join(f"{_c_cast(b.dtype)} *restrict {b.name}" for b in region.buffers)
    parallel_axes: list[Axis] = []
    thread_body = None
    total_tasks = 1
    if (
        sys.platform == "darwin"
        and len(region.body) == 1
        and isinstance(region.body[0], For)
        and region.body[0].axis.kind == "parallel"
    ):
        current = region.body[0]
        parallel_axes = [current.axis]
        thread_body = current.body
        while (
            len(current.body) == 1
            and isinstance(current.body[0], For)
            and current.body[0].axis.kind == "parallel"
        ):
            current = current.body[0]
            parallel_axes.append(current.axis)
            thread_body = current.body
        for axis in parallel_axes:
            total_tasks *= axis.extent
        if _thread_count(total_tasks) <= 1:
            parallel_axes = []
            thread_body = None
    if not parallel_axes:
        lines.append(f"void kernel({params or 'void'}) {{")
        lines.extend(scratch_decls("  "))
        emit(lines, region.body, 1, {}, set())
        lines.append("}")
        return "\n".join(lines) + "\n"

    suffix = hashlib.sha256(
        (repr(region) + "|" + matmul_schedule).encode()
    ).hexdigest()[:12]
    ctx_name = f"mu_region_ctx_{suffix}"
    worker_name = f"mu_region_worker_{suffix}"
    for axis in parallel_axes:
        take(axis.name, "axis")
    axis_names = [axis.name for axis in parallel_axes]
    body_lines: list[str] = []
    emit(body_lines, thread_body, 1, {}, set(axis_names))
    lines.append("#include <dispatch/dispatch.h>")
    lines.append("typedef struct {")
    for b in region.buffers:
        lines.append(f"  {_c_cast(b.dtype)} *{b.name};")
    lines.append(f"}} {ctx_name};")
    lines.append("")
    lines.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
    lines.append(f"  {ctx_name} *c = ({ctx_name} *)p;")
    lines.append("  int64_t mu_task = (int64_t)mu_t;")
    for pos in reversed(range(len(parallel_axes))):
        axis = parallel_axes[pos]
        if pos == 0:
            lines.append(f"  int64_t {axis.name} = mu_task;")
        else:
            lines.append(f"  int64_t {axis.name} = mu_task % {axis.extent};")
            lines.append(f"  mu_task /= {axis.extent};")
    for b in region.buffers:
        lines.append(f"  {_c_cast(b.dtype)} *restrict {b.name} = c->{b.name};")
    lines.extend(scratch_decls("  "))
    lines.extend(body_lines)
    lines.append("}")
    lines.append("")
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  {ctx_name} c;")
    for b in region.buffers:
        lines.append(f"  c.{b.name} = {b.name};")
    lines.append(
        f"  dispatch_apply_f({total_tasks}, dispatch_get_global_queue(0, 0), &c, {worker_name});"
    )
    lines.append("}")
    return "\n".join(lines) + "\n"
