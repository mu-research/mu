"""C lowering for the region IR (Stage 3A; CPU-local Matmul schedule 3.5a-1).

Walks the region's loop nest and emits C. Every buffer maps to a global pointer
or a local scratchpad array. The C backend's schedule is local to this emitter:
a chain of nested `parallel` loops (when it forms the whole parallel region) is
dispatched across GCD threads on macOS with one private local scratch per
task. `Matmul` stages keep per-output k accumulation order and use a
C-backend-local schedule: the tile-buffer schedule for global composed
operands, the 4x4 register schedule for scratchpad-tiled fused stages. Other
backends choose their own schedule from the declarative Region IR.
"""

import hashlib
import math
import os
import sys
from dataclasses import fields, is_dataclass
from typing import Any

from mu.dim import render_dim
from mu.region_ir import (
    Axis,
    For,
    Const,
    Elem,
    Gather,
    Let,
    Load,
    Matmul,
    QMatmul,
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

from .render import (
    _MINIMUM,
    _arith_type,
    _c_type,
    _half_suffix,
    _is_half,
    _is_uint8,
)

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


def _as_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise UnsupportedKernel(f"expected concrete int, got {value!r}")
    return value


def _c_cast(dtype: Any) -> str:
    return _arith_type(dtype)


_RAW_COPY_REGIONS = ("copy", "gather", "write")


def _scan_half(value: Any, seen: set[int] | None = None) -> bool:
    if _is_half(value):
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
    if dtype is not None and _is_half(dtype):
        return True
    if is_dataclass(value):
        for field in fields(value):
            if field.name == "sym_params":
                continue
            if _scan_half(getattr(value, field.name), seen):
                return True
        return False
    if isinstance(value, (tuple, list)):
        return any(_scan_half(item, seen) for item in value)
    return False


def _uses_half(region: Region) -> bool:
    return _scan_half(region)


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
    has_half = _uses_half(region)
    has_uint8 = _uses_uint8(region)
    if not has_half and not has_uint8:
        return []
    lines: list[str] = []
    if has_half:
        lines.extend(_half_helper_lines())
    if has_uint8:
        lines.extend(
            [
                "#ifndef MU_UINT8_CONVERSION_HELPERS",
                "#define MU_UINT8_CONVERSION_HELPERS",
                "static inline uint8_t mu_f32_to_u8(float v) {",
                "  if (isnan(v) || v <= 0.0f) return (uint8_t)0;",
                "  if (v >= 255.0f) return (uint8_t)255;",
                "  return (uint8_t)rintf(v);",
                "}",
                "#endif",
                "",
            ]
        )
    return lines


def _half_helper_lines() -> list[str]:
    return [
        "#ifndef MU_HALF_CONVERSION_HELPERS",
        "#define MU_HALF_CONVERSION_HELPERS",
        "#include <string.h>",
        "static inline float mu_f16_to_f32(uint16_t h) {",
        "  uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;",
        "  uint32_t exp = ((uint32_t)h >> 10) & 0x1Fu;",
        "  uint32_t mant = (uint32_t)h & 0x3FFu;",
        "  uint32_t bits;",
        "  if (exp == 0u) {",
        "    if (mant == 0u) {",
        "      bits = sign;",
        "    } else {",
        "      int e = -14;",
        "      uint32_t m = mant;",
        "      while (!(m & 0x400u)) { m <<= 1; e -= 1; }",
        "      bits = sign | ((uint32_t)(e + 127) << 23) | ((m & 0x3FFu) << 13);",
        "    }",
        "  } else if (exp == 31u) {",
        "    bits = sign | 0x7F800000u | (mant << 13);",
        "  } else {",
        "    bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);",
        "  }",
        "  float f;",
        "  memcpy(&f, &bits, sizeof(f));",
        "  return f;",
        "}",
        "static inline uint16_t mu_f32_to_f16(float f) {",
        "  uint32_t bits;",
        "  memcpy(&bits, &f, sizeof(bits));",
        "  uint16_t sign = (uint16_t)((bits >> 16) & 0x8000u);",
        "  uint32_t exp = (bits >> 23) & 0xFFu;",
        "  uint32_t mant = bits & 0x7FFFFFu;",
        "  if (exp == 0xFFu) {",
        "    if (mant != 0u) {",
        "      uint16_t payload = (uint16_t)((mant >> 13) | 0x0200u);",
        "      return (uint16_t)(sign | 0x7C00u | payload);",
        "    }",
        "    return (uint16_t)(sign | 0x7C00u);",
        "  }",
        "  if (exp == 0u) return sign;",
        "  int unbiased = (int)exp - 127;",
        "  if (unbiased > 15) return (uint16_t)(sign | 0x7C00u);",
        "  if (unbiased < -14) {",
        "    uint32_t sig = mant | 0x800000u;",
        "    int shift = -unbiased - 1;",
        "    if (shift >= 32) return sign;",
        "    uint32_t q = sig >> shift;",
        "    uint32_t rem = sig & ((1u << shift) - 1u);",
        "    uint32_t half = 1u << (shift - 1);",
        "    if (rem > half || (rem == half && (q & 1u))) q += 1u;",
        "    if (q == 0u) return sign;",
        "    if (q >= 1024u) return (uint16_t)(sign | (1u << 10));",
        "    return (uint16_t)(sign | q);",
        "  }",
        "  uint32_t he = (uint32_t)(unbiased + 15);",
        "  uint32_t q = mant >> 13;",
        "  uint32_t rem = mant & 0x1FFFu;",
        "  uint32_t half = 0x1000u;",
        "  if (rem > half || (rem == half && (q & 1u))) {",
        "    q += 1u;",
        "    if (q == 1024u) {",
        "      q = 0u;",
        "      he += 1u;",
        "      if (he >= 31u) return (uint16_t)(sign | 0x7C00u);",
        "    }",
        "  }",
        "  return (uint16_t)(sign | (he << 10) | q);",
        "}",
        "static inline float mu_bf16_to_f32(uint16_t b) {",
        "  uint32_t bits = ((uint32_t)b) << 16;",
        "  float f;",
        "  memcpy(&f, &bits, sizeof(f));",
        "  return f;",
        "}",
        "static inline uint16_t mu_f32_to_bf16(float f) {",
        "  uint32_t bits;",
        "  memcpy(&bits, &f, sizeof(bits));",
        "  if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x7FFFFFu)) {",
        "    return (uint16_t)(((bits >> 16) | 0x0040u) & 0xFFFFu);",
        "  }",
        "  uint32_t rounding_bias = 0x7FFFu + ((bits >> 16) & 1u);",
        "  return (uint16_t)(((bits + rounding_bias) >> 16) & 0xFFFFu);",
        "}",
        "#endif",
        "",
    ]


def _load_half_expr(name: str, index: str, dtype: Any) -> str:
    return f"mu_{_half_suffix(dtype)}_to_f32({name}[{index}])"


def _store_half_expr(dtype: Any, value: str) -> str:
    return f"mu_f32_to_{_half_suffix(dtype)}((float)({value}))"


def _load_float_expr(name: str, index: str, dtype: Any) -> str:
    if _is_half(dtype):
        return _load_half_expr(name, index, dtype)
    return f"({name}[{index}])"


def _store_float_expr(dtype: Any, value: str) -> str:
    if _is_half(dtype):
        return _store_half_expr(dtype, value)
    return f"({_arith_type(dtype)})({value})"


def _cast_expr(dtype: Any, arg: str) -> str:
    if _is_uint8(dtype):
        return f"mu_f32_to_u8((float)({arg}))"
    if _is_half(dtype):
        suffix = _half_suffix(dtype)
        return f"mu_{suffix}_to_f32(mu_f32_to_{suffix}((float)({arg})))"
    return f"({_arith_type(dtype)})({arg})"


def _index_expr_map(index, axis_exprs: dict[str, str]) -> str:
    terms: list[str] = []
    append = terms.append
    for axis, stride in index.terms:
        try:
            expr_axis = axis_exprs[axis]
        except KeyError:
            raise ValueError(f"index axis {axis!r} is not in scope") from None
        if stride == 0:
            continue
        append(f"(({expr_axis})*{stride})")
    if index.offset:
        append(str(index.offset))
    return " + ".join(terms) if terms else "0"


def _index_expr(index, axes: set[str]) -> str:
    """Affine index rendered with identity loop names (no dict build)."""
    terms: list[str] = []
    append = terms.append
    for axis, stride in index.terms:
        if axis not in axes:
            raise ValueError(f"index axis {axis!r} is not in scope")
        if stride == 0:
            continue
        append(f"(({axis})*{stride})")
    if index.offset:
        append(str(index.offset))
    return " + ".join(terms) if terms else "0"


def _literal(value: float | int, dtype: Any) -> str:
    # Render like the legacy C emitter: plain C literals (not narrowed casts) so
    # int/float constants follow the same C promotion and rounding rules.
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        raise UnsupportedKernel(f"non-finite literal {value!r}")
    return repr(value)


_THREAD_DEFAULT = min(max(1, os.cpu_count() or 1), 16)
_MATMUL_MIN_WORK_DEFAULT = 8_000_000
_ELEM_MIN_WORK_DEFAULT = 1_000_000


def _thread_count(extent: int, want: int | None = None) -> int:
    if want is None:
        want = _thread_want()
    return max(1, min(extent, want))


# Keep the platform check out of `if sys.platform ...`: mypy narrows
# `sys.platform` to the target OS and would call the rest unreachable on Linux.
_IS_DARWIN: bool = sys.platform == "darwin"


def _thread_want() -> int:
    if not _IS_DARWIN:
        return 1
    try:
        want = int(os.environ.get("MU_THREADS", str(_THREAD_DEFAULT)))
    except ValueError:
        return 1
    return want if want > 1 else 1


def _matmul_min_work() -> int:
    try:
        return int(os.environ.get("MU_THREAD_MIN_WORK", str(_MATMUL_MIN_WORK_DEFAULT)))
    except ValueError:
        return _MATMUL_MIN_WORK_DEFAULT


def _matmul_region_threads(st: Matmul, want: int | None = None) -> int:
    if want is None:
        want = _thread_want()
    if want <= 1:
        return 1
    min_work = _matmul_min_work()
    m, n, k = _as_int(st.m), _as_int(st.n), _as_int(st.k)
    if m * n * k < min_work or m <= 1:
        return 1
    return min(want, m)


def _flat_region_threads(work: int, rows: int, want: int | None = None) -> int:
    if want is None:
        want = _thread_want()
    if want <= 1:
        return 1
    try:
        min_work = int(
            os.environ.get("MU_THREAD_MIN_ELEMS", str(_ELEM_MIN_WORK_DEFAULT))
        )
    except ValueError:
        min_work = _ELEM_MIN_WORK_DEFAULT
    if work < min_work or rows <= 1:
        return 1
    return min(want, rows)


_MM_CACHE_TILE = 16
_MM_REGISTER_TILE = 4
_ROW_TOK = "\x01R\x02"
_K_TOK = "\x01K\x02"
_COL_TOK = "\x01C\x02"
_ACC_TOK = "\x01A\x02"
_SUF_TOK = "\x01S\x02"


def _suffix(prefix: str, source_with_token: str) -> str:
    """Deterministic 12-hex symbol suffix from emitted source content.

    Hashing the generated worker source (with a placeholder where the suffix
    goes) avoids traversing the whole region tree with dataclass `repr`, and
    keeps symbols unique per distinct kernel in a bundled translation unit.
    """
    payload = prefix + ":" + source_with_token
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


_LOWER_CACHE: dict = {}
_LOWER_CACHE_MAX = 1024


def lower_region(region: Region, *, matmul_schedule: str = "tuned") -> str:
    """Emit C for one region. Names must be unique across buffers, axes, temps.

    `matmul_schedule` is a C-backend-local knobs pair: `tuned` uses cache and
    register tiling; `generic` is the scalar reference schedule. Both preserve
    per-output k accumulation order and must be bit-identical.

    Emitted source depends only on the immutable region value, the schedule,
    and the backend-local thread knobs. Equal regions (the warm planning case
    across steps) reuse the emitted text; every artifact still keys on the
    content hash of that source in the device compiler.
    """
    if not isinstance(region, Region):
        raise TypeError(f"lower_region needs a Region, got {type(region).__name__}")
    if matmul_schedule not in ("tuned", "generic"):
        raise ValueError(f"unknown region matmul schedule {matmul_schedule!r}")
    key = (
        region,
        matmul_schedule,
        sys.platform,
        _MM_CACHE_TILE,
        _MM_REGISTER_TILE,
        _THREAD_DEFAULT,
        os.environ.get("MU_THREADS"),
        os.environ.get("MU_THREAD_MIN_WORK"),
        os.environ.get("MU_THREAD_MIN_ELEMS"),
    )
    cached = _LOWER_CACHE.get(key)
    if cached is not None:
        return cached
    source = _lower_region(region, matmul_schedule)
    if len(_LOWER_CACHE) >= _LOWER_CACHE_MAX:
        _LOWER_CACHE.clear()
    _LOWER_CACHE[key] = source
    return source


def _lower_symbolic_region(region: Region) -> str:
    """Serial generic C lowering for symbolic Regions (static paths unchanged)."""
    buffer_names = {b.name for b in region.buffers} | {b.name for b in region.scratch}
    buffer_by_name = {b.name: b for b in (*region.buffers, *region.scratch)}
    if any(name.startswith("mu_") for name in buffer_names):
        raise ValueError(
            "names starting with 'mu_' are reserved for lowering temporaries"
        )
    if "sym_vals" in buffer_names:
        raise ValueError("buffer name 'sym_vals' is reserved")
    sym_map = {var.name: f"sym_vals[{i}]" for i, var in enumerate(region.sym_params)}
    buffer_c = {b.name: _c_type(b.dtype) for b in (*region.buffers, *region.scratch)}
    raw_half = region.name in _RAW_COPY_REGIONS
    taken: set[str] = set(buffer_names) | {"sym_vals"}
    counter = [0]

    def fresh(prefix: str) -> str:
        counter[0] += 1
        return f"mu_{prefix}_{counter[0]}"

    def take_local(name: str) -> str:
        if name in taken:
            raise ValueError(f"name {name!r} collides with another name")
        taken.add(name)
        return name

    def dim_expr(value) -> str:
        return render_dim(value, sym_map)

    def index_expr(index, axes: dict[str, str]) -> str:
        terms: list[str] = []
        for axis, stride in index.terms:
            if axis not in axes:
                raise ValueError(f"index axis {axis!r} is not in scope")
            if stride == 0:
                continue
            terms.append(f"(({axes[axis]})*({dim_expr(stride)}))")
        if index.offset != 0:
            terms.append(dim_expr(index.offset))
        return " + ".join(terms) if terms else "0"

    def value_dtype(value):
        if isinstance(value, (Const, Elem)):
            return value.dtype
        if isinstance(value, Load):
            return value.buffer.dtype
        raise TypeError(f"value {type(value).__name__} has no dtype here")

    def value_expr(value, axes: dict[str, str], refs: dict[str, str]) -> str:
        if isinstance(value, Const):
            return _literal(value.value, value.dtype)
        if isinstance(value, Load):
            if value.buffer.name not in buffer_names:
                raise ValueError(f"load from undeclared buffer {value.buffer.name!r}")
            idx = index_expr(value.index, axes)
            if _is_half(value.buffer.dtype) and not raw_half:
                return _load_half_expr(value.buffer.name, idx, value.buffer.dtype)
            return f"{value.buffer.name}[{idx}]"
        if isinstance(value, Ref):
            if value.name not in refs:
                raise ValueError(f"ref {value.name!r} is not in scope")
            return refs[value.name]
        if isinstance(value, Elem):
            if value.op is Op.CAST:
                arg = value_expr(value.args[0], axes, refs)
                return _cast_expr(value.dtype, arg)
            if value.op in UNARY_ELEM_OPS:
                arg = value_expr(value.args[0], axes, refs)
                text = f"{_FUNCS[value.op]}({arg})"
            elif value.op is Op.EQ:
                left = value_expr(value.args[0], axes, refs)
                right = value_expr(value.args[1], axes, refs)
                text = f"(({left}) == ({right}))"
            else:
                if value.op not in _INFIX:
                    raise UnsupportedKernel(f"unsupported C op {value.op}")
                left = value_expr(value.args[0], axes, refs)
                right = value_expr(value.args[1], axes, refs)
                text = f"({left} {_INFIX[value.op]} {right})"
            ctype = _arith_type(value.dtype)
            return f"({ctype})({text})"
        raise TypeError(f"unsupported region value {type(value).__name__}")

    def emit(
        stmts, lines: list[str], depth: int, axes: dict[str, str], refs: dict[str, str]
    ) -> None:
        pad = "  " * depth
        for st in stmts:
            if isinstance(st, Let):
                name = take_local(st.name)
                dtype = value_dtype(st.value)
                ctype = _arith_type(dtype)
                lines.append(
                    f"{pad}{ctype} {name} = {value_expr(st.value, axes, refs)};"
                )
                refs[st.name] = name
                continue
            if isinstance(st, For):
                if st.axis.kind == "reduction":
                    raise ValueError("reduction axis in For")
                name = take_local(st.axis.name)
                lines.append(
                    f"{pad}for (int64_t {name} = 0; "
                    f"{name} < ({dim_expr(st.axis.extent)}); ++{name}) {{"
                )
                child_axes = dict(axes)
                child_axes[st.axis.name] = name
                emit(st.body, lines, depth + 1, child_axes, refs)
                lines.append(f"{pad}}}")
                continue
            if isinstance(st, Reduce):
                red_axes = st.axis if isinstance(st.axis, tuple) else (st.axis,)
                for ax in red_axes:
                    take_local(ax.name)
                acc_c = _arith_type(st.acc_dtype)
                out_c = _arith_type(st.dtype)
                red_var = fresh("red")
                lines.append(f"{pad}{acc_c} {red_var}_acc = 0;")
                child_axes = dict(axes)
                for p, ax in enumerate(red_axes):
                    lp = "  " * (depth + p)
                    lines.append(
                        f"{lp}for (int64_t {ax.name} = 0; "
                        f"{ax.name} < ({dim_expr(ax.extent)}); ++{ax.name}) {{"
                    )
                    child_axes[ax.name] = ax.name
                inner = "  " * (depth + len(red_axes))
                of = value_expr(st.of, child_axes, refs)
                if st.kind is Op.SUM:
                    lines.append(f"{inner}{red_var}_acc += ({acc_c})({of});")
                else:
                    tmp = fresh("maxv")
                    lines.append(f"{inner}{acc_c} {tmp} = ({acc_c})({of});")
                    lines.append(
                        f"{inner}if ({tmp} > {red_var}_acc) {red_var}_acc = {tmp};"
                    )
                for p in reversed(range(len(red_axes))):
                    lp = "  " * (depth + p)
                    lines.append(f"{lp}}}")
                out_name = take_local(st.name)
                lines.append(f"{pad}{out_c} {out_name} = ({out_c}){red_var}_acc;")
                refs[st.name] = out_name
                continue
            if isinstance(st, Store):
                if st.buffer.name not in buffer_by_name:
                    raise ValueError(f"store to undeclared buffer {st.buffer.name!r}")
                ctype = buffer_c[st.buffer.name]
                buf_dtype = st.buffer.dtype
                val = value_expr(st.value, axes, refs)
                idx = index_expr(st.index, axes)
                if _is_half(buf_dtype):
                    if raw_half and isinstance(st.value, Load):
                        lines.append(f"{pad}{st.buffer.name}[{idx}] = {val};")
                        continue
                    if raw_half and isinstance(st.value, Const) and st.value.value == 0:
                        lines.append(f"{pad}{st.buffer.name}[{idx}] = (uint16_t)0;")
                        continue
                    lines.append(
                        f"{pad}{st.buffer.name}[{idx}] = "
                        f"{_store_half_expr(buf_dtype, val)};"
                    )
                    continue
                lines.append(f"{pad}{st.buffer.name}[{idx}] = ({ctype})({val});")
                continue
            if isinstance(st, Gather):
                for name in (st.out.name, st.table.name, st.indices.name):
                    if name not in buffer_names:
                        raise ValueError(f"gather buffer {name!r} is undeclared")
                idx_var = fresh("gidx")
                off_var = fresh("goff")
                out_i = index_expr(st.out_index, axes)
                idx_i = index_expr(st.indices_index, axes)
                tab_i = index_expr(st.table_index, axes)
                stride0 = dim_expr(st.table.strides[0])
                ctype = buffer_c[st.out.name]
                lines.append(f"{pad}{{")
                lines.append(
                    f"{pad}  int64_t {idx_var} = (int64_t)({st.indices.name}[{idx_i}]);"
                )
                lines.append(
                    f"{pad}  int64_t {off_var} = ((int64_t)({tab_i})) + "
                    f"{idx_var} * ((int64_t)({stride0}));"
                )
                if _is_half(st.out.dtype):
                    lines.append(
                        f"{pad}  {st.out.name}[{out_i}] = {st.table.name}[{off_var}];"
                    )
                else:
                    lines.append(
                        f"{pad}  {st.out.name}[{out_i}] = ({ctype})"
                        f"({st.table.name}[{off_var}]);"
                    )
                lines.append(f"{pad}}}")
                continue
            if isinstance(st, QMatmul):
                for label, buf in (
                    ("out", st.out),
                    ("x", st.x),
                    ("weight_q", st.weight_q),
                    ("scales", st.scales),
                    ("biases", st.biases),
                ):
                    if buf.name not in buffer_names:
                        raise ValueError(
                            f"qmatmul {label} buffer {buf.name!r} is undeclared"
                        )
                if st.bits != 4 or st.group_size not in (32, 64, 128):
                    raise UnsupportedKernel("unsupported C qmatmul metadata")
                m_expr = dim_expr(st.m)
                n_expr = str(st.n)
                k_val = st.k
                words = k_val // 8
                group = st.group_size
                x_base_expr = index_expr(st.x_index, axes)
                out_base_expr = index_expr(st.out_index, axes)
                x_stride_m = dim_expr(st.x_stride_m)
                x_offset = dim_expr(st.x_offset)
                out_stride_m = dim_expr(st.out_stride_m)
                x_base_parts = [
                    part for part in (x_base_expr, x_offset) if part not in ("0", "0.0")
                ]
                out_base_parts = [
                    part for part in (out_base_expr,) if part not in ("0", "0.0")
                ]
                lines.append(f"{pad}{{")
                lines.append(
                    f"{pad}  for (int64_t mu_qm_i = 0; mu_qm_i < ({m_expr}); ++mu_qm_i) {{"
                )
                lines.append(
                    f"{pad}    for (int64_t mu_qm_j = 0; mu_qm_j < ({n_expr}); ++mu_qm_j) {{"
                )
                lines.append(f"{pad}      float mu_qm_acc = 0.0f;")
                lines.append(
                    f"{pad}      for (int64_t mu_qm_kw = 0; mu_qm_kw < {words}; ++mu_qm_kw) {{"
                )
                lines.append(
                    f"{pad}        uint32_t mu_qm_word = {st.weight_q.name}[mu_qm_j * {words} + mu_qm_kw];"
                )
                lines.append(
                    f"{pad}        int64_t mu_qm_g = (mu_qm_kw * 8) / {group};"
                )
                s_load = _load_float_expr(
                    st.scales.name,
                    f"mu_qm_j * {k_val // group} + mu_qm_g",
                    st.scales.dtype,
                )
                b_load = _load_float_expr(
                    st.biases.name,
                    f"mu_qm_j * {k_val // group} + mu_qm_g",
                    st.biases.dtype,
                )
                lines.append(f"{pad}        float mu_qm_s = {s_load};")
                lines.append(f"{pad}        float mu_qm_b = {b_load};")
                for nibble in range(8):
                    k_expr = f"(mu_qm_kw * 8 + {nibble})"
                    x_idx_parts = x_base_parts + [
                        f"mu_qm_i * ({x_stride_m})",
                        f"{k_expr} * ({st.x_stride_k})",
                    ]
                    x_idx = " + ".join(x_idx_parts) if x_idx_parts else "0"
                    x_load = _load_float_expr(st.x.name, x_idx, st.x.dtype)
                    lines.append(
                        f"{pad}        mu_qm_acc += {x_load} * "
                        f"((float)((mu_qm_word >> {4 * nibble}) & 0xFu) * mu_qm_s + mu_qm_b);"
                    )
                lines.append(f"{pad}      }}")
                out_idx_parts = out_base_parts + [
                    "mu_qm_i * (" + out_stride_m + ")",
                    f"mu_qm_j * ({st.out_stride_n})",
                ]
                out_idx = " + ".join(out_idx_parts) if out_idx_parts else "0"
                lines.append(
                    f"{pad}      {st.out.name}[{out_idx}] = "
                    f"{_store_float_expr(st.out.dtype, 'mu_qm_acc')};"
                )
                lines.append(f"{pad}    }}")
                lines.append(f"{pad}  }}")
                lines.append(f"{pad}}}")
                continue
            if isinstance(st, Matmul):
                for label, buf, needed in (
                    ("a", st.a, st.a_expr is None),
                    ("b", st.b, st.b_expr is None),
                    ("c", st.c, True),
                ):
                    if needed and buf.name not in buffer_names:
                        raise ValueError(
                            f"matmul {label} buffer {buf.name!r} is undeclared"
                        )
                acc_c = _arith_type(st.acc_dtype)
                c_c = buffer_c[st.c.name]
                row = fresh("mm_i")
                col = fresh("mm_j")
                kdim = fresh("mm_k")
                lines.append(f"{pad}{{")
                lines.append(
                    f"{pad}  const int64_t mu_mm_abase = ({index_expr(st.a_index, axes)});"
                )
                lines.append(
                    f"{pad}  const int64_t mu_mm_bbase = ({index_expr(st.b_index, axes)});"
                )
                lines.append(
                    f"{pad}  const int64_t mu_mm_cbase = ({index_expr(st.c_index, axes)});"
                )
                lines.append(
                    f"{pad}  for (int64_t {row} = 0; {row} < ({dim_expr(st.m)}); ++{row}) {{"
                )
                lines.append(
                    f"{pad}    for (int64_t {col} = 0; {col} < ({dim_expr(st.n)}); ++{col}) {{"
                )
                acc = fresh("mm_acc")
                lines.append(f"{pad}      {acc_c} {acc} = 0;")
                lines.append(
                    f"{pad}      for (int64_t {kdim} = 0; {kdim} < ({dim_expr(st.k)}); ++{kdim}) {{"
                )
                mm_axes = dict(axes)
                mm_axes[MM_ROW_AXIS] = row
                mm_axes[MM_COL_AXIS] = col
                mm_axes[MM_K_AXIS] = kdim
                if st.a_expr is not None:
                    a_val = value_expr(st.a_expr, mm_axes, refs)
                else:
                    a_idx = (
                        f"mu_mm_abase + ({row})*({dim_expr(st.a_strides[0])})"
                        f" + ({kdim})*({dim_expr(st.a_strides[1])})"
                    )
                    if _is_half(st.a.dtype):
                        a_val = _load_half_expr(st.a.name, a_idx, st.a.dtype)
                    else:
                        a_val = f"{st.a.name}[{a_idx}]"
                if st.b_expr is not None:
                    b_val = value_expr(st.b_expr, mm_axes, refs)
                else:
                    b_idx = (
                        f"mu_mm_bbase + ({kdim})*({dim_expr(st.b_strides[0])})"
                        f" + ({col})*({dim_expr(st.b_strides[1])})"
                    )
                    if _is_half(st.b.dtype):
                        b_val = _load_half_expr(st.b.name, b_idx, st.b.dtype)
                    else:
                        b_val = f"{st.b.name}[{b_idx}]"
                lines.append(
                    f"{pad}        {acc} += ({acc_c})({a_val}) * ({acc_c})({b_val});"
                )
                lines.append(f"{pad}      }}")
                if st.epilogue is not None:
                    epi_axes = dict(axes)
                    epi_axes[MM_ROW_AXIS] = row
                    epi_axes[MM_COL_AXIS] = col
                    epi_refs = dict(refs)
                    epi_refs[MM_ACCUM] = acc
                    out_val = value_expr(st.epilogue, epi_axes, epi_refs)
                else:
                    out_val = acc
                c_idx = (
                    f"mu_mm_cbase + ({row})*({dim_expr(st.c_strides[0])})"
                    f" + ({col})*({dim_expr(st.c_strides[1])})"
                )
                if _is_half(st.c.dtype):
                    if st.accumulate:
                        prev = _load_half_expr(st.c.name, c_idx, st.c.dtype)
                        lines.append(
                            f"{pad}      {st.c.name}[{c_idx}] = "
                            f"{_store_half_expr(st.c.dtype, f'{prev} + (float)({out_val})')};"
                        )
                    else:
                        lines.append(
                            f"{pad}      {st.c.name}[{c_idx}] = "
                            f"{_store_half_expr(st.c.dtype, out_val)};"
                        )
                else:
                    op = "+=" if st.accumulate else "="
                    lines.append(
                        f"{pad}      {st.c.name}[{c_idx}] {op} ({c_c})({out_val});"
                    )
                lines.append(f"{pad}    }}")
                lines.append(f"{pad}  }}")
                lines.append(f"{pad}}}")
                continue
            raise TypeError(f"unsupported region stmt {type(st).__name__}")

    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        *_helper_lines(region),
        "",
    ]
    params = [f"{buffer_c[b.name]} *restrict {b.name}" for b in region.buffers]
    params.append("const int64_t *sym_vals")
    lines.append(f"void kernel({', '.join(params)}) {{")
    for buf in region.scratch:
        lines.append(f"  {buffer_c[buf.name]} {buf.name}[{_as_int(buf.numel)}];")
    emit(region.body, lines, 1, {}, {})
    lines.append("}")
    return "\n".join(lines) + "\n"


def _lower_region(region: Region, matmul_schedule: str) -> str:
    if region.sym_params:
        return _lower_symbolic_region(region)
    buffer_names = {b.name for b in region.buffers} | {b.name for b in region.scratch}
    buffer_by_name = {b.name: b for b in (*region.buffers, *region.scratch)}
    if any(name.startswith("mu_") for name in buffer_names):
        raise ValueError(
            "names starting with 'mu_' are reserved for lowering temporaries"
        )
    for b in region.scratch:
        if _as_int(b.numel) <= 0:
            raise UnsupportedKernel(f"scratchpad {b.name!r} needs a positive size")
    taken: set[str] = set(buffer_names)
    raw_half = region.name in _RAW_COPY_REGIONS
    cast_cache: dict[tuple[str, int, str], str] = {}
    arith_cache: dict[tuple[str, int, str], str] = {}

    def cast(dtype: Any) -> str:
        key = (dtype.kind, dtype.bits, getattr(dtype, "name", ""))
        text = cast_cache.get(key)
        if text is None:
            text = _c_type(dtype)
            cast_cache[key] = text
        return text

    def arith_cast(dtype: Any) -> str:
        key = (dtype.kind, dtype.bits, getattr(dtype, "name", ""))
        text = arith_cache.get(key)
        if text is None:
            text = _arith_type(dtype)
            arith_cache[key] = text
        return text

    buffer_c = {b.name: cast(b.dtype) for b in (*region.buffers, *region.scratch)}
    want = _thread_want()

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

    def expr(
        value: Value,
        env: dict[str, Any],
        axes: set[str],
        *,
        axis_exprs: dict[str, str] | None = None,
        ref_exprs: dict[str, str] | None = None,
    ) -> str:
        if axis_exprs is None:
            axis_exprs = {axis: axis for axis in axes}
        if isinstance(value, Const):
            return _literal(value.value, value.dtype)
        if isinstance(value, Load):
            if value.buffer.name not in buffer_names:
                raise ValueError(f"load from undeclared buffer {value.buffer.name!r}")
            idx = _index_expr_map(value.index, axis_exprs)
            if _is_half(value.buffer.dtype) and not raw_half:
                return _load_half_expr(value.buffer.name, idx, value.buffer.dtype)
            return f"{value.buffer.name}[{idx}]"
        if isinstance(value, Ref):
            if ref_exprs is not None and value.name in ref_exprs:
                return ref_exprs[value.name]
            if value.name not in env:
                raise ValueError(f"ref {value.name!r} is not in scope")
            return value.name
        if isinstance(value, Elem):
            if value.op is Op.CAST:
                arg = expr(
                    value.args[0],
                    env,
                    axes,
                    axis_exprs=axis_exprs,
                    ref_exprs=ref_exprs,
                )
                return _cast_expr(value.dtype, arg)
            if value.op in UNARY_ELEM_OPS:
                arg = expr(
                    value.args[0],
                    env,
                    axes,
                    axis_exprs=axis_exprs,
                    ref_exprs=ref_exprs,
                )
                text = f"{_FUNCS[value.op]}({arg})"
            else:
                left = expr(
                    value.args[0],
                    env,
                    axes,
                    axis_exprs=axis_exprs,
                    ref_exprs=ref_exprs,
                )
                right = expr(
                    value.args[1],
                    env,
                    axes,
                    axis_exprs=axis_exprs,
                    ref_exprs=ref_exprs,
                )
                text = f"({left} {_INFIX[value.op]} {right})"
            # Each region value has an explicit dtype; round to it like the
            # legacy per-temp C chain so nested expressions stay bit-identical.
            return f"({arith_cast(value.dtype)})({text})"
        raise TypeError(f"unsupported region value {type(value).__name__}")

    def _mm_axis_map(axes: set[str], **extra: str) -> dict[str, str]:
        mapping = {axis: axis for axis in axes}
        mapping.update(extra)
        return mapping

    def _make_load(st: Matmul, side: str, env: dict[str, Any], axes: set[str]):
        """Return a fast loader `(row, kdim)`/`(kdim, col)` for one matmul side.

        Prologue expressions are rendered once as a template with tokens for
        the operand coordinates, then substituted per generated line; direct
        operand loads use the hoisted base pointer and stride pairs.
        """
        if side == "a":
            a0, a1 = st.a_strides
            if st.a_expr is None:
                name = st.a.name
                a_dtype = st.a.dtype

                def direct_a(row: str, kdim: str) -> str:
                    idx = f"mu_mm_abase + {row}*{a0} + {kdim}*{a1}"
                    if _is_half(a_dtype):
                        return _load_half_expr(name, idx, a_dtype)
                    return f"{name}[{idx}]"

                return direct_a
            amap = {axis: axis for axis in axes}
            amap[MM_ROW_AXIS] = _ROW_TOK
            amap[MM_K_AXIS] = _K_TOK
            tmpl = expr(st.a_expr, env, axes, axis_exprs=amap)
            return lambda row, kdim: (
                "(" + tmpl.replace(_ROW_TOK, row).replace(_K_TOK, kdim) + ")"
            )
        b0, b1 = st.b_strides
        if st.b_expr is None:
            name = st.b.name
            b_dtype = st.b.dtype

            def direct_b(kdim: str, col: str) -> str:
                idx = f"mu_mm_bbase + {kdim}*{b0} + {col}*{b1}"
                if _is_half(b_dtype):
                    return _load_half_expr(name, idx, b_dtype)
                return f"{name}[{idx}]"

            return direct_b
        bmap = {axis: axis for axis in axes}
        bmap[MM_K_AXIS] = _K_TOK
        bmap[MM_COL_AXIS] = _COL_TOK
        tmpl = expr(st.b_expr, env, axes, axis_exprs=bmap)
        return lambda kdim, col: (
            "(" + tmpl.replace(_K_TOK, kdim).replace(_COL_TOK, col) + ")"
        )

    def _mm_load(
        st: Matmul,
        side: str,
        env: dict[str, Any],
        axes: set[str],
        *,
        row: str | None = None,
        kdim: str | None = None,
        col: str | None = None,
    ) -> str:
        if side == "a":
            if st.a_expr is not None:
                assert row is not None and kdim is not None
                amap = _mm_axis_map(axes, **{MM_ROW_AXIS: row, MM_K_AXIS: kdim})
                return f"({expr(st.a_expr, env, axes, axis_exprs=amap)})"
            a0, a1 = st.a_strides
            a_idx = f"mu_mm_abase + {row}*{a0} + {kdim}*{a1}"
            if _is_half(st.a.dtype):
                return _load_half_expr(st.a.name, a_idx, st.a.dtype)
            return f"{st.a.name}[{a_idx}]"
        if st.b_expr is not None:
            assert kdim is not None and col is not None
            amap = _mm_axis_map(axes, **{MM_K_AXIS: kdim, MM_COL_AXIS: col})
            return f"({expr(st.b_expr, env, axes, axis_exprs=amap)})"
        b0, b1 = st.b_strides
        b_idx = f"mu_mm_bbase + {kdim}*{b0} + {col}*{b1}"
        if _is_half(st.b.dtype):
            return _load_half_expr(st.b.name, b_idx, st.b.dtype)
        return f"{st.b.name}[{b_idx}]"

    def _mm_store_lines(
        st: Matmul,
        env: dict[str, Any],
        axes: set[str],
        c_c: str,
        acc_var: str,
        row: str,
        col: str,
        indent: str,
    ) -> list[str]:
        c0, c1 = st.c_strides
        c_idx = f"{st.c.name}[mu_mm_cbase + {row}*{c0} + {col}*{c1}]"
        if _is_half(st.c.dtype):
            if st.epilogue is not None:
                emap = _mm_axis_map(axes, **{MM_ROW_AXIS: row, MM_COL_AXIS: col})
                value = expr(
                    st.epilogue,
                    env,
                    axes,
                    axis_exprs=emap,
                    ref_exprs={MM_ACCUM: f"(({c_c})({acc_var}))"},
                )
            else:
                value = acc_var
            if st.accumulate:
                prev = _load_half_expr(
                    st.c.name, f"mu_mm_cbase + {row}*{c0} + {col}*{c1}", st.c.dtype
                )
                return [
                    f"{indent}{c_idx} = {_store_half_expr(st.c.dtype, f'{prev} + (float)({value})')};"
                ]
            return [f"{indent}{c_idx} = {_store_half_expr(st.c.dtype, value)};"]
        idx = f"{st.c.name}[mu_mm_cbase + {row}*{c0} + {col}*{c1}]"
        if st.epilogue is not None:
            # Render once per store in the generic path; the tuned emitter
            # pre-renders its epilogue template once per Matmul stage.
            emap = _mm_axis_map(axes, **{MM_ROW_AXIS: row, MM_COL_AXIS: col})
            value = expr(
                st.epilogue,
                env,
                axes,
                axis_exprs=emap,
                ref_exprs={MM_ACCUM: f"(({c_c})({acc_var}))"},
            )
            if st.accumulate:
                return [f"{indent}{idx} += ({c_c})({value});"]
            return [f"{indent}{idx} = ({c_c})({value});"]
        if st.accumulate:
            return [f"{indent}{idx} += ({c_c}){acc_var};"]
        return [f"{indent}{idx} = ({c_c}){acc_var};"]

    def emit_matmul_tiled(
        st: Matmul,
        out: list[str],
        pad: str,
        depth: int,
        axes: set[str],
        env: dict[str, Any],
        *,
        row_start: str = "0",
        row_end: str | None = None,
    ):
        for label, buf, expr_value in (
            ("a", st.a, st.a_expr),
            ("b", st.b, st.b_expr),
            ("c", st.c, None),
        ):
            if expr_value is None and buf.name not in buffer_names:
                raise ValueError(f"matmul {label} buffer {buf.name!r} is undeclared")
        a_base = _index_expr(st.a_index, axes)
        b_base = _index_expr(st.b_index, axes)
        c_base = _index_expr(st.c_index, axes)
        acc_c = arith_cast(st.acc_dtype)
        tile = _MM_CACHE_TILE
        m, n, k = st.m, st.n, st.k
        rend = str(m) if row_end is None else row_end
        load_a, load_b, store_line = _matmul_prologue_epilogue(st, env, axes)

        p0 = pad
        p1 = p0 + "  "
        p2 = p1 + "  "
        p3 = p2 + "  "
        p4 = p3 + "  "
        p5 = p4 + "  "
        p6 = p5 + "  "
        p7 = p6 + "  "
        append = out.append
        append(f"{p0}{{")
        append(f"{p1}const int64_t mu_mm_abase = ({a_base});")
        append(f"{p1}const int64_t mu_mm_bbase = ({b_base});")
        append(f"{p1}const int64_t mu_mm_cbase = ({c_base});")
        append(
            f"{p1}for (int64_t mu_mm_i0 = {row_start}; mu_mm_i0 < {rend}; "
            f"mu_mm_i0 += {tile}) {{"
        )
        append(
            f"{p2}const int64_t mu_mm_iend = (mu_mm_i0 + {tile} < {rend}) ? "
            f"(mu_mm_i0 + {tile}) : {rend};"
        )
        append(f"{p2}for (int64_t mu_mm_nc = 0; mu_mm_nc < {n}; mu_mm_nc += {tile}) {{")
        append(
            f"{p3}const int64_t mu_mm_nend = (mu_mm_nc + {tile} < {n}) ? "
            f"(mu_mm_nc + {tile}) : {n};"
        )
        append(f"{p3}{acc_c} mu_mm_tile[{tile * tile}];")
        append(
            f"{p3}for (int64_t mu_mm_t = 0; mu_mm_t < {tile * tile}; "
            f"++mu_mm_t) mu_mm_tile[mu_mm_t] = 0;"
        )
        append(f"{p3}for (int64_t mu_mm_k0 = 0; mu_mm_k0 < {k}; mu_mm_k0 += {tile}) {{")
        append(
            f"{p4}const int64_t mu_mm_kend = (mu_mm_k0 + {tile} < {k}) ? "
            f"(mu_mm_k0 + {tile}) : {k};"
        )
        append(
            f"{p4}for (int64_t mu_mm_i = mu_mm_i0; mu_mm_i < mu_mm_iend; ++mu_mm_i) {{"
        )
        append(
            f"{p5}for (int64_t mu_mm_j = mu_mm_nc; mu_mm_j < mu_mm_nend; ++mu_mm_j) {{"
        )
        append(
            f"{p6}for (int64_t mu_mm_kk = mu_mm_k0; mu_mm_kk < mu_mm_kend; "
            f"++mu_mm_kk) {{"
        )
        append(
            f"{p7}mu_mm_tile[(mu_mm_i - mu_mm_i0) * {tile} + "
            f"(mu_mm_j - mu_mm_nc)] += ({acc_c})({load_a('mu_mm_i', 'mu_mm_kk')})"
            f" * ({acc_c})({load_b('mu_mm_kk', 'mu_mm_j')});"
        )
        append(f"{p6}}}")
        append(f"{p5}}}")
        append(f"{p4}}}")
        append(f"{p3}}}")
        append(
            f"{p4}for (int64_t mu_mm_i = mu_mm_i0; mu_mm_i < mu_mm_iend; ++mu_mm_i) {{"
        )
        append(
            f"{p5}for (int64_t mu_mm_j = mu_mm_nc; mu_mm_j < mu_mm_nend; ++mu_mm_j) {{"
        )
        append(
            f"{p6}{acc_c} mu_mm_acc = mu_mm_tile[(mu_mm_i - mu_mm_i0) * "
            f"{tile} + (mu_mm_j - mu_mm_nc)];"
        )
        append(store_line(p6, "mu_mm_acc", "mu_mm_i", "mu_mm_j"))
        append(f"{p5}}}")
        append(f"{p4}}}")
        append(f"{p2}}}")
        append(f"{p1}}}")
        append(f"{p0}}}")

    def _matmul_prologue_epilogue(st: Matmul, env: dict[str, Any], axes: set[str]):
        """Shared per-stage operand/epilogue scaffolding for tuned schedules."""
        load_a = _make_load(st, "a", env, axes)
        load_b = _make_load(st, "b", env, axes)
        epi_tmpl = None
        if st.epilogue is not None:
            emap = {axis: axis for axis in axes}
            emap[MM_ROW_AXIS] = _ROW_TOK
            emap[MM_COL_AXIS] = _COL_TOK
            epi_tmpl = expr(
                st.epilogue,
                env,
                axes,
                axis_exprs=emap,
                ref_exprs={MM_ACCUM: _ACC_TOK},
            )
        c_c = arith_cast(st.c.dtype)
        c0, c1 = st.c_strides
        c_name = st.c.name

        def store_line(indent: str, acc_var: str, row: str, col: str) -> str:
            idx = f"{c_name}[mu_mm_cbase + {row}*{c0} + {col}*{c1}]"
            if epi_tmpl is not None:
                value = (
                    epi_tmpl.replace(_ROW_TOK, row)
                    .replace(_COL_TOK, col)
                    .replace(_ACC_TOK, f"(({c_c})({acc_var}))")
                )
            else:
                value = acc_var
            if _is_half(st.c.dtype):
                if st.accumulate:
                    prev = _load_half_expr(
                        c_name,
                        f"mu_mm_cbase + {row}*{c0} + {col}*{c1}",
                        st.c.dtype,
                    )
                    return (
                        f"{indent}{idx} = "
                        f"{_store_half_expr(st.c.dtype, f'{prev} + (float)({value})')};"
                    )
                return f"{indent}{idx} = {_store_half_expr(st.c.dtype, value)};"
            if epi_tmpl is not None:
                if st.accumulate:
                    return f"{indent}{idx} += ({c_c})({value});"
                return f"{indent}{idx} = ({c_c})({value});"
            if st.accumulate:
                return f"{indent}{idx} += ({c_c}){value};"
            return f"{indent}{idx} = ({c_c}){value};"

        return load_a, load_b, store_line

    def emit_matmul_micro(
        st: Matmul,
        out: list[str],
        pad: str,
        depth: int,
        axes: set[str],
        env: dict[str, Any],
        *,
        row_start: str = "0",
        row_end: str | None = None,
    ):
        for label, buf, expr_value in (
            ("a", st.a, st.a_expr),
            ("b", st.b, st.b_expr),
            ("c", st.c, None),
        ):
            if expr_value is None and buf.name not in buffer_names:
                raise ValueError(f"matmul {label} buffer {buf.name!r} is undeclared")
        a_base = _index_expr(st.a_index, axes)
        b_base = _index_expr(st.b_index, axes)
        c_base = _index_expr(st.c_index, axes)
        acc_c = arith_cast(st.acc_dtype)
        mt = _MM_CACHE_TILE
        rt = _MM_REGISTER_TILE
        assert rt == 4
        m, n, k = st.m, st.n, st.k
        rend = str(m) if row_end is None else row_end
        load_a, load_b, store_line = _matmul_prologue_epilogue(st, env, axes)

        p1 = pad + "  "
        p2 = p1 + "  "
        p3 = p2 + "  "
        p4 = p3 + "  "
        p5 = p4 + "  "
        p6 = p5 + "  "
        d1, d2, d3, d4, d5, d6 = p1, p2, p3, p4, p5, p6
        append = out.append
        append(f"{pad}{{")
        append(f"{d1}const int64_t mu_mm_abase = ({a_base});")
        append(f"{d1}const int64_t mu_mm_bbase = ({b_base});")
        append(f"{d1}const int64_t mu_mm_cbase = ({c_base});")
        append(f"{d1}for (int64_t mu_mm_nc = 0; mu_mm_nc < {n}; mu_mm_nc += {mt}) {{")
        append(
            f"{d2}const int64_t mu_mm_nend = (mu_mm_nc + {mt} < {n}) ? "
            f"(mu_mm_nc + {mt}) : {n};"
        )
        omit_col_tail = n % rt == 0
        omit_row_tail = row_end is None and m % rt == 0
        if not omit_col_tail:
            append(
                f"{d2}const int64_t mu_mm_jt_start = "
                f"mu_mm_nend - ((mu_mm_nend - mu_mm_nc) % {rt});"
            )
        append(
            f"{d2}for (int64_t mu_mm_mc = {row_start}; mu_mm_mc < {rend}; "
            f"mu_mm_mc += {mt}) {{"
        )
        append(
            f"{d3}const int64_t mu_mm_mend = (mu_mm_mc + {mt} < {rend}) ? "
            f"(mu_mm_mc + {mt}) : {rend};"
        )
        append(
            f"{d3}const int64_t mu_mm_ib_end = "
            f"mu_mm_mend - ((mu_mm_mend - mu_mm_mc) % {rt});"
        )
        append(
            f"{d3}for (int64_t mu_mm_jb = mu_mm_nc; "
            f"mu_mm_jb + {rt} <= mu_mm_nend; mu_mm_jb += {rt}) {{"
        )
        append(
            f"{d4}for (int64_t mu_mm_ib = mu_mm_mc; "
            f"mu_mm_ib < mu_mm_ib_end; mu_mm_ib += {rt}) {{"
        )
        out.extend(
            f"{d5}{acc_c} mu_mm_acc{r}{col} = 0;"
            for r in range(rt)
            for col in range(rt)
        )
        append(f"{d5}for (int64_t mu_mm_k = 0; mu_mm_k < {k}; ++mu_mm_k) {{")
        for r in range(rt):
            row = "mu_mm_ib" if r == 0 else f"(mu_mm_ib + {r})"
            append(f"{d6}{acc_c} mu_mm_a{r} = ({acc_c})({load_a(row, 'mu_mm_k')});")
        for col in range(rt):
            jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
            append(f"{d6}{acc_c} mu_mm_b{col} = ({acc_c})({load_b('mu_mm_k', jcol)});")
        out.extend(
            f"{d6}mu_mm_acc{r}{col} += mu_mm_a{r} * mu_mm_b{col};"
            for r in range(rt)
            for col in range(rt)
        )
        append(f"{d5}}}")
        for r in range(rt):
            row = "mu_mm_ib" if r == 0 else f"(mu_mm_ib + {r})"
            for col in range(rt):
                jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
                append(store_line(d5, f"mu_mm_acc{r}{col}", row, jcol))
        append(f"{d4}}}")
        if not omit_row_tail:
            append(
                f"{d4}for (int64_t mu_mm_it = mu_mm_ib_end; "
                f"mu_mm_it < mu_mm_mend; ++mu_mm_it) {{"
            )
            for col in range(rt):
                append(f"{d5}{acc_c} mu_mm_at{col} = 0;")
            append(f"{d5}for (int64_t mu_mm_kt = 0; mu_mm_kt < {k}; ++mu_mm_kt) {{")
            append(
                f"{d6}{acc_c} mu_mm_av = ({acc_c})({load_a('mu_mm_it', 'mu_mm_kt')});"
            )
            for col in range(rt):
                jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
                append(
                    f"{d6}mu_mm_at{col} += mu_mm_av * ({acc_c})"
                    f"({load_b('mu_mm_kt', jcol)});"
                )
            append(f"{d5}}}")
            for col in range(rt):
                jcol = "mu_mm_jb" if col == 0 else f"(mu_mm_jb + {col})"
                append(store_line(d5, f"mu_mm_at{col}", "mu_mm_it", jcol))
            append(f"{d4}}}")
        append(f"{d3}}}")
        if not omit_col_tail:
            append(
                f"{d3}for (int64_t mu_mm_jt = mu_mm_jt_start; "
                f"mu_mm_jt < mu_mm_nend; ++mu_mm_jt) {{"
            )
            append(
                f"{d4}for (int64_t mu_mm_ir = mu_mm_mc; "
                f"mu_mm_ir < mu_mm_mend; ++mu_mm_ir) {{"
            )
            append(f"{d5}{acc_c} mu_mm_acc = 0;")
            append(f"{d5}for (int64_t mu_mm_kc = 0; mu_mm_kc < {k}; ++mu_mm_kc) {{")
            append(
                f"{d6}{acc_c} mu_mm_avt = ({acc_c})({load_a('mu_mm_ir', 'mu_mm_kc')});"
            )
            append(
                f"{d6}mu_mm_acc += mu_mm_avt * ({acc_c})"
                f"({load_b('mu_mm_kc', 'mu_mm_jt')});"
            )
            append(f"{d5}}}")
            append(store_line(d5, "mu_mm_acc", "mu_mm_ir", "mu_mm_jt"))
            append(f"{d4}}}")
            append(f"{d3}}}")
        append(f"{d2}}}")
        append(f"{d1}}}")
        append(f"{pad}}}")

    def emit_matmul_tuned(
        st: Matmul,
        out: list[str],
        pad: str,
        depth: int,
        axes: set[str],
        env: dict[str, Any],
        *,
        row_start: str = "0",
        row_end: str | None = None,
    ):
        # C-local schedule choice, measured on the named workloads: the
        # tile-buffer schedule matches/beats the legacy composed matmul
        # emitter on global operands, while the 4x4 register tile is needed
        # for scratchpad-tiled fused stages (attention forward/backward).
        if (
            st.a.space == "scratchpad"
            or st.b.space == "scratchpad"
            or st.c.space == "scratchpad"
        ):
            emit_matmul_micro(
                st, out, pad, depth, axes, env, row_start=row_start, row_end=row_end
            )
        else:
            emit_matmul_tiled(
                st, out, pad, depth, axes, env, row_start=row_start, row_end=row_end
            )

    def emit_matmul_generic_general(
        st: Matmul,
        out: list[str],
        pad: str,
        depth: int,
        axes: set[str],
        env: dict[str, Any],
    ):
        for label, buf, expr_value in (
            ("a", st.a, st.a_expr),
            ("b", st.b, st.b_expr),
            ("c", st.c, None),
        ):
            if expr_value is None and buf.name not in buffer_names:
                raise ValueError(f"matmul {label} buffer {buf.name!r} is undeclared")
        a_base = _index_expr(st.a_index, axes)
        b_base = _index_expr(st.b_index, axes)
        c_base = _index_expr(st.c_index, axes)
        acc_c = arith_cast(st.acc_dtype)
        c_c = arith_cast(st.c.dtype)
        c0, c1 = st.c_strides
        m, n, k = st.m, st.n, st.k
        d1 = pad + "  "
        d2 = pad + "    "
        d3 = pad + "      "
        d4 = pad + "        "
        out.append(f"{pad}{{")
        out.append(f"{d1}const int64_t mu_mm_abase = ({a_base});")
        out.append(f"{d1}const int64_t mu_mm_bbase = ({b_base});")
        out.append(f"{d1}const int64_t mu_mm_cbase = ({c_base});")
        out.append(f"{d1}for (int64_t mu_mm_i = 0; mu_mm_i < {m}; ++mu_mm_i) {{")
        out.append(
            f"{d2}for (int64_t mu_mm_jb = 0; mu_mm_jb + 4 <= {n}; mu_mm_jb += 4) {{"
        )
        for lane in range(4):
            out.append(f"{d3}{acc_c} mu_mm_acc{lane} = 0;")
        out.append(f"{d3}for (int64_t mu_mm_k = 0; mu_mm_k < {k}; ++mu_mm_k) {{")
        out.append(
            f"{d4}{acc_c} mu_mm_av = ({acc_c})"
            f"({_mm_load(st, 'a', env, axes, row='mu_mm_i', kdim='mu_mm_k')});"
        )
        for lane in range(4):
            out.append(
                f"{d4}mu_mm_acc{lane} += mu_mm_av * ({acc_c})"
                f"({_mm_load(st, 'b', env, axes, kdim='mu_mm_k', col=f'(mu_mm_jb + {lane})')});"
            )
        out.append(f"{d3}}}")
        for lane in range(4):
            out.extend(
                _mm_store_lines(
                    st,
                    env,
                    axes,
                    c_c,
                    f"mu_mm_acc{lane}",
                    "mu_mm_i",
                    f"(mu_mm_jb + {lane})",
                    d3,
                )
            )
        out.append(f"{d2}}}")
        tail_start = n - n % 4
        out.append(
            f"{d2}for (int64_t mu_mm_j = {tail_start}; mu_mm_j < {n}; ++mu_mm_j) {{"
        )
        out.append(f"{d3}{acc_c} mu_mm_acc = 0;")
        out.append(f"{d3}for (int64_t mu_mm_k = 0; mu_mm_k < {k}; ++mu_mm_k) {{")
        out.append(
            f"{d4}mu_mm_acc += ({acc_c})"
            f"({_mm_load(st, 'a', env, axes, row='mu_mm_i', kdim='mu_mm_k')}) * "
            f"({acc_c})({_mm_load(st, 'b', env, axes, kdim='mu_mm_k', col='mu_mm_j')});"
        )
        out.append(f"{d3}}}")
        out.extend(
            _mm_store_lines(
                st,
                env,
                axes,
                c_c,
                "mu_mm_acc",
                "mu_mm_i",
                "mu_mm_j",
                d3,
            )
        )
        out.append(f"{d2}}}")
        out.append(f"{d1}}}")
        out.append(f"{pad}}}")

    def emit(
        out: list[str],
        stmts,
        depth: int,
        env: dict[str, Any],
        axes: set[str],
        axis_exprs: dict[str, str] | None = None,
    ):
        pad = "  " * depth
        if axis_exprs is None:
            axis_exprs = {axis: axis for axis in axes}
        for st in stmts:
            if isinstance(st, Let):
                take(st.name, "let")
                dtype = dtype_of(st.value, env)
                out.append(
                    f"{pad}{arith_cast(dtype)} {st.name} = "
                    f"{expr(st.value, env, axes, axis_exprs=axis_exprs)};"
                )
                env[st.name] = dtype
            elif isinstance(st, For):
                take(st.axis.name, "axis")
                out.append(
                    f"{pad}for (int64_t {st.axis.name} = 0; "
                    f"{st.axis.name} < {st.axis.extent}; ++{st.axis.name}) {{"
                )
                child_axes = axes | {st.axis.name}
                child_exprs = dict(axis_exprs)
                child_exprs[st.axis.name] = st.axis.name
                emit(out, st.body, depth + 1, dict(env), child_axes, child_exprs)
                out.append(f"{pad}}}")
            elif isinstance(st, Reduce):
                take(st.name, "reduce")
                red_axes = st.axis if isinstance(st.axis, tuple) else (st.axis,)
                for ax in red_axes:
                    take(ax.name, "axis")
                acc_c = arith_cast(st.acc_dtype)
                out_c = arith_cast(st.dtype)
                red_exprs = dict(axis_exprs)
                for ax in red_axes:
                    red_exprs[ax.name] = ax.name
                if st.kind is Op.SUM:
                    init = "0"
                else:
                    try:
                        init = _MINIMUM[(st.dtype.kind, st.dtype.bits)]
                    except KeyError:
                        raise UnsupportedKernel(
                            f"max has no minimum for dtype {st.dtype}"
                        ) from None
                inner = "  " * (depth + len(red_axes))
                inner_scope = axes | {ax.name for ax in red_axes}
                of = expr(st.of, env, inner_scope, axis_exprs=red_exprs)
                out.append(f"{pad}{acc_c} {st.name}_acc = {init};")
                for pos, ax in enumerate(red_axes):
                    lp = "  " * (depth + pos)
                    out.append(
                        f"{lp}for (int64_t {ax.name} = 0; "
                        f"{ax.name} < {ax.extent}; ++{ax.name}) {{"
                    )
                if st.kind is Op.SUM:
                    out.append(f"{inner}{st.name}_acc += ({acc_c})({of});")
                else:
                    out.append(f"{inner}{acc_c} {st.name}_v = ({acc_c})({of});")
                    out.append(
                        f"{inner}if ({st.name}_v > {st.name}_acc) "
                        f"{st.name}_acc = {st.name}_v;"
                    )
                for pos in reversed(range(len(red_axes))):
                    lp = "  " * (depth + pos)
                    out.append(f"{lp}}}")
                out.append(f"{pad}{out_c} {st.name} = ({out_c}){st.name}_acc;")
                env[st.name] = st.dtype
            elif isinstance(st, Store):
                if st.buffer.name not in buffer_by_name:
                    raise ValueError(f"store to undeclared buffer {st.buffer.name!r}")
                c_type = buffer_c[st.buffer.name]
                buf_dtype = st.buffer.dtype
                value = expr(st.value, env, axes, axis_exprs=axis_exprs)
                idx = _index_expr(st.index, axes)
                if _is_half(buf_dtype):
                    if raw_half and isinstance(st.value, Load):
                        out.append(f"{pad}{st.buffer.name}[{idx}] = {value};")
                        continue
                    if raw_half and isinstance(st.value, Const) and st.value.value == 0:
                        out.append(f"{pad}{st.buffer.name}[{idx}] = (uint16_t)0;")
                        continue
                    out.append(
                        f"{pad}{st.buffer.name}[{idx}] = "
                        f"{_store_half_expr(buf_dtype, value)};"
                    )
                    continue
                out.append(f"{pad}{st.buffer.name}[{idx}] = ({c_type})({value});")
            elif isinstance(st, Gather):
                for name in (st.out.name, st.table.name, st.indices.name):
                    if name not in buffer_names:
                        raise ValueError(f"gather buffer {name!r} is undeclared")
                out_i = _index_expr_map(st.out_index, axis_exprs)
                idx_i = _index_expr_map(st.indices_index, axis_exprs)
                tab_i = _index_expr_map(st.table_index, axis_exprs)
                stride0 = st.table.strides[0]
                out.append(f"{pad}{{")
                out.append(
                    f"{pad}  int64_t mu_gather_idx = (int64_t)"
                    f"({st.indices.name}[{idx_i}]);"
                )
                out.append(
                    f"{pad}  int64_t mu_gather_off = ((int64_t)({tab_i})) + "
                    f"mu_gather_idx * (int64_t)({stride0});"
                )
                if _is_half(st.out.dtype):
                    out.append(
                        f"{pad}  {st.out.name}[{out_i}] = "
                        f"{st.table.name}[mu_gather_off];"
                    )
                else:
                    out.append(
                        f"{pad}  {st.out.name}[{out_i}] = ({cast(st.out.dtype)})"
                        f"({st.table.name}[mu_gather_off]);"
                    )
                out.append(f"{pad}}}")
            elif isinstance(st, QMatmul):
                for label, buf in (
                    ("out", st.out),
                    ("x", st.x),
                    ("weight_q", st.weight_q),
                    ("scales", st.scales),
                    ("biases", st.biases),
                ):
                    if buf.name not in buffer_names:
                        raise ValueError(
                            f"qmatmul {label} buffer {buf.name!r} is undeclared"
                        )
                if st.bits != 4 or st.group_size not in (32, 64, 128):
                    raise UnsupportedKernel("unsupported C qmatmul metadata")
                m_val = _as_int(st.m)
                n_val = st.n
                k_val = st.k
                words = k_val // 8
                group = st.group_size
                x_base_expr = _index_expr(st.x_index, axes)
                out_base_expr = _index_expr(st.out_index, axes)
                x_stride_m = _as_int(st.x_stride_m)
                x_offset = _as_int(st.x_offset)
                out_stride_m = _as_int(st.out_stride_m)
                x_base_parts = [
                    part
                    for part in (x_base_expr, str(x_offset))
                    if part not in ("0", "0.0")
                ]
                out_base_parts = [
                    part for part in (out_base_expr,) if part not in ("0", "0.0")
                ]
                out.append(f"{pad}{{")
                out.append(
                    f"{pad}  for (int64_t mu_qm_i = 0; mu_qm_i < {m_val}; ++mu_qm_i) {{"
                )
                out.append(
                    f"{pad}    for (int64_t mu_qm_j = 0; mu_qm_j < {n_val}; ++mu_qm_j) {{"
                )
                out.append(f"{pad}      float mu_qm_acc = 0.0f;")
                out.append(
                    f"{pad}      for (int64_t mu_qm_kw = 0; mu_qm_kw < {words}; ++mu_qm_kw) {{"
                )
                out.append(
                    f"{pad}        uint32_t mu_qm_word = {st.weight_q.name}[mu_qm_j * {words} + mu_qm_kw];"
                )
                out.append(f"{pad}        int64_t mu_qm_g = (mu_qm_kw * 8) / {group};")
                s_load = _load_float_expr(
                    st.scales.name,
                    f"mu_qm_j * {k_val // group} + mu_qm_g",
                    st.scales.dtype,
                )
                b_load = _load_float_expr(
                    st.biases.name,
                    f"mu_qm_j * {k_val // group} + mu_qm_g",
                    st.biases.dtype,
                )
                out.append(f"{pad}        float mu_qm_s = {s_load};")
                out.append(f"{pad}        float mu_qm_b = {b_load};")
                for nibble in range(8):
                    k_expr = f"(mu_qm_kw * 8 + {nibble})"
                    x_idx_parts = x_base_parts + [
                        f"mu_qm_i * ({x_stride_m})",
                        f"{k_expr} * ({st.x_stride_k})",
                    ]
                    x_idx = " + ".join(x_idx_parts) if x_idx_parts else "0"
                    x_load = _load_float_expr(st.x.name, x_idx, st.x.dtype)
                    out.append(
                        f"{pad}        mu_qm_acc += {x_load} * "
                        f"((float)((mu_qm_word >> {4 * nibble}) & 0xFu) * mu_qm_s + mu_qm_b);"
                    )
                out.append(f"{pad}      }}")
                out_idx_parts = out_base_parts + [
                    f"mu_qm_i * ({out_stride_m})",
                    f"mu_qm_j * ({st.out_stride_n})",
                ]
                out_idx = " + ".join(out_idx_parts) if out_idx_parts else "0"
                out.append(
                    f"{pad}      {st.out.name}[{out_idx}] = "
                    f"{_store_float_expr(st.out.dtype, 'mu_qm_acc')};"
                )
                out.append(f"{pad}    }}")
                out.append(f"{pad}  }}")
                out.append(f"{pad}}}")
            elif isinstance(st, Matmul):
                if matmul_schedule != "generic":
                    emit_matmul_tuned(st, out, pad, depth, axes, env)
                    continue
                if (
                    st.a_expr is not None
                    or st.b_expr is not None
                    or st.epilogue is not None
                    or not st.accumulate
                ):
                    emit_matmul_generic_general(st, out, pad, depth, axes, env)
                    continue
                for label, buf in (("a", st.a), ("b", st.b), ("c", st.c)):
                    if buf.name not in buffer_names:
                        raise ValueError(
                            f"matmul {label} buffer {buf.name!r} is undeclared"
                        )
                a_base = _index_expr(st.a_index, axes)
                b_base = _index_expr(st.b_index, axes)
                c_base = _index_expr(st.c_index, axes)
                acc_c = arith_cast(st.acc_dtype)
                c_c = arith_cast(st.c.dtype)
                a0, a1 = st.a_strides
                b0, b1 = st.b_strides
                c0, c1 = st.c_strides
                inner = "  " * (depth + 1)
                inner2 = "  " * (depth + 2)
                inner3 = "  " * (depth + 3)
                out.append(f"{pad}{{")
                out.append(f"{pad}  const int64_t mu_mm_abase = ({a_base});")
                out.append(f"{pad}  const int64_t mu_mm_bbase = ({b_base});")
                out.append(f"{pad}  const int64_t mu_mm_cbase = ({c_base});")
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
                a_idx = f"mu_mm_abase + mu_mm_i*{a0} + mu_mm_k*{a1}"
                if _is_half(st.a.dtype):
                    a_expr = _load_half_expr(st.a.name, a_idx, st.a.dtype)
                else:
                    a_expr = f"{st.a.name}[{a_idx}]"
                out.append(f"{inner3}{acc_c} mu_mm_av = ({acc_c})({a_expr});")
                for lane in range(4):
                    b_idx = f"mu_mm_bbase + mu_mm_k*{b0} + (mu_mm_jb + {lane})*{b1}"
                    if _is_half(st.b.dtype):
                        b_expr = _load_half_expr(st.b.name, b_idx, st.b.dtype)
                    else:
                        b_expr = f"{st.b.name}[{b_idx}]"
                    out.append(
                        f"{inner3}mu_mm_acc{lane} += mu_mm_av * ({acc_c})({b_expr});"
                    )
                out.append(f"{inner2}}}")
                if _is_half(st.c.dtype):
                    for lane in range(4):
                        c_idx = f"mu_mm_cbase + mu_mm_i*{c0} + (mu_mm_jb + {lane})*{c1}"
                        out.append(
                            f"{inner2}{st.c.name}[{c_idx}] = "
                            f"{_store_half_expr(st.c.dtype, f'mu_mm_acc{lane}')};"
                        )
                else:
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
                a_idx2 = f"mu_mm_abase + mu_mm_i*{a0} + mu_mm_k*{a1}"
                b_idx2 = f"mu_mm_bbase + mu_mm_k*{b0} + mu_mm_j*{b1}"
                a_expr2 = (
                    _load_half_expr(st.a.name, a_idx2, st.a.dtype)
                    if _is_half(st.a.dtype)
                    else f"{st.a.name}[{a_idx2}]"
                )
                b_expr2 = (
                    _load_half_expr(st.b.name, b_idx2, st.b.dtype)
                    if _is_half(st.b.dtype)
                    else f"{st.b.name}[{b_idx2}]"
                )
                out.append(
                    f"{inner3}mu_mm_acc += ({acc_c})({a_expr2}) * ({acc_c})({b_expr2});"
                )
                out.append(f"{inner2}}}")
                if _is_half(st.c.dtype):
                    c_idx2 = f"mu_mm_cbase + mu_mm_i*{c0} + mu_mm_j*{c1}"
                    out.append(
                        f"{inner2}{st.c.name}[{c_idx2}] = "
                        f"{_store_half_expr(st.c.dtype, 'mu_mm_acc')};"
                    )
                else:
                    c_expr2 = f"{st.c.name}[mu_mm_cbase + mu_mm_i*{c0} + mu_mm_j*{c1}]"
                    out.append(f"{inner2}{c_expr2} += ({c_c})mu_mm_acc;")
                out.append(f"{inner}}}")
                out.append(f"{pad}}}")
                out.append(f"{pad}}}")
            else:
                raise TypeError(f"unsupported region statement {type(st).__name__}")

    def scratch_decls(indent: str) -> list[str]:
        return [f"{indent}{cast(b.dtype)} {b.name}[{b.numel}];" for b in region.scratch]

    def _leading_axes(stmts):
        axes_found: list[Axis] = []
        cur = stmts
        while len(cur) == 1 and isinstance(cur[0], For):
            axes_found.append(cur[0].axis)
            cur = cur[0].body
        return axes_found, cur

    def _prod(values) -> int:
        out_v = 1
        for v in values:
            out_v *= _as_int(v)
        return out_v

    def _decode_lines(axis_list: list[Axis], rvar: str, indent: str) -> list[str]:
        if not axis_list:
            return []
        res = [f"{indent}int64_t mu_rem = {rvar};"]
        for pos in reversed(range(len(axis_list))):
            ax = axis_list[pos]
            if pos == 0:
                res.append(f"{indent}int64_t {ax.name} = mu_rem;")
            else:
                res.append(f"{indent}int64_t {ax.name} = mu_rem % {ax.extent};")
                res.append(f"{indent}mu_rem /= {ax.extent};")
        return res

    def _emit_flat_threaded(region: Region, nthreads: int, total: int, worker_body):
        ctx_name = f"mu_rt_ctx_{_SUF_TOK}"
        worker_name = f"mu_rt_worker_{_SUF_TOK}"
        res = [
            "#include <stdint.h>",
            "#include <math.h>",
            *_helper_lines(region),
            "#include <dispatch/dispatch.h>",
            "",
            "typedef struct {",
        ]
        for b in region.buffers:
            res.append(f"  {buffer_c[b.name]} *{b.name};")
        res.append("  int64_t total;")
        res.append("  int64_t chunk;")
        res.append(f"}} {ctx_name};")
        res.append("")
        res.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
        res.append(f"  {ctx_name} *mu_ctx = ({ctx_name} *)p;")
        res.append("  int64_t mu_r0 = (int64_t)mu_t * mu_ctx->chunk;")
        res.append("  int64_t mu_r1 = mu_r0 + mu_ctx->chunk;")
        res.append("  if (mu_r1 > mu_ctx->total) mu_r1 = mu_ctx->total;")
        res.append("  if (mu_r0 >= mu_r1) return;")
        for b in region.buffers:
            res.append(f"  {buffer_c[b.name]} *restrict {b.name} = mu_ctx->{b.name};")
        for line in worker_body:
            res.append(line)
        res.append("}")
        res.append("")
        res.append(f"void kernel({params}) {{")
        res.append(f"  {ctx_name} mu_ctx;")
        for b in region.buffers:
            res.append(f"  mu_ctx.{b.name} = {b.name};")
        res.append(f"  mu_ctx.total = {total};")
        res.append(f"  mu_ctx.chunk = (mu_ctx.total + {nthreads} - 1) / {nthreads};")
        res.append(
            f"  dispatch_apply_f({nthreads}, dispatch_get_global_queue(0, 0), &mu_ctx, {worker_name});"
        )
        res.append("}")
        text = "\n".join(res)
        suffix = _suffix(f"flat|{nthreads}", text)
        return text.replace(_SUF_TOK, suffix) + "\n"

    def _try_flat_threaded(region: Region):
        if want <= 1 or region.name not in (
            "elementwise",
            "elementwise_multi",
            "reduction",
        ):
            return None
        if region.scratch:
            return None
        prefix_axes, leaf = _leading_axes(region.body)
        lets = sum(1 for st in leaf if isinstance(st, Let))
        if region.name in ("elementwise", "elementwise_multi"):
            if len(prefix_axes) == 0:
                return None
            all_axes = prefix_axes
            extents = [_as_int(a.extent) for a in all_axes]
            total = _prod(extents)
            if len(all_axes) == 1:
                rows = _as_int(all_axes[0].extent)
                work = total * max(1, lets)
                nthreads = _flat_region_threads(work, rows, want)
                if nthreads <= 1:
                    return None
                for ax in all_axes:
                    take(ax.name, "axis")
                body: list[str] = []
                body.append("  for (int64_t mu_r = mu_r0; mu_r < mu_r1; ++mu_r) {")
                body.append(f"    int64_t {all_axes[0].name} = mu_r;")
                env_leaf: dict[str, Any] = {}
                emit(body, leaf, 2, env_leaf, {all_axes[0].name})
                body.append("  }")
                return _emit_flat_threaded(region, nthreads, rows, body)
            outer = all_axes[:-1]
            inner = all_axes[-1]
            rows = _prod([_as_int(a.extent) for a in outer])
            work = total * max(1, lets)
            nthreads = _flat_region_threads(work, rows, want)
            if nthreads <= 1:
                return None
            for ax in all_axes:
                take(ax.name, "axis")
            body = []
            body.append("  for (int64_t mu_r = mu_r0; mu_r < mu_r1; ++mu_r) {")
            body.extend(_decode_lines(outer, "mu_r", "    "))
            body.append(
                f"    for (int64_t {inner.name} = 0; {inner.name} < {inner.extent}; ++{inner.name}) {{"
            )
            env_leaf = {}
            emit(body, leaf, 3, env_leaf, {ax.name for ax in all_axes})
            body.append("    }")
            body.append("  }")
            return _emit_flat_threaded(region, nthreads, rows, body)
        # reduction: prefix axes are kept output cells; flatten all into rows.
        if not prefix_axes:
            return None
        rows = _prod([_as_int(a.extent) for a in prefix_axes])
        red_extent = 1

        def scan_reduce(stmts):
            nonlocal red_extent
            for st in stmts:
                if isinstance(st, Reduce):
                    axes_r = st.axis if isinstance(st.axis, tuple) else (st.axis,)
                    for ax in axes_r:
                        red_extent *= _as_int(ax.extent)
                elif isinstance(st, For):
                    scan_reduce(st.body)

        scan_reduce(leaf)
        total = rows * red_extent
        work = total * max(1, lets + 1)
        nthreads = _flat_region_threads(work, rows, want)
        if nthreads <= 1:
            return None
        for ax in prefix_axes:
            take(ax.name, "axis")
        body = []
        body.append("  for (int64_t mu_r = mu_r0; mu_r < mu_r1; ++mu_r) {")
        body.extend(_decode_lines(prefix_axes, "mu_r", "    "))
        env_leaf = {}
        emit(body, leaf, 2, env_leaf, {ax.name for ax in prefix_axes})
        body.append("  }")
        return _emit_flat_threaded(region, nthreads, rows, body)

    def _try_matmul_threaded(region: Region):
        if want <= 1 or matmul_schedule != "tuned" or region.scratch:
            return None
        unit_axes: list[Axis] = []
        stmts = region.body
        while (
            len(stmts) == 1 and isinstance(stmts[0], For) and stmts[0].axis.extent == 1
        ):
            unit_axes.append(stmts[0].axis)
            stmts = stmts[0].body
        if len(stmts) != 1 or not isinstance(stmts[0], Matmul):
            return None
        st = stmts[0]
        nthreads = _matmul_region_threads(st, want)
        if nthreads <= 1:
            return None
        ctx_name = f"mu_mt_ctx_{_SUF_TOK}"
        worker_name = f"mu_mt_worker_{_SUF_TOK}"
        worker_body: list[str] = [f"  int64_t {axis.name} = 0;" for axis in unit_axes]
        emit_matmul_tuned(
            st,
            worker_body,
            "  ",
            1,
            {axis.name for axis in unit_axes},
            {},
            row_start="mu_r0",
            row_end="mu_r1",
        )
        res = [
            "#include <stdint.h>",
            "#include <math.h>",
            *_helper_lines(region),
            "#include <dispatch/dispatch.h>",
            "",
            "typedef struct {",
        ]
        for b in region.buffers:
            res.append(f"  {buffer_c[b.name]} *{b.name};")
        res.append("  int64_t total;")
        res.append("  int64_t chunk;")
        res.append(f"}} {ctx_name};")
        res.append("")
        res.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
        res.append(f"  {ctx_name} *mu_ctx = ({ctx_name} *)p;")
        res.append("  int64_t mu_r0 = (int64_t)mu_t * mu_ctx->chunk;")
        res.append("  int64_t mu_r1 = mu_r0 + mu_ctx->chunk;")
        res.append("  if (mu_r1 > mu_ctx->total) mu_r1 = mu_ctx->total;")
        res.append("  if (mu_r0 >= mu_r1) return;")
        for b in region.buffers:
            res.append(f"  {buffer_c[b.name]} *restrict {b.name} = mu_ctx->{b.name};")
        res.extend(worker_body)
        res.append("}")
        res.append("")
        res.append(f"void kernel({params}) {{")
        res.append(f"  {ctx_name} mu_ctx;")
        for b in region.buffers:
            res.append(f"  mu_ctx.{b.name} = {b.name};")
        res.append(f"  mu_ctx.total = {st.m};")
        res.append(f"  mu_ctx.chunk = (mu_ctx.total + {nthreads} - 1) / {nthreads};")
        res.append(
            f"  dispatch_apply_f({nthreads}, dispatch_get_global_queue(0, 0), &mu_ctx, {worker_name});"
        )
        res.append("}")
        text = "\n".join(res)
        suffix = _suffix(f"mmt|{nthreads}", text)
        return text.replace(_SUF_TOK, suffix) + "\n"

    lines = ["#include <stdint.h>", "#include <math.h>", *_helper_lines(region), ""]
    params = ", ".join(
        [f"{buffer_c[b.name]} *restrict {b.name}" for b in region.buffers]
    )
    parallel_axes: list[Axis] = []
    thread_body = None
    total_tasks = 1
    if (
        _IS_DARWIN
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
            total_tasks *= _as_int(axis.extent)
        if _thread_count(total_tasks, want) <= 1:
            parallel_axes = []
            thread_body = None
        elif region.name == "matmul":
            stmts = thread_body
            while len(stmts) == 1 and isinstance(stmts[0], For):
                stmts = stmts[0].body
            if stmts and isinstance(stmts[0], Matmul):
                st = stmts[0]
                if (
                    total_tasks * _as_int(st.m) * _as_int(st.n) * _as_int(st.k)
                    < _matmul_min_work()
                ):
                    parallel_axes = []
                    thread_body = None
    if not parallel_axes:
        threaded = _try_flat_threaded(region) or _try_matmul_threaded(region)
        if threaded is not None:
            return threaded
        lines.append(f"void kernel({params or 'void'}) {{")
        lines.extend(scratch_decls("  "))
        emit(lines, region.body, 1, {}, set())
        lines.append("}")
        return "\n".join(lines) + "\n"

    ctx_name = f"mu_region_ctx_{_SUF_TOK}"
    worker_name = f"mu_region_worker_{_SUF_TOK}"
    for axis in parallel_axes:
        take(axis.name, "axis")
    axis_names = [axis.name for axis in parallel_axes]
    body_lines: list[str] = []
    emit(body_lines, thread_body, 1, {}, set(axis_names))
    lines.append("#include <dispatch/dispatch.h>")
    lines.append("typedef struct {")
    for b in region.buffers:
        lines.append(f"  {buffer_c[b.name]} *{b.name};")
    lines.append(f"}} {ctx_name};")
    lines.append("")
    lines.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
    lines.append(f"  {ctx_name} *mu_ctx = ({ctx_name} *)p;")
    lines.append("  int64_t mu_task = (int64_t)mu_t;")
    for pos in reversed(range(len(parallel_axes))):
        axis = parallel_axes[pos]
        if pos == 0:
            lines.append(f"  int64_t {axis.name} = mu_task;")
        else:
            lines.append(f"  int64_t {axis.name} = mu_task % {axis.extent};")
            lines.append(f"  mu_task /= {axis.extent};")
    for b in region.buffers:
        lines.append(f"  {buffer_c[b.name]} *restrict {b.name} = mu_ctx->{b.name};")
    lines.extend(scratch_decls("  "))
    lines.extend(body_lines)
    lines.append("}")
    lines.append("")
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  {ctx_name} mu_ctx;")
    for b in region.buffers:
        lines.append(f"  mu_ctx.{b.name} = {b.name};")
    lines.append(
        f"  dispatch_apply_f({total_tasks}, dispatch_get_global_queue(0, 0), &mu_ctx, {worker_name});"
    )
    lines.append("}")
    text = "\n".join(lines)
    suffix = _suffix(matmul_schedule, text)
    return text.replace(_SUF_TOK, suffix) + "\n"
