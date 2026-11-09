"""C lowering: Kernel IR -> C source text.

Pure text emission. Compiling, loading, and allocation live in `.runtime`;
tile/thread selection lives in `.tune`.
"""

import hashlib
import os

from mu.kernel_ir import UnsupportedKernel, contiguous_strides
from mu.stitch import Op

from .render import _MINIMUM, _c_type, _render_op, _render_ref


def _ref_key(ref):
    """Hashable form of a Kernel ref, for cache keys spanning prologues."""
    if ref is None:
        return None
    tag = ref[0]
    if tag == "tmp":
        return ("tmp", ref[1])
    if tag == "buf":
        return ("buf", ref[1])
    if tag == "acc":
        return ("acc",)
    return ("lit", repr(ref[1]), ref[2], ref[3])


def _matmul_operand_value(kernel, side, idx_vars, indent):
    """C lines and expression reading matmul operand `side` at `idx_vars`.

    With a prologue on that side, emits per-element evaluation into `t{j}`
    temps (each loop nest is its own brace scope, as elsewhere) and returns
    the final temp; otherwise returns a direct `in{N}[...]` read where N is
    the bind-order slot (`a_param` / `b_param`). Shared by the serial and
    threaded lowerings so both stay bit-identical.
    """
    lines = []
    if kernel.prologue is not None and kernel.prologue_side == side:
        pk = kernel.prologue
        temp_c = _c_type(pk.out_dtype.kind, pk.out_dtype.bits)
        index_exprs = _input_index_exprs(pk.inputs, pk.out_shape, idx_vars)
        for j, (op, left, right) in enumerate(pk.ops):
            lines.append(
                f"{indent}{temp_c} t{j} = "
                f"{_render_op(op, left, right, pk, index_exprs)};"
            )
        last = pk.out_ref[1] if pk.out_ref[0] == "tmp" else None
        if last is None:
            raise UnsupportedKernel("matmul prologue must end in a computed temp")
        return lines, f"(t{last})"
    if side == "a":
        pos, strides, off = kernel.a_param, kernel.a.strides, kernel.a.offset
    else:
        pos, strides, off = kernel.b_param, kernel.b.strides, kernel.b.offset
    terms = [f"({v}*{s})" for v, s in zip(idx_vars, strides)]
    if off:
        terms.append(str(off))
    return lines, f"in{pos}[{' + '.join(terms) if terms else '0'}]"


def _chain_key(chain, *head):
    """Hashable identity of one fused elementwise chain (`Kernel`).

    Shared by `_prologue_key` and `_epilogue_key`; anything the chain
    varies (side, operand vs output shape) goes in `head`.
    """
    return (
        *head,
        tuple(chain.out_shape),
        chain.out_dtype.kind,
        chain.out_dtype.bits,
        tuple(
            (
                tuple(b.shape),
                tuple(b.strides),
                b.offset,
                b.buffer.dtype.kind,
                b.buffer.dtype.bits,
            )
            for b in chain.inputs
        ),
        tuple(
            (op.name, _ref_key(left), _ref_key(right)) for op, left, right in chain.ops
        ),
        chain.out_ref,
    )


def _prologue_key(kernel):
    """Hashable identity of a matmul prologue (`None` when absent).

    Part of the `_MATMUL_CACHE` key: same (m, n, k, strides) with different
    prologues must not share a compiled artifact. `out_shape` here is the
    operand shape the prologue produces.
    """
    pro = kernel.prologue
    if pro is None:
        return None
    return _chain_key(pro, kernel.prologue_side)


def _epilogue_key(kernel):
    """Hashable identity of a matmul epilogue (`None` when absent).

    Part of the `_MATMUL_CACHE` key: same (m, n, k, strides) with different
    epilogues must not share a compiled artifact.
    """
    epi = kernel.epilogue
    if epi is None:
        return None
    return _chain_key(epi)


def _broadcasts_to(shape, out_shape):
    """True when `shape` can broadcast to `out_shape` (rank-aligned, 1s)."""
    if len(shape) > len(out_shape):
        return False
    pad = len(out_shape) - len(shape)
    for j, dim in enumerate(shape):
        if dim != 1 and dim != out_shape[pad + j]:
            return False
    return True


def _input_index_exprs(inputs, out_shape, index_vars=None):
    """C index expressions addressing each input at the output position.

    Defaults to fused-loop names (`i0`, `i1`, ...); pass-through callers
    with their own loop variables (e.g. matmul's `i`, `j`) give those.
    """
    rank = len(out_shape)
    if index_vars is None:
        index_vars = [f"i{j}" for j in range(rank)]
    index_exprs = []
    for b in inputs:
        pad = rank - len(b.shape)
        terms = []
        for j in range(rank):
            if j < pad:
                continue
            dim_in = b.shape[j - pad]
            if dim_in == 1 and out_shape[j] != 1:
                continue
            terms.append(f"({index_vars[j]}*{b.strides[j - pad]})")
        index = " + ".join(terms) if terms else "0"
        if b.offset:
            index += f" + {b.offset}"
        index_exprs.append(index)
    return index_exprs


def _lower_elementwise(kernel):
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    rank = len(kernel.out_shape)

    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in kernel.inputs
    ]

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines.append(f"void kernel({params}) {{")

    indent = "  "
    for j, dim in enumerate(kernel.out_shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body_indent = indent * (rank + 1)

    index_exprs = _input_index_exprs(kernel.inputs, kernel.out_shape)

    for j, ((op, left, right), (kind, bits)) in enumerate(
        zip(kernel.ops, kernel.node_dtypes)
    ):
        temp_c = _c_type(kind, bits)
        lines.append(
            f"{body_indent}{temp_c} t{j} = "
            f"{_render_op(op, left, right, kernel, index_exprs)};"
        )

    out_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.out_strides)]
    out_index = " + ".join(out_terms) if out_terms else "0"
    last = kernel.out_ref[1] if kernel.out_ref[0] == "tmp" else None
    if last is None:
        raise UnsupportedKernel("kernel output must be a computed temp")
    lines.append(f"{body_indent}out[{out_index}] = ({out_c})(t{last});")

    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def lower(kernel):
    """Emit C for one kernel: elementwise, or a reduction with an epilogue."""
    if kernel.reduce is None:
        return _lower_elementwise(kernel)
    return _lower_reduction(kernel)


def _lower_reduction(kernel):
    """Emit the reduction form: init, fold over `loop_shape`, optional epilogue.

    Reproduces the pre-unification sum/max emitters exactly, so switching the
    live path is bit-identical in output and source.
    """
    rank = len(kernel.loop_shape)
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = "double" if kernel.out_dtype.kind == "float" else out_c
    out_numel = 1
    for d in kernel.out_shape:
        out_numel *= d
    kept = [i for i in range(rank) if i not in set(kernel.reduce.axes)]
    kind_name = kernel.reduce.kind.name.lower()

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in kernel.inputs
    ]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines.append(f"void kernel({params}) {{")
    if kernel.reduce.kind is Op.SUM:
        lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = 0;")
    else:
        try:
            lowest = _MINIMUM[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        except KeyError:
            raise UnsupportedKernel(
                f"max has no minimum for dtype {kernel.out_dtype}"
            ) from None
        lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = {lowest};")
    indent = "  "
    for j, dim in enumerate(kernel.loop_shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    out_terms = [f"(i{ax}*{st})" for ax, st in zip(kept, kernel.out_strides)]
    out_idx = " + ".join(out_terms) if out_terms else "0"
    index_exprs = _input_index_exprs(kernel.inputs, kernel.loop_shape)
    temp_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    for j, (op, left, right) in enumerate(kernel.ops):
        lines.append(
            f"{body}{temp_c} t{j} = {_render_op(op, left, right, kernel, index_exprs)};"
        )
    value = _render_ref(kernel.out_ref, kernel, index_exprs)
    folded = f"({value})" if kernel.ops else value
    if kernel.reduce.kind is Op.SUM:
        lines.append(f"{body}out[{out_idx}] += ({acc_c}){folded};")
    else:
        lines.append(f"{body}{acc_c} v = ({acc_c}){folded};")
        lines.append(
            f"{body}if (v > ({acc_c})out[{out_idx}]) out[{out_idx}] = ({out_c})v;"
        )
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    if kernel.epilogue is not None:
        lines.extend(
            _epilogue_lines(
                kernel.epilogue,
                kernel.inputs,
                kernel.out_shape,
                kernel.out_strides,
                kernel.out_dtype,
                out_c,
                kind_name,
                indent,
                kernel,
            )
        )
    lines.append("}")
    return "\n".join(lines) + "\n"


def _thread_suffix(kernel, tiles, nthreads) -> str:
    """Deterministic C identifier suffix per matmul variant.

    Hash of the full cache identity (shape, strides, epilogue, tiles,
    threads) so bundled kernels never collide and identical kernels share
    one artifact.
    """
    epi = _epilogue_key(kernel)
    pro = _prologue_key(kernel)
    payload = repr(
        (
            kernel.m,
            kernel.n,
            kernel.k,
            tuple(kernel.batch_shape),
            tuple(tiles),
            nthreads,
            tuple(kernel.a.strides),
            kernel.a.offset,
            tuple(kernel.b.strides),
            kernel.b.offset,
            kernel.a is kernel.b,
            epi,
            pro,
        )
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def lower_matmul(kernel, tiles, nthreads=1):
    if int(nthreads) > 1:
        return _lower_matmul_threaded(kernel, tiles, int(nthreads))
    tm, tn, tk = (int(t) for t in tiles)
    if min(tm, tn, tk) <= 0:
        raise ValueError(f"tile dims must be positive, got {tiles}")
    m, n, k = kernel.m, kernel.n, kernel.k
    batch = list(kernel.batch_shape)
    bvars = [f"b{t}" for t in range(len(batch))]
    out_shape_full = tuple(batch) + (m, n)
    ostr = contiguous_strides(out_shape_full)
    if bvars:
        out_sub = " + ".join(
            [f"(b{t}*{s})" for t, s in enumerate(ostr[: len(batch)])]
            + [f"i * {n}", "j"]
        )
        B = "  " * len(batch)
    else:
        out_sub = f"i * {n} + j"
        B = ""
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    # Float32 matmul accumulates in float32 (was double). Double halved the
    # SIMD width and doubled register pressure on CPU. MU_ACC=double
    # restores the old accumulation for bisection.
    acc_c = (
        "double"
        if kernel.out_dtype.kind == "float" and os.environ.get("MU_ACC") == "double"
        else out_c
    )
    a_c = _c_type(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)
    b_c = _c_type(kernel.b.buffer.dtype.kind, kernel.b.buffer.dtype.bits)
    a_strides, a_off = kernel.a.strides, kernel.a.offset
    b_strides, b_off = kernel.b.strides, kernel.b.offset

    def addr(base, strides, offset, idx_vars):
        terms = [f"({v}*{s})" for v, s in zip(idx_vars, strides)]
        if offset:
            terms.append(str(offset))
        return f"{base}[{' + '.join(terms) if terms else '0'}]"

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    aliased = kernel.a is kernel.b
    pro = kernel.prologue
    if kernel.epilogue is None and pro is None:
        params = (
            f"{out_c} *restrict out, {a_c} *restrict in0"
            if aliased
            else f"{out_c} *restrict out, {a_c} *restrict in0, {b_c} *restrict in1"
        )
    else:
        fused_inputs = _kernel_inputs(kernel)
        fused_c_types = [
            _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in fused_inputs
        ]
        params = ", ".join(
            [f"{out_c} *restrict out"]
            + [f"{t} *restrict in{i}" for i, t in enumerate(fused_c_types)]
        )
    lines.append(f"void kernel({params}) {{")
    ind = "  "
    for t, d in enumerate(batch):
        lines.append(f"{ind}{'  ' * t}for (int64_t b{t} = 0; b{t} < {d}; ++b{t}) {{")
    lines.append(f"{ind}{B}for (int64_t i = 0; i < {m}; ++i) {{")
    lines.append(f"{ind}{B}  for (int64_t j = 0; j < {n}; ++j) {{")
    lines.append(f"{ind}{B}    out[{out_sub}] = 0;")
    lines.append(f"{ind}{B}  }}")
    lines.append(f"{ind}{B}}}")
    lines.append(f"{ind}{B}for (int64_t i0 = 0; i0 < {m}; i0 += {tm}) {{")
    lines.append(f"{ind}{B}  for (int64_t j0 = 0; j0 < {n}; j0 += {tn}) {{")
    lines.append(f"{ind}{B}    for (int64_t k0 = 0; k0 < {k}; k0 += {tk}) {{")
    lines.append(
        f"{ind}{B}      for (int64_t i = i0; i < ((i0 + {tm}) < {m} ? (i0 + {tm}) : {m}); ++i) {{"
    )
    lines.append(
        f"{ind}{B}        for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    lines.append(f"{ind}{B}          {acc_c} acc = out[{out_sub}];")
    lines.append(
        f"{ind}{B}          for (int64_t kk = k0; kk < ((k0 + {tk}) < {k} ? (k0 + {tk}) : {k}); ++kk) {{"
    )
    if pro is None and kernel.epilogue is None:
        a_idx = addr("in0", a_strides, a_off, bvars + ["i", "kk"])
        b_idx = addr("in0" if aliased else "in1", b_strides, b_off, bvars + ["kk", "j"])
        lines.append(f"{ind}{B}            acc += ({acc_c}){a_idx} * ({acc_c}){b_idx};")
    else:
        kk_body = f"{ind}{B}          "
        a_pre, a_val = _matmul_operand_value(kernel, "a", bvars + ["i", "kk"], kk_body)
        b_pre, b_val = _matmul_operand_value(kernel, "b", bvars + ["kk", "j"], kk_body)
        lines.extend(a_pre)
        lines.extend(b_pre)
        lines.append(f"{ind}{B}            acc += ({acc_c}){a_val} * ({acc_c}){b_val};")
    lines.append(f"{ind}{B}          }}")
    lines.append(f"{ind}{B}          out[{out_sub}] = ({out_c})acc;")
    lines.append(f"{ind}{B}        }}")
    lines.append(f"{ind}{B}      }}")
    lines.append(f"{ind}{B}    }}")
    lines.append(f"{ind}{B}  }}")
    lines.append(f"{ind}{B}}}")
    if kernel.epilogue is not None:
        epi = kernel.epilogue
        temp_c = _c_type(epi.out_dtype.kind, epi.out_dtype.bits)
        # Only buffers the epilogue actually reads need to broadcast to the
        # output; prebound (a, b) may be shape-incompatible and simply unused.
        used = {
            ref[1]
            for _, left, right in epi.ops
            for ref in (left, right)
            if ref is not None and ref[0] == "buf"
        }
        for idx in used:
            b = epi.inputs[idx]
            if not _broadcasts_to(b.shape, out_shape_full):
                raise UnsupportedKernel(
                    f"epilogue input shape {b.shape} does not broadcast to {out_shape_full}"
                )
        index_exprs = _input_index_exprs(epi.inputs, out_shape_full, bvars + ["i", "j"])
        lines.append(f"{ind}{B}for (int64_t i = 0; i < {m}; ++i) {{")
        lines.append(f"{ind}{B}  for (int64_t j = 0; j < {n}; ++j) {{")
        lines.append(f"{ind}{B}    {temp_c} acc = out[{out_sub}];")
        for t_idx, (op, left, right) in enumerate(epi.ops):
            lines.append(
                f"{ind}{B}    {temp_c} t{t_idx} = "
                f"{_render_op(op, left, right, epi, index_exprs)};"
            )
        last = epi.out_ref[1] if epi.out_ref[0] == "tmp" else None
        if last is None:
            raise UnsupportedKernel("matmul epilogue must end in a computed temp")
        lines.append(f"{ind}{B}    out[{out_sub}] = ({out_c})t{last};")
        lines.append(f"{ind}{B}  }}")
        lines.append(f"{ind}{B}}}")
    for t in reversed(range(len(batch))):
        lines.append(f"{ind}{'  ' * t}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _lower_matmul_threaded(kernel, tiles, nthreads):
    """GCD row-split matmul for Apple Silicon (darwin only).

    One `dispatch_apply_f` over `nthreads` chunks; chunk `t` owns flat rows
    `[t*chunk, min((t+1)*chunk, total))` where flat row `r` maps to
    `(batch..., i)` via `r = batch_flat * m + i`. Zero-init is inside the
    owned range, so no two chunks share a write (the R4 feasibility fix).
    Per-element k order matches the serial nest, so bits are identical.
    """
    tm, tn, tk = (int(t) for t in tiles)
    if min(tm, tn, tk) <= 0:
        raise ValueError(f"tile dims must be positive, got {tiles}")
    m, n, k = kernel.m, kernel.n, kernel.k
    batch = list(kernel.batch_shape)
    bvars = [f"b{t}" for t in range(len(batch))]
    out_shape_full = tuple(batch) + (m, n)
    ostr = contiguous_strides(out_shape_full)
    if bvars:
        out_sub = " + ".join(
            [f"(b{t}*{s})" for t, s in enumerate(ostr[: len(batch)])]
            + [f"i * {n}", "j"]
        )
    else:
        out_sub = f"i * {n} + j"
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = (
        "double"
        if kernel.out_dtype.kind == "float" and os.environ.get("MU_ACC") == "double"
        else out_c
    )
    a_c = _c_type(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)
    b_c = _c_type(kernel.b.buffer.dtype.kind, kernel.b.buffer.dtype.bits)
    a_strides, a_off = kernel.a.strides, kernel.a.offset
    b_strides, b_off = kernel.b.strides, kernel.b.offset

    def addr(base, strides, offset, idx_vars):
        terms = [f"({v}*{s})" for v, s in zip(idx_vars, strides)]
        if offset:
            terms.append(str(offset))
        return f"{base}[{' + '.join(terms) if terms else '0'}]"

    pro = kernel.prologue
    epi = kernel.epilogue
    if epi is None and pro is None:
        aliased = kernel.a is kernel.b
        param_names = ["out", "in0"] if aliased else ["out", "in0", "in1"]
        param_types = [out_c, a_c] if aliased else [out_c, a_c, b_c]
    else:
        fused_inputs = _kernel_inputs(kernel)
        fused_c_types = [
            _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in fused_inputs
        ]
        param_names = ["out"] + [f"in{i}" for i in range(len(fused_c_types))]
        param_types = [out_c] + fused_c_types
    if epi is not None:
        used = {
            ref[1]
            for _, left, right in epi.ops
            for ref in (left, right)
            if ref is not None and ref[0] == "buf"
        }
        for idx in used:
            b = epi.inputs[idx]
            if not _broadcasts_to(b.shape, out_shape_full):
                raise UnsupportedKernel(
                    f"epilogue input shape {b.shape} does not broadcast to {out_shape_full}"
                )
    suffix = _thread_suffix(kernel, (tm, tn, tk), nthreads)
    ctx_name = f"mu_mt_ctx_{suffix}"
    worker_name = f"mu_mt_worker_{suffix}"
    total_rows = 1
    for d in batch:
        total_rows *= d
    total_rows *= m

    def decode_lines(body_ind):
        dl = []
        if not bvars:
            dl.append(f"{body_ind}int64_t i = r;")
            return dl
        dl.append(f"{body_ind}int64_t i = r % {m};")
        dl.append(f"{body_ind}int64_t _flat = r / {m};")
        for idx in range(len(batch) - 1, -1, -1):
            d = batch[idx]
            if idx == 0:
                dl.append(f"{body_ind}int64_t b0 = _flat;")
            else:
                dl.append(f"{body_ind}int64_t b{idx} = _flat % {d};")
                dl.append(f"{body_ind}_flat /= {d};")
        return dl

    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        "#include <dispatch/dispatch.h>",
        "",
    ]
    lines.append("typedef struct {")
    for nm, ty in zip(param_names, param_types):
        lines.append(f"  {ty} *{nm};")
    lines.append("  int64_t total;")
    lines.append("  int64_t chunk;")
    lines.append(f"}} {ctx_name};")
    lines.append("")
    lines.append(f"static void {worker_name}(void *p, size_t t) {{")
    lines.append(f"  {ctx_name} *c = ({ctx_name} *)p;")
    for nm in param_names:
        lines.append(f"  {dict(zip(param_names, param_types))[nm]} *{nm} = c->{nm};")
    lines.append("  int64_t r0 = (int64_t)t * c->chunk;")
    lines.append("  int64_t r1 = r0 + c->chunk;")
    lines.append("  if (r1 > c->total) r1 = c->total;")
    lines.append("  if (r0 >= r1) return;")
    lines.append("  for (int64_t r = r0; r < r1; ++r) {")
    B1 = "    "
    lines.extend(decode_lines(B1 + "  "))
    lines.append(f"{B1}  for (int64_t j = 0; j < {n}; ++j) out[{out_sub}] = 0;")
    lines.append(f"{B1}  for (int64_t j0 = 0; j0 < {n}; j0 += {tn}) {{")
    lines.append(f"{B1}    for (int64_t k0 = 0; k0 < {k}; k0 += {tk}) {{")
    lines.append(
        f"{B1}      for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    lines.append(f"{B1}        {acc_c} acc = out[{out_sub}];")
    lines.append(
        f"{B1}        for (int64_t kk = k0; kk < ((k0 + {tk}) < {k} ? (k0 + {tk}) : {k}); ++kk) {{"
    )
    # Per-row form has no i0/i tiling on the owned row; i is the decoded row.
    if pro is None and epi is None:
        a_idx = addr("in0", a_strides, a_off, bvars + ["i", "kk"])
        b_idx = addr("in0" if aliased else "in1", b_strides, b_off, bvars + ["kk", "j"])
        lines.append(f"{B1}          acc += ({acc_c}){a_idx} * ({acc_c}){b_idx};")
    else:
        kk_body = f"{B1}          "
        a_pre, a_val = _matmul_operand_value(kernel, "a", bvars + ["i", "kk"], kk_body)
        b_pre, b_val = _matmul_operand_value(kernel, "b", bvars + ["kk", "j"], kk_body)
        lines.extend(a_pre)
        lines.extend(b_pre)
        lines.append(f"{B1}          acc += ({acc_c}){a_val} * ({acc_c}){b_val};")
    lines.append(f"{B1}        }}")
    lines.append(f"{B1}        out[{out_sub}] = ({out_c})acc;")
    lines.append(f"{B1}      }}")
    lines.append(f"{B1}    }}")
    lines.append(f"{B1}  }}")
    if epi is not None:
        temp_c = _c_type(epi.out_dtype.kind, epi.out_dtype.bits)
        index_exprs = _input_index_exprs(epi.inputs, out_shape_full, bvars + ["i", "j"])
        lines.append(f"{B1}  for (int64_t j = 0; j < {n}; ++j) {{")
        lines.append(f"{B1}    {temp_c} acc = out[{out_sub}];")
        for t_idx, (op, left, right) in enumerate(epi.ops):
            lines.append(
                f"{B1}    {temp_c} t{t_idx} = "
                f"{_render_op(op, left, right, epi, index_exprs)};"
            )
        last = epi.out_ref[1] if epi.out_ref[0] == "tmp" else None
        if last is None:
            raise UnsupportedKernel("matmul epilogue must end in a computed temp")
        lines.append(f"{B1}    out[{out_sub}] = ({out_c})t{last};")
        lines.append(f"{B1}  }}")
    lines.append("  }")
    lines.append("}")
    lines.append("")
    params = ", ".join(
        f"{ty} *restrict {nm}" for nm, ty in zip(param_names, param_types)
    )
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  {ctx_name} c;")
    for nm in param_names:
        lines.append(f"  c.{nm} = {nm};")
    lines.append(f"  c.total = {total_rows};")
    lines.append(f"  c.chunk = (c.total + {nthreads} - 1) / {nthreads};")
    lines.append(
        f"  dispatch_apply_f({nthreads}, dispatch_get_global_queue(0, 0), &c, {worker_name});"
    )
    lines.append("}")
    return "\n".join(lines) + "\n"


def lower_copy(out_shape, in_strides, in_offset, in_dtype, out_dtype):
    """Contiguous copy of a strided view: `out[i] = in[stride . i + offset]`.

    Replaces the Python element gather in `storage.materialize` for the
    compiled path. The interpreter keeps using `materialize` as the oracle.
    """
    out_c = _c_type(out_dtype.kind, out_dtype.bits)
    in_c = _c_type(in_dtype.kind, in_dtype.bits)
    rank = len(out_shape)
    out_strides = contiguous_strides(out_shape)
    lines = ["#include <stdint.h>", ""]
    lines.append(f"void kernel({out_c} *out, {in_c} *in0) {{")
    indent = "  "
    for j, dim in enumerate(out_shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    oterms = [f"(i{j}*{s})" for j, s in enumerate(out_strides)]
    iterms = [f"(i{j}*{s})" for j, s in enumerate(in_strides)]
    if in_offset:
        iterms.append(str(in_offset))
    lines.append(
        f"{body}out[{' + '.join(oterms) if oterms else '0'}] = "
        f"({out_c})in0[{' + '.join(iterms) if iterms else '0'}];"
    )
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def lower_pad(kernel):
    """Zero the full output, then write the strided input at `dim`/`start`.

    The output is a fresh contiguous buffer. The zero pass does not rely on
    the allocator: an arena or a reused slot must still leave untouched
    elements at zero.
    """
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    in_c = _c_type(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)
    rank = len(kernel.a.shape)
    out_numel = 1
    for d in kernel.out_shape:
        out_numel *= d
    lines = ["#include <stdint.h>", ""]
    lines.append(f"void kernel({out_c} *out, {in_c} *in0) {{")
    lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = 0;")
    indent = "  "
    for j, dim in enumerate(kernel.a.shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    dst_terms = []
    for j, stride in enumerate(kernel.out_strides):
        pos = f"(i{j} + {kernel.start})" if j == kernel.dim else f"i{j}"
        dst_terms.append(f"({pos}*{stride})")
    src_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.a.strides)]
    if kernel.a.offset:
        src_terms.append(str(kernel.a.offset))
    lines.append(
        f"{body}out[{' + '.join(dst_terms) if dst_terms else '0'}] = "
        f"in0[{' + '.join(src_terms) if src_terms else '0'}];"
    )
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _kernel_inputs(kernel):
    """Bound inputs a compiled matmul expects, in bind order.

    The prologue/epilogue share one prebound prefix in bind order, so the
    fused inputs are exactly what `_bind_buffers` produces. Pure matmul:
    (a, b).
    """
    if kernel.epilogue is not None:
        return list(kernel.epilogue.inputs)
    if kernel.prologue is not None:
        return list(kernel.prologue.inputs)
    if kernel.a is kernel.b:
        return [kernel.a]
    return [kernel.a, kernel.b]


def lower_sum(kernel):
    rank = len(kernel.a.shape)
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = "double" if kernel.out_dtype.kind == "float" else out_c
    out_numel = 1
    for d in kernel.out_shape:
        out_numel *= d
    kept = [i for i in range(rank) if i not in set(kernel.axes)]

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    red_inputs = _reduction_inputs(kernel)
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in red_inputs
    ]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = 0;")
    indent = "  "
    for j, dim in enumerate(kernel.a.shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    out_terms = [f"(i{ax}*{st})" for ax, st in zip(kept, kernel.out_strides)]
    out_idx = " + ".join(out_terms) if out_terms else "0"
    if kernel.prologue is None:
        in_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.a.strides)]
        if kernel.a.offset:
            in_terms.append(str(kernel.a.offset))
        in_idx = " + ".join(in_terms) if in_terms else "0"
        lines.append(f"{body}out[{out_idx}] += ({acc_c})in0[{in_idx}];")
    else:
        pk = kernel.prologue
        temp_c = _c_type(pk.out_dtype.kind, pk.out_dtype.bits)
        index_exprs = _input_index_exprs(pk.inputs, pk.out_shape)
        for j, (op, left, right) in enumerate(pk.ops):
            lines.append(
                f"{body}{temp_c} t{j} = {_render_op(op, left, right, pk, index_exprs)};"
            )
        last = pk.out_ref[1] if pk.out_ref[0] == "tmp" else None
        if last is None:
            raise UnsupportedKernel("sum prologue must end in a computed temp")
        lines.append(f"{body}out[{out_idx}] += ({acc_c})(t{last});")
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    if kernel.epilogue is not None:
        lines.extend(_reduce_epilogue_lines(kernel, "sum", out_c, indent))
    lines.append("}")
    return "\n".join(lines) + "\n"


def _epilogue_lines(
    chain, inputs, out_shape, out_strides, out_dtype, out_c, kind, indent, owner
):
    """C lines for an epilogue pass over the output.

    `chain` exposes `ops` and `out_ref`; buffer refs index `inputs`. Loop
    variables are `e*` so they never collide with the accumulation nest's
    `i*`. `kind` (`"sum"`/`"max"`) appears only in the error message.
    """
    temp_c = _c_type(out_dtype.kind, out_dtype.bits)
    out_rank = len(out_shape)
    evars = [f"e{j}" for j in range(out_rank)]
    # Only buffers the epilogue actually reads are addressed at output
    # positions (prebound prologue inputs ride along for the
    # accumulation nest and are exempt, as in lower_matmul).
    used = {
        ref[1]
        for _, left, right in chain.ops
        for ref in (left, right)
        if ref is not None and ref[0] == "buf"
    }
    lines = []
    for idx in used:
        b = inputs[idx]
        if not _broadcasts_to(b.shape, out_shape):
            raise UnsupportedKernel(
                f"{kind} epilogue input shape {b.shape} does not broadcast to {out_shape}"
            )
    for j, dim in enumerate(out_shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t e{j} = 0; e{j} < {dim}; ++e{j}) {{"
        )
    ebody = indent * (out_rank + 1)
    e_terms = [f"(e{j}*{s})" for j, s in enumerate(out_strides)]
    e_idx = " + ".join(e_terms) if e_terms else "0"
    index_exprs = _input_index_exprs(inputs, out_shape, evars)
    lines.append(f"{ebody}{temp_c} acc = out[{e_idx}];")
    for t_idx, (op, left, right) in enumerate(chain.ops):
        lines.append(
            f"{ebody}{temp_c} t{t_idx} = "
            f"{_render_op(op, left, right, owner, index_exprs)};"
        )
    elast = chain.out_ref[1] if chain.out_ref[0] == "tmp" else None
    if elast is None:
        raise UnsupportedKernel(f"{kind} epilogue must end in a computed temp")
    lines.append(f"{ebody}out[{e_idx}] = ({out_c})t{elast};")
    for j in reversed(range(out_rank)):
        lines.append(f"{indent * (j + 1)}}}")
    return lines


def _reduce_epilogue_lines(kernel, kind, out_c, indent):
    """Old-path wrapper: the epilogue is a nested `Kernel`."""
    epi = kernel.epilogue
    return _epilogue_lines(
        epi,
        epi.inputs,
        kernel.out_shape,
        kernel.out_strides,
        epi.out_dtype,
        out_c,
        kind,
        indent,
        epi,
    )


def _reduction_inputs(kernel):
    """Ordered inputs for a reduce kernel.

    Without an epilogue: prologue inputs (or `a`), matching `_bind_buffers`.
    With an epilogue: the epilogue inputs, whose prebound prefix is exactly
    the prologue side (matmul-epilogue style), followed by epilogue extras —
    again matching `_bind_buffers` over the group.
    """
    if kernel.epilogue is not None:
        return list(kernel.epilogue.inputs)
    if kernel.prologue is not None:
        return list(kernel.prologue.inputs)
    return [kernel.a]


def lower_max(kernel):
    rank = len(kernel.a.shape)
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = "double" if kernel.out_dtype.kind == "float" else out_c
    try:
        lowest = _MINIMUM[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
    except KeyError:
        raise UnsupportedKernel(
            f"max has no minimum for dtype {kernel.out_dtype}"
        ) from None
    out_numel = 1
    for d in kernel.out_shape:
        out_numel *= d
    kept = [i for i in range(rank) if i not in set(kernel.axes)]

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    red_inputs = _reduction_inputs(kernel)
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in red_inputs
    ]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = {lowest};")
    indent = "  "
    for j, dim in enumerate(kernel.a.shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    out_terms = [f"(i{ax}*{st})" for ax, st in zip(kept, kernel.out_strides)]
    out_idx = " + ".join(out_terms) if out_terms else "0"
    if kernel.prologue is None:
        in_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.a.strides)]
        if kernel.a.offset:
            in_terms.append(str(kernel.a.offset))
        in_idx = " + ".join(in_terms) if in_terms else "0"
        lines.append(f"{body}{acc_c} v = ({acc_c})in0[{in_idx}];")
    else:
        pk = kernel.prologue
        temp_c = _c_type(pk.out_dtype.kind, pk.out_dtype.bits)
        index_exprs = _input_index_exprs(pk.inputs, pk.out_shape)
        for j, (op, left, right) in enumerate(pk.ops):
            lines.append(
                f"{body}{temp_c} t{j} = {_render_op(op, left, right, pk, index_exprs)};"
            )
        last = pk.out_ref[1] if pk.out_ref[0] == "tmp" else None
        if last is None:
            raise UnsupportedKernel("max prologue must end in a computed temp")
        lines.append(f"{body}{acc_c} v = ({acc_c})(t{last});")
    lines.append(f"{body}if (v > ({acc_c})out[{out_idx}]) out[{out_idx}] = ({out_c})v;")
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    if kernel.epilogue is not None:
        lines.extend(_reduce_epilogue_lines(kernel, "max", out_c, indent))
    lines.append("}")
    return "\n".join(lines) + "\n"
