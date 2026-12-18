"""C lowering: Kernel IR -> C source text.

Pure text emission. Compiling, loading, and allocation live in `.runtime`;
tile/thread selection lives in `.tune`.
"""

import hashlib
import os

from mu.kernel_ir import Kernel, UnsupportedKernel, contiguous_strides
from mu.stitch import Op

from .render import _MINIMUM, _c_type, _render_op, _render_ref


def _acc_c(kernel, stage):
    """C accumulator type for a reduce or matmul stage.

    An explicit `kernel.acc_dtype` wins (a target's numeric policy). Otherwise
    the CPU defaults apply: float32 reductions accumulate in double, matmul
    accumulates in the output type, and MU_ACC=double restores double matmul
    accumulation for bisection.
    """
    if kernel.acc_dtype is not None:
        return _c_type(kernel.acc_dtype.kind, kernel.acc_dtype.bits)
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    double = kernel.out_dtype.kind == "float" and (
        stage == "reduce" or os.environ.get("MU_ACC") == "double"
    )
    return "double" if double else out_c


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

    Used by the threaded symbol suffix: same (m, n, k, strides) with different
    prologues must not share worker/context names. `out_shape` here is the
    operand shape the prologue produces.
    """
    pro = kernel.prologue
    if pro is None:
        return None
    return _chain_key(pro, kernel.prologue_side)


def _epilogue_key(kernel):
    """Hashable identity of a matmul epilogue (`None` when absent).

    Used by the threaded symbol suffix: same (m, n, k, strides) with different
    epilogues must not share worker/context names.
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


def _addr(base, strides, offset, idx_vars):
    terms = [f"({v}*{s})" for v, s in zip(idx_vars, strides)]
    if offset:
        terms.append(str(offset))
    return f"{base}[{' + '.join(terms) if terms else '0'}]"


def _epilogue_chain_lines(
    chain, inputs, out_shape, out_dtype, kind, index_exprs, indent, acc_name
):
    """C lines applying an epilogue chain to a scalar accumulator.

    Returns `(lines, result_expr)`: the lines declare the chain accumulator and
    its temps; the result is the final temp's C name. Validates that every
    buffer the chain reads broadcasts to `out_shape`. Epilogues preserve the
    stage's output dtype, so `out_dtype` is the kernel's.
    """
    temp_c = _c_type(out_dtype.kind, out_dtype.bits)
    used = {
        ref[1]
        for _, left, right in chain.ops
        for ref in (left, right)
        if ref is not None and ref[0] == "buf"
    }
    for idx in used:
        b = inputs[idx]
        if not _broadcasts_to(b.shape, out_shape):
            raise UnsupportedKernel(
                f"{kind} epilogue input shape {b.shape} does not broadcast to {out_shape}"
            )
    lines = [f"{indent}{temp_c} epi_acc = ({temp_c}){acc_name};"]
    for t_idx, (op, left, right) in enumerate(chain.ops):
        lines.append(
            f"{indent}{temp_c} t{t_idx} = "
            f"{_render_op(op, left, right, chain, index_exprs, acc_name='epi_acc')};"
        )
    last = chain.out_ref[1] if chain.out_ref[0] == "tmp" else None
    if last is None:
        raise UnsupportedKernel(f"{kind} epilogue must end in a computed temp")
    return lines, f"t{last}"


def _elementwise_body_lines(kernel, out_c, index_exprs, out_index, body_indent):
    lines = []
    for j, ((op, left, right), (kind, bits)) in enumerate(
        zip(kernel.ops, kernel.node_dtypes)
    ):
        temp_c = _c_type(kind, bits)
        lines.append(
            f"{body_indent}{temp_c} t{j} = "
            f"{_render_op(op, left, right, kernel, index_exprs)};"
        )
    last = kernel.out_ref[1] if kernel.out_ref[0] == "tmp" else None
    if last is None:
        raise UnsupportedKernel("kernel output must be a computed temp")
    lines.append(f"{body_indent}out[{out_index}] = ({out_c})(t{last});")
    return lines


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
    out_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.out_strides)]
    out_index = " + ".join(out_terms) if out_terms else "0"
    lines.extend(
        _elementwise_body_lines(kernel, out_c, index_exprs, out_index, body_indent)
    )
    for j in reversed(range(rank)):
        lines.append(f"{indent * (j + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _lower_elementwise_threaded(kernel, nthreads):
    rank = len(kernel.out_shape)
    if rank == 0:
        return _lower_elementwise(kernel)
    serial_src = _lower_elementwise(kernel)
    suffix = hashlib.sha256(f"{serial_src}|ew|{nthreads}".encode()).hexdigest()[:12]
    ctx_name = f"mu_ew_ctx_{suffix}"
    worker_name = f"mu_ew_worker_{suffix}"
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in kernel.inputs
    ]
    param_names = ["out"] + [f"in{i}" for i in range(len(input_c_types))]
    param_types = [out_c] + input_c_types
    params = ", ".join(f"{ty} *{nm}" for ty, nm in zip(param_types, param_names))
    if rank == 1:
        total = kernel.out_shape[0]
        outer_dims = []
        last_dim = kernel.out_shape[0]
    else:
        outer_dims = list(kernel.out_shape[:-1])
        total = 1
        for d in outer_dims:
            total *= d
        last_dim = kernel.out_shape[-1]
    body = "    "
    index_exprs = _input_index_exprs(kernel.inputs, kernel.out_shape)
    out_terms = [f"(i{j}*{s})" for j, s in enumerate(kernel.out_strides)]
    out_index = " + ".join(out_terms) if out_terms else "0"

    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        "#include <dispatch/dispatch.h>",
        "",
    ]
    lines.append("typedef struct {")
    for ty, nm in zip(param_types, param_names):
        lines.append(f"  {ty} *{nm};")
    lines.append("  int64_t total;")
    lines.append("  int64_t chunk;")
    lines.append(f"}} {ctx_name};")
    lines.append("")
    lines.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
    lines.append(f"  {ctx_name} *c = ({ctx_name} *)p;")
    lines.append("  (void)mu_t;")
    for ty, nm in zip(param_types, param_names):
        lines.append(f"  {ty} *{nm} = c->{nm};")
    lines.append("  int64_t r0 = (int64_t)mu_t * c->chunk;")
    lines.append("  int64_t r1 = r0 + c->chunk;")
    lines.append("  if (r1 > c->total) r1 = c->total;")
    lines.append("  if (r0 >= r1) return;")
    lines.append("  for (int64_t r = r0; r < r1; ++r) {")
    if rank == 1:
        lines.append(f"{body}int64_t i0 = r;")
        lines.extend(
            _elementwise_body_lines(kernel, out_c, index_exprs, out_index, body)
        )
    else:
        lines.append(f"{body}int64_t _rem = r;")
        for ax in reversed(range(rank - 1)):
            dim = outer_dims[ax]
            if ax == 0:
                lines.append(f"{body}int64_t i0 = _rem;")
            else:
                lines.append(f"{body}int64_t i{ax} = _rem % {dim};")
                lines.append(f"{body}_rem /= {dim};")
        inner_ax = rank - 1
        lines.append(
            f"{body}for (int64_t i{inner_ax} = 0; i{inner_ax} < {last_dim}; "
            f"++i{inner_ax}) {{"
        )
        lines.extend(
            _elementwise_body_lines(kernel, out_c, index_exprs, out_index, body + "  ")
        )
        lines.append(f"{body}}}")
    lines.append("  }")
    lines.append("}")
    lines.append("")
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  {ctx_name} c;")
    for nm in param_names:
        lines.append(f"  c.{nm} = {nm};")
    lines.append(f"  c.total = {total};")
    lines.append(f"  c.chunk = (c.total + {nthreads} - 1) / {nthreads};")
    lines.append(
        f"  dispatch_apply_f({nthreads}, dispatch_get_global_queue(0, 0), &c, {worker_name});"
    )
    lines.append("}")
    return "\n".join(lines) + "\n"


def lower(kernel, threads=1):
    """Emit C for one kernel: elementwise, reduction, matmul, or write.

    `threads > 1` selects the GCD row-split schedule for elementwise and
    reduction kernels (matmul carries its own schedule on the kernel).
    """
    if kernel.write is not None:
        return _lower_write(kernel)
    if kernel.matmul is not None:
        variant = kernel.schedule.variant
        if variant == "generic":
            return _lower_matmul_generic(kernel)
        if variant == "tuned":
            return lower_matmul(
                _MatmulScheduleView(kernel),
                kernel.schedule.tiles,
                kernel.schedule.nthreads,
            )
        raise UnsupportedKernel(f"unknown matmul schedule {variant!r}")
    threads = int(threads)
    if threads > 1:
        if kernel.reduce is None:
            return _lower_elementwise_threaded(kernel, threads)
        return _lower_reduction_threaded(kernel, threads)
    if kernel.reduce is None:
        return _lower_elementwise(kernel)
    return _lower_reduction(kernel)


def _prologue_kernel(chain, operand, inputs):
    """Rebuild a matmul prologue Chain as the nested Kernel the emitter reads."""
    shape = tuple(operand.shape)
    return Kernel(
        out_shape=shape,
        out_strides=tuple(contiguous_strides(shape)),
        out_dtype=operand.dtype,
        inputs=inputs,
        ops=chain.ops,
        node_dtypes=[],
        out_ref=chain.out_ref,
    )


def _epilogue_kernel(chain, kernel):
    """Rebuild a matmul epilogue Chain as the nested Kernel the emitter reads."""
    return Kernel(
        out_shape=kernel.out_shape,
        out_strides=kernel.out_strides,
        out_dtype=kernel.out_dtype,
        inputs=kernel.inputs,
        ops=chain.ops,
        node_dtypes=[],
        out_ref=chain.out_ref,
    )


class _MatmulScheduleView:
    """Present a unified matmul Kernel with the fields the tuned emitter reads."""

    __slots__ = (
        "m",
        "n",
        "k",
        "batch_shape",
        "a",
        "b",
        "out_dtype",
        "prologue",
        "prologue_side",
        "epilogue",
        "acc_dtype",
        "a_param",
        "b_param",
    )

    def __init__(self, kernel):
        mm = kernel.matmul
        self.m = mm.m
        self.n = mm.n
        self.k = mm.k
        self.batch_shape = mm.batch_shape
        self.a = mm.a
        self.b = mm.b
        self.out_dtype = kernel.out_dtype
        self.acc_dtype = kernel.acc_dtype
        self.a_param = mm.a_index
        self.b_param = mm.b_index
        self.prologue_side = mm.prologue_side
        self.prologue = (
            _prologue_kernel(
                mm.prologue,
                mm.a if mm.prologue_side == "a" else mm.b,
                kernel.inputs,
            )
            if mm.prologue is not None
            else None
        )
        self.epilogue = (
            _epilogue_kernel(kernel.epilogue, kernel)
            if kernel.epilogue is not None
            else None
        )


def _lower_matmul_generic(kernel):
    """Plain nested-loop matmul: the reference schedule, no tiling or threads."""
    view = _MatmulScheduleView(kernel)
    m, n, k = view.m, view.n, view.k
    batch = list(view.batch_shape)
    bvars = [f"b{t}" for t in range(len(batch))]
    out_shape = tuple(batch) + (m, n)
    ostr = contiguous_strides(out_shape)
    if bvars:
        out_sub = " + ".join(
            [f"(b{t}*{s})" for t, s in enumerate(ostr[: len(batch)])]
            + [f"i * {n}", "j"]
        )
    else:
        out_sub = f"i * {n} + j"
    out_c = _c_type(view.out_dtype.kind, view.out_dtype.bits)
    acc_c = _acc_c(kernel, "matmul")
    inputs = _kernel_inputs(view)
    input_c_types = [_c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in inputs]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        "",
        f"void kernel({params}) {{",
    ]
    depth = 0

    def ind():
        return "  " * (depth + 1)

    for t, dim in enumerate(batch):
        lines.append(f"{ind()}for (int64_t b{t} = 0; b{t} < {dim}; ++b{t}) {{")
        depth += 1
    lines.append(f"{ind()}for (int64_t i = 0; i < {m}; ++i) {{")
    depth += 1
    lines.append(f"{ind()}for (int64_t j = 0; j < {n}; ++j) {{")
    depth += 1
    body = ind()
    lines.append(f"{body}{acc_c} acc = 0;")
    lines.append(f"{body}for (int64_t kk = 0; kk < {k}; ++kk) {{")
    kkbody = body + "  "
    a_pre, a_val = _matmul_operand_value(view, "a", bvars + ["i", "kk"], kkbody)
    b_pre, b_val = _matmul_operand_value(view, "b", bvars + ["kk", "j"], kkbody)
    lines.extend(a_pre)
    lines.extend(b_pre)
    lines.append(f"{kkbody}acc += ({acc_c}){a_val} * ({acc_c}){b_val};")
    lines.append(f"{body}}}")
    if view.epilogue is not None:
        epi = view.epilogue
        temp_c = _c_type(epi.out_dtype.kind, epi.out_dtype.bits)
        lines.append(f"{body}{temp_c} acc_out = ({temp_c})acc;")
        index_exprs = _input_index_exprs(epi.inputs, epi.out_shape, bvars + ["i", "j"])
        for t_idx, (op, left, right) in enumerate(epi.ops):
            lines.append(
                f"{body}{temp_c} t{t_idx} = "
                f"{_render_op(op, left, right, epi, index_exprs, acc_name='acc_out')};"
            )
        last = epi.out_ref[1]
        lines.append(f"{body}out[{out_sub}] = ({out_c})t{last};")
    else:
        lines.append(f"{body}out[{out_sub}] = ({out_c})acc;")
    while depth:
        depth -= 1
        lines.append(f"{'  ' * (depth + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _reduction_cell_lines(
    kernel, cell_indent, unit, out_c, acc_c, kept, reduced, kind_name
):
    lines = []
    if kernel.reduce.kind is Op.SUM:
        lines.append(f"{cell_indent}{acc_c} acc = 0;")
    else:
        try:
            lowest = _MINIMUM[(kernel.out_dtype.kind, kernel.out_dtype.bits)]
        except KeyError:
            raise UnsupportedKernel(
                f"max has no minimum for dtype {kernel.out_dtype}"
            ) from None
        lines.append(f"{cell_indent}{acc_c} acc = {lowest};")
    for pos, ax in enumerate(reduced):
        dim = kernel.loop_shape[ax]
        lines.append(
            f"{cell_indent}{unit * pos}for (int64_t i{ax} = 0; i{ax} < {dim}; ++i{ax}) {{"
        )
    inner = cell_indent + unit * len(reduced)
    index_exprs = _input_index_exprs(kernel.inputs, kernel.loop_shape)
    temp_c = out_c
    for j, (op, left, right) in enumerate(kernel.ops):
        lines.append(
            f"{inner}{temp_c} t{j} = {_render_op(op, left, right, kernel, index_exprs)};"
        )
    value = _render_ref(kernel.out_ref, kernel, index_exprs)
    folded = f"({value})" if kernel.ops else value
    if kernel.reduce.kind is Op.SUM:
        lines.append(f"{inner}acc += ({acc_c}){folded};")
    else:
        lines.append(f"{inner}{acc_c} v = ({acc_c}){folded};")
        lines.append(f"{inner}if (v > acc) acc = v;")
    for pos in reversed(range(len(reduced))):
        lines.append(f"{cell_indent}{unit * pos}}}")
    out_terms = [f"(i{ax}*{st})" for ax, st in zip(kept, kernel.out_strides)]
    out_idx = " + ".join(out_terms) if out_terms else "0"
    if kernel.epilogue is not None:
        epi = kernel.epilogue
        epi_index = _input_index_exprs(
            kernel.inputs, kernel.out_shape, [f"i{ax}" for ax in kept]
        )
        epi_lines, result = _epilogue_chain_lines(
            epi,
            kernel.inputs,
            kernel.out_shape,
            kernel.out_dtype,
            kind_name,
            epi_index,
            cell_indent,
            "acc",
        )
        lines.extend(epi_lines)
        lines.append(f"{cell_indent}out[{out_idx}] = ({out_c}){result};")
    else:
        lines.append(f"{cell_indent}out[{out_idx}] = ({out_c})acc;")
    return lines


def _lower_reduction(kernel):
    """Emit the reduction form: per-output accumulators with the epilogue inline.

    Output (kept) axes are the outer loops and reduced axes are inner. Each
    output cell accumulates in a register of `_acc_c(kernel, "reduce")`, and
    its epilogue chain applies to that accumulator before the single store, so
    no second pass rereads the output.
    """
    rank = len(kernel.loop_shape)
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = _acc_c(kernel, "reduce")
    reduce_axes = set(kernel.reduce.axes)
    kept = [i for i in range(rank) if i not in reduce_axes]
    reduced = [i for i in range(rank) if i in reduce_axes]
    kind_name = kernel.reduce.kind.name.lower()

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in kernel.inputs
    ]
    params = ", ".join(
        [f"{out_c} *out"] + [f"{t} *in{i}" for i, t in enumerate(input_c_types)]
    )
    lines.append(f"void kernel({params}) {{")
    indent = "  "
    for pos, ax in enumerate(kept):
        dim = kernel.loop_shape[ax]
        lines.append(
            f"{indent * (pos + 1)}for (int64_t i{ax} = 0; i{ax} < {dim}; ++i{ax}) {{"
        )
    body = indent * (len(kept) + 1)
    lines.extend(
        _reduction_cell_lines(
            kernel, body, indent, out_c, acc_c, kept, reduced, kind_name
        )
    )
    for pos in reversed(range(len(kept))):
        lines.append(f"{indent * (pos + 1)}}}")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _lower_reduction_threaded(kernel, nthreads):
    rank = len(kernel.loop_shape)
    reduce_axes = set(kernel.reduce.axes)
    kept = [i for i in range(rank) if i not in reduce_axes]
    reduced = [i for i in range(rank) if i in reduce_axes]
    if not kept:
        return _lower_reduction(kernel)
    serial_src = _lower_reduction(kernel)
    suffix = hashlib.sha256(f"{serial_src}|er|{nthreads}".encode()).hexdigest()[:12]
    ctx_name = f"mu_er_ctx_{suffix}"
    worker_name = f"mu_er_worker_{suffix}"
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    acc_c = _acc_c(kernel, "reduce")
    kind_name = kernel.reduce.kind.name.lower()
    input_c_types = [
        _c_type(b.buffer.dtype.kind, b.buffer.dtype.bits) for b in kernel.inputs
    ]
    param_names = ["out"] + [f"in{i}" for i in range(len(input_c_types))]
    param_types = [out_c] + input_c_types
    params = ", ".join(f"{ty} *{nm}" for ty, nm in zip(param_types, param_names))
    total = 1
    for ax in kept:
        total *= kernel.loop_shape[ax]
    body = "    "
    lines = [
        "#include <stdint.h>",
        "#include <math.h>",
        "#include <dispatch/dispatch.h>",
        "",
    ]
    lines.append("typedef struct {")
    for ty, nm in zip(param_types, param_names):
        lines.append(f"  {ty} *{nm};")
    lines.append("  int64_t total;")
    lines.append("  int64_t chunk;")
    lines.append(f"}} {ctx_name};")
    lines.append("")
    lines.append(f"static void {worker_name}(void *p, size_t mu_t) {{")
    lines.append(f"  {ctx_name} *c = ({ctx_name} *)p;")
    for ty, nm in zip(param_types, param_names):
        lines.append(f"  {ty} *{nm} = c->{nm};")
    lines.append("  int64_t r0 = (int64_t)mu_t * c->chunk;")
    lines.append("  int64_t r1 = r0 + c->chunk;")
    lines.append("  if (r1 > c->total) r1 = c->total;")
    lines.append("  if (r0 >= r1) return;")
    lines.append("  for (int64_t r = r0; r < r1; ++r) {")
    lines.append(f"{body}int64_t _rem = r;")
    for pos in reversed(range(len(kept))):
        ax = kept[pos]
        dim = kernel.loop_shape[ax]
        if pos == 0:
            lines.append(f"{body}int64_t i{ax} = _rem;")
        else:
            lines.append(f"{body}int64_t i{ax} = _rem % {dim};")
            lines.append(f"{body}_rem /= {dim};")
    lines.extend(
        _reduction_cell_lines(
            kernel, body, "  ", out_c, acc_c, kept, reduced, kind_name
        )
    )
    lines.append("  }")
    lines.append("}")
    lines.append("")
    lines.append(f"void kernel({params}) {{")
    lines.append(f"  {ctx_name} c;")
    for nm in param_names:
        lines.append(f"  c.{nm} = {nm};")
    lines.append(f"  c.total = {total};")
    lines.append(f"  c.chunk = (c.total + {nthreads} - 1) / {nthreads};")
    lines.append(
        f"  dispatch_apply_f({nthreads}, dispatch_get_global_queue(0, 0), &c, {worker_name});"
    )
    lines.append("}")
    return "\n".join(lines) + "\n"


def _thread_suffix(kernel, tiles, nthreads) -> str:
    """Deterministic C identifier suffix per threaded matmul variant.

    Hash of the variant identity (shape, strides, epilogue, tiles, threads) so
    bundled threaded kernels never collide on worker/context names.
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
    acc_c = _acc_c(kernel, "matmul")
    a_c = _c_type(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)
    b_c = _c_type(kernel.b.buffer.dtype.kind, kernel.b.buffer.dtype.bits)
    a_strides, a_off = kernel.a.strides, kernel.a.offset
    b_strides, b_off = kernel.b.strides, kernel.b.offset

    lines = ["#include <stdint.h>", "#include <math.h>", ""]
    aliased = kernel.a is kernel.b
    pro = kernel.prologue
    epi = kernel.epilogue
    if epi is None and pro is None:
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
    lines.append(f"{ind}{B}for (int64_t i0 = 0; i0 < {m}; i0 += {tm}) {{")
    lines.append(f"{ind}{B}  for (int64_t j0 = 0; j0 < {n}; j0 += {tn}) {{")
    t_body = f"{ind}{B}    "
    lines.append(f"{t_body}{acc_c} tile[{tm * tn}];")
    lines.append(f"{t_body}for (int64_t t = 0; t < {tm * tn}; ++t) tile[t] = 0;")
    lines.append(f"{t_body}for (int64_t k0 = 0; k0 < {k}; k0 += {tk}) {{")
    lines.append(
        f"{t_body}  for (int64_t i = i0; i < ((i0 + {tm}) < {m} ? (i0 + {tm}) : {m}); ++i) {{"
    )
    lines.append(
        f"{t_body}    for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    kk_body = f"{t_body}      "
    lines.append(
        f"{kk_body}for (int64_t kk = k0; kk < ((k0 + {tk}) < {k} ? (k0 + {tk}) : {k}); ++kk) {{"
    )
    eff_body = f"{kk_body}  "
    slot = f"tile[(i - i0) * {tn} + (j - j0)]"
    if pro is None and epi is None:
        a_idx = _addr("in0", a_strides, a_off, bvars + ["i", "kk"])
        b_idx = _addr(
            "in0" if aliased else "in1", b_strides, b_off, bvars + ["kk", "j"]
        )
        lines.append(f"{eff_body}{slot} += ({acc_c}){a_idx} * ({acc_c}){b_idx};")
    else:
        a_pre, a_val = _matmul_operand_value(kernel, "a", bvars + ["i", "kk"], eff_body)
        b_pre, b_val = _matmul_operand_value(kernel, "b", bvars + ["kk", "j"], eff_body)
        lines.extend(a_pre)
        lines.extend(b_pre)
        lines.append(f"{eff_body}{slot} += ({acc_c}){a_val} * ({acc_c}){b_val};")
    lines.append(f"{kk_body}}}")
    lines.append(f"{t_body}    }}")
    lines.append(f"{t_body}  }}")
    lines.append(f"{t_body}}}")
    # Epilogue and the single store, after all k tiles of the block.
    lines.append(
        f"{t_body}for (int64_t i = i0; i < ((i0 + {tm}) < {m} ? (i0 + {tm}) : {m}); ++i) {{"
    )
    lines.append(
        f"{t_body}  for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    store_body = f"{t_body}    "
    lines.append(f"{store_body}{acc_c} acc = {slot};")
    if epi is not None:
        epi_index = _input_index_exprs(epi.inputs, out_shape_full, bvars + ["i", "j"])
        epi_lines, result = _epilogue_chain_lines(
            epi,
            epi.inputs,
            out_shape_full,
            kernel.out_dtype,
            "matmul",
            epi_index,
            store_body,
            "acc",
        )
        lines.extend(epi_lines)
        lines.append(f"{store_body}out[{out_sub}] = ({out_c}){result};")
    else:
        lines.append(f"{store_body}out[{out_sub}] = ({out_c})acc;")
    lines.append(f"{t_body}  }}")
    lines.append(f"{t_body}}}")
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
    acc_c = _acc_c(kernel, "matmul")
    a_c = _c_type(kernel.a.buffer.dtype.kind, kernel.a.buffer.dtype.bits)
    b_c = _c_type(kernel.b.buffer.dtype.kind, kernel.b.buffer.dtype.bits)
    a_strides, a_off = kernel.a.strides, kernel.a.offset
    b_strides, b_off = kernel.b.strides, kernel.b.offset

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
    lines.append(f"{B1}  for (int64_t j0 = 0; j0 < {n}; j0 += {tn}) {{")
    lines.append(f"{B1}    {acc_c} tile[{tn}];")
    lines.append(f"{B1}    for (int64_t t = 0; t < {tn}; ++t) tile[t] = 0;")
    lines.append(f"{B1}    for (int64_t k0 = 0; k0 < {k}; k0 += {tk}) {{")
    lines.append(
        f"{B1}      for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    lines.append(
        f"{B1}        for (int64_t kk = k0; kk < ((k0 + {tk}) < {k} ? (k0 + {tk}) : {k}); ++kk) {{"
    )
    # Per-row form has no i0/i tiling on the owned row; i is the decoded row.
    kk_body = f"{B1}          "
    slot = "tile[j - j0]"
    if pro is None and epi is None:
        a_idx = _addr("in0", a_strides, a_off, bvars + ["i", "kk"])
        b_idx = _addr(
            "in0" if aliased else "in1", b_strides, b_off, bvars + ["kk", "j"]
        )
        lines.append(f"{kk_body}{slot} += ({acc_c}){a_idx} * ({acc_c}){b_idx};")
    else:
        a_pre, a_val = _matmul_operand_value(kernel, "a", bvars + ["i", "kk"], kk_body)
        b_pre, b_val = _matmul_operand_value(kernel, "b", bvars + ["kk", "j"], kk_body)
        lines.extend(a_pre)
        lines.extend(b_pre)
        lines.append(f"{kk_body}{slot} += ({acc_c}){a_val} * ({acc_c}){b_val};")
    lines.append(f"{B1}        }}")
    lines.append(f"{B1}      }}")
    lines.append(f"{B1}    }}")
    lines.append(
        f"{B1}    for (int64_t j = j0; j < ((j0 + {tn}) < {n} ? (j0 + {tn}) : {n}); ++j) {{"
    )
    body = f"{B1}      "
    lines.append(f"{body}{acc_c} acc = {slot};")
    if epi is not None:
        epi_index = _input_index_exprs(epi.inputs, out_shape_full, bvars + ["i", "j"])
        epi_lines, result = _epilogue_chain_lines(
            epi,
            epi.inputs,
            out_shape_full,
            kernel.out_dtype,
            "matmul",
            epi_index,
            body,
            "acc",
        )
        lines.extend(epi_lines)
        lines.append(f"{body}out[{out_sub}] = ({out_c}){result};")
    else:
        lines.append(f"{body}out[{out_sub}] = ({out_c})acc;")
    lines.append(f"{B1}    }}")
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


def _lower_write(kernel):
    """Zero the full output, then write the strided input at `dim`/`start`.

    The output is a fresh contiguous buffer. The zero pass does not rely on
    the allocator: an arena or a reused slot must still leave untouched
    elements at zero.
    """
    a = kernel.inputs[0]
    out_c = _c_type(kernel.out_dtype.kind, kernel.out_dtype.bits)
    in_c = _c_type(a.dtype.kind, a.dtype.bits)
    rank = len(a.shape)
    out_numel = 1
    for d in kernel.out_shape:
        out_numel *= d
    lines = ["#include <stdint.h>", ""]
    lines.append(f"void kernel({out_c} *out, {in_c} *in0) {{")
    lines.append(f"  for (int64_t o = 0; o < {out_numel}; ++o) out[o] = 0;")
    indent = "  "
    for j, dim in enumerate(a.shape):
        lines.append(
            f"{indent * (j + 1)}for (int64_t i{j} = 0; i{j} < {dim}; ++i{j}) {{"
        )
    body = indent * (rank + 1)
    dst_terms = []
    for j, stride in enumerate(kernel.out_strides):
        pos = f"(i{j} + {kernel.write.start})" if j == kernel.write.dim else f"i{j}"
        dst_terms.append(f"({pos}*{stride})")
    src_terms = [f"(i{j}*{s})" for j, s in enumerate(a.strides)]
    if a.offset:
        src_terms.append(str(a.offset))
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
