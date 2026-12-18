"""Region builders for the legacy composed group forms (Stage 3.5a-2).

These translate the existing executable group descriptions (elementwise,
reduction, matmul with prologue/epilogue, write/PAD, and copy/view
materialization) into `Region` programs. They are not wired into the default
route yet; the current `Kernel` lowering remains the reference during the A/B
slice.
"""

from __future__ import annotations

from typing import Any

from mu.dim import strides_for_shape
from mu.dtype import dtypes
from mu.kernel_ir import Kernel, build_kernel
from mu.region_ir import (
    Axis,
    Buffer,
    Const,
    Elem,
    For,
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
)

__all__ = [
    "build_region",
    "copy_region",
    "elementwise_multi_region",
    "elementwise_region",
    "matmul_region",
    "reduction_region",
    "region_from_kernel",
    "write_region",
]

_DTYPE_BY_KIND_BITS = {
    ("bool", 1): dtypes.bool,
    ("int", 8): dtypes.int8,
    ("int", 16): dtypes.int16,
    ("int", 32): dtypes.int32,
    ("int", 64): dtypes.int64,
    ("float", 16): dtypes.float16,
    ("float", 32): dtypes.float32,
    ("float", 64): dtypes.float64,
}


def _dtype(kind: str, bits: int) -> Any:
    try:
        return _DTYPE_BY_KIND_BITS[(kind, bits)]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {kind}{bits} in region builder") from exc


def _cint(value: Any) -> int:
    """Concrete integer from a legacy kernel descriptor (symbols already resolved)."""
    return int(value)


def _input_buffer(kb, name: str) -> Buffer:
    return Buffer(
        name,
        tuple(_cint(d) for d in kb.shape),
        tuple(_cint(d) for d in kb.strides),
        kb.buffer.dtype,
        space="global",
        offset=_cint(kb.offset),
    )


def _out_buffer(name: str, shape, dtype: Any) -> Buffer:
    shape = tuple(_cint(d) for d in shape)
    return Buffer(
        name,
        shape,
        tuple(_cint(s) for s in strides_for_shape(shape)),
        dtype,
        space="global",
    )


def _input_load_index(kb, out_shape, axis_names, *, include_offset=True) -> Index:
    """Affine Index addressing `kb` at `out_shape` coordinates (broadcast)."""
    rank = len(out_shape)
    pad = rank - len(kb.shape)
    terms = []
    for j in range(rank):
        if j < pad:
            continue
        dim_in = kb.shape[j - pad]
        if dim_in == 1 and out_shape[j] != 1:
            continue
        stride = kb.strides[j - pad]
        if stride:
            terms.append((axis_names[j], _cint(stride)))
    offset = _cint(kb.offset) if include_offset else 0
    return Index(tuple(terms), offset)


def _nested_for(axes: list[Axis], body: tuple) -> list:
    stmts = body
    for axis in reversed(axes):
        stmts = (For(axis, tuple(stmts)),)
    return list(stmts)


def _ref_tree(
    ops,
    node_dtypes,
    out_ref,
    *,
    default_dtype,
    load_value,
    acc_value=None,
):
    cache: dict[int, Any] = {}

    def build(ref):
        tag = ref[0]
        if tag == "tmp":
            idx = ref[1]
            if idx not in cache:
                op, left, right = ops[idx]
                dtype = (
                    _dtype(*node_dtypes[idx])
                    if node_dtypes is not None
                    else default_dtype
                )
                args = [build(left)]
                if right is not None:
                    args.append(build(right))
                cache[idx] = Elem(op, tuple(args), dtype)
            return cache[idx]
        if tag == "buf":
            return load_value(ref[1])
        if tag == "lit":
            _, value, kind, bits = ref
            dtype = _dtype(kind, bits)
            if isinstance(value, bool):
                value = _cint(value)
            return Const(value, dtype)
        if tag == "acc":
            if acc_value is None:
                raise ValueError("acc_ref used outside an epilogue")
            return acc_value()
        raise ValueError(f"unsupported kernel ref {ref!r}")

    return build(out_ref)


def _ref_value_no_let(ref, *, load_value, acc_value=None):
    tag = ref[0]
    if tag == "buf":
        return load_value(ref[1])
    if tag == "lit":
        _, value, kind, bits = ref
        dtype = _dtype(kind, bits)
        if isinstance(value, bool):
            value = _cint(value)
        return Const(value, dtype)
    if tag == "acc":
        if acc_value is None:
            raise ValueError("acc_ref used outside an epilogue")
        return acc_value()
    raise ValueError(f"unsupported kernel ref {ref!r}")


def _legacy_acc_dtype(kernel: Kernel, stage: str) -> Any:
    if kernel.acc_dtype is not None:
        return kernel.acc_dtype
    if stage == "reduce" and kernel.out_dtype.kind == "float":
        return dtypes.float64
    return kernel.out_dtype


def elementwise_region(kernel: Kernel) -> Region:
    """Build a degenerate region for one fused elementwise group."""
    out_shape = tuple(kernel.out_shape)
    rank = len(out_shape)
    axes = [Axis(f"i{j}", _cint(dim)) for j, dim in enumerate(out_shape)]
    out = _out_buffer("out", out_shape, kernel.out_dtype)
    inputs = [_input_buffer(kb, f"in{i}") for i, kb in enumerate(kernel.inputs)]
    axis_names = [ax.name for ax in axes]

    def load_value(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, out_shape, axis_names),
        )

    def value_ref(ref):
        if ref[0] == "tmp":
            return Ref(f"t{ref[1]}")
        return _ref_value_no_let(ref, load_value=load_value)

    body: list[Any] = []
    for j, (op, left, right) in enumerate(kernel.ops):
        dtype = _dtype(*kernel.node_dtypes[j])
        args = [value_ref(left)]
        if right is not None:
            args.append(value_ref(right))
        body.append(Let(f"t{j}", Elem(op, tuple(args), dtype)))
    out_terms = tuple(
        (axis_names[j], _cint(kernel.out_strides[j]))
        for j in range(rank)
        if _cint(kernel.out_strides[j])
    )
    body.append(Store(out, Index(out_terms), value_ref(kernel.out_ref)))
    stmts = _nested_for(axes, tuple(body))
    return Region(
        "elementwise",
        buffers=(out, *inputs),
        body=tuple(stmts),
    )


def elementwise_multi_region(nodes, terminals, resolve_input) -> Region:
    """Build one multi-output region for an elementwise group's terminals."""
    nodes = list(nodes)
    terminals = list(terminals)
    if not terminals:
        raise ValueError("elementwise_multi_region needs at least one terminal")
    kernel = build_kernel(nodes, terminals[0], resolve_input)
    if (
        kernel.matmul is not None
        or kernel.reduce is not None
        or kernel.write is not None
    ):
        raise ValueError("elementwise_multi_region needs an elementwise group")
    out_shape = tuple(kernel.out_shape)
    rank = len(out_shape)
    axes = [Axis(f"i{j}", _cint(dim)) for j, dim in enumerate(out_shape)]
    axis_names = [ax.name for ax in axes]
    outputs = []
    for t_idx, terminal in enumerate(terminals):
        if terminal not in nodes:
            raise ValueError("multi-output terminal is not in the group")
        outputs.append(
            _out_buffer(f"out{t_idx}", tuple(terminal.shape), terminal.dtype)
        )
    inputs = [_input_buffer(kb, f"in{i}") for i, kb in enumerate(kernel.inputs)]

    def load_value(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, out_shape, axis_names),
        )

    def value_ref(ref):
        if ref[0] == "tmp":
            return Ref(f"t{ref[1]}")
        return _ref_value_no_let(ref, load_value=load_value)

    body: list[Any] = []
    for j, (op, left, right) in enumerate(kernel.ops):
        dtype = _dtype(*kernel.node_dtypes[j])
        args = [value_ref(left)]
        if right is not None:
            args.append(value_ref(right))
        body.append(Let(f"t{j}", Elem(op, tuple(args), dtype)))
    for terminal, out in zip(terminals, outputs):
        idx = nodes.index(terminal)
        out_terms = tuple(
            (axis_names[j], _cint(strides_for_shape(tuple(terminal.shape))[j]))
            for j in range(len(terminal.shape))
            if _cint(strides_for_shape(tuple(terminal.shape))[j])
        )
        if len(terminal.shape) != rank:
            raise ValueError("multi-output terminals must share the group shape")
        body.append(Store(out, Index(out_terms), Ref(f"t{idx}")))
    stmts = _nested_for(axes, tuple(body))
    return Region(
        "elementwise_multi",
        buffers=(*outputs, *inputs),
        body=tuple(stmts),
        n_outputs=len(outputs),
    )


def reduction_region(kernel: Kernel) -> Region:
    """Build a degenerate region for one reduction group (prologue+epilogue)."""
    rank = len(kernel.loop_shape)
    out_shape = tuple(kernel.out_shape)
    reduce_axes = set(kernel.reduce.axes)
    kept = [i for i in range(rank) if i not in reduce_axes]
    reduced = [i for i in range(rank) if i in reduce_axes]
    loop_names = [f"i{j}" for j in range(rank)]
    out = _out_buffer("out", out_shape, kernel.out_dtype)
    inputs = [_input_buffer(kb, f"in{i}") for i, kb in enumerate(kernel.inputs)]

    def body_load(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, kernel.loop_shape, loop_names),
        )

    of = _ref_tree(
        kernel.ops,
        kernel.node_dtypes,
        kernel.out_ref,
        default_dtype=kernel.out_dtype,
        load_value=body_load,
    )
    red_axes = [
        Axis(f"i{ax}", _cint(kernel.loop_shape[ax]), kind="reduction") for ax in reduced
    ]
    red_axis = red_axes[0] if len(red_axes) == 1 else tuple(red_axes)
    reduce_stmt = Reduce(
        "red",
        kernel.reduce.kind,
        red_axis,
        of,
        kernel.out_dtype,
        _legacy_acc_dtype(kernel, "reduce"),
    )

    out_axis_names = [f"i{ax}" for ax in kept]

    def epi_load(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, out_shape, out_axis_names),
        )

    if kernel.epilogue is not None:
        epi_value = _ref_tree(
            kernel.epilogue.ops,
            None,
            kernel.epilogue.out_ref,
            default_dtype=kernel.out_dtype,
            load_value=epi_load,
            acc_value=lambda: Ref("red"),
        )
    else:
        epi_value = Ref("red")
    out_terms = tuple(
        (f"i{ax}", _cint(st)) for ax, st in zip(kept, kernel.out_strides) if _cint(st)
    )
    body = (reduce_stmt, Store(out, Index(out_terms), epi_value))
    kept_axes = [Axis(f"i{ax}", _cint(kernel.loop_shape[ax])) for ax in kept]
    stmts = _nested_for(kept_axes, body)
    return Region(
        "reduction",
        buffers=(out, *inputs),
        body=tuple(stmts),
    )


def matmul_region(kernel: Kernel) -> Region:
    """Build a degenerate region for one matmul group (prologue/epilogue)."""
    mm = kernel.matmul
    assert mm is not None
    batch = list(mm.batch_shape)
    batch_names = [f"b{t}" for t in range(len(batch))]
    out_shape = tuple(kernel.out_shape)
    out_strides = tuple(strides_for_shape(out_shape))
    out = _out_buffer("out", out_shape, kernel.out_dtype)
    inputs = [_input_buffer(kb, f"in{i}") for i, kb in enumerate(kernel.inputs)]

    prologue_side = mm.prologue_side if mm.prologue is not None else None

    def operand_buffer(side: str, operand_kb, input_index):
        if mm.prologue is not None and prologue_side == side:
            shape = tuple(_cint(d) for d in operand_kb.shape)
            strides = tuple(_cint(s) for s in strides_for_shape(shape))
            return Buffer(
                f"__{side}_operand",
                shape,
                strides,
                operand_kb.dtype,
                space="global",
            )
        return inputs[input_index]

    a_buf = operand_buffer("a", mm.a, mm.a_index)
    b_buf = operand_buffer("b", mm.b, mm.b_index)

    def operand_expr(side: str, operand_kb, operand_shape):
        if mm.prologue is None or prologue_side != side:
            return None
        axes = batch_names + (
            [MM_ROW_AXIS, MM_K_AXIS] if side == "a" else [MM_K_AXIS, MM_COL_AXIS]
        )

        def load_value(idx: int):
            kb = kernel.inputs[idx]
            return Load(
                inputs[idx],
                _input_load_index(kb, operand_shape, axes),
            )

        return _ref_tree(
            mm.prologue.ops,
            None,
            mm.prologue.out_ref,
            default_dtype=operand_kb.dtype,
            load_value=load_value,
        )

    a_expr = operand_expr("a", mm.a, tuple(mm.a.shape))
    b_expr = operand_expr("b", mm.b, tuple(mm.b.shape))

    out_axes = batch_names + [MM_ROW_AXIS, MM_COL_AXIS]

    def epi_load(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, out_shape, out_axes),
        )

    epilogue = None
    if kernel.epilogue is not None:
        epilogue = _ref_tree(
            kernel.epilogue.ops,
            None,
            kernel.epilogue.out_ref,
            default_dtype=kernel.out_dtype,
            load_value=epi_load,
            acc_value=lambda: Ref(MM_ACCUM),
        )

    def base_index(side: str, operand_kb, operand_input_index) -> Index:
        if mm.prologue is not None and prologue_side == side:
            return Index()
        terms = tuple(
            (batch_names[t], _cint(operand_kb.strides[t]))
            for t in range(len(batch))
            if _cint(operand_kb.strides[t])
        )
        return Index(terms, _cint(operand_kb.offset))

    a_stride_pair = (
        (_cint(mm.a.strides[-2]), _cint(mm.a.strides[-1]))
        if a_expr is not None
        else (_cint(a_buf.strides[-2]), _cint(a_buf.strides[-1]))
    )
    # Direct operands take their inner strides from the original descriptor.
    if a_expr is None:
        a_stride_pair = (_cint(mm.a.strides[-2]), _cint(mm.a.strides[-1]))
    if b_expr is None:
        b_stride_pair = (_cint(mm.b.strides[-2]), _cint(mm.b.strides[-1]))
    else:
        b_stride_pair = (_cint(mm.b.strides[-2]), _cint(mm.b.strides[-1]))

    c_index = Index(
        tuple(
            (batch_names[t], _cint(out_strides[t]))
            for t in range(len(batch))
            if _cint(out_strides[t])
        )
    )
    stage = Matmul(
        a_buf,
        b_buf,
        out,
        _cint(mm.m),
        _cint(mm.n),
        _cint(mm.k),
        base_index("a", mm.a, mm.a_index),
        base_index("b", mm.b, mm.b_index),
        c_index,
        a_stride_pair,
        b_stride_pair,
        (_cint(out_strides[-2]), _cint(out_strides[-1])),
        _legacy_acc_dtype(kernel, "matmul"),
        a_expr=a_expr,
        b_expr=b_expr,
        epilogue=epilogue,
        accumulate=False,
    )
    batch_axes = [Axis(name, _cint(extent)) for name, extent in zip(batch_names, batch)]
    stmts = _nested_for(batch_axes, (stage,))
    return Region("matmul", buffers=(out, *inputs), body=tuple(stmts))


def write_region(kernel: Kernel) -> Region:
    """Build a degenerate region for the `narrow` adjoint write (PAD)."""
    write = kernel.write
    assert write is not None
    a_kb = kernel.inputs[0]
    out_shape = tuple(kernel.out_shape)
    out = _out_buffer("out", out_shape, kernel.out_dtype)
    inp = _input_buffer(a_kb, "in0")
    zero_axes = [Axis(f"z{j}", _cint(dim)) for j, dim in enumerate(out_shape)]
    zero_terms = tuple(
        (f"z{j}", _cint(st))
        for j, st in enumerate(strides_for_shape(out_shape))
        if _cint(st)
    )
    zero = Store(out, Index(zero_terms), Const(0.0, kernel.out_dtype))
    zero_stmts = _nested_for(zero_axes, (zero,))

    copy_axes = [Axis(f"i{j}", _cint(dim)) for j, dim in enumerate(a_kb.shape)]
    src = Load(
        inp,
        Index(
            tuple(
                (f"i{j}", _cint(stride))
                for j, stride in enumerate(a_kb.strides)
                if _cint(stride)
            ),
            _cint(a_kb.offset),
        ),
    )
    dst_terms = tuple(
        (f"i{j}", _cint(st)) for j, st in enumerate(kernel.out_strides) if _cint(st)
    )
    dst_offset = _cint(write.start) * _cint(kernel.out_strides[write.dim])
    copy_stmts = _nested_for(
        copy_axes,
        (Store(out, Index(dst_terms, dst_offset), src),),
    )
    return Region(
        "write",
        buffers=(out, inp),
        body=tuple(zero_stmts + copy_stmts),
    )


def copy_region(
    out_shape,
    in_strides,
    in_offset: int,
    in_dtype: Any,
    out_dtype: Any | None = None,
) -> Region:
    """Build a degenerate region for a strided-view contiguous copy."""
    shape = tuple(_cint(d) for d in out_shape)
    out = _out_buffer("out", shape, out_dtype or in_dtype)
    inp = Buffer(
        "in",
        shape,
        tuple(_cint(s) for s in in_strides),
        in_dtype,
        space="global",
    )
    axes = [Axis(f"i{j}", dim) for j, dim in enumerate(shape)]
    in_terms = tuple((f"i{j}", _cint(s)) for j, s in enumerate(in_strides) if _cint(s))
    out_terms = tuple(
        (f"i{j}", _cint(s)) for j, s in enumerate(strides_for_shape(shape)) if _cint(s)
    )
    body = (
        Store(
            out,
            Index(out_terms),
            Load(inp, Index(in_terms, _cint(in_offset))),
        ),
    )
    stmts = _nested_for(axes, body)
    return Region("copy", buffers=(out, inp), body=tuple(stmts))


def region_from_kernel(kernel: Kernel) -> Region:
    """Dispatch one legacy `Kernel` descriptor to its region builder."""
    if kernel.write is not None:
        return write_region(kernel)
    if kernel.matmul is not None:
        return matmul_region(kernel)
    if kernel.reduce is not None:
        return reduction_region(kernel)
    return elementwise_region(kernel)


def build_region(nodes, terminal, resolve_input) -> Region:
    """Build a region program for one legacy scheduled group terminal."""
    kernel = build_kernel(list(nodes), terminal, resolve_input)
    return region_from_kernel(kernel)
