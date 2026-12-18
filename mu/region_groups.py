"""Region builders for the legacy composed group forms (Stage 3.5a-2).

These translate the existing executable group descriptions (elementwise,
reduction, matmul with prologue/epilogue, write/PAD, and copy/view
materialization) into `Region` programs. They are not wired into the default
route yet; the current `Kernel` lowering remains the reference during the A/B
slice.
"""

from __future__ import annotations

from typing import Any

from mu.dim import resolve, strides_for_shape
from mu.dtype import dtypes
from mu.kernel_ir import (
    Kernel,
    UnsupportedKernel,
    bound_input_nodes,
    build_kernel,
    split_matmul_group,
    split_reduction_group,
)
from mu.stitch import FAMILY, Op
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

    out_axis_names = [f"i{ax}" for ax in kept]

    def epi_load(idx: int):
        kb = kernel.inputs[idx]
        return Load(
            inputs[idx],
            _input_load_index(kb, out_shape, out_axis_names),
        )

    out_terms = tuple(
        (f"i{ax}", _cint(st)) for ax, st in zip(kept, kernel.out_strides) if _cint(st)
    )

    def build_epi(acc_ref_name: str):
        if kernel.epilogue is not None:
            return _ref_tree(
                kernel.epilogue.ops,
                None,
                kernel.epilogue.out_ref,
                default_dtype=kernel.out_dtype,
                load_value=epi_load,
                acc_value=lambda: Ref(acc_ref_name),
            )
        return Ref(acc_ref_name)

    # SUM over an empty reduced axis is the additive identity; axes=() is an
    # identity fold over each output cell.
    empty_reduce = any(_cint(kernel.loop_shape[ax]) == 0 for ax in reduced)
    if not reduced or empty_reduce:
        if empty_reduce and kernel.reduce.kind is not Op.SUM:
            raise ValueError("empty reduction is not a sum")
        if not reduced:
            value_expr = _ref_tree(
                kernel.ops,
                kernel.node_dtypes,
                kernel.out_ref,
                default_dtype=kernel.out_dtype,
                load_value=body_load,
            )
        else:
            value_expr = Const(0.0, kernel.out_dtype)
        cell_body = (
            Let("redval", value_expr),
            Store(out, Index(out_terms), build_epi("redval")),
        )
        kept_axes = [Axis(f"i{ax}", _cint(kernel.loop_shape[ax])) for ax in kept]
        stmts = _nested_for(kept_axes, cell_body)
        return Region(
            "reduction",
            buffers=(out, *inputs),
            body=tuple(stmts),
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
    epi_value = build_epi("red")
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
    batch_axes = [
        Axis(name, _cint(extent), kind="parallel")
        for name, extent in zip(batch_names, batch)
    ]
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


_SHAPE_CACHE: dict = {}
_STRIDES_CACHE: dict = {}
_LOAD_INDEX_CACHE: dict = {}
_BUFFER_CACHE: dict = {}
_AXIS_CACHE: dict = {}
_INDEX_CACHE: dict = {}


def _make_buffer(
    name: str,
    shape: tuple[int, ...],
    strides: tuple[int, ...],
    dtype: Any,
    space: str = "global",
    offset: int = 0,
) -> Buffer:
    key = (name, shape, strides, dtype, space, offset)
    cached = _BUFFER_CACHE.get(key)
    if cached is not None:
        return cached
    buf = Buffer(name, shape, strides, dtype, space=space, offset=offset)
    if len(_BUFFER_CACHE) >= 4096:
        _BUFFER_CACHE.clear()
    _BUFFER_CACHE[key] = buf
    return buf


def _make_axis(
    name: str,
    extent: int,
    kind: str = "serial",
) -> Axis:
    key = (name, extent, kind)
    cached = _AXIS_CACHE.get(key)
    if cached is not None:
        return cached
    axis = Axis(name, extent, kind=kind)
    if len(_AXIS_CACHE) >= 4096:
        _AXIS_CACHE.clear()
    _AXIS_CACHE[key] = axis
    return axis


def _make_index(terms: tuple, offset: int = 0) -> Index:
    key = (terms, offset)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    index = Index(terms, offset)
    if len(_INDEX_CACHE) >= 4096:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = index
    return index


def _cshape(shape) -> tuple[int, ...]:
    """Resolve a shape/strides tuple to concrete ints (fast path for ints)."""
    try:
        cached = _SHAPE_CACHE.get(shape)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    out = []
    for dim in shape:
        if type(dim) is int:
            out.append(dim)
        else:
            try:
                out.append(resolve(dim, {}))
            except KeyError as exc:
                raise UnsupportedKernel(f"symbolic shape {shape}: {exc}") from exc
    result = tuple(out)
    if type(shape) is tuple and all(type(d) is int for d in result):
        if len(_SHAPE_CACHE) >= 4096:
            _SHAPE_CACHE.clear()
        _SHAPE_CACHE[shape] = result
    return result


def _cdim(dim) -> int:
    if type(dim) is int:
        return dim
    try:
        return resolve(dim, {})
    except KeyError as exc:
        raise UnsupportedKernel(f"symbolic dim {dim!r}: {exc}") from exc


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    cached = _STRIDES_CACHE.get(shape)
    if cached is not None:
        return cached
    out = [0] * len(shape)
    stride = 1
    for i in range(len(shape) - 1, -1, -1):
        out[i] = stride
        dim = shape[i]
        if dim != 0:
            stride *= dim
    result = tuple(out)
    if len(_STRIDES_CACHE) >= 4096:
        _STRIDES_CACHE.clear()
    _STRIDES_CACHE[shape] = result
    return result


def _fast_out_buffer(name: str, shape: tuple[int, ...], dtype: Any) -> Buffer:
    return _make_buffer(name, shape, _contiguous_strides(shape), dtype)


def _const_from_resolved(resolved) -> Const:
    _, value, kind, bits = resolved
    if isinstance(value, bool):
        value = int(value)
    return Const(value, _dtype(kind, bits))


def _load_index_for(
    buf: Buffer,
    out_shape: tuple[int, ...],
    axis_names: list[str],
) -> Index:
    """Affine broadcast Index addressing `buf` at `out_shape` coordinates."""
    cache_key = (buf.shape, buf.strides, buf.offset, out_shape, tuple(axis_names))
    cached = _LOAD_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rank = len(out_shape)
    pad = rank - len(buf.shape)
    terms: list[tuple[str, int]] = []
    append = terms.append
    buf_shape = buf.shape
    buf_strides = buf.strides
    for j in range(rank):
        if j < pad:
            continue
        dim_in = buf_shape[j - pad]
        if dim_in == 1 and out_shape[j] != 1:
            continue
        stride = buf_strides[j - pad]
        if stride:
            append((axis_names[j], stride))
    result = _make_index(tuple(terms), buf.offset)
    if len(_LOAD_INDEX_CACHE) >= 4096:
        _LOAD_INDEX_CACHE.clear()
    _LOAD_INDEX_CACHE[cache_key] = result
    return result


def _resolve_inputs(bound, resolve, label: str):
    inputs: list[Buffer] = []
    index_of = {}
    for node in bound:
        resolved = resolve(node)
        if resolved[0] != "buf":
            raise UnsupportedKernel(f"{label} input must be a buffer")
        _, base, shape, strides, offset = resolved
        index_of[node] = len(inputs)
        inputs.append(
            _make_buffer(
                f"in{len(inputs)}",
                _cshape(shape),
                _cshape(strides),
                base.dtype,
                offset=_cdim(offset),
            )
        )
    return inputs, index_of


def _reaches_in_group(nodes_set, start, target) -> bool:
    seen = set()
    stack = [start]
    while stack:
        n = stack.pop()
        if n is target:
            return True
        if n in seen or n not in nodes_set:
            continue
        seen.add(n)
        stack.extend(n.inputs)
    return False


def _build_elementwise_region(nodes, terminal, resolve_input) -> Region:
    out_shape = _cshape(terminal.shape)
    rank = len(out_shape)
    axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(out_shape)]
    axis_names = [ax.name for ax in axes]
    out = _fast_out_buffer("out", out_shape, terminal.dtype)
    bound = bound_input_nodes(nodes)
    resolved_cache: dict = {}

    def resolve(node):
        r = resolved_cache.get(node)
        if r is None:
            r = resolve_input(node)
            resolved_cache[node] = r
        return r

    inputs, index_of = _resolve_inputs(bound, resolve, "elementwise")
    tmp_index = {node: i for i, node in enumerate(nodes)}

    def value(node):
        idx = tmp_index.get(node)
        if idx is not None:
            return Ref(f"t{idx}")
        idx = index_of.get(node)
        if idx is not None:
            buf = inputs[idx]
            return Load(buf, _load_index_for(buf, out_shape, axis_names))
        r = resolve(node)
        if r[0] == "lit":
            return _const_from_resolved(r)
        raise UnsupportedKernel(f"elementwise group cannot bind {node!r}")

    body: list[Any] = []
    for j, node in enumerate(nodes):
        args = [value(node.inputs[0])]
        if len(node.inputs) == 2:
            args.append(value(node.inputs[1]))
        body.append(
            Let(
                f"t{j}",
                Elem(node.op, tuple(args), node.dtype),
            )
        )
    out_terms = tuple(
        (axis_names[j], out.strides[j]) for j in range(rank) if out.strides[j]
    )
    body.append(Store(out, _make_index(out_terms), value(terminal)))
    return Region(
        "elementwise",
        buffers=(out, *inputs),
        body=tuple(_nested_for(axes, tuple(body))),
    )


def _build_reduction_region(nodes, terminal, resolve_input) -> Region:
    reds = [n for n in nodes if FAMILY.get(n.op) == "reduction"]
    if len(reds) != 1:
        raise UnsupportedKernel("reduction groups hold exactly one reduction")
    red = reds[0]
    if red.op not in (Op.SUM, Op.MAX):
        raise UnsupportedKernel(f"cannot compile {red.op}")
    if terminal is not red and FAMILY.get(terminal.op) != "elementwise":
        raise UnsupportedKernel(
            "reduction terminal must be the reduction or an elementwise consumer"
        )
    if red.dtype.kind == "bool":
        raise UnsupportedKernel(
            f"bool {red.op.name.lower()} has no defined lowering yet"
        )
    prologue_nodes, epilogue_nodes = split_reduction_group(nodes, red)
    in_group = set(nodes)
    if any(FAMILY.get(n.op) != "elementwise" for n in prologue_nodes):
        raise UnsupportedKernel("reduction prologue must be elementwise")
    epis: list = []
    if terminal is not red:
        if terminal not in epilogue_nodes:
            raise UnsupportedKernel(
                "reduction terminal is neither the reduction nor its consumer"
            )
        epis = [n for n in epilogue_nodes if _reaches_in_group(in_group, terminal, n)]
        if any(FAMILY.get(n.op) != "elementwise" for n in epis):
            raise UnsupportedKernel("reduction epilogue must be elementwise")
        red_out = _cshape(red.shape)
        if _cshape(terminal.shape) != red_out:
            raise UnsupportedKernel(
                f"reduction epilogue must end at a {red_out} elementwise node"
            )
        if (terminal.dtype.kind, terminal.dtype.bits) != (
            red.dtype.kind,
            red.dtype.bits,
        ):
            raise UnsupportedKernel("reduction epilogue must preserve dtype")
        epi_set = set(epis)
        for ep_node in epis:
            for i in ep_node.inputs:
                if i is red or i in epi_set:
                    continue
                if i in in_group:
                    raise UnsupportedKernel("reduction epilogue reads an internal node")
    for n in prologue_nodes + epis:
        if n.op is Op.DIV and {i.dtype.kind for i in n.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")
    (src,) = red.inputs
    loop_shape = _cshape(src.shape)
    out_shape = _cshape(red.shape)
    axes = tuple(red.arg)
    if len(axes) + len(out_shape) != len(loop_shape):
        raise ValueError(
            f"{red.op.name.lower()} axes {axes} do not match input "
            f"{loop_shape} -> output {out_shape}"
        )
    if red.op is Op.MAX and any(loop_shape[ax] == 0 for ax in axes):
        raise UnsupportedKernel("max over an empty axis is undefined")

    bind_nodes = (
        bound_input_nodes(nodes)
        if terminal is not red
        else bound_input_nodes(prologue_nodes + [red])
    )
    resolved_cache: dict = {}

    def resolve(node):
        r = resolved_cache.get(node)
        if r is None:
            r = resolve_input(node)
            resolved_cache[node] = r
        return r

    inputs, index_of = _resolve_inputs(bind_nodes, resolve, "reduction")
    rank = len(loop_shape)
    loop_names = [f"i{j}" for j in range(rank)]
    reduce_axes = set(axes)
    kept = [i for i in range(rank) if i not in reduce_axes]
    reduced = [i for i in range(rank) if i in reduce_axes]
    out_axis_names = [f"i{ax}" for ax in kept]
    out = _fast_out_buffer("out", out_shape, red.dtype)
    out_terms = tuple(
        (f"i{ax}", out.strides[pos]) for pos, ax in enumerate(kept) if out.strides[pos]
    )

    prologue_index = {n: i for i, n in enumerate(prologue_nodes)}

    def body_value(node, cache):
        idx = prologue_index.get(node)
        if idx is not None:
            cached = cache.get(node)
            if cached is not None:
                return cached
            n = prologue_nodes[idx]
            args = [body_value(n.inputs[0], cache)]
            if len(n.inputs) == 2:
                args.append(body_value(n.inputs[1], cache))
            elem = Elem(n.op, tuple(args), n.dtype)
            cache[node] = elem
            return elem
        idx = index_of.get(node)
        if idx is not None:
            buf = inputs[idx]
            return Load(buf, _load_index_for(buf, loop_shape, loop_names))
        r = resolve(node)
        if r[0] == "lit":
            return _const_from_resolved(r)
        raise UnsupportedKernel(f"reduction body cannot bind {node!r}")

    body_cache: dict = {}
    if src in prologue_index or src in index_of:
        of = body_value(src, body_cache)
    else:
        raise UnsupportedKernel(f"{red.op.name.lower()} over a scalar is deferred")

    epi_index = {n: i for i, n in enumerate(epis)}
    epi_cache: dict = {}

    def epi_value(node, target_name):
        if node is red:
            return Ref(target_name)
        if node in epi_index:
            cached = epi_cache.get((node, target_name))
            if cached is not None:
                return cached
            n = epis[epi_index[node]]
            args = [epi_value(n.inputs[0], target_name)]
            if len(n.inputs) == 2:
                args.append(epi_value(n.inputs[1], target_name))
            elem = Elem(n.op, tuple(args), red.dtype)
            epi_cache[(node, target_name)] = elem
            return elem
        idx = index_of.get(node)
        if idx is not None:
            buf = inputs[idx]
            return Load(buf, _load_index_for(buf, out_shape, out_axis_names))
        r = resolve(node)
        if r[0] == "lit":
            return _const_from_resolved(r)
        raise UnsupportedKernel(f"reduction epilogue cannot bind {node!r}")

    empty_reduce = any(loop_shape[ax] == 0 for ax in reduced)
    if not reduced or empty_reduce:
        if empty_reduce and red.op is not Op.SUM:
            raise ValueError("empty reduction is not a sum")
        if reduced:
            cell_value: Any = Const(0.0, red.dtype)
        else:
            cell_value = of
        epi = epi_value(terminal, "redval") if terminal is not red else Ref("redval")
        cell_body = (
            Let("redval", cell_value),
            Store(out, _make_index(out_terms), epi),
        )
        kept_axes = [_make_axis(f"i{ax}", loop_shape[ax]) for ax in kept]
        return Region(
            "reduction",
            buffers=(out, *inputs),
            body=tuple(_nested_for(kept_axes, cell_body)),
        )

    red_axes = [
        _make_axis(f"i{ax}", loop_shape[ax], kind="reduction") for ax in reduced
    ]
    red_axis = red_axes[0] if len(red_axes) == 1 else tuple(red_axes)
    acc_dtype = dtypes.float64 if red.dtype.kind == "float" else red.dtype
    reduce_stmt = Reduce("red", red.op, red_axis, of, red.dtype, acc_dtype)
    if terminal is not red:
        epi_expr: Any = epi_value(terminal, "red")
    else:
        epi_expr = Ref("red")
    body = (reduce_stmt, Store(out, _make_index(out_terms), epi_expr))
    kept_axes = [_make_axis(f"i{ax}", loop_shape[ax]) for ax in kept]
    return Region(
        "reduction",
        buffers=(out, *inputs),
        body=tuple(_nested_for(kept_axes, body)),
    )


def _build_matmul_region(nodes, terminal, resolve_input) -> Region:
    heavies = [n for n in nodes if FAMILY.get(n.op) == "heavy"]
    if len(heavies) != 1:
        raise UnsupportedKernel("matmul groups hold exactly one MATMUL node")
    node = heavies[0]
    if node.dtype.kind == "bool":
        raise UnsupportedKernel("bool matmul has no defined lowering yet")
    in_group = set(nodes)
    (a_node, b_node) = node.inputs
    pro_a, pro_b, epi = split_matmul_group(nodes, node)
    if any(FAMILY.get(n.op) != "elementwise" for n in pro_a + pro_b + epi):
        raise UnsupportedKernel("matmul prologue/epilogue must be elementwise")

    resolved_cache: dict = {}

    def resolve(node):
        r = resolved_cache.get(node)
        if r is None:
            r = resolve_input(node)
            resolved_cache[node] = r
        return r

    bound = bound_input_nodes(nodes)
    inputs, index_of = _resolve_inputs(bound, resolve, "matmul")

    def operand(node, side: str):
        if node.op is Op.CONST:
            raise UnsupportedKernel("matmul over scalars is deferred (no alpha yet)")
        idx = index_of.get(node)
        if idx is not None:
            return inputs[idx]
        shape = _cshape(node.shape)
        return _make_buffer(
            f"__{side}_operand",
            shape,
            _contiguous_strides(shape),
            node.dtype,
        )

    a_desc = operand(a_node, "a")
    b_desc = operand(b_node, "b")
    a_shape, b_shape = a_desc.shape, b_desc.shape
    if len(a_shape) < 2 or len(b_shape) < 2:
        raise UnsupportedKernel(f"matmul needs rank >= 2, got {a_shape} @ {b_shape}")
    batch = a_shape[:-2]
    if batch != b_shape[:-2]:
        raise UnsupportedKernel(
            f"matmul batch dims must match (no broadcast yet), got {a_shape} @ {b_shape}"
        )
    (m, k1), (k2, cols) = a_shape[-2:], b_shape[-2:]
    if k1 != k2:
        raise ValueError(f"matmul inner dims differ: {k1} vs {k2}")
    out_shape = _cshape(node.shape)
    if batch + (m, cols) != out_shape:
        raise ValueError(f"matmul out shape {node.shape} != {batch + (m, cols)}")

    batch_names = [f"b{t}" for t in range(len(batch))]
    out = _fast_out_buffer("out", out_shape, node.dtype)
    out_strides = out.strides

    def chain_check(chain_nodes):
        for n in chain_nodes:
            if n.op is Op.DIV and {i.dtype.kind for i in n.inputs} & {"int", "bool"}:
                raise UnsupportedKernel(
                    "integer/bool division has no defined lowering yet"
                )

    chain_check(pro_a)
    chain_check(pro_b)
    chain_check(epi)

    def build_operand_expr(chain_nodes, operand_node, side, operand_desc):
        index_in_chain = {n: i for i, n in enumerate(chain_nodes)}
        if operand_node not in index_in_chain:
            raise UnsupportedKernel("matmul prologue does not end at its operand")
        axes = batch_names + (
            [MM_ROW_AXIS, MM_K_AXIS] if side == "a" else [MM_K_AXIS, MM_COL_AXIS]
        )
        operand_shape = operand_desc.shape
        operand_dtype = operand_desc.dtype
        cache: dict = {}

        def value(node):
            if node in index_in_chain:
                cached = cache.get(node)
                if cached is not None:
                    return cached
                n = chain_nodes[index_in_chain[node]]
                args = [value(n.inputs[0])]
                if len(n.inputs) == 2:
                    args.append(value(n.inputs[1]))
                elem = Elem(n.op, tuple(args), operand_dtype)
                cache[node] = elem
                return elem
            if node.op is Op.CONST:
                r = resolve(node)
                if r[0] != "lit":
                    raise UnsupportedKernel("matmul chain constant is not a literal")
                return _const_from_resolved(r)
            idx = index_of.get(node)
            if idx is not None:
                buf = inputs[idx]
                return Load(buf, _load_index_for(buf, operand_shape, axes))
            raise UnsupportedKernel("matmul chain reads an internal node")

        return value(operand_node)

    a_expr = None
    b_expr = None
    if pro_a:
        a_expr = build_operand_expr(pro_a, a_node, "a", a_desc)
    elif pro_b:
        b_expr = build_operand_expr(pro_b, b_node, "b", b_desc)

    epi_expr = None
    if epi:
        if terminal is node:
            raise UnsupportedKernel(
                "matmul groups hold exactly one MATMUL node when an epilogue is present"
            )
        if terminal not in epi:
            raise UnsupportedKernel(
                "matmul terminal is neither the matmul nor its epilogue"
            )
        if _cshape(terminal.shape) != out_shape:
            raise UnsupportedKernel(
                f"matmul epilogue must end at a {out_shape} elementwise node"
            )
        if (terminal.dtype.kind, terminal.dtype.bits) != (
            node.dtype.kind,
            node.dtype.bits,
        ):
            raise UnsupportedKernel("matmul epilogue must preserve dtype")
        epis = [
            ep_node for ep_node in epi if _reaches_in_group(in_group, terminal, ep_node)
        ]
        if not epis:
            raise UnsupportedKernel("matmul epilogue is unattached")
        epi_set = set(epis)
        for ep_node in epis:
            for i in ep_node.inputs:
                if i is node or i in epi_set:
                    continue
                if i in in_group:
                    raise UnsupportedKernel("matmul epilogue reads an internal node")
        epi_index = {n: i for i, n in enumerate(epis)}
        out_axes = batch_names + [MM_ROW_AXIS, MM_COL_AXIS]
        out_dtype = node.dtype
        epi_cache: dict = {}

        def epi_value(n):
            if n is node:
                return Ref(MM_ACCUM)
            if n in epi_index:
                cached = epi_cache.get(n)
                if cached is not None:
                    return cached
                en = epis[epi_index[n]]
                args = [epi_value(en.inputs[0])]
                if len(en.inputs) == 2:
                    args.append(epi_value(en.inputs[1]))
                elem = Elem(en.op, tuple(args), out_dtype)
                epi_cache[n] = elem
                return elem
            if n.op is Op.CONST:
                r = resolve(n)
                if r[0] != "lit":
                    raise UnsupportedKernel("matmul chain constant is not a literal")
                return _const_from_resolved(r)
            idx = index_of.get(n)
            if idx is not None:
                buf = inputs[idx]
                return Load(buf, _load_index_for(buf, out_shape, out_axes))
            raise UnsupportedKernel("matmul chain reads an internal node")

        epi_expr = epi_value(terminal)
    elif terminal is not node:
        raise UnsupportedKernel("matmul groups hold exactly one MATMUL node")

    def base_index(desc: Buffer, prologue: bool) -> Index:
        if prologue:
            return Index()
        terms = tuple(
            (batch_names[t], desc.strides[t])
            for t in range(len(batch))
            if desc.strides[t]
        )
        return _make_index(terms, desc.offset)

    a_index = base_index(a_desc, a_expr is not None)
    b_index = base_index(b_desc, b_expr is not None)
    c_index = _make_index(
        tuple(
            (batch_names[t], out_strides[t])
            for t in range(len(batch))
            if out_strides[t]
        )
    )
    stage = Matmul(
        a_desc,
        b_desc,
        out,
        m,
        cols,
        k1,
        a_index,
        b_index,
        c_index,
        (a_desc.strides[-2], a_desc.strides[-1]),
        (b_desc.strides[-2], b_desc.strides[-1]),
        (out_strides[-2], out_strides[-1]),
        node.dtype,
        a_expr=a_expr,
        b_expr=b_expr,
        epilogue=epi_expr,
        accumulate=False,
    )
    batch_axes = [
        _make_axis(name, extent, kind="parallel")
        for name, extent in zip(batch_names, batch)
    ]
    return Region(
        "matmul",
        buffers=(out, *inputs),
        body=tuple(_nested_for(batch_axes, (stage,))),
    )


def _build_write_region(nodes, terminal, resolve_input) -> Region:
    if len(nodes) != 1 or nodes[0].op is not Op.PAD:
        raise UnsupportedKernel("write groups hold exactly one PAD node")
    node = nodes[0]
    if terminal is not node:
        raise UnsupportedKernel("write group terminal must be the PAD node")
    resolved = resolve_input(node.inputs[0])
    if resolved[0] != "buf":
        raise UnsupportedKernel("pad over a scalar is deferred")
    _, _base, shape, strides, offset = resolved
    shape_c = _cshape(shape)
    strides_c = _cshape(strides)
    offset_c = _cdim(offset)
    out_shape = _cshape(node.shape)
    dim = int(node.arg[0])
    start = int(node.arg[1])
    if len(shape_c) != len(out_shape):
        raise ValueError(f"pad input {shape_c} and output {out_shape} rank differ")
    if dim < 0 or dim >= len(out_shape):
        raise ValueError(f"pad dim {dim} out of range for {out_shape}")
    for axis, (src_dim, dst_dim) in enumerate(zip(shape_c, out_shape)):
        if axis != dim and src_dim != dst_dim:
            raise ValueError(f"pad input {shape_c} does not fit output {out_shape}")
    if start < 0 or start + shape_c[dim] > out_shape[dim]:
        raise ValueError(
            f"pad slice [{start}, {start + shape_c[dim]}) "
            f"does not fit axis {dim} of {out_shape}"
        )
    if (_base.dtype.kind, _base.dtype.bits) != (
        node.dtype.kind,
        node.dtype.bits,
    ):
        raise UnsupportedKernel("pad must preserve dtype")
    out = _fast_out_buffer("out", out_shape, node.dtype)
    inp = _make_buffer(
        "in0",
        shape_c,
        strides_c,
        _base.dtype,
        offset=offset_c,
    )
    zero_axes = [_make_axis(f"z{j}", dim) for j, dim in enumerate(out_shape)]
    zero = Store(
        out,
        _make_index(
            tuple(
                (f"z{j}", out.strides[j])
                for j in range(len(out_shape))
                if out.strides[j]
            )
        ),
        Const(0.0, node.dtype),
    )
    zero_stmts = _nested_for(zero_axes, (zero,))
    copy_axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(shape_c)]
    src = Load(
        inp,
        _make_index(
            tuple((f"i{j}", stride) for j, stride in enumerate(strides_c) if stride),
            offset_c,
        ),
    )
    dst_offset = start * out.strides[dim]
    copy_stmts = _nested_for(
        copy_axes,
        (
            Store(
                out,
                Index(
                    tuple(
                        (f"i{j}", stride)
                        for j, stride in enumerate(out.strides)
                        if stride
                    ),
                    dst_offset,
                ),
                src,
            ),
        ),
    )
    return Region(
        "write",
        buffers=(out, inp),
        body=tuple(zero_stmts + copy_stmts),
    )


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
    """Build a region program for one scheduled composed-group terminal.

    Dispatches on the group's core op (same order as the legacy Kernel
    builder) and emits the `Region` program directly from the graph nodes.
    """
    nodes = list(nodes)
    if terminal not in nodes:
        raise ValueError("terminal is not in the group")
    if any(FAMILY.get(node.op) == "heavy" for node in nodes):
        return _build_matmul_region(nodes, terminal, resolve_input)
    if any(FAMILY.get(node.op) == "reduction" for node in nodes):
        return _build_reduction_region(nodes, terminal, resolve_input)
    if any(FAMILY.get(node.op) == "write" for node in nodes):
        return _build_write_region(nodes, terminal, resolve_input)
    for node in nodes:
        if FAMILY.get(node.op) != "elementwise":
            raise UnsupportedKernel(f"cannot compile {node.op}")
        if node.op is Op.DIV and {i.dtype.kind for i in node.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")
    return _build_elementwise_region(nodes, terminal, resolve_input)
