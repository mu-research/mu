"""Region builders for scheduled composed groups and shared group rules.

Elementwise chains, reductions with prologue/epilogue, batched/strided matmul
with prologue/epilogue, `PAD` writes, strided-view copies, and multi-output
elementwise groups are emitted directly as `Region` programs. The same module
owns the matmul/reduction group split rules so routing, planning, and execution
cannot drift; bind order itself is owned by `region_ir.bound_input_nodes`.
"""

from __future__ import annotations

import os
from typing import Any

from mu.dim import Dim, is_contiguous, max_value, min_value
from mu.dtype import dtypes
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
    QMatmul,
    Ref,
    Region,
    Store,
    UnsupportedKernel,
    bound_input_nodes,
)
from mu.stitch import FAMILY, Op

__all__ = [
    "UnsupportedKernel",
    "bound_input_nodes",
    "build_region",
    "copy_region",
    "elementwise_multi_region",
    "split_matmul_group",
    "split_reduction_group",
]

_DTYPE_BY_KIND_BITS = {
    ("bool", 1): dtypes.bool,
    ("int", 8): dtypes.int8,
    ("int", 16): dtypes.int16,
    ("int", 32): dtypes.int32,
    ("int", 64): dtypes.int64,
    ("uint", 8): dtypes.uint8,
    ("uint", 32): dtypes.uint32,
    ("float", 16): dtypes.float16,
    ("float", 32): dtypes.float32,
    ("float", 64): dtypes.float64,
}


def _dtype(kind: str, bits: int) -> Any:
    try:
        return _DTYPE_BY_KIND_BITS[(kind, bits)]
    except KeyError as exc:
        raise ValueError(f"unsupported dtype {kind}{bits} in region builder") from exc


def _nested_for(axes: list[Axis], body: tuple) -> list:
    stmts = body
    for axis in reversed(axes):
        stmts = (For(axis, tuple(stmts)),)
    return list(stmts)


_SHAPE_CACHE: dict = {}
_STRIDES_CACHE: dict = {}
_LOAD_INDEX_CACHE: dict = {}
_BUFFER_CACHE: dict = {}
_AXIS_CACHE: dict = {}
_INDEX_CACHE: dict = {}


def _make_buffer(
    name: str,
    shape: tuple[Dim, ...],
    strides: tuple[Dim, ...],
    dtype: Any,
    space: str = "global",
    offset: Dim = 0,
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
    extent: Dim,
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


def _make_index(terms: tuple, offset: Dim = 0) -> Index:
    key = (terms, offset)
    cached = _INDEX_CACHE.get(key)
    if cached is not None:
        return cached
    index = Index(terms, offset)
    if len(_INDEX_CACHE) >= 4096:
        _INDEX_CACHE.clear()
    _INDEX_CACHE[key] = index
    return index


def _shape_tuple(shape) -> tuple[Dim, ...]:
    """Normalize a shape/strides tuple; symbolic Dims are preserved."""
    try:
        cached = _SHAPE_CACHE.get(shape)
    except TypeError:
        cached = None
    if cached is not None:
        return cached
    result = tuple(shape)
    if len(_SHAPE_CACHE) >= 4096:
        _SHAPE_CACHE.clear()
    try:
        _SHAPE_CACHE[shape] = result
    except TypeError:
        pass
    return result


def _contiguous_strides(shape: tuple[Dim, ...]) -> tuple[Dim, ...]:
    cached = _STRIDES_CACHE.get(shape)
    if cached is not None:
        return cached
    out: list[Dim] = [0] * len(shape)
    stride: Dim = 1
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


def _fast_out_buffer(name: str, shape: tuple[Dim, ...], dtype: Any) -> Buffer:
    return _make_buffer(name, shape, _contiguous_strides(shape), dtype)


def _const_from_resolved(resolved) -> Const:
    if len(resolved) >= 5:
        dtype = resolved[4]
    else:
        _, value, kind, bits = resolved[:4]
        dtype = _dtype(kind, bits)
    _, value = resolved[:2]
    if isinstance(value, bool):
        value = int(value)
    return Const(value, dtype)


def _same_dtype(a: Any, b: Any) -> bool:
    return (
        a.kind == b.kind
        and a.bits == b.bits
        and getattr(a, "name", None) == getattr(b, "name", None)
    )


def _load_index_for(
    buf: Buffer,
    out_shape: tuple[Dim, ...],
    axis_names: list[str],
) -> Index:
    """Affine broadcast Index addressing `buf` at `out_shape` coordinates."""
    cache_key = (buf.shape, buf.strides, buf.offset, out_shape, tuple(axis_names))
    cached = _LOAD_INDEX_CACHE.get(cache_key)
    if cached is not None:
        return cached
    rank = len(out_shape)
    pad = rank - len(buf.shape)
    terms: list[tuple[str, Dim]] = []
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
                _shape_tuple(shape),
                _shape_tuple(strides),
                base.dtype,
                offset=offset,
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


def copy_region(
    out_shape,
    in_strides,
    in_offset: Dim,
    in_dtype: Any,
    out_dtype: Any | None = None,
) -> Region:
    """Build a degenerate region for a strided-view contiguous copy."""
    shape = _shape_tuple(out_shape)
    strides = _shape_tuple(in_strides)
    out = _make_buffer("out", shape, _contiguous_strides(shape), out_dtype or in_dtype)
    inp = _make_buffer("in", shape, strides, in_dtype)
    if any(dim == 0 for dim in shape):
        return Region("copy", buffers=(out, inp), body=())
    axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(shape)]
    in_terms = tuple((f"i{j}", s) for j, s in enumerate(strides) if s)
    out_terms = tuple((f"i{j}", s) for j, s in enumerate(out.strides) if s)
    body = (
        Store(
            out,
            _make_index(out_terms),
            Load(inp, _make_index(in_terms, in_offset)),
        ),
    )
    return Region("copy", buffers=(out, inp), body=tuple(_nested_for(axes, body)))


def elementwise_multi_region(nodes, terminals, resolve_input) -> Region:
    """Build one multi-output region for an elementwise group's terminals.

    The executor currently emits per-terminal regions so capture can record one
    output slot per call; this builder is kept as the future multi-output
    elementwise path once multi-output capture is wired.
    """
    nodes = list(nodes)
    terminals = list(terminals)
    if not terminals:
        raise ValueError("elementwise_multi_region needs at least one terminal")
    for terminal in terminals:
        if terminal not in nodes:
            raise ValueError("multi-output terminal is not in the group")
    if any(
        FAMILY.get(n.op) in ("heavy", "reduction", "write", "gather") for n in nodes
    ):
        raise ValueError("elementwise_multi_region needs an elementwise group")
    for node in nodes:
        if FAMILY.get(node.op) != "elementwise":
            raise UnsupportedKernel(f"cannot compile {node.op}")
        if node.op is Op.DIV and {i.dtype.kind for i in node.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")
    out_shape = _shape_tuple(terminals[0].shape)
    rank = len(out_shape)
    outputs = []
    for t_idx, terminal in enumerate(terminals):
        t_shape = _shape_tuple(terminal.shape)
        if t_shape != out_shape:
            raise ValueError("multi-output terminals must share the group shape")
        outputs.append(_fast_out_buffer(f"out{t_idx}", t_shape, terminal.dtype))
    bound = bound_input_nodes(nodes)
    resolved_cache: dict = {}

    def resolve(node):
        r = resolved_cache.get(node)
        if r is None:
            r = resolve_input(node)
            resolved_cache[node] = r
        return r

    inputs, index_of = _resolve_inputs(bound, resolve, "elementwise")
    if any(dim == 0 for dim in out_shape):
        return Region(
            "elementwise_multi",
            buffers=(*outputs, *inputs),
            body=(),
            n_outputs=len(outputs),
        )
    axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(out_shape)]
    axis_names = [ax.name for ax in axes]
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
        body.append(Let(f"t{j}", Elem(node.op, tuple(args), node.dtype)))
    for terminal, out in zip(terminals, outputs):
        idx = tmp_index[terminal]
        terms = tuple(
            (axis_names[j], out.strides[j]) for j in range(rank) if out.strides[j]
        )
        body.append(Store(out, _make_index(terms), Ref(f"t{idx}")))
    return Region(
        "elementwise_multi",
        buffers=(*outputs, *inputs),
        body=tuple(_nested_for(axes, tuple(body))),
        n_outputs=len(outputs),
    )


def _build_elementwise_region(nodes, terminal, resolve_input) -> Region:
    out_shape = _shape_tuple(terminal.shape)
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
    if any(dim == 0 for dim in out_shape):
        return Region("elementwise", buffers=(out, *inputs), body=())
    rank = len(out_shape)
    axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(out_shape)]
    axis_names = [ax.name for ax in axes]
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


def _build_reduction_region(
    nodes, terminal, resolve_input, *, allow_f32_reduction_accum: bool = False
) -> Region:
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
        red_out = _shape_tuple(red.shape)
        if _shape_tuple(terminal.shape) != red_out:
            raise UnsupportedKernel(
                f"reduction epilogue must end at a {red_out} elementwise node"
            )
        if not _same_dtype(terminal.dtype, red.dtype) and not any(
            n.op is Op.CAST for n in epis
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
    loop_shape = _shape_tuple(src.shape)
    out_shape = _shape_tuple(red.shape)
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
    final_dtype = red.dtype if terminal is red else terminal.dtype
    out = _fast_out_buffer("out", out_shape, final_dtype)
    if any(dim == 0 for dim in out_shape):
        return Region("reduction", buffers=(out, *inputs), body=())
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

    if prologue_nodes and src not in prologue_index:
        raise UnsupportedKernel("reduction prologue does not end at its input")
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
            elem = Elem(n.op, tuple(args), n.dtype)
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
    if red.dtype.kind == "float":
        if red.dtype.bits == 16:
            acc_dtype = dtypes.float32
        else:
            acc_dtype = red.dtype if allow_f32_reduction_accum else dtypes.float64
    else:
        acc_dtype = red.dtype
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
        shape = _shape_tuple(node.shape)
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
    out_shape = _shape_tuple(node.shape)
    if batch + (m, cols) != out_shape:
        raise ValueError(f"matmul out shape {node.shape} != {batch + (m, cols)}")
    final_dtype = (
        terminal.dtype if terminal is not node and terminal in epi else node.dtype
    )

    if any(dim == 0 for dim in out_shape):
        out = _fast_out_buffer("out", out_shape, final_dtype)
        return Region("matmul", buffers=(out, *inputs), body=())
    if k1 == 0:
        out = _fast_out_buffer("out", out_shape, final_dtype)
        axes = [_make_axis(f"i{j}", dim) for j, dim in enumerate(out_shape)]
        terms = tuple(
            (f"i{j}", out.strides[j]) for j in range(len(out_shape)) if out.strides[j]
        )
        body = (Store(out, _make_index(terms), Const(0.0, node.dtype)),)
        return Region(
            "matmul",
            buffers=(out, *inputs),
            body=tuple(_nested_for(axes, body)),
        )

    batch_names = [f"b{t}" for t in range(len(batch))]
    out = _fast_out_buffer("out", out_shape, final_dtype)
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
                elem = Elem(n.op, tuple(args), n.dtype)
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
        if _shape_tuple(terminal.shape) != out_shape:
            raise UnsupportedKernel(
                f"matmul epilogue must end at a {out_shape} elementwise node"
            )
        epis = [
            ep_node for ep_node in epi if _reaches_in_group(in_group, terminal, ep_node)
        ]
        if not epis:
            raise UnsupportedKernel("matmul epilogue is unattached")
        if not _same_dtype(terminal.dtype, node.dtype) and not any(
            n.op is Op.CAST for n in epis
        ):
            raise UnsupportedKernel("matmul epilogue must preserve dtype")
        epi_set = set(epis)
        for ep_node in epis:
            for i in ep_node.inputs:
                if i is node or i in epi_set:
                    continue
                if i in in_group:
                    raise UnsupportedKernel("matmul epilogue reads an internal node")
        epi_index = {n: i for i, n in enumerate(epis)}
        out_axes = batch_names + [MM_ROW_AXIS, MM_COL_AXIS]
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
                elem = Elem(en.op, tuple(args), en.dtype)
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
    if node.dtype.kind == "float" and os.environ.get("MU_ACC") == "double":
        acc_dtype = dtypes.float64
    elif node.dtype.kind == "float" and node.dtype.bits == 16:
        acc_dtype = dtypes.float32
    else:
        acc_dtype = node.dtype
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
        acc_dtype,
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


def _build_qmatmul_region(nodes, terminal, resolve_input) -> Region:
    if len(nodes) != 1 or nodes[0].op is not Op.QMATMUL:
        raise UnsupportedKernel("qmatmul groups hold exactly one QMATMUL node")
    node = nodes[0]
    if terminal is not node:
        raise UnsupportedKernel("qmatmul terminal must be the QMATMUL node")
    if len(node.inputs) != 4:
        raise UnsupportedKernel("QMATMUL needs x, weight_q, scales, biases inputs")
    if not isinstance(node.arg, tuple) or len(node.arg) != 2:
        raise UnsupportedKernel("QMATMUL needs arg=(bits, group_size)")
    bits, group_size = node.arg
    if bits != 4 or group_size not in (32, 64, 128):
        raise UnsupportedKernel(f"unsupported QMATMUL metadata ({bits}, {group_size})")
    x_node, w_node, s_node, b_node = node.inputs
    bound = bound_input_nodes([node])
    resolved_cache: dict = {}

    def resolve(n):
        r = resolved_cache.get(n)
        if r is None:
            r = resolve_input(n)
            resolved_cache[n] = r
        return r

    inputs, index_of = _resolve_inputs(bound, resolve, "qmatmul")
    for label, n in (
        ("x", x_node),
        ("weight_q", w_node),
        ("scales", s_node),
        ("biases", b_node),
    ):
        if n not in index_of:
            raise UnsupportedKernel(f"qmatmul {label} must be a buffer")
    x_buf = inputs[index_of[x_node]]
    w_buf = inputs[index_of[w_node]]
    s_buf = inputs[index_of[s_node]]
    b_buf = inputs[index_of[b_node]]
    if w_buf.dtype.kind != "uint" or w_buf.dtype.bits != 32:
        raise UnsupportedKernel("qmatmul weight_q must be uint32")
    if not _same_dtype(s_buf.dtype, x_buf.dtype) or not _same_dtype(
        b_buf.dtype, x_buf.dtype
    ):
        raise UnsupportedKernel("qmatmul scales/biases must match x dtype")
    x_shape = _shape_tuple(x_buf.shape)
    w_shape = _shape_tuple(w_buf.shape)
    if len(x_shape) < 2 or len(w_shape) != 2:
        raise UnsupportedKernel("qmatmul needs rank>=2 x and 2-D weight_q")
    k = x_shape[-1]
    n = w_shape[0]
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k <= 0
        or isinstance(n, bool)
        or not isinstance(n, int)
        or n <= 0
    ):
        raise UnsupportedKernel("qmatmul needs concrete positive K and N")
    if w_shape != (n, k // 8):
        raise ValueError(f"qmatmul weight_q shape {w_shape} != {(n, k // 8)}")
    group_shape = (n, k // group_size)
    if (
        _shape_tuple(s_buf.shape) != group_shape
        or _shape_tuple(b_buf.shape) != group_shape
    ):
        raise ValueError(f"qmatmul scales/biases shapes must be {group_shape}")
    for label, buf, shape in (
        ("weight_q", w_buf, w_shape),
        ("scales", s_buf, group_shape),
        ("biases", b_buf, group_shape),
    ):
        if buf.offset != 0 or tuple(buf.strides) != _contiguous_strides(shape):
            raise UnsupportedKernel(f"qmatmul {label} must be contiguous row-major")

    if len(x_shape) > 2:
        if not is_contiguous(x_shape, x_buf.strides):
            raise UnsupportedKernel(
                "qmatmul non-contiguous rank > 2 x must be materialized"
            )
        x_stride_m: Dim = k
        x_stride_k = 1
    else:
        x_stride_m = x_buf.strides[0]
        x_stride_k = x_buf.strides[1]
        if isinstance(x_stride_k, bool) or not isinstance(x_stride_k, int):
            raise UnsupportedKernel("qmatmul 2-D x column stride must be concrete int")
    m: Dim = 1
    for dim in x_shape[:-1]:
        m = m * dim
    out_shape = tuple(x_shape[:-1]) + (n,)
    out = _fast_out_buffer("out", out_shape, node.dtype)
    if any(isinstance(d, int) and d == 0 for d in out_shape):
        return Region("qmatmul", buffers=(out, *inputs), body=())
    x_flat = _make_buffer(
        x_buf.name,
        (m, k),
        (x_stride_m, x_stride_k),
        x_buf.dtype,
    )
    out_flat = _make_buffer(out.name, (m, n), (n, 1), out.dtype)
    stage = QMatmul(
        out=out_flat,
        x=x_flat,
        weight_q=w_buf,
        scales=s_buf,
        biases=b_buf,
        out_index=Index(),
        x_index=Index(),
        m=m,
        n=n,
        k=k,
        bits=bits,
        group_size=group_size,
        acc_dtype=dtypes.float32,
        x_offset=x_buf.offset,
        x_stride_m=x_stride_m,
        x_stride_k=x_stride_k,
        out_stride_m=n,
        out_stride_n=1,
    )
    return Region("qmatmul", buffers=(out, *inputs), body=(stage,))


def _build_gather_region(node, terminal, resolve_input, nodes=None) -> Region:
    if node.op is not Op.GATHER:
        raise UnsupportedKernel("gather group needs a GATHER node")
    if terminal is not node:
        raise UnsupportedKernel("gather group terminal must be the GATHER node")
    if nodes is not None and (len(nodes) != 1 or nodes[0] is not node):
        raise UnsupportedKernel("gather groups hold exactly one GATHER node")
    if tuple(node.arg) != (0,):
        raise UnsupportedKernel(f"4b-1 gather needs axis 0, got {node.arg!r}")
    if len(node.inputs) != 2:
        raise UnsupportedKernel("GATHER needs table and indices inputs")
    table_node, indices_node = node.inputs
    if (
        node.dtype.kind != "float"
        or node.dtype.bits not in (16, 32)
        or not _same_dtype(node.dtype, table_node.dtype)
    ):
        raise UnsupportedKernel(
            "gather output/table must share float16, bfloat16, or float32 dtype"
        )
    if indices_node.dtype.kind != "int" or indices_node.dtype.bits != 32:
        raise UnsupportedKernel("gather indices must be int32")
    table_shape = _shape_tuple(table_node.shape)
    index_shape = _shape_tuple(indices_node.shape)
    if len(table_shape) < 1:
        raise ValueError("gather table needs rank >= 1")
    expected = index_shape + table_shape[1:]
    out_shape = _shape_tuple(node.shape)
    if out_shape != expected:
        raise ValueError(f"gather output shape {out_shape} != {expected}")

    bound = bound_input_nodes([node])
    inputs, index_of = _resolve_inputs(bound, resolve_input, "gather")
    if table_node not in index_of or indices_node not in index_of:
        raise UnsupportedKernel("gather table and indices must be buffers")
    table_buf = inputs[index_of[table_node]]
    indices_buf = inputs[index_of[indices_node]]
    if tuple(table_buf.shape) != table_shape:
        raise ValueError(
            f"gather table shape {table_buf.shape} != graph shape {table_shape}"
        )
    if tuple(indices_buf.shape) != index_shape:
        raise ValueError(
            f"gather indices shape {indices_buf.shape} != graph shape {index_shape}"
        )
    out_buf = _fast_out_buffer("out", out_shape, node.dtype)
    buffers = (out_buf, table_buf, indices_buf)
    if any(dim == 0 for dim in out_shape):
        return Region("gather", buffers=buffers, body=())

    out_rank = len(out_shape)
    index_rank = len(index_shape)
    out_axes = [_make_axis(f"i{j}", out_shape[j]) for j in range(out_rank)]
    out_terms = tuple(
        (f"i{j}", out_buf.strides[j]) for j in range(out_rank) if out_buf.strides[j]
    )
    out_index = _make_index(out_terms)
    indices_terms = tuple(
        (f"i{j}", indices_buf.strides[j])
        for j in range(index_rank)
        if indices_buf.strides[j]
    )
    indices_index = _make_index(indices_terms, indices_buf.offset)
    table_terms = tuple(
        (f"i{index_rank + j - 1}", table_buf.strides[j])
        for j in range(1, len(table_buf.shape))
        if table_buf.strides[j]
    )
    table_index = _make_index(table_terms, table_buf.offset)
    stmt = Gather(
        out_buf,
        table_buf,
        indices_buf,
        out_index,
        table_index,
        indices_index,
        axis=0,
    )
    return Region(
        "gather",
        buffers=buffers,
        body=tuple(_nested_for(out_axes, (stmt,))),
    )


def _build_write_region(nodes, terminal, resolve_input) -> Region:
    if len(nodes) != 1 or nodes[0].op not in (Op.PAD, Op.SLICE_WRITE):
        raise UnsupportedKernel("write groups hold exactly one PAD/SLICE_WRITE node")
    node = nodes[0]
    if node.op is Op.SLICE_WRITE:
        return _build_slice_write_region(node, terminal, resolve_input)
    if terminal is not node:
        raise UnsupportedKernel("write group terminal must be the PAD node")
    resolved = resolve_input(node.inputs[0])
    if resolved[0] != "buf":
        raise UnsupportedKernel("pad over a scalar is deferred")
    _, _base, shape, strides, offset = resolved
    shape_c = _shape_tuple(shape)
    strides_c = _shape_tuple(strides)
    offset_c = offset
    out_shape = _shape_tuple(node.shape)
    dim = int(node.arg[0])
    start = int(node.arg[1])
    if len(shape_c) != len(out_shape):
        raise ValueError(f"pad input {shape_c} and output {out_shape} rank differ")
    if dim < 0 or dim >= len(out_shape):
        raise ValueError(f"pad dim {dim} out of range for {out_shape}")
    for axis, (src_dim, dst_dim) in enumerate(zip(shape_c, out_shape)):
        if axis != dim and src_dim != dst_dim:
            raise ValueError(f"pad input {shape_c} does not fit output {out_shape}")
    if min_value(start) < 0 or max_value(start + shape_c[dim]) > max_value(
        out_shape[dim]
    ):
        raise ValueError(
            f"pad slice [{start}, {start + shape_c[dim]}) "
            f"does not fit axis {dim} of {out_shape}"
        )
    if not _same_dtype(_base.dtype, node.dtype):
        raise UnsupportedKernel("pad must preserve dtype")
    out = _fast_out_buffer("out", out_shape, node.dtype)
    inp = _make_buffer(
        "in0",
        shape_c,
        strides_c,
        _base.dtype,
        offset=offset_c,
    )
    if any(dim == 0 for dim in out_shape):
        return Region("write", buffers=(out, inp), body=())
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


def _build_slice_write_region(node, terminal, resolve_input) -> Region:
    if terminal is not node:
        raise UnsupportedKernel("write group terminal must be the SLICE_WRITE node")
    dim, start = node.arg
    dim = int(dim)
    resolved_dst = resolve_input(node.inputs[0])
    resolved_src = resolve_input(node.inputs[1])
    if resolved_dst[0] != "buf" or resolved_src[0] != "buf":
        raise UnsupportedKernel("slice_write needs buffer inputs")
    _, dst_base, dst_shape, dst_strides, dst_offset = resolved_dst
    _, src_base, src_shape, src_strides, src_offset = resolved_src
    if dst_offset != 0:
        raise UnsupportedKernel("slice_write destination offset must be zero")
    dst_shape = _shape_tuple(dst_shape)
    dst_strides = _shape_tuple(dst_strides)
    src_shape = _shape_tuple(src_shape)
    src_strides = _shape_tuple(src_strides)
    if len(dst_shape) != len(src_shape):
        raise ValueError(f"slice_write rank mismatch: {src_shape} vs {dst_shape}")
    if not 0 <= dim < len(dst_shape):
        raise ValueError(f"slice_write dim {dim} out of range for {dst_shape}")
    for axis, (a, b) in enumerate(zip(src_shape, dst_shape)):
        if axis != dim and a != b:
            raise ValueError(
                f"slice_write non-slice dim {axis} mismatch: {a!r} vs {b!r}"
            )
    out = _make_buffer("out", dst_shape, dst_strides, dst_base.dtype, offset=0)
    inp = _make_buffer("in0", src_shape, src_strides, src_base.dtype, offset=src_offset)
    if any(dim_expr == 0 for dim_expr in src_shape):
        return Region("write", buffers=(out, inp), body=())
    axes = [_make_axis(f"i{j}", extent) for j, extent in enumerate(src_shape)]
    src_terms = tuple(
        (f"i{j}", stride) for j, stride in enumerate(src_strides) if stride != 0
    )
    dst_terms = tuple(
        (f"i{j}", stride) for j, stride in enumerate(dst_strides) if stride != 0
    )
    offset_expr: Dim = 0
    if start != 0:
        offset_expr = start * dst_strides[dim]
    store = Store(
        out,
        _make_index(dst_terms, offset_expr),
        Load(inp, _make_index(src_terms, src_offset)),
    )
    return Region("write", buffers=(out, inp), body=tuple(_nested_for(axes, (store,))))


def split_matmul_group(nodes, node):
    """Split a matmul group's non-MATMUL nodes into prologue/epilogue sides.

    Consumers of the matmul are epilogue nodes; nodes feeding exactly one
    operand are that side's prologue. A node feeding both operands, or
    feeding neither side, is rejected; so is any group with a prologue on
    **both** sides. This is the one place the both-side rule lives.
    """
    in_group = set(nodes)
    (a_node, b_node) = node.inputs
    pro_a, pro_b, epi = [], [], []
    for n in nodes:
        if n is node:
            continue
        if _reaches_in_group(in_group, n, node):
            epi.append(n)
        else:
            reaches_a = a_node in in_group and _reaches_in_group(in_group, a_node, n)
            reaches_b = b_node in in_group and _reaches_in_group(in_group, b_node, n)
            if reaches_a and reaches_b:
                raise UnsupportedKernel(
                    "matmul prologue feeds both operands; stays split"
                )
            if reaches_a:
                pro_a.append(n)
            elif reaches_b:
                pro_b.append(n)
            else:
                raise UnsupportedKernel("matmul group has an unattached node")
    if pro_a and pro_b:
        raise UnsupportedKernel("matmul prologue feeds both operands; stays split")
    return pro_a, pro_b, epi


def split_reduction_group(nodes, red):
    """Split a reduction group's non-reduction nodes into prologue/epilogue.

    Epilogue nodes consume the reduction output (transitively); prologue
    nodes feed the reduction input. The red-consumes check comes first: a
    consumer that also reaches the input (skip connection) is still an
    epilogue node.
    """
    in_group = set(nodes)
    (src,) = red.inputs
    prologue_nodes = []
    epilogue_nodes = []
    for n in nodes:
        if n is red:
            continue
        if _reaches_in_group(in_group, n, red):
            epilogue_nodes.append(n)
        else:
            prologue_nodes.append(n)
    return prologue_nodes, epilogue_nodes


def build_region(
    nodes,
    terminal,
    resolve_input,
    *,
    allow_f32_reduction_accum: bool = False,
) -> Region:
    """Build a region program for one scheduled composed-group terminal.

    Dispatches on the group's core op and emits the `Region` program directly
    from the graph nodes.
    """
    nodes = list(nodes)
    if terminal not in nodes:
        raise ValueError("terminal is not in the group")
    if any(FAMILY.get(node.op) == "gather" for node in nodes):
        if len(nodes) != 1 or nodes[0].op is not Op.GATHER:
            raise UnsupportedKernel("gather groups hold exactly one GATHER node")
        return _build_gather_region(nodes[0], terminal, resolve_input, nodes=nodes)
    if any(FAMILY.get(node.op) == "qmatmul" for node in nodes):
        return _build_qmatmul_region(nodes, terminal, resolve_input)
    if any(FAMILY.get(node.op) == "heavy" for node in nodes):
        return _build_matmul_region(nodes, terminal, resolve_input)
    if any(FAMILY.get(node.op) == "reduction" for node in nodes):
        return _build_reduction_region(
            nodes,
            terminal,
            resolve_input,
            allow_f32_reduction_accum=allow_f32_reduction_accum,
        )
    if any(FAMILY.get(node.op) == "write" for node in nodes):
        return _build_write_region(nodes, terminal, resolve_input)
    for node in nodes:
        if FAMILY.get(node.op) != "elementwise":
            raise UnsupportedKernel(f"cannot compile {node.op}")
        if node.op is Op.DIV and {i.dtype.kind for i in node.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")
    return _build_elementwise_region(nodes, terminal, resolve_input)
