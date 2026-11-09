"""Kernel IR: device-agnostic execution plan for one fused group.

A `Kernel` says what to compute (linearized elementwise ops over input
buffers) and how to iterate (output shape). No registers, no SIMD, no
threadgroups. Lowering to C/Metal/CUDA consumes this IR.
"""

from __future__ import annotations

from mu.dim import resolve, resolve_shape, strides_for_shape
from mu.stitch import FAMILY, Node, Op


class UnsupportedKernel(Exception):
    """A group cannot be compiled to a kernel (yet)."""


class KernelBuffer:
    """An external tensor input: base buffer plus concrete address math."""

    __slots__ = ("buffer", "shape", "strides", "offset")

    def __init__(self, buffer, shape, strides, offset):
        self.buffer = buffer
        self.shape = shape
        self.strides = strides
        self.offset = offset

    @property
    def dtype(self):
        return self.buffer.dtype


class Reduce:
    """Optional reduction step in a `Kernel`: fold the body into `out`."""

    __slots__ = ("axes", "kind")

    def __init__(self, axes, kind):
        self.axes = tuple(axes)
        self.kind = kind


class Chain:
    """Elementwise chain over a kernel's output (the epilogue)."""

    __slots__ = ("ops", "node_dtypes", "out_ref")

    def __init__(self, ops, node_dtypes, out_ref):
        self.ops = ops
        self.node_dtypes = node_dtypes
        self.out_ref = out_ref


class Kernel:
    """One execution plan: an elementwise body with an optional reduction.

    Fused groups have `reduce=None` and `loop_shape == out_shape`. Reduction
    groups iterate `loop_shape` (the reduction input) and fold `out_ref` into
    `out` over `reduce.axes`; `epilogue`, when present, is a second elementwise
    chain over the output with the reduction result as `("acc",)`.

    `inputs` are `KernelBuffer`s in bind order; `input_nodes` records the same
    order as graph nodes so runtime binding and lowering share one source.
    """

    __slots__ = (
        "out_shape",
        "out_strides",
        "out_dtype",
        "inputs",
        "ops",
        "node_dtypes",
        "out_ref",
        "loop_shape",
        "reduce",
        "epilogue",
        "input_nodes",
    )

    def __init__(
        self,
        out_shape,
        out_strides,
        out_dtype,
        inputs,
        ops,
        node_dtypes,
        out_ref,
        loop_shape=None,
        reduce=None,
        epilogue=None,
        input_nodes=None,
    ):
        self.out_shape = out_shape
        self.out_strides = out_strides
        self.out_dtype = out_dtype
        self.inputs = inputs
        self.ops = ops
        self.node_dtypes = node_dtypes
        self.out_ref = out_ref
        self.loop_shape = tuple(out_shape) if loop_shape is None else tuple(loop_shape)
        self.reduce = reduce
        self.epilogue = epilogue
        self.input_nodes = tuple(input_nodes) if input_nodes is not None else ()


def _concrete_shape(shape):
    """Resolve a shape to ints, mapping unbound symbols to UnsupportedKernel.

    Not a duplicate of `storage.concrete`: that returns raw `resolve_shape`
    and lets `KeyError` escape, while a kernel that cannot bind a symbol
    must surface as `UnsupportedKernel` so the executor falls back to the
    interpreter. `kernel_ir` also may not import `storage` (layer rule).
    """
    try:
        return resolve_shape(tuple(shape), {})
    except KeyError as e:
        raise UnsupportedKernel(f"symbolic shape {shape}: {e}") from e


def _concrete_dim(dim):
    """Resolve one dim, mapping unbound symbols to UnsupportedKernel."""
    try:
        return resolve(dim, {})
    except KeyError as e:
        raise UnsupportedKernel(f"symbolic dim {dim!r}: {e}") from e


def contiguous_strides(shape):
    """Row-major strides for a concrete shape; single source is `dim`.

    Exposed here (not re-implemented in `backends`) because backends may
    import `kernel_ir` but not `dim` (layer rule), and duplicated stride
    math has already caused real bugs.
    """
    return strides_for_shape(tuple(shape))


class _DtypeOnly:
    """Metadata-only stand-in for a value the kernel computes in registers.

    `KernelBuffer` exposes `dtype` through its base buffer; a fused prologue
    output has no buffer, but lowering only reads `dtype` for bind metadata.
    """

    __slots__ = ("dtype",)

    def __init__(self, dtype):
        self.dtype = dtype


def build_kernel(nodes, terminal, resolve_input, aliases=None, prebound=()):
    """Build a Kernel for one fused group evaluated at `terminal`.

    `nodes` are the group's compute nodes in order. `resolve_input(node)`
    returns ("lit", value, kind, bits) for scalars or ("buf", base, shape,
    strides, offset) for tensor inputs. `aliases` maps nodes to precomputed
    refs (e.g. a matmul's accumulator as ("acc",)); aliased nodes are never
    lowered themselves. `prebound` lists nodes whose buffers are bound first
    (in order), so later refs share their indices instead of allocating new
    input slots. Refs: ("buf", i), ("tmp", j), ("acc",),
    ("lit", value, kind, bits).
    """
    nodes = list(nodes)
    aliases = aliases or {}
    if terminal not in nodes:
        raise ValueError("terminal is not in the group")
    if any(FAMILY.get(node.op) == "reduction" for node in nodes):
        if aliases or prebound:
            raise UnsupportedKernel(
                "reduction groups do not take aliases or prebound inputs"
            )
        return _build_reduce_kernel(nodes, terminal, resolve_input)
    for node in nodes:
        if FAMILY.get(node.op) != "elementwise":
            raise UnsupportedKernel(f"cannot compile {node.op}")
        if node.op is Op.DIV and {i.dtype.kind for i in node.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")

    tmp_index = {node: i for i, node in enumerate(nodes)}
    inputs: list[KernelBuffer] = []
    buf_index: dict[Node, int] = {}
    for pn in prebound:
        if pn in buf_index:
            continue
        r = resolve_input(pn)
        if r[0] != "buf":
            raise UnsupportedKernel("prebound input must be a buffer")
        _, base, shape, strides, offset = r
        buf_index[pn] = len(inputs)
        inputs.append(
            KernelBuffer(
                base,
                _concrete_shape(shape),
                _concrete_shape(strides),
                _concrete_dim(offset),
            )
        )

    def ref(node):
        if node in aliases:
            return aliases[node]
        if node in tmp_index:
            return ("tmp", tmp_index[node])
        resolved = resolve_input(node)
        if resolved[0] == "lit":
            _, value, kind, bits = resolved
            return ("lit", value, kind, bits)
        _, base, shape, strides, offset = resolved
        if node not in buf_index:
            buf_index[node] = len(inputs)
            inputs.append(
                KernelBuffer(
                    base,
                    _concrete_shape(shape),
                    _concrete_shape(strides),
                    _concrete_dim(offset),
                )
            )
        return ("buf", buf_index[node])

    ops = []
    for node in nodes:
        if len(node.inputs) == 1:
            ops.append((node.op, ref(node.inputs[0]), None))
            continue
        left = ref(node.inputs[0])
        right = ref(node.inputs[1])
        ops.append((node.op, left, right))

    out_shape = _concrete_shape(terminal.shape)
    return Kernel(
        out_shape=out_shape,
        out_strides=tuple(strides_for_shape(out_shape)),
        out_dtype=terminal.dtype,
        inputs=inputs,
        ops=ops,
        node_dtypes=[(n.dtype.kind, n.dtype.bits) for n in nodes],
        out_ref=("tmp", tmp_index[terminal]),
        input_nodes=tuple(sorted(buf_index, key=buf_index.__getitem__)),
    )


def _build_reduce_kernel(nodes, terminal, resolve_input):
    """Build the unified Kernel for a single-reduction group.

    The body is the elementwise prologue chain evaluated at each iteration;
    `reduce` folds it into the output over `axes`. When the terminal is an
    elementwise consumer, `epilogue` is that chain over the reduced output with
    the reduction result as `("acc",)`.
    """
    nodes = list(nodes)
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
        red_out = _concrete_shape(red.shape)
        if _concrete_shape(terminal.shape) != red_out:
            raise UnsupportedKernel(
                f"reduction epilogue must end at a {red_out} elementwise node"
            )
        if (terminal.dtype.kind, terminal.dtype.bits) != (
            red.dtype.kind,
            red.dtype.bits,
        ):
            raise UnsupportedKernel("reduction epilogue must preserve dtype")
        epi_set = set(epis)
        for n in epis:
            for i in n.inputs:
                if i is red or i in epi_set:
                    continue
                if i in in_group:
                    raise UnsupportedKernel("reduction epilogue reads an internal node")

    for n in prologue_nodes + epis:
        if n.op is Op.DIV and {i.dtype.kind for i in n.inputs} & {"int", "bool"}:
            raise UnsupportedKernel("integer/bool division has no defined lowering yet")

    (src,) = red.inputs
    loop_shape = _concrete_shape(src.shape)
    out_shape = _concrete_shape(red.shape)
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
    inputs: list[KernelBuffer] = []
    node_index: dict[Node, int] = {}
    for n in bind_nodes:
        r = resolve_input(n)
        if r[0] != "buf":
            raise UnsupportedKernel("reduction input must be a buffer")
        _, base, shape, strides, offset = r
        node_index[n] = len(inputs)
        inputs.append(
            KernelBuffer(
                base,
                _concrete_shape(shape),
                _concrete_shape(strides),
                _concrete_dim(offset),
            )
        )

    body_index = {n: i for i, n in enumerate(prologue_nodes)}
    if prologue_nodes and src not in body_index:
        raise UnsupportedKernel("reduction prologue does not end at its input")

    def body_ref(n):
        if n in body_index:
            return ("tmp", body_index[n])
        r = resolve_input(n)
        if r[0] == "lit":
            _, value, kind, bits = r
            return ("lit", value, kind, bits)
        if n not in node_index:
            raise UnsupportedKernel(f"reduction body cannot bind {n!r}")
        return ("buf", node_index[n])

    body_ops = []
    for n in prologue_nodes:
        if len(n.inputs) == 1:
            body_ops.append((n.op, body_ref(n.inputs[0]), None))
        else:
            body_ops.append((n.op, body_ref(n.inputs[0]), body_ref(n.inputs[1])))
    if src in body_index:
        body_ref_out = ("tmp", body_index[src])
    elif src in node_index:
        body_ref_out = ("buf", node_index[src])
    else:
        raise UnsupportedKernel(f"{red.op.name.lower()} over a scalar is deferred")

    epilogue = None
    if terminal is not red:
        epi_index = {n: i for i, n in enumerate(epis)}

        def epi_ref(n):
            if n is red:
                return ("acc",)
            if n in epi_index:
                return ("tmp", epi_index[n])
            r = resolve_input(n)
            if r[0] == "lit":
                _, value, kind, bits = r
                return ("lit", value, kind, bits)
            if n not in node_index:
                raise UnsupportedKernel(f"reduction epilogue cannot bind {n!r}")
            return ("buf", node_index[n])

        epi_ops = []
        for n in epis:
            if len(n.inputs) == 1:
                epi_ops.append((n.op, epi_ref(n.inputs[0]), None))
            else:
                epi_ops.append((n.op, epi_ref(n.inputs[0]), epi_ref(n.inputs[1])))
        epilogue = Chain(
            epi_ops,
            [(n.dtype.kind, n.dtype.bits) for n in epis],
            ("tmp", epi_index[terminal]),
        )

    return Kernel(
        out_shape=out_shape,
        out_strides=tuple(strides_for_shape(out_shape)),
        out_dtype=red.dtype,
        inputs=inputs,
        ops=body_ops,
        node_dtypes=[(n.dtype.kind, n.dtype.bits) for n in prologue_nodes],
        out_ref=body_ref_out,
        loop_shape=loop_shape,
        reduce=Reduce(axes, red.op),
        epilogue=epilogue,
        input_nodes=tuple(bind_nodes),
    )


class MatmulKernel:
    """Device-agnostic batched matmul: C[..., M, N] = A[..., M, K] @ B[..., K, N].

    A and B are KernelBuffers (views fold in via strides/offset).
    `batch_shape` holds the leading dims (identical for A, B, and the
    output); rank 2 is the degenerate case with an empty batch. `prologue`
    is an optional fused elementwise chain evaluated per input element
    instead of reading one operand (`prologue_side` says which); `epilogue`
    is an optional fused elementwise chain applied per output element after
    accumulation; its inputs bind alongside A and B, and one of them must
    be the ("acc",) accumulator placeholder. Prologue and epilogue share
    one prebound input prefix in bind order, so a buffer has one slot.
    """

    __slots__ = (
        "m",
        "n",
        "k",
        "a",
        "b",
        "out_dtype",
        "epilogue",
        "batch_shape",
        "prologue",
        "prologue_side",
        "a_param",
        "b_param",
    )

    def __init__(
        self,
        m,
        n,
        k,
        a,
        b,
        out_dtype,
        epilogue=None,
        batch_shape=(),
        prologue=None,
        prologue_side=None,
        a_param=None,
        b_param=None,
    ):
        self.m = m
        self.n = n
        self.k = k
        self.a = a
        self.b = b
        self.out_dtype = out_dtype
        self.epilogue = epilogue
        self.batch_shape = tuple(batch_shape)
        self.prologue = prologue
        self.prologue_side = prologue_side
        self.a_param = a_param
        self.b_param = b_param

    @property
    def out_shape(self):
        return tuple(self.batch_shape) + (self.m, self.n)

    @property
    def out_numel(self):
        numel = self.m * self.n
        for d in self.batch_shape:
            numel *= d
        return numel


def bound_input_nodes(nodes):
    """External inputs in bind order (one source for building and binding).

    Kernel IR and the backends both use this order; `runtime.bound_input_nodes`
    delegates here so the two cannot drift.
    """
    in_group = set(nodes)
    seen = set()
    ordered = []
    for n in nodes:
        for inp in n.inputs:
            if inp in in_group or inp in seen:
                continue
            seen.add(inp)
            if inp.op is Op.CONST:
                continue
            ordered.append(inp)
    return ordered


def split_matmul_group(nodes, node):
    """Split a matmul group's non-MATMUL nodes into prologue/epilogue sides.

    Consumers of the matmul are epilogue nodes; nodes feeding exactly one
    operand are that side's prologue. A node feeding both operands, or
    feeding neither side, is rejected by the builder (stays split, as
    today). Shared with the executor so both sides agree.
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
            # Prologue membership is ancestorhood: n feeds the operand, so
            # the operand reaches n walking inputs upstream.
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
    return pro_a, pro_b, epi


def build_matmul(nodes, terminal, resolve_input):
    """Build a MatmulKernel for a single-MATMUL group, plus optional prologue.

    `resolve_input(node)` returns ("buf", base, shape, strides, offset);
    scalars are rejected (scaled matmul is alpha*A@B, deferred). Elementwise
    chains feeding at most one operand form a prologue evaluated per input
    element instead of reading that operand; extra elementwise nodes form an
    epilogue evaluated per output element after accumulation; the matmul
    output is referenced as ("acc",) inside it. Prologue and epilogue share
    one prebound input prefix in bind order, so a buffer has one slot.
    """
    nodes = list(nodes)
    heavies = [n for n in nodes if FAMILY.get(n.op) == "heavy"]
    if len(heavies) != 1:
        raise UnsupportedKernel("matmul groups hold exactly one MATMUL node")
    node = heavies[0]
    if node.dtype.kind == "bool":
        raise UnsupportedKernel("bool matmul has no defined lowering yet")
    in_group = set(nodes)
    (a_node, b_node) = node.inputs
    pro_a, pro_b, epi = split_matmul_group(nodes, node)
    if pro_a and pro_b:
        raise UnsupportedKernel("matmul prologue feeds both operands; stays split")
    parts = {}
    for inp in node.inputs:
        resolved = resolve_input(inp)
        if resolved[0] != "buf":
            raise UnsupportedKernel("matmul over scalars is deferred (no alpha yet)")
        _, base, shape, strides, offset = resolved
        parts[inp] = KernelBuffer(
            base,
            _concrete_shape(shape),
            _concrete_shape(strides),
            _concrete_dim(offset),
        )
    a_shape, b_shape = parts[node.inputs[0]].shape, parts[node.inputs[1]].shape
    if len(a_shape) < 2 or len(b_shape) < 2:
        raise UnsupportedKernel(f"matmul needs rank >= 2, got {a_shape} @ {b_shape}")
    batch = tuple(a_shape[:-2])
    if batch != tuple(b_shape[:-2]):
        raise UnsupportedKernel(
            f"matmul batch dims must match (no broadcast yet), got {a_shape} @ {b_shape}"
        )
    (m, k1), (k2, n) = a_shape[-2:], b_shape[-2:]
    if k1 != k2:
        raise ValueError(f"matmul inner dims differ: {k1} vs {k2}")
    if tuple(batch) + (m, n) != tuple(_concrete_shape(node.shape)):
        raise ValueError(f"matmul out shape {node.shape} != {tuple(batch) + (m, n)}")
    # One prebound prefix in bind order shared by prologue and epilogue, so
    # every buffer has exactly the slot `_bind_buffers` provides.
    prebound = [i for i in bound_input_nodes(nodes) if resolve_input(i)[0] == "buf"]
    prologue = None
    prologue_side = None
    if pro_a or pro_b:
        if any(FAMILY.get(n.op) != "elementwise" for n in pro_a + pro_b):
            raise UnsupportedKernel("matmul prologue must be elementwise")
        prologue_side = "a" if pro_a else "b"
        chain = pro_a if pro_a else pro_b
        operand = a_node if pro_a else b_node
        prologue = build_kernel(chain, operand, resolve_input, prebound=prebound)
    epilogue = None
    if epi:
        if any(FAMILY.get(n.op) != "elementwise" for n in epi):
            raise UnsupportedKernel("matmul epilogue must be elementwise")
        expected_out = tuple(batch) + (m, n)
        if terminal is node or tuple(_concrete_shape(terminal.shape)) != expected_out:
            raise UnsupportedKernel(
                f"matmul epilogue must end at a {expected_out} elementwise node"
            )
        if (terminal.dtype.kind, terminal.dtype.bits) != (
            node.dtype.kind,
            node.dtype.bits,
        ):
            raise UnsupportedKernel("matmul epilogue must preserve dtype")
        epis = [n for n in epi if _reaches_in_group(in_group, terminal, n)]
        epilogue = build_kernel(
            epis, terminal, resolve_input, aliases={node: ("acc",)}, prebound=prebound
        )
    elif terminal is not node:
        raise UnsupportedKernel("matmul groups hold exactly one MATMUL node")
    pre_index = {n: i for i, n in enumerate(prebound)}
    return MatmulKernel(
        m,
        n,
        k1,
        parts[node.inputs[0]],
        parts[node.inputs[1]],
        node.dtype,
        epilogue,
        batch_shape=batch,
        prologue=prologue,
        prologue_side=prologue_side,
        a_param=pre_index.get(a_node),
        b_param=pre_index.get(b_node),
    )


class SumKernel:
    """Device-agnostic reduction over a strided input.

    `a` is the reduction input. `prologue` is an optional fused elementwise
    chain evaluated per input element before accumulation (same `Kernel`
    built by `build_kernel`; its out shape is the input shape and its final
    temp feeds the accumulator). `epilogue` is an optional fused elementwise
    chain applied per output element after accumulation (the reduction output
    is referenced as `("acc",)` inside it, mirroring `MatmulKernel.epilogue`).
    None means a plain reduction.
    """

    __slots__ = (
        "a",
        "axes",
        "out_shape",
        "out_strides",
        "out_dtype",
        "prologue",
        "epilogue",
    )

    def __init__(
        self, a, axes, out_shape, out_strides, out_dtype, prologue=None, epilogue=None
    ):
        self.a = a
        self.axes = axes
        self.out_shape = out_shape
        self.out_strides = out_strides
        self.out_dtype = out_dtype
        self.prologue = prologue
        self.epilogue = epilogue


class MaxKernel:
    """Device-agnostic max reduction over strided input axes.

    Same shape as `SumKernel` (`a`, `axes`, output shape/strides/dtype,
    optional elementwise `prologue` and `epilogue`); only the accumulation
    differs (conditional update from a type minimum instead of `+=` from
    zero).
    """

    __slots__ = (
        "a",
        "axes",
        "out_shape",
        "out_strides",
        "out_dtype",
        "prologue",
        "epilogue",
    )

    def __init__(
        self, a, axes, out_shape, out_strides, out_dtype, prologue=None, epilogue=None
    ):
        self.a = a
        self.axes = axes
        self.out_shape = out_shape
        self.out_strides = out_strides
        self.out_dtype = out_dtype
        self.prologue = prologue
        self.epilogue = epilogue


def build_sum(nodes, terminal, resolve_input):
    return _build_reduction(nodes, terminal, resolve_input, Op.SUM, SumKernel)


def build_max(nodes, terminal, resolve_input):
    kernel = _build_reduction(nodes, terminal, resolve_input, Op.MAX, MaxKernel)
    if any(kernel.a.shape[ax] == 0 for ax in kernel.axes):
        raise UnsupportedKernel("max over an empty axis is undefined")
    return kernel


class PadKernel:
    """Device-agnostic write of a strided input into a zero-filled output.

    This is the adjoint of `narrow`: `a` is the slice, `out_shape` is the full
    target, and `dim`/`start` place the slice along one axis. The output is a
    fresh contiguous buffer; every other element is zero.
    """

    __slots__ = ("a", "out_shape", "out_strides", "out_dtype", "dim", "start")

    def __init__(self, a, out_shape, out_strides, out_dtype, dim, start):
        self.a = a
        self.out_shape = out_shape
        self.out_strides = out_strides
        self.out_dtype = out_dtype
        self.dim = dim
        self.start = start


def build_pad(nodes, terminal, resolve_input):
    """Build a PadKernel for a single-PAD group (the `narrow` adjoint)."""
    nodes = list(nodes)
    if len(nodes) != 1 or nodes[0].op is not Op.PAD:
        raise UnsupportedKernel("pad groups hold exactly one PAD node")
    node = nodes[0]
    if terminal is not node:
        raise UnsupportedKernel("pad group terminal must be the PAD node")
    resolved = resolve_input(node.inputs[0])
    if resolved[0] != "buf":
        raise UnsupportedKernel("pad over a scalar is deferred")
    _, base, shape, strides, offset = resolved
    a = KernelBuffer(
        base,
        _concrete_shape(shape),
        _concrete_shape(strides),
        _concrete_dim(offset),
    )
    out_shape = _concrete_shape(node.shape)
    dim = int(node.arg[0])
    start = int(node.arg[1])
    if len(a.shape) != len(out_shape):
        raise ValueError(f"pad input {a.shape} and output {out_shape} rank differ")
    if dim < 0 or dim >= len(out_shape):
        raise ValueError(f"pad dim {dim} out of range for {out_shape}")
    for axis, (src, dst) in enumerate(zip(a.shape, out_shape)):
        if axis != dim and src != dst:
            raise ValueError(f"pad input {a.shape} does not fit output {out_shape}")
    if start < 0 or start + a.shape[dim] > out_shape[dim]:
        raise ValueError(
            f"pad slice [{start}, {start + a.shape[dim]}) "
            f"does not fit axis {dim} of {out_shape}"
        )
    if (a.buffer.dtype.kind, a.buffer.dtype.bits) != (
        node.dtype.kind,
        node.dtype.bits,
    ):
        raise UnsupportedKernel("pad must preserve dtype")
    return PadKernel(
        a, out_shape, tuple(strides_for_shape(out_shape)), node.dtype, dim, start
    )


def _reaches_in_group(nodes_set, start, target):
    """True when `target` is reachable from `start` following inputs in-group."""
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


def split_reduction_group(nodes, red):
    """Split a reduction group's non-reduction nodes into prologue/epilogue.

    Epilogue nodes consume the reduction output (transitively); prologue
    nodes feed the reduction input. The red-consumes check comes first: a
    consumer that also reaches the input (skip connection) is still an
    epilogue node. Anything else keeps the legacy meaning (prologue), so
    unmodeled shapes behave exactly as before. Shared with the executor so
    both sides agree on which nodes belong where.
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


def _build_reduction(nodes, terminal, resolve_input, kind, kernel_cls):
    nodes = list(nodes)
    reds = [n for n in nodes if FAMILY.get(n.op) == "reduction"]
    if len(reds) != 1 or (
        reds[0] is not terminal and FAMILY.get(terminal.op) != "elementwise"
    ):
        raise UnsupportedKernel(
            f"{kind.name.lower()} groups hold exactly one {kind.name} terminal"
        )
    node = reds[0]
    if node.op is not kind:
        raise UnsupportedKernel(f"mixed reduction group: {node.op} is not {kind}")
    if node.dtype.kind == "bool":
        raise UnsupportedKernel(f"bool {kind.name.lower()} has no defined lowering yet")
    prologue_nodes, epilogue_nodes = split_reduction_group(nodes, node)
    in_group = set(nodes)
    # Structural epilogue checks first (no buffer resolution): a shape- or
    # dtype-changing epilogue must fail here as UnsupportedKernel so both
    # the session planner and the legacy per-group path fall back to the
    # interpreter instead of crashing on a missing in-group value.
    epis: list = []
    if terminal is not node:
        if terminal not in epilogue_nodes:
            raise UnsupportedKernel(
                f"{kind.name.lower()} terminal is neither the reduction nor its consumer"
            )
        epis = [n for n in epilogue_nodes if _reaches_in_group(in_group, terminal, n)]
        if any(FAMILY.get(n.op) != "elementwise" for n in epis):
            raise UnsupportedKernel(f"{kind.name.lower()} epilogue must be elementwise")
        red_out = _concrete_shape(node.shape)
        if tuple(_concrete_shape(terminal.shape)) != red_out:
            raise UnsupportedKernel(
                f"{kind.name.lower()} epilogue must end at a {red_out} elementwise node"
            )
        if (terminal.dtype.kind, terminal.dtype.bits) != (
            node.dtype.kind,
            node.dtype.bits,
        ):
            raise UnsupportedKernel(f"{kind.name.lower()} epilogue must preserve dtype")
        epi_set = set(epis)
        for n in epis:
            for i in n.inputs:
                if i is node or i in epi_set:
                    continue
                if i in in_group:
                    raise UnsupportedKernel(
                        f"{kind.name.lower()} epilogue reads an internal node"
                    )
    if prologue_nodes:
        # The reduction reads the fused prologue's output, which has no
        # buffer in this execution: `a` carries shape/dtype metadata only.
        # Resolving the source node here would look up an in-group value the
        # executor never stores (the fallback this function used to cause).
        src_node = node.inputs[0]
        shape = _concrete_shape(src_node.shape)
        a = KernelBuffer(
            _DtypeOnly(src_node.dtype), shape, tuple(strides_for_shape(shape)), 0
        )
    else:
        resolved = resolve_input(node.inputs[0])
        if resolved[0] != "buf":
            raise UnsupportedKernel(f"{kind.name.lower()} over a scalar is deferred")
        _, base, shape, strides, offset = resolved
        a = KernelBuffer(
            base,
            _concrete_shape(shape),
            _concrete_shape(strides),
            _concrete_dim(offset),
        )
    axes = tuple(node.arg)
    out_shape = _concrete_shape(node.shape)
    if len(axes) + len(out_shape) != len(a.shape):
        raise ValueError(
            f"{kind.name.lower()} axes {axes} do not match input {a.shape} -> output {out_shape}"
        )
    prologue = None
    if prologue_nodes:
        if any(FAMILY.get(n.op) != "elementwise" for n in prologue_nodes):
            raise UnsupportedKernel(f"{kind.name.lower()} prologue must be elementwise")
        (src,) = node.inputs
        prologue = build_kernel(prologue_nodes, src, resolve_input)
    epilogue = None
    if terminal is not node:
        # Epilogue inputs besides the accumulator must be external buffers.
        # Nodes shared with the prologue side need no guard: they are
        # prebound below, so both sides share one buffer slot
        # (matmul-epilogue style).
        (src,) = node.inputs
        prebound = []
        seen_pre = set()
        for n in prologue_nodes:
            for i in n.inputs:
                if i in in_group or i in seen_pre:
                    continue
                seen_pre.add(i)
                if resolve_input(i)[0] == "buf":
                    prebound.append(i)
        if src not in in_group and src not in seen_pre:
            if resolve_input(src)[0] == "buf":
                prebound.append(src)
        epi_set = set(epis)
        for n in epis:
            for i in n.inputs:
                if i is node or i in epi_set:
                    continue
                if resolve_input(i)[0] != "buf":
                    continue
                if i in in_group:
                    raise UnsupportedKernel(
                        f"{kind.name.lower()} epilogue reads an internal node"
                    )
        epilogue = build_kernel(
            epis, terminal, resolve_input, aliases={node: ("acc",)}, prebound=prebound
        )
    return kernel_cls(
        a,
        axes,
        out_shape,
        tuple(strides_for_shape(out_shape)),
        node.dtype,
        prologue,
        epilogue,
    )
