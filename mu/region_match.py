"""Attention pattern matching for the fused-region route (Stage 3A).

Matches the chain the composed attention path builds: optional scale MUL, QK
matmul, optional additive-mask ADD, softmax (MAX, SUB, EXP, SUM, DIV), PV
matmul, with views between. Matching is structural and backend-neutral; the
scheduler (forward) and autograd backward seam apply the policy predicate
`regions.should_fuse_region(desc, backend=...)` to choose a match.
"""

from dataclasses import dataclass

from mu.regions import AttentionRegion, LayerNormRegion, MaskSpec
from mu.stitch import FAMILY, Op

__all__ = [
    "AttentionMatch",
    "BackwardMatch",
    "LayerNormMatch",
    "match_attention",
    "match_backward",
    "match_layernorm",
    "match_regions",
]


@dataclass(frozen=True)
class AttentionMatch:
    nodes: tuple
    out_node: object
    q_node: object
    k_node: object
    v_node: object
    mask_node: object | None
    batch: int
    heads: int
    seq: int
    head_dim: int
    scale: float
    desc: AttentionRegion


@dataclass(frozen=True)
class BackwardMatch:
    """A fused attention-backward call: three marker output nodes and inputs."""

    nodes: tuple
    q_node: object
    k_node: object
    v_node: object
    out_node: object
    dout_node: object
    mask_node: object | None
    batch: int
    heads: int
    seq: int
    head_dim: int
    scale: float


@dataclass(frozen=True)
class LayerNormMatch:
    nodes: tuple
    out_node: object
    x_node: object
    weight_node: object | None
    bias_node: object | None
    rows: int
    cols: int
    eps: float
    desc: LayerNormRegion


def _is_view(node) -> bool:
    return FAMILY.get(node.op) == "view"


def _through_views(node):
    while _is_view(node) and node.op is not Op.STOP_GRAD:
        (node,) = node.inputs
    return node


def _f32(node) -> bool:
    return node.dtype.kind == "float" and node.dtype.bits == 32


def _match_chain(pv, cons_map, topo, keep):
    p = _through_views(pv.inputs[0])
    if p.op is not Op.DIV:
        return None
    num = _through_views(p.inputs[0])
    den = _through_views(p.inputs[1])
    if num.op is not Op.EXP or den.op is not Op.SUM:
        return None
    if _through_views(den.inputs[0]) is not num:
        return None
    sub = _through_views(num.inputs[0])
    if sub.op is not Op.SUB:
        return None
    a, b = _through_views(sub.inputs[0]), _through_views(sub.inputs[1])
    if a.op is Op.MAX and b.op is not Op.MAX:
        mx, scores = a, b
    elif b.op is Op.MAX and a.op is not Op.MAX:
        mx, scores = b, a
    else:
        return None
    if _through_views(mx.inputs[0]) is not scores:
        return None

    mask_node = None
    if scores.op is Op.ADD:
        s0, s1 = scores.inputs
        if s0.op is Op.MATMUL and s1.op is not Op.MATMUL:
            qk, mask_node = s0, s1
        elif s1.op is Op.MATMUL and s0.op is not Op.MATMUL:
            qk, mask_node = s1, s0
        else:
            return None
    elif scores.op is Op.MATMUL:
        qk = scores
    else:
        return None

    q_in, k_in = qk.inputs
    scale = 1.0
    if q_in.op is Op.MUL:
        m0, m1 = q_in.inputs
        if m0.op is Op.CONST and m1.op is not Op.CONST:
            q_node, const = m1, m0
        elif m1.op is Op.CONST and m0.op is not Op.CONST:
            q_node, const = m0, m1
        else:
            q_node, const = q_in, None
        if const is not None:
            value = const.value
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            scale = float(value)
    else:
        q_node = q_in

    q_shape = tuple(q_node.shape)
    if len(q_shape) != 4 or any(
        isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in q_shape
    ):
        return None
    batch, heads, seq, head_dim = q_shape
    k_shape = tuple(k_in.shape)
    if (
        k_shape == (batch, heads, head_dim, seq)
        and k_in.op is Op.PERMUTE
        and tuple(k_in.arg) == (0, 1, 3, 2)
        and tuple(k_in.inputs[0].shape) == q_shape
    ):
        k_node = k_in.inputs[0]
    elif k_shape == q_shape:
        k_node = k_in
    else:
        return None
    v_node = pv.inputs[1]
    if tuple(v_node.shape) != q_shape or tuple(pv.shape) != q_shape:
        return None
    if tuple(p.shape) != (batch, heads, seq, seq):
        return None
    if tuple(scores.shape) != (batch, heads, seq, seq):
        return None
    if mask_node is not None:
        if tuple(mask_node.shape) != (seq, seq):
            return None
        mask_spec = MaskSpec("additive", (seq, seq))
    else:
        mask_spec = MaskSpec()

    boundaries = {q_node, k_node, v_node}
    if mask_node is not None:
        boundaries.add(mask_node)
    group = set()
    stack = [pv]
    while stack:
        n = stack.pop()
        if n in group or n in boundaries or n.op in (Op.INPUT, Op.CONST):
            continue
        group.add(n)
        for inp in n.inputs:
            if inp not in boundaries:
                stack.append(inp)

    for n in group:
        if n.op is Op.STOP_GRAD:
            return None
        if not _f32(n):
            return None
        if n in keep and n is not pv:
            return None
        if n is not pv:
            for consumer in cons_map.get(n, ()):
                if consumer not in group:
                    return None
    for boundary in boundaries:
        if boundary.op is Op.STOP_GRAD:
            return None
        if not _f32(boundary):
            return None

    desc = AttentionRegion(
        batch=batch,
        heads=heads,
        seq=seq,
        head_dim=head_dim,
        dtype="float32",
        mask=mask_spec,
    )
    ordered = tuple(n for n in topo if n in group)
    return AttentionMatch(
        nodes=ordered,
        out_node=pv,
        q_node=q_node,
        k_node=k_node,
        v_node=v_node,
        mask_node=mask_node,
        batch=batch,
        heads=heads,
        seq=seq,
        head_dim=head_dim,
        scale=scale,
        desc=desc,
    )


def match_attention(nodes, keep=frozenset()):
    """Return attention matches for one topo-ordered node list."""
    cons_map: dict = {}
    for n in nodes:
        for inp in n.inputs:
            cons_map.setdefault(inp, []).append(n)
    used: set = set()
    matches = []
    for pv in nodes:
        if pv in used or pv.op is not Op.MATMUL:
            continue
        m = _match_chain(pv, cons_map, nodes, keep)
        if m is None or any(n in used for n in m.nodes):
            continue
        matches.append(m)
        used.update(m.nodes)
    return matches


def _const_float(node):
    if node.op is not Op.CONST:
        return None
    value = node.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _match_layernorm(final, cons_map, topo, keep, used):
    weight_node = bias_node = None
    norm = final
    if final.op is Op.ADD:
        a, b = final.inputs
        if a.op is Op.MUL and b.op is not Op.MUL:
            mul, bias_node = a, b
        elif b.op is Op.MUL and a.op is not Op.MUL:
            mul, bias_node = b, a
        else:
            return None
        m0, m1 = mul.inputs
        if m0.op is Op.DIV and m1.op is not Op.DIV:
            norm, weight_node = m0, m1
        elif m1.op is Op.DIV and m0.op is not Op.DIV:
            norm, weight_node = m1, m0
        else:
            return None
    if norm.op is not Op.DIV:
        return None
    centered = norm.inputs[0]
    if centered.op is not Op.SUB:
        return None
    sqrt = _through_views(norm.inputs[1])
    if sqrt.op is not Op.SQRT:
        return None
    add = sqrt.inputs[0]
    if add.op is not Op.ADD:
        return None
    a0, a1 = add.inputs
    eps_val = _const_float(a0)
    if eps_val is not None:
        var_div = a1
    else:
        eps_val = _const_float(a1)
        var_div = a0
        if eps_val is None:
            return None
    if var_div.op is not Op.DIV:
        return None
    v0, v1 = var_div.inputs
    cnt2 = _const_float(v1)
    if cnt2 is not None:
        var_sum = v0
    else:
        cnt2 = _const_float(v0)
        var_sum = v1
        if cnt2 is None:
            return None
    if var_sum.op is not Op.SUM:
        return None
    var_mul = var_sum.inputs[0]
    if (
        var_mul.op is not Op.MUL
        or var_mul.inputs[0] is not centered
        or var_mul.inputs[1] is not centered
    ):
        return None
    c0, c1 = centered.inputs
    mean_div = _through_views(c1)
    if mean_div.op is Op.DIV and _through_views(c0).op is not Op.DIV:
        x_node = c0
    elif _through_views(c0).op is Op.DIV and _through_views(c1).op is not Op.DIV:
        mean_div = _through_views(c0)
        x_node = c1
    else:
        return None
    if mean_div.op is not Op.DIV:
        return None
    n0, n1 = mean_div.inputs
    cnt1 = _const_float(n1)
    if cnt1 is not None:
        mean_sum = n0
    else:
        cnt1 = _const_float(n0)
        mean_sum = n1
        if cnt1 is None:
            return None
    if mean_sum.op is not Op.SUM:
        return None
    if _through_views(mean_sum.inputs[0]) is not x_node:
        return None
    x_shape = tuple(x_node.shape)
    if not x_shape or any(
        isinstance(d, bool) or not isinstance(d, int) or d <= 0 for d in x_shape
    ):
        return None
    axes = tuple(mean_sum.arg)
    if not axes or axes != tuple(range(len(x_shape) - len(axes), len(x_shape))):
        return None
    if tuple(var_sum.arg) != axes:
        return None
    cols = 1
    for d in x_shape[len(x_shape) - len(axes) :]:
        cols *= d
    rows = 1
    for d in x_shape[: len(x_shape) - len(axes)]:
        rows *= d
    if float(cnt1) != float(cols) or float(cnt2) != float(cols):
        return None
    if weight_node is not None:
        if bias_node is None:
            return None
        if tuple(weight_node.shape) != (cols,) or tuple(bias_node.shape) != (cols,):
            return None
    boundaries = {x_node}
    if weight_node is not None:
        boundaries.add(weight_node)
        boundaries.add(bias_node)
    group = set()
    stack = [final]
    while stack:
        n = stack.pop()
        if n in group or n in boundaries or n.op in (Op.INPUT, Op.CONST):
            continue
        group.add(n)
        for inp in n.inputs:
            if inp not in boundaries:
                stack.append(inp)
    for n in group:
        if n.op is Op.STOP_GRAD:
            return None
        if not _f32(n):
            return None
        if n in used:
            return None
        if n in keep and n is not final:
            return None
        if n is not final:
            for consumer in cons_map.get(n, ()):
                if consumer not in group:
                    return None
    for boundary in boundaries:
        if boundary.op is Op.STOP_GRAD:
            return None
        if not _f32(boundary):
            return None
    desc = LayerNormRegion(rows=rows, cols=cols, eps=eps_val, dtype="float32")
    ordered = tuple(n for n in topo if n in group)
    return LayerNormMatch(
        nodes=ordered,
        out_node=final,
        x_node=x_node,
        weight_node=weight_node,
        bias_node=bias_node,
        rows=rows,
        cols=cols,
        eps=eps_val,
        desc=desc,
    )


def match_layernorm(nodes, keep=frozenset(), used=frozenset()):
    """Return LayerNorm matches for one topo-ordered node list."""
    cons_map: dict = {}
    for n in nodes:
        for inp in n.inputs:
            cons_map.setdefault(inp, []).append(n)
    taken = set(used)
    matches = []
    for final in reversed(nodes):
        if final.op not in (Op.ADD, Op.DIV):
            continue
        m = _match_layernorm(final, cons_map, nodes, keep, taken)
        if m is not None:
            matches.append(m)
            taken.update(m.nodes)
    return matches


def match_backward(nodes):
    """Group fused backward marker nodes by call, in dq/dk/dv order.

    Returns `(match, present_outputs)` pairs. A call may have only some of its
    output nodes reachable from this graph's roots; the executor still runs the
    multi-output kernel and stores only the present outputs.
    """
    present = set(nodes)
    seen: set = set()
    found = []
    for node in nodes:
        match = getattr(node, "region_call", None)
        if match is None or id(match) in seen:
            continue
        seen.add(id(match))
        outputs = tuple(n for n in match.nodes if n in present)
        if outputs:
            found.append((match, outputs))
    return found


def match_regions(nodes, keep=frozenset()):
    """Attention matches first, then LayerNorm matches over unused nodes."""
    att = match_attention(nodes, keep)
    used = set()
    for m in att:
        used.update(m.nodes)
    return att + match_layernorm(nodes, keep, used)
