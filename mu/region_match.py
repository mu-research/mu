"""Attention pattern matching for the fused-region route (Stage 3A).

Matches the chain the composed attention path builds: optional scale MUL, QK
matmul, optional additive-mask ADD, softmax (MAX, SUB, EXP, SUM, DIV), PV
matmul, with views between. A match is returned only when the descriptor passes
`should_fuse_region`; otherwise the scheduler groups normally.
"""

from dataclasses import dataclass

from mu import regions
from mu.regions import AttentionRegion, MaskSpec
from mu.stitch import FAMILY, Op

__all__ = ["AttentionMatch", "match_attention"]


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


def _is_view(node) -> bool:
    return FAMILY.get(node.op) == "view"


def _through_views(node):
    while _is_view(node):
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
        if not _f32(n):
            return None
        if n in keep and n is not pv:
            return None
        if n is not pv:
            for consumer in cons_map.get(n, ()):
                if consumer not in group:
                    return None
    for boundary in boundaries:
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
    if not regions.should_fuse_region(
        desc, single_consumer=True, keep=False, backend="c"
    ):
        return None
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
