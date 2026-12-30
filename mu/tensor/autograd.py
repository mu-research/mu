"""Reverse-mode autograd: VJP rules and `backward` orchestration.

Lives beside `core.py` (which owns the public API). `core.py` imports
this lazily inside `Tensor.backward`, so this module may import `Tensor`
normally without creating a cycle.

The whole forward + loss + every parameter gradient is handed to the
scheduler as one DAG, so fusion can see across the fwd/bwd boundary and the
loss value comes out as a by-product.
"""

from mu import regions
from mu.dim import strides_for_shape
from mu.executor.interpreter import CompileSession, Executor, materialize_view
from mu.region_match import BackwardMatch, match_attention
from mu.scheduler import Scheduler
from mu.stitch import Node, Op, Stitch
from mu.storage import Handle, View
from mu.tensor.core import Tensor, _wrap_trace_handle
from mu.trace import active_trace


def _default_targets(root, topo):
    """Tracking INPUT leaves reachable without crossing STOP_GRAD."""
    seen: set = set()
    leaves: set = set()
    stack = [root]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.op is Op.INPUT:
            if node.requires_grad:
                leaves.add(node)
            continue
        if node.op is Op.STOP_GRAD:
            continue
        stack.extend(node.inputs)
    return [n for n in topo if n in leaves]


def _normalize_targets(targets, topo, topo_set, root=None):
    """Validated leaf targets; `None` means every tracking leaf."""
    if targets is None:
        if root is not None:
            return _default_targets(root, topo)
        return [n for n in topo if n.op is Op.INPUT and n.requires_grad]
    out = []
    for t in targets:
        node = t.node if isinstance(t, Tensor) else t
        if node not in topo_set:
            raise ValueError("backward target is not in this graph")
        if node.op is not Op.INPUT:
            raise ValueError("backward targets must be leaf tensors")
        if not node.requires_grad:
            raise ValueError("backward target does not require grad")
        out.append(node)
    # stable de-duplication, preserving caller order
    return list(dict.fromkeys(out))


def _needed_nodes(targets, topo):
    """Nodes on a path from a target up to the output (target descendants)."""
    consumers: dict = {}
    for node in topo:
        for inp in node.inputs:
            consumers.setdefault(inp, []).append(node)
    needed: set = set()
    stack = list(targets)
    while stack:
        node = stack.pop()
        if node in needed:
            continue
        needed.add(node)
        stack.extend(consumers.get(node, ()))
    return needed


def _normalize_gradient(tensor, gradient):
    if gradient is None:
        if tensor.shape != ():
            raise ValueError(
                f"backward needs a scalar output or an explicit grad, got shape {tensor.shape}"
            )
        return Tensor(1.0)
    if not isinstance(gradient, Tensor):
        raise TypeError(
            f"backward grad must be a Tensor, got {type(gradient).__name__}"
        )
    if gradient.shape != tensor.shape:
        raise ValueError(
            f"backward grad shape {gradient.shape} does not match output shape {tensor.shape}"
        )
    return gradient


def _attach_backward_region(match, grad, grads):
    """Attach one fused attention-backward call for a matched forward chain."""
    inputs = [
        match.q_node,
        match.k_node,
        match.v_node,
        grad.node,
        match.out_node,
    ]
    if match.mask_node is not None:
        inputs.append(match.mask_node)
    out_nodes = [
        Node(
            op=None,
            inputs=list(inputs),
            shape=boundary.shape,
            dtype=boundary.dtype,
            requires_grad=False,
        )
        for boundary in (match.q_node, match.k_node, match.v_node)
    ]
    call = BackwardMatch(
        nodes=tuple(out_nodes),
        q_node=match.q_node,
        k_node=match.k_node,
        v_node=match.v_node,
        out_node=match.out_node,
        dout_node=grad.node,
        mask_node=match.mask_node,
        batch=match.batch,
        heads=match.heads,
        seq=match.seq,
        head_dim=match.head_dim,
        scale=match.scale,
    )
    for node in out_nodes:
        setattr(node, "region_call", call)
    for boundary, node in zip((match.q_node, match.k_node, match.v_node), out_nodes):
        g = Tensor(node=node, shape=boundary.shape, dtype=boundary.dtype)
        grads[boundary] = grads[boundary] + g if boundary in grads else g


def grad_expressions(
    tensor, gradient=None, targets=None, accumulate=False, backend=None
):
    """Lazy gradients for validated leaf `targets`, without realizing.

    Used by `backward` (accumulating) and by `CompiledStep` (fresh graph per
    captured step). Only branches on a path from the output to a target are
    differentiated. With a backend, matched forward attention chains may emit
    one fused backward region instead of per-op VJPs when the region policy
    selects them for that backend.
    """
    gradient = _normalize_gradient(tensor, gradient)
    topo = Stitch(tensor.node).topo_sort()
    targets = _normalize_targets(targets, topo, set(topo), tensor.node)
    if not targets:
        return {}
    matches = {}
    if backend is not None:
        for match in match_attention(topo):
            if match.mask_node is not None and match.mask_node.requires_grad:
                continue
            if not regions.should_fuse_region(
                match.desc,
                single_consumer=True,
                keep=False,
                backend=backend,
                backward=True,
            ):
                continue
            matches[match.out_node] = match
    needed = _needed_nodes(targets, topo)
    grads = {tensor.node: gradient}
    for node in reversed(topo):
        if node not in needed:
            continue
        g = grads.get(node)
        if g is None:
            continue
        match = matches.get(node)
        if match is not None:
            _attach_backward_region(match, g, grads)
            continue
        for inp, g_in in _vjp(tensor, node, g):
            if inp not in needed:
                continue
            grads[inp] = g_in if inp not in grads else grads[inp] + g_in
    out = {node: grads[node] for node in targets if node in grads}
    missing = [node for node in targets if node not in grads]
    if missing:
        live = set(_default_targets(tensor.node, topo))
        unexpected = [node for node in missing if node in live]
        if unexpected:
            raise ValueError(f"backward targets were not reached: {unexpected}")
    if not accumulate:
        return out
    # Gradients accumulate across backward() calls until `zero_grad()`. Fold
    # `existing + new` into the same graph so it rides the one realize.
    for node, g in out.items():
        existing = node.grad
        if existing is None:
            continue
        if existing.shape != g.shape:
            raise ValueError(
                f"cannot accumulate grad: existing shape {existing.shape} "
                f"vs new {g.shape}"
            )
        if existing.dtype is not g.dtype:
            raise TypeError(
                f"cannot accumulate grad: existing dtype {existing.dtype} "
                f"vs new {g.dtype}"
            )
        out[node] = existing + g
    return out


def backward(tensor, gradient=None, backend="c", replay=None, targets=None):
    """Reverse-mode grads for INPUT leaves; needs a scalar or explicit grad."""
    if backend not in ("c", "interp", "metal"):
        raise ValueError(f"backend must be 'c', 'interp', or 'metal', got {backend!r}")
    grads_out = grad_expressions(
        tensor, gradient, targets, accumulate=True, backend=backend
    )
    if not grads_out:
        return
    # The loss itself is a root too: forward + loss + every gradient is
    # one graph, so the forward runs once per step and the loss value is
    # a by-product rather than a second realization.
    ctx = active_trace()
    keep = ctx.keep_nodes() if ctx is not None else frozenset()
    roots = [tensor.node] + [grads_out[node].node for node in grads_out]
    if ctx is not None:
        roots += ctx.extra_roots()
    stitch = Stitch(roots)
    ex = Executor(stitch, backend=backend)
    if backend == "interp":
        values = ex.run(keep=keep) if ctx is not None else ex.run()
    else:
        session = CompileSession(backend=backend)
        scheduler = Scheduler(stitch, backend=backend)
        candidates = (
            scheduler.schedule(keep=keep) if ctx is not None else scheduler.schedule()
        )
        ex.plan_into(candidates, keep, replay, session)
        session.compile()
        if ctx is not None:
            values = ex.run_candidates(
                candidates, backend=backend, replay=replay, session=session, keep=keep
            )
        else:
            values = ex.run_candidates(
                candidates, backend=backend, replay=replay, session=session
            )
    if ctx is not None:
        ctx.record_values(ex.retained, _wrap_trace_handle)
    if len(roots) == 1:
        values = {roots[0]: values}
    loss_handle = values[tensor.node]
    if isinstance(loss_handle, Handle):
        loss_buf = loss_handle.buffer
        if isinstance(loss_buf, View):
            loss_buf = materialize_view(loss_buf)
        tensor.buffer = loss_buf
        tensor.strides = strides_for_shape(tensor.shape)
    for node, g in grads_out.items():
        h = values[g.node]
        if not isinstance(h, Handle):
            raise RuntimeError(f"gradient for {node!r} did not realize a buffer")
        # A grad is a value, not a recipe: rewrap the realized buffer in a
        # fresh INPUT node so update expressions like `w - lr * w.grad`
        # do not embed the grad graph.
        buf = h.buffer
        if isinstance(buf, View):
            buf = materialize_view(buf)
        grad_node = Node(
            op=Op.INPUT, inputs=[], shape=h.shape, dtype=h.dtype, value=buf
        )
        node.grad = Tensor(node=grad_node, shape=h.shape, dtype=h.dtype, buffer=buf)


def _as_handle(n):
    return Tensor(node=n)


def _unbroadcast(grad, shape):
    shape = tuple(shape)
    current = grad.shape
    pad = len(current) - len(shape)
    axes = [
        i
        for i in range(len(current))
        if i < pad or (shape[i - pad] == 1 and current[i] != 1)
    ]
    for ax in sorted(axes, reverse=True):
        grad = grad.sum(ax)
    if grad.shape != shape:
        grad = grad.reshape(*shape)
    return grad


def _vjp(tensor, node, grad):
    if node.op is Op.ADD:
        pairs = [(node.inputs[0], grad), (node.inputs[1], grad)]
    elif node.op is Op.SUB:
        pairs = [(node.inputs[0], grad), (node.inputs[1], -grad)]
    elif node.op is Op.MUL:
        a = _as_handle(node.inputs[0])
        b = _as_handle(node.inputs[1])
        pairs = [(node.inputs[0], grad * b), (node.inputs[1], grad * a)]
    elif node.op is Op.DIV:
        a = _as_handle(node.inputs[0])
        b = _as_handle(node.inputs[1])
        pairs = [
            (node.inputs[0], grad / b),
            (node.inputs[1], -(grad * a / (b * b))),
        ]
    elif node.op is Op.EXP:
        (x,) = node.inputs
        pairs = [(x, grad * _as_handle(x).exp())]
    elif node.op is Op.LOG:
        (x,) = node.inputs
        pairs = [(x, grad / _as_handle(x))]
    elif node.op is Op.SQRT:
        (x,) = node.inputs
        pairs = [(x, grad * 0.5 / _as_handle(x).sqrt())]
    elif node.op is Op.TANH:
        (x,) = node.inputs
        y = _as_handle(x).tanh()
        pairs = [(x, grad * (1.0 - y * y))]
    elif node.op is Op.MATMUL:
        a = _as_handle(node.inputs[0])
        b = _as_handle(node.inputs[1])
        axes = list(range(len(node.shape)))
        axes[-2], axes[-1] = axes[-1], axes[-2]
        pairs = [
            (node.inputs[0], grad.matmul(b.permute(*axes))),
            (node.inputs[1], a.permute(*axes).matmul(grad)),
        ]
    elif node.op is Op.SUM:
        (x,) = node.inputs
        reduced = set(node.arg)
        if not reduced:
            pairs = [(x, grad)]
        else:
            full = []
            it = iter(grad.shape)
            for i in range(len(x.shape)):
                full.append(1 if i in reduced else next(it))
            pairs = [(x, grad.reshape(*full).expand(*x.shape))]
    elif node.op is Op.MAX:
        (x,) = node.inputs
        reduced = set(node.arg)
        full = []
        it = iter(grad.shape)
        for i in range(len(x.shape)):
            full.append(1 if i in reduced else next(it))
        grad_full = grad.reshape(*full).expand(*x.shape)
        max_full = _as_handle(node).reshape(*full).expand(*x.shape)
        mask = _as_handle(x).eq(max_full) * 1.0
        if reduced:
            count = mask.sum(dim=node.arg).reshape(*full).expand(*x.shape)
        else:
            count = mask
        pairs = [(x, grad_full * mask / count)]
    elif node.op is Op.STOP_GRAD:
        pairs = []
    elif node.op is Op.EQ:
        raise NotImplementedError(
            "eq has no grad rule: boolean masks are not differentiable"
        )
    elif node.op is Op.RESHAPE:
        (x,) = node.inputs
        pairs = [(x, grad.reshape(*x.shape))]
    elif node.op is Op.PERMUTE:
        (x,) = node.inputs
        inv = [0] * len(node.arg)
        for i, ax in enumerate(node.arg):
            inv[ax] = i
        pairs = [(x, grad.permute(*inv))]
    elif node.op is Op.EXPAND:
        (x,) = node.inputs
        pairs = [(x, _unbroadcast(grad, x.shape))]
    elif node.op is Op.NARROW:
        (x,) = node.inputs
        dim, start, _length = node.arg
        if not isinstance(start, int) or not isinstance(x.shape[dim], int):
            raise NotImplementedError("symbolic narrow backward is not supported")
        pairs = [(x, _pad_grad(grad, dim, start, x.shape))]
    elif node.op is Op.PAD:
        (x,) = node.inputs
        dim, start = node.arg
        pairs = [(x, grad.narrow(dim, start, x.shape[dim]))]
    elif node.op is Op.GATHER:
        raise NotImplementedError(
            "GATHER backward is deferred (SCATTER_ADD not implemented yet)"
        )
    elif node.op is Op.CAST:
        (x,) = node.inputs
        if x.dtype.kind != "float":
            raise NotImplementedError("cast from non-float dtype has no gradient")
        pairs = [(x, grad.cast(x.dtype))]
    elif node.op in (Op.INPUT, Op.CONST):
        pairs = []
    else:
        raise NotImplementedError(f"no grad rule for {node.op}")
    out = []
    for inp, g in pairs:
        if inp.op is Op.CONST:
            continue
        if g.shape != inp.shape:
            g = _unbroadcast(g, inp.shape)
        out.append((inp, g))
    return out


def _pad_grad(grad, dim, start, out_shape):
    """Adjoint of `narrow`: a zero buffer with `grad` written at `start`."""
    node = Node(
        op=Op.PAD,
        inputs=[grad.node],
        shape=tuple(out_shape),
        dtype=grad.dtype,
        arg=(dim, start),
    )
    return Tensor(shape=tuple(out_shape), dtype=grad.dtype, node=node)
