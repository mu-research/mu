"""Session planning: register plannable C groups without executing them.

`Planner` composes an `Executor` (it reads the executor's backend, stitch,
and roots) so planning stays out of the executor core without a base class.
"""

from mu.dim import is_one, strides_for_shape
from mu.region_groups import build_region
from mu.region_ir import UnsupportedKernel
from mu.stitch import FAMILY, Op
from mu.storage import Handle, View, reshape_view_strides

from .fingerprint import _fingerprint_group
from .routing import GroupKeys, MatmulRoute, route_group
from .session import _PlannedBase


class Planner:
    """Static group planning for one `Executor`'s graph."""

    def __init__(self, executor):
        self.ex = executor

    def _plan_values(self, topo):
        """Static value stand-ins for session planning (no execution).

        INPUT nodes use their real buffers; views mirror `_execute_view`
        address math onto placeholder bases; computed nodes get fresh
        contiguous placeholders. Anything unmodelable raises and the
        session builder falls back to direct per-group compilation.
        """
        values = {}
        for node in topo:
            if node.op is Op.INPUT:
                if node.value is None:
                    # Backward checkpoint placeholder: the buffer does not
                    # exist until the forward run executes, but its address
                    # math is fixed by convention (fresh contiguous buffer,
                    # exactly what `_realize_checkpoints` materializes), so
                    # planning sees identical metadata either way.
                    values[node] = Handle(
                        node=node,
                        shape=node.shape,
                        dtype=node.dtype,
                        buffer=_PlannedBase(node.dtype),
                    )
                else:
                    values[node] = Handle(
                        node=node, shape=node.shape, dtype=node.dtype, buffer=node.value
                    )
            elif node.op is Op.CONST:
                values[node] = node.value
            elif FAMILY.get(node.op) == "view":
                values[node] = self._plan_view(node, values)
            else:
                # Any other compute node is modeled by metadata alone. This is
                # what lets planning degrade per group: an unmodelable kind
                # loses its own plan instead of abandoning the whole graph.
                values[node] = Handle(
                    node=node,
                    shape=node.shape,
                    dtype=node.dtype,
                    buffer=_PlannedBase(node.dtype),
                )
        return values

    def _plan_view(self, node, values):
        """Planned address of a view node, mirroring `_execute_view`/`storage`.

        Returns a Handle over a View with the same base token, shape,
        strides, and offset execution would produce (reshape of a
        non-contiguous input materializes, exactly as `reshape_view` does).
        """
        (src,) = node.inputs
        base, shape, strides, offset = self.ex._unwrap_tensor(values[src])
        if node.op is Op.STOP_GRAD:
            view = View(base, shape, strides, offset)
            return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=view)
        if node.op is Op.RESHAPE:
            new_shape = tuple(node.shape)
            view_strides = reshape_view_strides(shape, strides, new_shape)
            if view_strides is not None:
                view = View(base, new_shape, view_strides, offset)
            else:
                view = View(
                    _PlannedBase(node.dtype), new_shape, strides_for_shape(new_shape), 0
                )
            return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=view)
        if node.op is Op.PERMUTE:
            axes = tuple(node.arg)
            view = View(
                base,
                tuple(shape[a] for a in axes),
                tuple(strides[a] for a in axes),
                offset,
            )
            return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=view)
        if node.op is Op.EXPAND:
            new_shape = tuple(node.shape)
            pad = len(new_shape) - len(shape)
            old = (1,) * pad + tuple(shape)
            old_strides = (0,) * pad + tuple(strides)
            out_strides = []
            for o, n, s in zip(old, new_shape, old_strides):
                if o == n:
                    out_strides.append(s)
                elif is_one(o):
                    out_strides.append(0)
                else:
                    raise UnsupportedKernel(f"cannot expand {shape} to {new_shape}")
            view = View(base, new_shape, tuple(out_strides), offset)
            return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=view)
        dim, start, length = node.arg
        narrowed = list(shape)
        narrowed[dim] = length
        view = View(
            base,
            tuple(narrowed),
            tuple(strides),
            offset + start * strides[dim],
        )
        return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=view)

    def plan_into(
        self, candidates, keep, replay, session, *, allow_f32_reduction_accum=None
    ):
        """Register plannable C groups of this graph into a session.

        Planning is static (no execution, no compilation). Groups that already
        hit `replay` or the session, or resist static planning, are skipped;
        execution compiles them directly with identical stats. Any planning
        failure degrades to registering nothing, never to a wrong artifact.
        """
        if allow_f32_reduction_accum is None:
            allow_f32 = self.ex._use_f32_reduction_accum()
        else:
            allow_f32 = bool(allow_f32_reduction_accum) and not bool(
                getattr(self.ex.backend, "supports_float64_accum", True)
            )
        consumers: dict = {}
        for node in self.ex.stitch.topo_sort():
            for inp in node.inputs:
                consumers.setdefault(inp, []).append(node)
        keep = frozenset(keep)
        try:
            planned = self._plan_values(self.ex.stitch.topo_sort())
        except (UnsupportedKernel, KeyError, TypeError, ValueError):
            return session

        def resolve(n):
            return self.ex._resolve_for_kernel(n, planned)

        for candidate in candidates:
            match = getattr(candidate, "region", None)
            if match is not None:
                try:
                    region = self.ex._region_for_match(match)
                    key = self.ex._fused_key(region)
                    if replay is not None and key in replay.plans:
                        continue
                    if key in session.compiled or key in session.plans:
                        continue
                    planned_region, source = self.ex.backend.plan_region(region)
                    session.plans[key] = (
                        "region",
                        {"region": planned_region, "source": source},
                    )
                except (UnsupportedKernel, KeyError, TypeError, ValueError):
                    continue
                continue
            compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
            if not compute:
                continue
            try:
                # Fused, reduction, matmul, and write groups share one route.
                route = route_group(compute)
                if route is None and not all(
                    FAMILY.get(n.op) == "elementwise" for n in compute
                ):
                    continue
                keys = GroupKeys(
                    route,
                    compute,
                    lambda nodes: _fingerprint_group(nodes, planned, self.ex),
                )
                if not keys.ready():
                    continue
                terminals = self.ex._group_terminals(
                    candidate, compute, consumers, keep
                )
                if isinstance(route, MatmulRoute):
                    finals = [t for t in terminals if t not in route.pro_set]
                    if len(finals) != 1:
                        continue
                pos = {n: i for i, n in enumerate(compute)}
                pos_pro = {n: i for i, n in enumerate(route.prologue)} if route else {}
                for t in terminals:
                    sub, _kind, key = keys.terminal(t, pos, pos_pro)
                    if key is None:
                        continue
                    if replay is not None and key in replay.plans:
                        continue
                    if key in session.compiled or key in session.plans:
                        continue
                    region = build_region(
                        sub,
                        t,
                        resolve,
                        allow_f32_reduction_accum=allow_f32,
                    )
                    planned_region, source = self.ex.backend.plan_region(region)
                    session.plans[key] = (
                        "region",
                        {"region": planned_region, "source": source},
                    )
                # Views-only or exotic groups fall back to direct compilation.
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                continue
        return session
