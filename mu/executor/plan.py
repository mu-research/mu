"""Session planning: register plannable C groups without executing them.

`Planner` composes an `Executor` (it reads the executor's backend, stitch,
and roots) so planning stays out of the executor core without a base class.
"""

from mu.backends import NeedsTuning
from mu.dim import is_contiguous, is_one, strides_for_shape
from mu.kernel_ir import UnsupportedKernel, split_matmul_group, split_reduction_group
from mu.stitch import FAMILY, Op
from mu.storage import Handle, View

from .fingerprint import _fingerprint_group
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
        session builder falls back to the legacy per-group path.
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
        if node.op is Op.RESHAPE:
            new_shape = tuple(node.shape)
            if is_contiguous(shape, strides):
                view = View(base, new_shape, strides_for_shape(new_shape), offset)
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

    def plan_into(self, candidates, keep, replay, session):
        """Register plannable C groups of this graph into a session.

        Planning is static (no execution, no compilation): identical
        sources to the legacy per-group path. Groups that already hit
        `replay` or the session, need tuning buffers, or resist static
        planning are skipped; execution serves them through the legacy
        path with identical stats. Any planning failure degrades to
        registering nothing, never to a wrong artifact.
        """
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
            compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
            if not compute:
                continue
            try:
                sums = [n for n in compute if FAMILY.get(n.op) == "reduction"]
                heavies = [n for n in compute if FAMILY.get(n.op) == "heavy"]
                if len(heavies) == 1 and all(
                    FAMILY.get(n.op) in ("heavy", "elementwise") for n in compute
                ):
                    terminals = self.ex._group_terminals(
                        candidate, compute, consumers, keep
                    )
                    pro_a, pro_b, _ = split_matmul_group(compute, heavies[0])
                    prologue = pro_a + pro_b
                    pro_set = set(prologue)
                    finals = [t for t in terminals if t not in pro_set]
                    if len(finals) != 1:
                        continue
                    final = finals[0]
                    pos_pro = {n: i for i, n in enumerate(prologue)}
                    fp = _fingerprint_group(compute, planned, self.ex)
                    if fp is None:
                        continue
                    fp_pro = _fingerprint_group(prologue, planned, self.ex)
                    for t in terminals:
                        if t is final:
                            mkey = fp
                        else:
                            if fp_pro is None:
                                continue
                            mkey = (fp_pro, pos_pro[t])
                        if replay is not None and mkey in replay.plans:
                            continue
                        if mkey in session.compiled or mkey in session.plans:
                            continue
                        if t is final:
                            plan = self.ex.backend.plan_matmul(compute, final, resolve)
                            if "cached" in plan:
                                session.compiled[mkey] = plan["cached"]
                            else:
                                session.plans[mkey] = ("matmul", plan)
                        else:
                            kernel, source = self.ex.backend.plan_group(
                                prologue, t, resolve
                            )
                            session.plans[mkey] = (
                                "fused",
                                {"kernel": kernel, "source": source},
                            )
                elif len(sums) == 1 and all(
                    FAMILY.get(n.op) == "elementwise" or n is sums[0] for n in compute
                ):
                    (sum_node,) = sums
                    prologue, epilogue = split_reduction_group(compute, sum_node)
                    pro_set = set(prologue)
                    red_compute = prologue + [sum_node]
                    pos = {n: i for i, n in enumerate(compute)}
                    pos_pro = {n: i for i, n in enumerate(prologue)}
                    terminals = self.ex._group_terminals(
                        candidate, compute, consumers, keep
                    )
                    fp = _fingerprint_group(compute, planned, self.ex)
                    if fp is None:
                        continue
                    fp_red = _fingerprint_group(red_compute, planned, self.ex)
                    if fp_red is None:
                        continue
                    fp_pro = _fingerprint_group(prologue, planned, self.ex)
                    for t in terminals:
                        plan_reduction = (
                            self.ex.backend.plan_sum
                            if sum_node.op is Op.SUM
                            else self.ex.backend.plan_max
                        )
                        if t is sum_node:
                            key: tuple = fp_red
                        elif t in pro_set:
                            if fp_pro is None:
                                continue
                            key = (fp_pro, pos_pro[t])
                        else:
                            key = (fp, pos[t])
                        if replay is not None and key in replay.plans:
                            continue
                        if key in session.compiled or key in session.plans:
                            continue
                        if t is sum_node:
                            kernel, source = plan_reduction(red_compute, t, resolve)
                            session.plans[key] = (
                                "sum",
                                {"kernel": kernel, "source": source},
                            )
                        elif t not in pro_set:
                            kernel, source = plan_reduction(compute, t, resolve)
                            session.plans[key] = (
                                "sum",
                                {"kernel": kernel, "source": source},
                            )
                        else:
                            kernel, source = self.ex.backend.plan_group(
                                prologue, t, resolve
                            )
                            session.plans[key] = (
                                "fused",
                                {"kernel": kernel, "source": source},
                            )
                elif len(compute) == 1 and compute[0].op is Op.PAD:
                    terminals = self.ex._group_terminals(
                        candidate, compute, consumers, keep
                    )
                    fp = _fingerprint_group(compute, planned, self.ex)
                    if fp is None:
                        continue
                    for t in terminals:
                        key = fp
                        if replay is not None and key in replay.plans:
                            continue
                        if key in session.compiled or key in session.plans:
                            continue
                        kernel, source = self.ex.backend.plan_pad(compute, t, resolve)
                        session.plans[key] = (
                            "pad",
                            {"kernel": kernel, "source": source},
                        )
                elif all(FAMILY.get(n.op) == "elementwise" for n in compute):
                    terminals = self.ex._group_terminals(
                        candidate, compute, consumers, keep
                    )
                    pos = {n: i for i, n in enumerate(compute)}
                    fp = _fingerprint_group(compute, planned, self.ex)
                    if fp is None:
                        continue
                    for t in terminals:
                        key = (fp, pos[t])
                        if replay is not None and key in replay.plans:
                            continue
                        if key in session.compiled or key in session.plans:
                            continue
                        kernel, source = self.ex.backend.plan_group(compute, t, resolve)
                        session.plans[key] = (
                            "fused",
                            {"kernel": kernel, "source": source},
                        )
                # else: views-only or exotic groups stay on the legacy path.
            except (
                UnsupportedKernel,
                NeedsTuning,
                KeyError,
                TypeError,
                ValueError,
            ):
                continue
        return session
