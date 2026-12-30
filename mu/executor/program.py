"""Captured execution program: ordered region calls over planned slots.

Built by `Executor.capture` from one compiled run. Replaying it re-binds the
external input slots, runs the same artifacts with `run_into` into a reusable
workspace, and leaves terminal values readable by slot. No planning, no
allocation after the first replay.

Scope: graphs whose every compute group compiles (no interpreter fallback).
View materialization is recorded as a copy region call. Multi-output regions
are refused at capture time with `UnsupportedKernel`; callers use the normal
path. Symbolic programs validate `sym_env` once per replay and expose resolved
runtime layouts from `Program.value`.
"""

from dataclasses import dataclass
from typing import cast

from mu.dim import (
    free_vars,
    resolve,
    resolve_shape,
    strides_for_shape,
    validate_env,
)
from mu.storage import Buffer, reshape_view_strides
from mu.stitch import Op
from mu.trace import active_trace

from .gather import collect_gather_specs, validate_gather_specs


@dataclass(frozen=True)
class Call:
    """One compiled region launch: artifact plus slot bindings."""

    artifact: object
    out_slot: int
    in_slots: tuple[int, ...]
    out_dtype: object
    in_dtypes: tuple


class Program:
    """A replayable sequence of compiled calls over a `SlotPlan`."""

    __slots__ = (
        "calls",
        "plan",
        "input_slots",
        "output_slots",
        "key",
        "runner",
        "state_slots",
        "sym_params",
        "_last_env",
        "_gather_specs",
        "_qmatmul_slots",
    )

    def __init__(self, calls, plan, stitch, runner=None):
        self.calls = tuple(calls)
        self.plan = plan
        self.input_slots = {
            node: plan.slot_of(node) for node in plan.assignment if node.op is Op.INPUT
        }
        self.output_slots = {node: plan.slot_of(node) for node in stitch.roots}
        self.state_slots = frozenset(getattr(plan, "state_slots", ()))
        params: list = []
        for call in self.calls:
            params.extend(getattr(call.artifact, "sym_params", ()))
        self.sym_params = free_vars(*params)
        self._last_env = None
        self._gather_specs = collect_gather_specs(stitch, plan)
        self._qmatmul_slots = tuple(
            tuple(plan.slot_of(inp) for inp in node.inputs)
            for node in stitch.topo_sort()
            if node.op is Op.QMATMUL
        )
        self.key = (
            plan.key,
            tuple(
                (call.out_slot, call.in_slots, call.out_dtype) for call in self.calls
            ),
            tuple((v.name, v.lo, v.hi) for v in self.sym_params),
        )
        self.runner = runner

    @property
    def replay_allocs(self) -> int:
        if self.runner is None:
            return 0
        return int(getattr(self.runner, "replay_allocs", 0))

    def replay(self, bindings, *, sym_env=None):
        """Run the program; `bindings` maps external slot -> Buffer."""
        if active_trace() is not None:
            raise RuntimeError("Program.replay does not support trace contexts yet")
        vals = validate_env(self.sym_params, sym_env)
        env = {var.name: val for var, val in zip(self.sym_params, vals)}
        missing = set(self.input_slots.values()) - set(bindings)
        if missing:
            raise ValueError(
                f"program is missing input bindings for slots {sorted(missing)}"
            )
        if self.runner is None:
            raise RuntimeError("program has no backend runner")
        backend_name = getattr(self.runner, "backend_name", "c")
        for slot in self.state_slots:
            buf = bindings.get(slot)
            if not isinstance(buf, Buffer):
                raise ValueError(
                    f"state slot {slot} must be bound to a Buffer, got {type(buf).__name__}"
                )
            if buf.backend != backend_name:
                raise ValueError(
                    f"state slot {slot} buffer backend {buf.backend!r} "
                    f"does not match execution backend {backend_name!r}"
                )
        for operand_slots in self._qmatmul_slots:
            tags = set()
            for slot in operand_slots:
                buf = bindings.get(slot)
                if buf is None:
                    tags.add(backend_name)
                    continue
                if not isinstance(buf, Buffer):
                    raise ValueError(
                        f"QMATMUL operand slot {slot} must be a Buffer, "
                        f"got {type(buf).__name__}"
                    )
                tags.add(buf.backend)
            if len(tags) > 1:
                raise ValueError(
                    f"QMATMUL operands must share one backend, got {sorted(tags)}"
                )
        validate_gather_specs(self._gather_specs, bindings, env)
        self.runner.replay(bindings, sym_env=env)
        self._last_env = env
        return self

    def _layout(
        self, node, env: dict[str, int], cache: dict
    ) -> tuple[tuple[int, ...], tuple[int, ...], int]:
        cached = cache.get(node)
        if cached is not None:
            return cached
        out: tuple[tuple[int, ...], tuple[int, ...], int]
        if node.op is Op.NARROW:
            (parent,) = node.inputs
            pshape, pstrides, poff = self._layout(parent, env, cache)
            dim, start, length = node.arg
            s = resolve(start, env)
            n = resolve(length, env)
            shape_list = list(pshape)
            shape_list[dim] = n
            out = (
                tuple(shape_list),
                pstrides,
                poff + s * pstrides[dim],
            )
        elif node.op is Op.PERMUTE:
            (parent,) = node.inputs
            pshape, pstrides, poff = self._layout(parent, env, cache)
            axes = tuple(node.arg)
            out = (
                tuple(pshape[a] for a in axes),
                tuple(pstrides[a] for a in axes),
                poff,
            )
        elif node.op is Op.EXPAND:
            (parent,) = node.inputs
            pshape, pstrides, poff = self._layout(parent, env, cache)
            shape = resolve_shape(tuple(node.shape), env)
            if len(shape) < len(pshape):
                raise ValueError(f"cannot expand {pshape} to smaller rank {shape}")
            pad = len(shape) - len(pshape)
            old = (1,) * pad + pshape
            old_strides = (0,) * pad + pstrides
            out_strides = []
            for o, n, s in zip(old, shape, old_strides):
                if o == n:
                    out_strides.append(s)
                elif o == 1:
                    out_strides.append(0)
                else:
                    raise ValueError(f"cannot expand dim {o} to {n}")
            out = (shape, tuple(out_strides), poff)
        elif node.op is Op.RESHAPE:
            (parent,) = node.inputs
            pshape, pstrides, poff = self._layout(parent, env, cache)
            shape = resolve_shape(tuple(node.shape), env)
            view_strides = reshape_view_strides(pshape, pstrides, shape)
            if view_strides is None:
                out = (shape, cast(tuple[int, ...], strides_for_shape(shape)), 0)
            else:
                out = (shape, view_strides, poff)
        elif node.op is Op.STOP_GRAD:
            (parent,) = node.inputs
            out = self._layout(parent, env, cache)
        else:
            shape = resolve_shape(tuple(node.shape), env)
            out = (shape, cast(tuple[int, ...], strides_for_shape(shape)), 0)
        cache[node] = out
        return out

    def value(self, node):
        """Buffer for `node` after a replay, with resolved runtime layout."""
        if self.runner is None:
            raise RuntimeError("program has no backend runner")
        env = self._last_env or {}
        slot = self.plan.slot_of(node)
        buf = self.runner.value(slot, node.dtype)
        shape, strides, offset = self._layout(node, env, {})
        numel = 1
        for dim in shape:
            numel *= dim
        need = numel * node.dtype.itemsize
        start = offset * node.dtype.itemsize
        if start < 0 or start + need > buf.nbytes:
            raise RuntimeError(
                f"program value for {node!r} needs bytes [{start}:{start + need}] "
                f"from a {buf.nbytes}-byte slot"
            )
        out = buf.slice(need, start)
        if out.dtype is not node.dtype:
            out = Buffer.wrap(out, node.dtype)
        return out.with_layout(shape, strides)


__all__ = ["Call", "Program"]
