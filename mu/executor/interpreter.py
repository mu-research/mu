"""Reference executor: runs a scheduled graph into Buffers.

The interpreter is the correctness oracle; compiled kernels are validated
against it. Session planning lives in `.plan`, fingerprints in
`.fingerprint`, the replay cache in `.replay`, and `CompileSession` in
`.session`. Those names are re-exported here so existing imports keep
working.
"""

import itertools
import math
import struct
from typing import Any

from mu import regions as _regions
from mu.region_groups import build_region, copy_region
from mu.region_match import AttentionMatch, BackwardMatch, LayerNormMatch
from mu.backends import default_backend, get_backend
from mu.dim import (
    is_contiguous,
    resolve_shape,
    strides_for_shape,
)
from mu.region_builders import (
    attention_backward_region,
    attention_region,
    layernorm_region,
)
from mu.region_ir import UnsupportedKernel, bound_input_nodes
from mu.stitch import FAMILY, Op
from mu.storage import (
    Buffer,
    Handle,
    View,
    concrete,
    expand_view,
    narrow_view,
    permute_view,
    reshape_view,
    reshape_view_strides,
    resolve_narrow_bounds,
)

from .fingerprint import _fingerprint_group
from .gather import validate_gathers
from .program import Call, Program
from .slots import assign_from_calls, group_terminals
from .plan import Planner
from .replay import ReplayCache
from .routing import GroupKeys, MatmulRoute, QMatmulRoute, route_group
from .session import CompileSession

__all__ = ["CompileSession", "Executor", "ReplayCache", "materialize_view"]


def materialize_view(view, backend=None) -> Buffer:
    """Copy a realized view into a contiguous Buffer using a compiled region.

    Data movement, not graph evaluation: used where a value must become a
    real buffer (backward checkpoints, gradient rewrapping, detach). The
    backend is injectable like everywhere else (the tensor callers pass
    none and get the default); the interpreter's `storage.materialize`
    stays the oracle for execution.
    """
    region = copy_region(view.shape, view.strides, view.offset, view.base.dtype)
    return (backend or default_backend()).compile_region(region).run([view.base])


def _bytes_read(compiled, out, buffers, bindings=None) -> int:
    """Traffic one compiled region reads, per stage.

    Formulas are the historical ones, kept byte-identical for static regions
    so recorded numbers stay comparable: a write reads the input slice, a
    matmul reads `out_numel * k` elements per operand, a reduction reads its
    input once, and a fused group reads one output-sized pass per buffer.
    Symbolic shapes resolve `k` with the active bindings.
    """
    bindings = {} if bindings is None else bindings
    if getattr(compiled, "qmatmul", False):
        return sum(b.nbytes for b in buffers)
    if compiled.write is not None:
        return sum(b.nbytes for b in buffers)
    if compiled.matmul is not None:
        out_numel = out.numel
        k = compiled.matmul.k
        if not isinstance(k, int):
            k = concrete(k, bindings)
        return out_numel * k * sum(b.dtype.itemsize for b in buffers)
    if compiled.reduce is not None:
        if len(buffers) == 1:
            return buffers[0].nbytes
        return sum(b.numel * b.dtype.itemsize for b in buffers)
    return sum(out.numel * b.dtype.itemsize for b in buffers)


class Executor:
    def __init__(
        self,
        stitch,
        backend=None,
        *,
        allow_f32_reduction_accum: bool = False,
    ):
        self.stitch = stitch
        if backend is None:
            self.backend = default_backend()
        elif isinstance(backend, str):
            self.backend = (
                default_backend() if backend == "interp" else get_backend(backend)
            )
        else:
            self.backend = backend
        self.roots = tuple(stitch.roots)
        self._backend = "interp"
        self._capture_recorder: list | None = None
        self.allow_f32_reduction_accum = bool(allow_f32_reduction_accum)
        self._sym_env: dict[str, int] = {}
        self._reset_stats()

    def _concrete(self, value):
        return concrete(value, self._sym_env)

    def _exec_backend_name(self):
        if self._backend == "interp":
            return "c"
        return getattr(self.backend, "name", "c")

    def _use_f32_reduction_accum(self) -> bool:
        return self.allow_f32_reduction_accum and not bool(
            getattr(self.backend, "supports_float64_accum", True)
        )

    def _slice_write_nodes(self):
        return [node for node in self.stitch.topo_sort() if node.op is Op.SLICE_WRITE]

    def _qmatmul_operands(self, node, values):
        if len(node.inputs) != 4:
            raise ValueError("QMATMUL needs four operands")
        parts = []
        for inp in node.inputs:
            value = values[inp]
            if not isinstance(value, Handle):
                raise ValueError("QMATMUL operands must be realized buffers")
            base, shape, strides, offset = self._unwrap_tensor(value)
            parts.append((base, shape, strides, offset))
        tags = {base.backend for base, _, _, _ in parts}
        if len(tags) > 1:
            raise ValueError(
                f"QMATMUL inputs must share one backend, got {sorted(tags)}"
            )
        return parts

    @staticmethod
    def _f32(value):
        return struct.unpack("<f", struct.pack("<f", float(value)))[0]

    def _validate_gathers(self) -> None:
        def resolve_buffer(node):
            value = getattr(node, "value", None)
            return value if isinstance(value, Buffer) else None

        validate_gathers(self.stitch, self._sym_env, resolve_buffer)

    def _validate_slice_writes(self) -> None:
        backend_name = self._exec_backend_name()
        writers: dict = {}
        consumers: dict = {}
        topo = self.stitch.topo_sort()
        for node in topo:
            for inp in node.inputs:
                consumers.setdefault(inp, []).append(node)
        for node in self._slice_write_nodes():
            if len(node.inputs) != 2:
                raise ValueError("SLICE_WRITE needs dst and src inputs")
            dst, src = node.inputs
            if dst.op is not Op.INPUT:
                raise ValueError("SLICE_WRITE destination must be an Op.INPUT leaf")
            if dst.requires_grad or src.requires_grad:
                raise RuntimeError("SLICE_WRITE does not support requires_grad tensors")
            if dst in writers:
                raise ValueError("SLICE_WRITE destination has more than one writer")
            writers[dst] = node
            dst_consumers = consumers.get(dst, [])
            if dst_consumers != [node]:
                raise ValueError(
                    "SLICE_WRITE destination has other consumers before its write"
                )
            buf = dst.value
            if not isinstance(buf, Buffer):
                raise ValueError("SLICE_WRITE destination must own a Buffer")
            if buf.backend != backend_name:
                raise ValueError(
                    f"SLICE_WRITE state buffer backend {buf.backend!r} does not "
                    f"match execution backend {backend_name!r}"
                )
            dim, start = node.arg
            src_shape = resolve_shape(tuple(src.shape), self._sym_env)
            dst_shape = resolve_shape(tuple(dst.shape), self._sym_env)
            s = concrete(start, self._sym_env)
            if s < 0 or s + src_shape[dim] > dst_shape[dim]:
                raise ValueError(
                    f"SLICE_WRITE [{s}:{s + src_shape[dim]}] exceeds "
                    f"dim {dim} size {dst_shape[dim]}"
                )

    def _snapshot_state(self):
        snapshots = []
        seen = set()
        for node in self._slice_write_nodes():
            buf = node.inputs[0].value
            if isinstance(buf, Buffer) and id(buf) not in seen:
                seen.add(id(buf))
                snapshots.append((buf, bytes(buf.data)))
        return snapshots

    @staticmethod
    def _restore_state(snapshots):
        for buf, data in snapshots:
            if len(data):
                buf.data[:] = data

    _operations: dict[Any, Any] = {
        Op.ADD: lambda a, b: a + b,
        Op.SUB: lambda a, b: a - b,
        Op.MUL: lambda a, b: a * b,
        Op.DIV: lambda a, b: a / b,
        Op.EXP: lambda a: math.exp(a),
        Op.LOG: lambda a: math.log(a),
        Op.SQRT: lambda a: math.sqrt(a),
        Op.TANH: lambda a: math.tanh(a),
        Op.EQ: lambda a, b: a == b,
        Op.CAST: lambda a: a,
    }

    @staticmethod
    def _realize_out(out, node):
        if node.op is Op.CAST or (node.dtype.kind == "float" and node.dtype.bits == 16):
            return Buffer(out, node.dtype)
        return Buffer.from_values(out)

    @staticmethod
    def _cast_scalar(value, dtype):
        if dtype.name == "uint8":
            if isinstance(value, bool):
                value = int(value)
            if isinstance(value, int):
                return max(0, min(255, value))
            if math.isnan(value) or value <= 0.0:
                return 0
            if value >= 255.0:
                return 255
            return int(round(value))
        if dtype.name == "float32":
            return float(value)
        return value

    def _reset_stats(self):
        self.stats = {
            "launches": 0,
            "c_launches": 0,
            "bytes_read": 0,
            "bytes_written": 0,
            "allocs": 0,
        }
        # Liveness accounting lives outside `stats`: B1-era tests assert the
        # stats dict exactly. `live_bytes` counts executor-allocated base
        # buffers currently referenced by `values` (shared views count once;
        # caller-owned INPUT bases never count). `peak_live_bytes` is the max.
        self.live_bytes = 0
        self.peak_live_bytes = 0
        self.metal_launches = 0
        self.metal_fallbacks = 0
        self.staging_copies = 0
        self.host_to_metal_copies = 0
        self.interp_nodes = 0
        self._live_bases = {}
        self._input_bases = set()

    def _resolve_backend(self, backend):
        if backend == "interp":
            return None
        if not isinstance(backend, str):
            return backend
        current_name = getattr(self.backend, "name", None)
        if backend == current_name:
            return self.backend
        return get_backend(backend)

    def _compiled_launch(
        self,
        compiled,
        output_count: int,
        written: int,
        read: int,
        host_before: int | None,
    ) -> None:
        self.stats["launches"] += 1
        self.stats["allocs"] += output_count
        self.stats["bytes_written"] += written
        self.stats["bytes_read"] += read
        backend_name = getattr(self.backend, "name", None)
        if backend_name == "c":
            self.stats["c_launches"] += 1
        elif backend_name == "metal":
            self.metal_launches += 1
        if host_before is not None:
            self.host_to_metal_copies += max(
                0, getattr(compiled, "host_to_metal_copies", 0) - host_before
            )

    def _run_compiled(self, compiled, buffers):
        before = getattr(compiled, "host_to_metal_copies", None)
        out = compiled.run(buffers, sym_env=self._sym_env)
        return out, before

    def _note_side_effects(self, compiled, host_before: int | None) -> None:
        if host_before is not None:
            self.host_to_metal_copies += max(
                0, getattr(compiled, "host_to_metal_copies", 0) - host_before
            )

    def run(self, keep=frozenset(), *, sym_env=None):
        self._backend = "interp"
        self._sym_env = {} if sym_env is None else dict(sym_env)
        self._reset_stats()
        self.retained = {}
        keep = frozenset(keep)
        self._validate_slice_writes()
        self._validate_gathers()
        values: dict = {}
        topo = self.stitch.topo_sort()
        remaining: dict = {}
        for node in topo:
            for inp in node.inputs:
                remaining[inp] = remaining.get(inp, 0) + 1
        for node in topo:
            self._track_store(values, node, self._execute_node(node, values))
            for inp in node.inputs:
                remaining[inp] -= 1
                if remaining[inp] == 0 and inp not in self.roots and inp not in keep:
                    self._track_free(values, inp)
        for node in keep:
            if node in values:
                self.retained[node] = values[node]
        return self._roots_result(values)

    def capture(
        self,
        candidates,
        keep=frozenset(),
        *,
        sym_env=None,
        allow_f32_reduction_accum=None,
    ):
        """Run once and return a replayable `Program`.

        Raises `UnsupportedKernel` when the graph is not fully compiled (an
        interpreter group ran) or produced no calls, so callers fall back.
        View materialization is captured as a region copy call.
        """
        recorder: list = []
        self._capture_recorder = recorder
        backend_name = getattr(self.backend, "name", "c")
        env = {} if sym_env is None else dict(sym_env)
        self._sym_env = env
        snapshots = self._snapshot_state()
        try:
            self.run_candidates(
                candidates,
                backend=backend_name,
                keep=keep,
                sym_env=env,
                allow_f32_reduction_accum=allow_f32_reduction_accum,
            )
        finally:
            self._capture_recorder = None
            self._restore_state(snapshots)
        if not recorder:
            raise UnsupportedKernel("graph produced no compiled calls")
        accelerated = self.stats["c_launches"] + self.metal_launches
        if self.stats["launches"] != accelerated:
            raise UnsupportedKernel("graph has interpreter groups; cannot capture")
        plan = assign_from_calls(recorder, self.stitch, keep)
        calls = [
            Call(
                artifact,
                plan.slot_of(out),
                tuple(plan.slot_of(node) for node in ins),
                out_dtype,
                in_dtypes,
            )
            for artifact, out, ins, out_dtype, in_dtypes in recorder
        ]
        input_slots = {
            node: plan.slot_of(node) for node in plan.assignment if node.op is Op.INPUT
        }
        runner = self.backend.create_program(calls, plan, input_slots)
        return Program(calls, plan, self.stitch, runner=runner)

    def run_candidates(
        self,
        candidates,
        backend="interp",
        replay=None,
        keep=frozenset(),
        session=None,
        *,
        sym_env=None,
        allow_f32_reduction_accum=None,
    ):
        """Execute scheduled groups, freeing dead values at last use.

        Nodes in `keep` are never freed; their final values are stashed on
        `self.retained` so a caller (e.g. checkpointing in `backward`) can
        reuse them after the run instead of recomputing.

        With `backend="c"` and no session, plans are bundled into one
        shared library for this call. A caller-owned `CompileSession`
        spans calls: it must already be compiled (see `plan_into`), and
        execution serves its artifacts, compiling unplanned groups directly.
        """
        old_allow = self.allow_f32_reduction_accum
        if allow_f32_reduction_accum is not None:
            self.allow_f32_reduction_accum = bool(allow_f32_reduction_accum)
        self._backend = backend
        self._sym_env = {} if sym_env is None else dict(sym_env)
        if backend != "interp":
            resolved = self._resolve_backend(backend)
            if resolved is not None:
                self.backend = resolved
        self._validate_slice_writes()
        self._validate_gathers()
        self._reset_stats()
        self.retained = {}
        keep = frozenset(keep)
        values: dict = {}
        for node in self.stitch.topo_sort():
            if node.op in (Op.INPUT, Op.CONST):
                self._track_store(values, node, self._execute_node(node, values))
        consumers: dict = {}
        for node in self.stitch.topo_sort():
            for inp in node.inputs:
                consumers.setdefault(inp, []).append(node)
        remaining: dict = {}
        for candidate in candidates:
            members = {n for n in candidate.nodes}
            for n in candidate.nodes:
                for inp in n.inputs:
                    if inp in members:
                        continue
                    # Count the edge, following view chains to their bases so
                    # a base stays alive while any view of it is alive.
                    # Views are unary, so chains are linear.
                    cur = inp
                    while True:
                        remaining[cur] = remaining.get(cur, 0) + 1
                        if FAMILY.get(cur.op) != "view":
                            break
                        (cur,) = cur.inputs
        if backend != "interp":
            if session is None:
                session = CompileSession(self.backend)
                self.plan_into(candidates, keep, replay, session)
                session.compile()
            compiled = session.compiled
        else:
            compiled = {}
        pending = list(candidates)
        while pending:
            progressed = False
            for candidate in list(pending):
                externals = {inp for n in candidate.nodes for inp in n.inputs} - {
                    n for n in candidate.nodes
                }
                ready = True
                for inp in externals:
                    if inp not in values and not self._materialize_view(inp, values):
                        ready = False
                        break
                if ready:
                    self._execute_candidate(
                        candidate,
                        consumers,
                        values,
                        backend,
                        replay,
                        remaining,
                        keep,
                        compiled,
                    )
                    pending.remove(candidate)
                    progressed = True
            if not progressed:
                raise RuntimeError("group dependency cycle in schedule")
        for node in list(keep) + list(self.roots):
            if node not in values:
                self._materialize_view(node, values)
        for node in keep:
            if node in values:
                self.retained[node] = values[node]
        self.allow_f32_reduction_accum = old_allow
        return self._roots_result(values)

    def _roots_result(self, values):
        """Root values: a Handle for one root, a node->value dict for many."""
        if len(self.roots) == 1:
            return values[self.roots[0]]
        return {node: values[node] for node in self.roots}

    def _execute_candidate(
        self,
        candidate,
        consumers,
        values,
        backend="interp",
        replay=None,
        remaining=None,
        keep=frozenset(),
        compiled=None,
    ):
        compute = [n for n in candidate.nodes if n.op not in (Op.INPUT, Op.CONST)]
        if not compute:
            return
        region_match = getattr(candidate, "region", None)
        if region_match is not None and backend != "interp":
            self._execute_region(
                region_match,
                candidate,
                values,
                remaining,
                keep,
                replay=replay,
                compiled=compiled,
            )
            return
        pos = {n: i for i, n in enumerate(compute)}
        route = route_group(compute)
        if isinstance(route, QMatmulRoute):
            self._qmatmul_operands(route.node, values)
        terminals = self._group_terminals(candidate, compute, consumers, keep)
        pos_pro = {n: i for i, n in enumerate(route.prologue)} if route else {}
        if backend != "interp":
            try:
                if isinstance(route, MatmulRoute):
                    finals = [t for t in terminals if t not in route.pro_set]
                    if len(finals) != 1:
                        raise UnsupportedKernel(
                            "matmul group needs one fused output terminal"
                        )
                keys_enabled = replay is not None or compiled
                fingerprint = (
                    (lambda nodes: _fingerprint_group(nodes, values, self))
                    if keys_enabled
                    else None
                )
                keys = GroupKeys(route, compute, fingerprint)
                group_entries = []
                for terminal in terminals:
                    sub, kind, key = keys.terminal(terminal, pos, pos_pro)
                    if key is not None and replay is not None and key in replay.plans:
                        replay.hits += 1
                        cc = replay.plans[key]
                    elif key is not None and compiled is not None and key in compiled:
                        cc = compiled[key]
                        if replay is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    else:
                        region = build_region(
                            sub,
                            terminal,
                            lambda n: self._resolve_for_kernel(n, values),
                            allow_f32_reduction_accum=self._use_f32_reduction_accum(),
                        )
                        cc = self.backend.compile_region(region)
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    group_entries.append((terminal, cc, sub, kind))
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                if backend == "metal":
                    self.metal_fallbacks += 1
                pass
            else:
                for terminal, cc, sub, _kind in group_entries:
                    if terminal.op is Op.SLICE_WRITE:
                        handle = self._eval_slice_write_compiled(terminal, cc, values)
                    else:
                        buffers = self._bind_buffers(sub, values)
                        handle = self._eval_compiled(terminal, cc, buffers, sub, values)
                    self._track_store(values, terminal, handle)
                self._release_group(values, candidate, remaining, keep)
                return
        if route is None and all(FAMILY.get(n.op) == "elementwise" for n in compute):
            in_group = set(compute)
            for terminal in terminals:
                self._track_store(
                    values,
                    terminal,
                    self._eval_fused_terminal(terminal, in_group, values),
                )
        else:
            for node in compute:
                self._track_store(values, node, self._execute_node(node, values))
        self._release_group(values, candidate, remaining, keep)

    def _eval_slice_write_compiled(self, terminal, compiled, values):
        dst_node, src_node = terminal.inputs
        dst_buf = self._unwrap_tensor(values[dst_node])[0]
        src_buf = self._unwrap_tensor(values[src_node])[0]
        before = getattr(compiled, "host_to_metal_copies", None)
        out = compiled.run_into(dst_buf, [src_buf], sym_env=self._sym_env)
        src_shape = resolve_shape(tuple(src_node.shape), self._sym_env)
        numel = 1
        for size in src_shape:
            numel *= size
        written = numel * src_buf.dtype.itemsize
        self._compiled_launch(compiled, 0, written, src_buf.nbytes, before)
        if self._capture_recorder is not None:
            self._capture_recorder.append(
                (
                    compiled,
                    terminal,
                    (src_node,),
                    terminal.dtype,
                    (src_buf.dtype,),
                )
            )
        return Handle(
            node=terminal,
            shape=terminal.shape,
            dtype=terminal.dtype,
            buffer=out,
        )

    def _record_call(self, terminal, compiled, binding_nodes, buffers):
        if self._capture_recorder is None:
            return
        in_nodes = bound_input_nodes(binding_nodes)
        if len(in_nodes) != len(buffers):
            raise UnsupportedKernel("capture binding mismatch")
        self._capture_recorder.append(
            (
                compiled,
                terminal,
                tuple(in_nodes),
                terminal.dtype,
                tuple(buffer.dtype for buffer in buffers),
            )
        )

    def _producer_node(self, node, values):
        """The node that produced a region input's base buffer (through views)."""
        cur = node
        while FAMILY.get(cur.op) == "view":
            (inp,) = cur.inputs
            if inp not in values:
                break
            cur_base = self._unwrap_tensor(values[cur])[0]
            inp_base = self._unwrap_tensor(values[inp])[0]
            if cur_base is not inp_base:
                break
            cur = inp
        return cur

    def _region_input(self, node, values):
        """A contiguous Buffer for one region boundary node."""
        value = values[node]
        base, shape, strides, offset = self._unwrap_tensor(value)
        if (
            not isinstance(value.buffer, View)
            and tuple(shape) == tuple(node.shape)
            and is_contiguous(self._concrete(shape), self._concrete(strides))
            and self._concrete(offset) == 0
        ):
            return base
        cc = self.backend.compile_region(
            copy_region(shape, strides, offset, base.dtype)
        )
        before = getattr(cc, "host_to_metal_copies", None)
        copied = cc.run([base], sym_env=self._sym_env)
        self._note_side_effects(cc, before)
        if getattr(self.backend, "name", None) == "metal":
            self.metal_launches += 1
            self.stats["launches"] += 1
            self.stats["allocs"] += 1
            self.stats["bytes_written"] += copied.nbytes
            self.stats["bytes_read"] += base.nbytes
        if self._capture_recorder is not None:
            src_node = self._producer_node(node, values)
            self._capture_recorder.append(
                (cc, node, (src_node,), node.dtype, (base.dtype,))
            )
        return copied

    def _region_for_match(self, match):
        """Build the region described by a matched fused pattern."""
        tile = _regions.ATTENTION_TILE
        if isinstance(match, BackwardMatch):
            mask_spec = _regions.MaskSpec()
            if match.mask_node is not None:
                mask_spec = _regions.MaskSpec("additive", (match.seq, match.seq))
            return attention_backward_region(
                match.batch,
                match.heads,
                match.seq,
                match.head_dim,
                query_tile=tile,
                key_tile=tile,
                mask=mask_spec,
                scale=match.scale,
            )
        if isinstance(match, AttentionMatch):
            mask_spec = _regions.MaskSpec()
            if match.mask_node is not None:
                mask_spec = _regions.MaskSpec("additive", (match.seq, match.seq))
            return attention_region(
                match.batch,
                match.heads,
                match.seq,
                match.head_dim,
                query_tile=tile,
                key_tile=tile,
                mask=mask_spec,
                scale=match.scale,
            )
        if isinstance(match, LayerNormMatch):
            return layernorm_region(
                match.rows,
                match.cols,
                eps=match.eps,
                elementwise_affine=match.weight_node is not None,
            )
        raise TypeError(f"unsupported region match {type(match).__name__}")

    @staticmethod
    def _fused_key(region):
        return ("fused", region)

    def _fused_compiled(self, region, replay=None, compiled=None):
        key = self._fused_key(region)
        if replay is not None and key in replay.plans:
            replay.hits += 1
            return replay.plans[key]
        if compiled is not None and key in compiled:
            cc = compiled[key]
            if replay is not None:
                replay.plans[key] = cc
                replay.misses += 1
            return cc
        cc = self.backend.compile_region(region)
        if replay is not None:
            replay.plans[key] = cc
            replay.misses += 1
        return cc

    def _execute_region(
        self,
        match,
        candidate,
        values,
        remaining,
        keep,
        *,
        replay=None,
        compiled=None,
    ):
        if isinstance(match, BackwardMatch):
            self._execute_backward_region(
                match,
                candidate,
                values,
                remaining,
                keep,
                replay=replay,
                compiled=compiled,
            )
            return
        region = self._region_for_match(match)
        if isinstance(match, AttentionMatch):
            inputs = [
                self._region_input(match.q_node, values),
                self._region_input(match.k_node, values),
                self._region_input(match.v_node, values),
            ]
            input_nodes = [match.q_node, match.k_node, match.v_node]
            if match.mask_node is not None:
                inputs.append(self._region_input(match.mask_node, values))
                input_nodes.append(match.mask_node)
        else:
            inputs = [self._region_input(match.x_node, values)]
            input_nodes = [match.x_node]
            if match.weight_node is not None:
                inputs.append(self._region_input(match.weight_node, values))
                inputs.append(self._region_input(match.bias_node, values))
                input_nodes.append(match.weight_node)
                input_nodes.append(match.bias_node)
        compiled_region = self._fused_compiled(region, replay, compiled)
        before = getattr(compiled_region, "host_to_metal_copies", None)
        out = compiled_region.run(inputs)
        if self._capture_recorder is not None:
            self._capture_recorder.append(
                (
                    compiled_region,
                    match.out_node,
                    tuple(input_nodes),
                    match.out_node.dtype,
                    tuple(buf.dtype for buf in inputs),
                )
            )
        self._compiled_launch(
            compiled_region,
            1,
            out.nbytes,
            sum(buf.nbytes for buf in inputs),
            before,
        )
        self._track_store(
            values,
            match.out_node,
            Handle(
                node=match.out_node,
                shape=match.out_node.shape,
                dtype=match.out_node.dtype,
                buffer=out,
            ),
        )
        self._release_group(values, candidate, remaining, keep)

    def _execute_backward_region(
        self,
        match,
        candidate,
        values,
        remaining,
        keep,
        *,
        replay=None,
        compiled=None,
    ):
        if self._capture_recorder is not None:
            raise UnsupportedKernel("multi-output region capture is not supported")
        region = self._region_for_match(match)
        inputs = [
            self._region_input(match.q_node, values),
            self._region_input(match.k_node, values),
            self._region_input(match.v_node, values),
            self._region_input(match.dout_node, values),
            self._region_input(match.out_node, values),
        ]
        if match.mask_node is not None:
            inputs.append(self._region_input(match.mask_node, values))
        compiled_region = self._fused_compiled(region, replay, compiled)
        before = getattr(compiled_region, "host_to_metal_copies", None)
        outputs = compiled_region.run(inputs)
        self._compiled_launch(
            compiled_region,
            len(outputs),
            sum(buf.nbytes for buf in outputs),
            sum(buf.nbytes for buf in inputs),
            before,
        )
        for node in candidate.nodes:
            buf = outputs[match.nodes.index(node)]
            self._track_store(
                values,
                node,
                Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=buf),
            )
        self._release_group(values, candidate, remaining, keep)

    def _eval_compiled(self, terminal, compiled, buffers, compute, values):
        self._assert_fresh_binding(compute, values, buffers)
        before = getattr(compiled, "host_to_metal_copies", None)
        out = compiled.run(buffers, sym_env=self._sym_env)
        self._record_call(terminal, compiled, compute, buffers)
        self._compiled_launch(
            compiled,
            1,
            out.nbytes,
            _bytes_read(compiled, out, buffers, self._sym_env),
            before,
        )
        return Handle(
            node=terminal, shape=terminal.shape, dtype=terminal.dtype, buffer=out
        )

    def _execute_node(self, node, values):
        if node.op == Op.INPUT:
            return Handle(
                node=node, shape=node.shape, dtype=node.dtype, buffer=node.value
            )
        if node.op == Op.CONST:
            return node.value
        if FAMILY.get(node.op) == "elementwise":
            if len(node.inputs) == 1:
                (source,) = [values[i] for i in node.inputs]
                return self._execute_unary(source, node, self._operations[node.op])
            input1, input2 = values[node.inputs[0]], values[node.inputs[1]]
            return self._execute_elementwise(
                input1, input2, node, self._operations[node.op]
            )
        if FAMILY.get(node.op) == "view":
            return self._execute_view(node, values)
        self.interp_nodes += 1
        if node.op == Op.SUM:
            return self._execute_sum(node, values)
        if node.op == Op.MAX:
            return self._execute_max(node, values)
        if node.op == Op.PAD:
            return self._execute_pad(node, values)
        if node.op == Op.GATHER:
            return self._execute_gather(node, values)
        if node.op == Op.SLICE_WRITE:
            return self._execute_slice_write(node, values)
        if node.op == Op.MATMUL:
            return self._execute_matmul(node, values)
        if node.op == Op.QMATMUL:
            return self._execute_qmatmul(node, values)
        raise NotImplementedError(f"executor cannot run {node.op}")

    def _execute_qmatmul(self, node, values):
        (
            (xb, xshape, xstrides, xoff),
            (wb, wshape, wstrides, woff),
            (
                sb,
                sshape,
                sstrides,
                soff,
            ),
            (bb, bshape, bstrides, boff),
        ) = self._qmatmul_operands(node, values)
        xshape = self._concrete(xshape)
        xstrides = self._concrete(xstrides)
        xoff = self._concrete(xoff)
        wshape = self._concrete(wshape)
        wstrides = self._concrete(wstrides)
        woff = self._concrete(woff)
        sshape = self._concrete(sshape)
        sstrides = self._concrete(sstrides)
        soff = self._concrete(soff)
        bshape = self._concrete(bshape)
        bstrides = self._concrete(bstrides)
        boff = self._concrete(boff)
        bits, group_size = node.arg
        if bits != 4:
            raise NotImplementedError(f"QMATMUL bits={bits} unsupported")
        k = xshape[-1]
        n = wshape[0]
        if wshape != (n, k // 8):
            raise ValueError(f"weight_q shape {wshape} != {(n, k // 8)}")
        group_shape = (n, k // group_size)
        if sshape != group_shape or bshape != group_shape:
            raise ValueError("scales/biases shape mismatch")
        xdata = xb.to_list()
        wdata = wb.to_list()
        sdata = sb.to_list()
        bdata = bb.to_list()
        lead_shape = xshape[:-1]
        out = []

        def at(data, off, strides, coords):
            return data[off + sum(c * s for c, s in zip(coords, strides))]

        for lead in itertools.product(*[range(d) for d in lead_shape]):
            for j in range(n):
                acc = 0.0
                for kk in range(k):
                    word = at(wdata, woff, wstrides, (j, kk // 8))
                    q = (word >> (4 * (kk % 8))) & 0xF
                    g = kk // group_size
                    s_val = at(sdata, soff, sstrides, (j, g))
                    b_val = at(bdata, boff, bstrides, (j, g))
                    x_val = at(xdata, xoff, xstrides, (*lead, kk))
                    term = self._f32(self._f32(q) * self._f32(s_val))
                    term = self._f32(term + self._f32(b_val))
                    acc = self._f32(acc + self._f32(x_val * term))
                out.append(acc)
        realized = self._realize_out(out, node)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        self.stats["bytes_read"] += xb.nbytes + wb.nbytes + sb.nbytes + bb.nbytes
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _execute_reduction(self, node, values, init, fold):
        """Reference interpreter for one reduction: fold `init` over each cell.

        Sum and max share the traversal (and the stats accounting); only the
        fold differs. `fold(acc, v)` runs left to right in reduction order.
        """
        (source,) = [values[i] for i in node.inputs]
        base, shape, strides, offset = self._unwrap_tensor(source)
        shape = self._concrete(shape)
        strides = self._concrete(strides)
        offset = self._concrete(offset)
        axes = node.arg
        kept = [i for i in range(len(shape)) if i not in set(axes)]
        out_shape = tuple(shape[i] for i in kept)
        data = base.to_list()
        out = []
        for out_index in itertools.product(*[range(s) for s in out_shape]):
            full = [0] * len(shape)
            for pos, k in enumerate(kept):
                full[k] = out_index[pos]
            acc = init
            for red in itertools.product(*[range(shape[a]) for a in axes]):
                for pos, a in enumerate(axes):
                    full[a] = red[pos]
                acc = fold(
                    acc, data[offset + sum(i * s for i, s in zip(full, strides))]
                )
            out.append(acc)
        realized = self._realize_out(out, node)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        self.stats["bytes_read"] += base.nbytes
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _execute_sum(self, node, values):
        return self._execute_reduction(node, values, 0, lambda acc, v: acc + v)

    def _execute_max(self, node, values):
        (source,) = [values[i] for i in node.inputs]
        _, shape, _, _ = self._unwrap_tensor(source)
        shape = self._concrete(shape)
        if any(shape[a] == 0 for a in node.arg):
            raise ValueError(f"max over empty axis: shape {shape}, axes {node.arg}")
        return self._execute_reduction(
            node, values, None, lambda acc, v: v if acc is None or v > acc else acc
        )

    def _execute_pad(self, node, values):
        (source,) = [values[i] for i in node.inputs]
        b, shape, strides, offset = self._array_parts(source)
        if b is None:
            raise RuntimeError("pad needs a tensor input")
        dim, start = int(node.arg[0]), int(node.arg[1])
        out_shape = self._concrete(node.shape)
        out_strides = self._concrete(strides_for_shape(out_shape))
        numel = 1
        for d in out_shape:
            numel *= d
        out = [0] * numel
        data = b.to_list()
        for pos in itertools.product(*[range(d) for d in shape]):
            dest = list(pos)
            dest[dim] = start + pos[dim]
            flat = int(sum(i * s for i, s in zip(dest, out_strides)))
            out[flat] = self._get_value(data, strides, offset, pos)
        realized = Buffer(out, node.dtype)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += numel * node.dtype.itemsize
        self.stats["bytes_read"] += b.nbytes
        return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=realized)

    def _execute_gather(self, node, values):
        table, indices = (values[i] for i in node.inputs)
        tbase, tshape, tstrides, toff = self._array_parts(table)
        ibase, ishape, istrides, ioff = self._array_parts(indices)
        if tbase is None or ibase is None:
            raise RuntimeError("gather needs tensor inputs")
        out_shape = self._concrete(node.shape)
        tdata = tbase.to_list()
        idata = ibase.to_list()
        a = len(ishape)
        out = []
        for pos in itertools.product(*[range(d) for d in out_shape]):
            ipos = pos[:a]
            tail = pos[a:]
            iflat = ioff + sum(i * s for i, s in zip(ipos, istrides))
            idx = idata[iflat]
            tflat = (
                toff
                + idx * tstrides[0]
                + sum(p * s for p, s in zip(tail, tstrides[1:]))
            )
            out.append(tdata[tflat])
        realized = Buffer(out, node.dtype)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * node.dtype.itemsize
        self.stats["bytes_read"] += len(out) * (
            tbase.dtype.itemsize + ibase.dtype.itemsize
        )
        return Handle(node=node, shape=node.shape, dtype=node.dtype, buffer=realized)

    def _execute_slice_write(self, node, values):
        dst_node, src_node = node.inputs
        dst_base, dst_shape, dst_strides, dst_offset = self._array_parts(
            values[dst_node]
        )
        src_base, src_shape, src_strides, src_offset = self._array_parts(
            values[src_node]
        )
        if dst_base is None or src_base is None:
            raise RuntimeError("slice_write needs tensor inputs")
        dim, start = node.arg
        dim = int(dim)
        start_val = self._concrete(start)
        if not 0 <= dim < len(dst_shape):
            raise ValueError(f"slice_write dim {dim} out of range for {dst_shape}")
        if start_val < 0 or start_val + src_shape[dim] > dst_shape[dim]:
            raise ValueError(
                f"slice_write [{start_val}:{start_val + src_shape[dim]}] "
                f"exceeds dim {dim} size {dst_shape[dim]}"
            )
        if dst_base.dtype is not src_base.dtype:
            raise TypeError("slice_write dtype mismatch")
        dst_data = dst_base.to_list()
        src_data = src_base.to_list()
        for pos in itertools.product(*[range(d) for d in src_shape]):
            src_flat = src_offset + int(sum(i * s for i, s in zip(pos, src_strides)))
            dst_pos = list(pos)
            dst_pos[dim] = start_val + pos[dim]
            dst_flat = dst_offset + int(
                sum(i * s for i, s in zip(dst_pos, dst_strides))
            )
            dst_data[dst_flat] = src_data[src_flat]
        packed = Buffer(dst_data, dst_base.dtype)
        dst_base.copy_from(packed)
        numel = 1
        for size in src_shape:
            numel *= size
        written = numel * src_base.dtype.itemsize
        self.stats["launches"] += 1
        self.stats["bytes_written"] += written
        self.stats["bytes_read"] += src_base.nbytes
        return Handle(
            node=node,
            shape=node.shape,
            dtype=node.dtype,
            buffer=dst_base,
        )

    def _execute_matmul(self, node, values):
        left, right = (values[i] for i in node.inputs)
        b1, s1, st1, off1 = self._array_parts(left)
        b2, s2, st2, off2 = self._array_parts(right)
        if b1 is None or b2 is None:
            raise RuntimeError("matmul needs tensor inputs")
        s1 = self._concrete(s1)
        s2 = self._concrete(s2)
        st1 = self._concrete(st1)
        st2 = self._concrete(st2)
        off1 = self._concrete(off1)
        off2 = self._concrete(off2)
        batch, (m, k1) = s1[:-2], s1[-2:]
        if tuple(batch) != tuple(s2[:-2]):
            raise ValueError(f"matmul batch dims differ: {s1} @ {s2}")
        (k2, n) = s2[-2:]
        assert k1 == k2
        d1 = b1.to_list()
        d2 = b2.to_list()
        out = []

        def at(data, off, st, pos):
            return data[off + sum(p * s for p, s in zip(pos, st))]

        for bpos in itertools.product(*[range(d) for d in batch]):
            for i in range(m):
                for j in range(n):
                    total = 0
                    for k in range(k1):
                        total += at(d1, off1, st1, (*bpos, i, k)) * at(
                            d2, off2, st2, (*bpos, k, j)
                        )
                    out.append(total)
        realized = self._realize_out(out, node)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        batch_numel = 1
        for d in batch:
            batch_numel *= d
        self.stats["bytes_read"] += (
            batch_numel * m * n * k1 * (b1.dtype.itemsize + b2.dtype.itemsize)
        )
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _execute_elementwise(self, input1, input2, node, operation):
        out = []
        out_shape = self._concrete(node.shape)
        b1, s1, st1, off1 = self._array_parts(input1)
        b2, s2, st2, off2 = self._array_parts(input2)

        bcd_i1_shape, bcd_i2_shape = self._broadcast(s1, s2, out_shape)

        i1_mrule, i2_mrule = self._get_mrules(bcd_i1_shape, bcd_i2_shape, out_shape)

        d1 = b1.to_list() if b1 is not None else None
        d2 = b2.to_list() if b2 is not None else None
        for i1_index, i2_index in self._get_index_map(
            s1, s2, bcd_i1_shape, bcd_i2_shape, i1_mrule, i2_mrule, out_shape
        ):
            v1 = input1 if d1 is None else self._get_value(d1, st1, off1, i1_index)
            v2 = input2 if d2 is None else self._get_value(d2, st2, off2, i2_index)
            out.append(operation(v1, v2))

        realized = self._realize_out(out, node)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        for base in (b1, b2):
            if base is not None:
                self.stats["bytes_read"] += len(out) * base.dtype.itemsize
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _execute_unary(self, input1, node, operation):
        if node.op is Op.CAST:
            cast_dtype = node.dtype

            def operation(value):
                return self._cast_scalar(value, cast_dtype)

        out = []
        out_shape = self._concrete(node.shape)
        b1, s1, st1, off1 = self._array_parts(input1)

        bcd_i1_shape = self._align_shape(s1, out_shape)
        i1_mrule = self._get_mrule(bcd_i1_shape, out_shape)

        d1 = b1.to_list() if b1 is not None else None
        for index in itertools.product(*[range(dim) for dim in out_shape]):
            i1_index = self._get_input_index_from_output(
                i1_mrule, index, bcd_i1_shape, s1
            )
            v1 = input1 if d1 is None else self._get_value(d1, st1, off1, i1_index)
            out.append(operation(v1))

        realized = self._realize_out(out, node)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        if b1 is not None:
            self.stats["bytes_read"] += len(out) * b1.dtype.itemsize
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _eval_fused_terminal(self, terminal, in_group, values):
        self.interp_nodes += len(in_group)
        out_shape = self._concrete(terminal.shape)
        mats = self._collect_externals(terminal, in_group, values)
        out = [
            self._eval_node_at(terminal, index, in_group, mats)
            for index in itertools.product(*[range(d) for d in out_shape])
        ]
        realized = self._realize_out(out, terminal)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        return Handle(
            node=terminal, shape=terminal.shape, dtype=realized.dtype, buffer=realized
        )

    def _collect_externals(self, terminal, in_group, values):
        mats = {}
        stack = [terminal]
        seen = set()
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            for inp in node.inputs:
                if inp in in_group:
                    stack.append(inp)
                elif inp.op is not Op.CONST and inp not in mats:
                    base, shape, strides, offset = self._unwrap_tensor(values[inp])
                    mats[inp] = (
                        base.to_list(),
                        self._concrete(strides),
                        self._concrete(offset),
                        base.dtype.itemsize,
                    )
        return mats

    def _eval_node_at(self, node, index, in_group, mats):
        if node.op == Op.CONST:
            return node.value
        if node not in in_group:
            return self._external_load(node, index, mats)
        if len(node.inputs) == 1:
            (n1,) = node.inputs
            s1 = () if n1.op == Op.CONST else self._concrete(n1.shape)
            out_shape = self._concrete(node.shape)
            bcd_i1_shape = self._align_shape(s1, out_shape)
            i1_mrule = self._get_mrule(bcd_i1_shape, out_shape)
            i1_index = self._get_input_index_from_output(
                i1_mrule, index, bcd_i1_shape, s1
            )
            arg = self._eval_node_at(n1, i1_index, in_group, mats)
            if node.op is Op.CAST:
                result = self._cast_scalar(arg, node.dtype)
            else:
                operation = self._operations[node.op]
                result = operation(arg)
        else:
            n1, n2 = node.inputs
            s1 = () if n1.op == Op.CONST else self._concrete(n1.shape)
            s2 = () if n2.op == Op.CONST else self._concrete(n2.shape)
            out_shape = self._concrete(node.shape)
            bcd_i1_shape, bcd_i2_shape = self._broadcast(s1, s2, out_shape)
            i1_mrule, i2_mrule = self._get_mrules(bcd_i1_shape, bcd_i2_shape, out_shape)
            i1_index = self._get_input_index_from_output(
                i1_mrule, index, bcd_i1_shape, s1
            )
            i2_index = self._get_input_index_from_output(
                i2_mrule, index, bcd_i2_shape, s2
            )
            operation = self._operations[node.op]
            result = operation(
                self._eval_node_at(n1, i1_index, in_group, mats),
                self._eval_node_at(n2, i2_index, in_group, mats),
            )
        if node.op is Op.CAST or (node.dtype.kind == "float" and node.dtype.bits == 16):
            return Buffer([result], node.dtype).to_list()[0]
        return result

    def _external_load(self, node, index, mats):
        data, strides, offset, itemsize = mats[node]
        flat = offset + sum(i * s for i, s in zip(index, strides))
        self.stats["bytes_read"] += itemsize
        return data[flat]

    def _execute_view(self, node, values):
        (source,) = [values[i] for i in node.inputs]
        if node.op is Op.STOP_GRAD:
            return Handle(
                node=node,
                shape=node.shape,
                dtype=node.dtype,
                buffer=source.buffer,
                strides=source.strides,
            )
        base, shape, strides, offset = self._unwrap_tensor(source)
        if node.op is Op.RESHAPE:
            if self._backend != "interp":
                view_strides = reshape_view_strides(shape, strides, node.shape)
                if view_strides is not None:
                    out = View(base, node.shape, view_strides, offset)
                    copied = None
                else:
                    cc = self.backend.compile_region(
                        copy_region(shape, strides, offset, base.dtype)
                    )
                    before = getattr(cc, "host_to_metal_copies", None)
                    copied = cc.run([base], sym_env=self._sym_env)
                    self._note_side_effects(cc, before)
                    if getattr(self.backend, "name", None) == "metal":
                        self.metal_launches += 1
                        self.stats["launches"] += 1
                        self.stats["allocs"] += 1
                        self.stats["bytes_written"] += copied.nbytes
                        self.stats["bytes_read"] += base.nbytes
                    if self._capture_recorder is not None:
                        self._capture_recorder.append(
                            (cc, node, (source.node,), node.dtype, (base.dtype,))
                        )
                    out = View(copied, node.shape, strides_for_shape(node.shape), 0)
            else:
                out = reshape_view(base, shape, strides, offset, node.shape)
        elif node.op is Op.PERMUTE:
            out = permute_view(base, shape, strides, offset, node.arg)
        elif node.op is Op.EXPAND:
            out = expand_view(base, shape, strides, offset, node.shape)
        elif node.op is Op.NARROW:
            dim, start, length = node.arg
            resolve_narrow_bounds(start, length, shape[dim], self._sym_env)
            out = narrow_view(base, shape, strides, offset, dim, start, length)
        else:
            raise NotImplementedError(f"executor cannot run {node.op}")
        if out.base is not base:
            self.stats["allocs"] += 1
            self.stats["bytes_read"] += out.base.numel * base.dtype.itemsize
            self.stats["bytes_written"] += out.base.nbytes
        return Handle(
            node=node,
            shape=node.shape,
            dtype=node.dtype,
            strides=out.strides,
            buffer=out,
        )

    def _unwrap_tensor(self, value):
        if not isinstance(value, Handle) or value.buffer is None:
            raise RuntimeError(f"cannot execute unrealized value {value!r}")
        if isinstance(value.buffer, View):
            view = value.buffer
            return view.base, view.shape, view.strides, view.offset
        return value.buffer, value.shape, value.strides, 0

    def _array_parts(self, value):
        if not isinstance(value, Handle):
            return None, (), (), 0
        base, shape, strides, offset = self._unwrap_tensor(value)
        return (
            base,
            self._concrete(shape),
            self._concrete(strides),
            self._concrete(offset),
        )

    def _resolve_for_kernel(self, node, values):
        value = values[node]
        if not isinstance(value, Handle):
            return ("lit", value, node.dtype.kind, node.dtype.bits, node.dtype)
        base, shape, strides, offset = self._unwrap_tensor(value)
        return ("buf", base, shape, strides, offset)

    def _group_terminals(self, candidate, compute, consumers, keep):
        return group_terminals(compute, consumers, self.roots, keep)

    def plan_into(
        self,
        candidates,
        keep,
        replay,
        session,
        *,
        allow_f32_reduction_accum=None,
    ):
        """Register plannable C groups of this graph into a session.

        Delegates to `plan.Planner`, which composes this executor (it reads
        the backend, stitch, and roots). See that method for the planning
        contract.
        """
        old_allow = self.allow_f32_reduction_accum
        if allow_f32_reduction_accum is not None:
            self.allow_f32_reduction_accum = bool(allow_f32_reduction_accum)
        try:
            return Planner(self).plan_into(candidates, keep, replay, session)
        finally:
            self.allow_f32_reduction_accum = old_allow

    def _bind_buffers(self, compute, values):
        """Base buffers in bind order (one helper: region_ir.bound_input_nodes)."""
        bases = []
        for node in bound_input_nodes(compute):
            base, _, _, _ = self._unwrap_tensor(values[node])
            bases.append(base)
        return bases

    def _assert_fresh_binding(self, compute, values, buffers):
        """Fail loudly if a C run is given a buffer from another execution.

        Recomputes the bound bases for this execution and requires identity:
        same count, same objects, same order. A compile-time buffer reused on
        a replay hit (the frozen-loss bug) is a different object and trips
        this, as does any caller that bypasses `_bind_buffers`.
        """
        fresh = self._bind_buffers(compute, values)
        if len(buffers) != len(fresh) or any(
            g is not e for g, e in zip(buffers, fresh)
        ):
            raise RuntimeError(
                "stale C kernel binding: input buffers are not the bound "
                f"buffers for this execution (got {len(buffers)}, "
                f"expected {len(fresh)})"
            )

    def _track_store(self, values, node, handle):
        """Store a value and account its base buffer as live.

        Caller-owned INPUT bases never count (they are constant across any
        memory policy); views share their base's single entry.
        """
        values[node] = handle
        if not isinstance(handle, Handle) or handle.buffer is None:
            return
        base = handle.buffer.base if isinstance(handle.buffer, View) else handle.buffer
        if id(base) in self._input_bases:
            return
        if node.op is Op.INPUT:
            self._input_bases.add(id(base))
            return
        entry = self._live_bases.get(id(base))
        if entry is None:
            self._live_bases[id(base)] = [base, 1]
            self.live_bytes += base.nbytes
            if self.live_bytes > self.peak_live_bytes:
                self.peak_live_bytes = self.live_bytes
        else:
            entry[1] += 1

    def _track_free(self, values, node):
        """Drop a dead value and release its base buffer if unshared."""
        handle = values.pop(node, None)
        if not isinstance(handle, Handle) or handle.buffer is None:
            return
        base = handle.buffer.base if isinstance(handle.buffer, View) else handle.buffer
        if id(base) in self._input_bases:
            return
        entry = self._live_bases.get(id(base))
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] <= 0:
            del self._live_bases[id(base)]
            self.live_bytes -= base.nbytes

    def _materialize_view(self, node, values):
        """Compute a view node on demand (views are never scheduled).

        Views carry address math, not compute: their value is a View over
        an already-computed base. Returns True if `node` has a value
        afterwards. Anything that is not a view must already be present;
        returning False makes the caller wait for its producer group.
        """
        if node in values:
            return True
        if FAMILY.get(node.op) != "view":
            return False
        (src,) = node.inputs
        if not self._materialize_view(src, values):
            return False
        self._track_store(values, node, self._execute_node(node, values))
        return True

    def _release_group(self, values, candidate, remaining, keep=frozenset()):
        """Free group externals whose last consumer just ran (never the root)."""
        if remaining is None:
            return
        members = {n for n in candidate.nodes}
        for n in candidate.nodes:
            for inp in n.inputs:
                if inp in members:
                    continue
                self._release_edge(values, inp, remaining, keep)

    def _release_edge(self, values, node, remaining, keep):
        """Release one use, following view chains to their bases.

        Mirrors the setup walk in `run_candidates`: every node on a
        view-chain was counted once per passing edge, so each is
        decremented once here. Frees whatever hits zero (except the
        root and `keep`, which stay alive by design).
        """
        cur = node
        while True:
            remaining[cur] -= 1
            if remaining[cur] == 0 and cur not in self.roots and cur not in keep:
                self._track_free(values, cur)
            if FAMILY.get(cur.op) != "view":
                break
            (cur,) = cur.inputs

    def _get_value(self, data, strides, offset, index):
        flat = offset
        for idx, stride in zip(index, strides):
            flat += idx * stride

        return data[flat]

    def _align_shape(self, in_shape, out_shape):
        bcd_in_shape = in_shape

        if len(in_shape) < len(out_shape):
            diff = len(out_shape) - len(in_shape)
            bcd_in_shape = (1,) * diff + in_shape

        return bcd_in_shape

    def _broadcast(self, i1_shape, i2_shape, out_shape):
        # aligned shape for i1 and i2 --- broadcasting

        bcd_i1_shape = self._align_shape(i1_shape, out_shape)
        bcd_i2_shape = self._align_shape(i2_shape, out_shape)

        return bcd_i1_shape, bcd_i2_shape

    def _get_mrule(self, bcd_in_shape, out_shape):
        # Mapping rule
        mrule: list = []
        for in_dim, out_dim in zip(reversed(bcd_in_shape), reversed(out_shape)):
            if in_dim == 1 and out_dim > 1:
                mrule.append(0)
            else:
                mrule.append(None)
        return list(reversed(mrule))

    def _get_mrules(self, bcd_i1_shape, bcd_i2_shape, out_shape):

        i1_mrule = self._get_mrule(bcd_i1_shape, out_shape)
        i2_mrule = self._get_mrule(bcd_i2_shape, out_shape)

        return i1_mrule, i2_mrule

    def _realign_original_shape(self, i_index, bcd_i_shape, i_shape):
        diff = len(bcd_i_shape) - len(i_shape)
        return i_index[diff:]

    def _get_input_index_from_output(self, mrule, out_index, bcd_in_shape, in_shape):
        index = []
        for rule, out_idx in zip(mrule, out_index):
            if rule is None:
                index.append(out_idx)
            else:
                index.append(rule)
        return self._realign_original_shape(index, bcd_in_shape, in_shape)

    def _get_index_map(
        self,
        i1_shape,
        i2_shape,
        bcd_i1_shape,
        bcd_i2_shape,
        i1_mrule,
        i2_mrule,
        out_shape,
    ):
        ranges = [range(dim) for dim in out_shape]
        for index in itertools.product(*ranges):
            i1_index = self._get_input_index_from_output(
                i1_mrule, index, bcd_i1_shape, i1_shape
            )
            i2_index = self._get_input_index_from_output(
                i2_mrule, index, bcd_i2_shape, i2_shape
            )

            # reduce aligned to actual --- for 5 after alignment (1, ) but should be ()
            # there is diff between 1d tensor [5] shape = (1, ) and scalar 5 shape = ()
            yield i1_index, i2_index
