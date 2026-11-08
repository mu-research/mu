"""Reference executor: runs a scheduled graph into Buffers.

The interpreter is the correctness oracle; compiled kernels are validated
against it. Session planning lives in `.plan`, fingerprints in
`.fingerprint`, the replay cache in `.replay`, and `CompileSession` in
`.session`. Those names are re-exported here so existing imports keep
working.
"""

import itertools
import math
from typing import Any

from mu.backends import default_backend
from mu.dim import is_contiguous, strides_for_shape
from mu.kernel_ir import UnsupportedKernel, split_matmul_group, split_reduction_group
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
)

from .fingerprint import _fingerprint_group
from .program import Call, CopyCall, Program
from .slots import assign_from_calls, group_terminals
from .plan import Planner
from .replay import ReplayCache
from .session import CompileSession

__all__ = ["CompileSession", "Executor", "ReplayCache", "materialize_view"]


def materialize_view(view, backend=None) -> Buffer:
    """Copy a realized view into a contiguous Buffer using a compiled kernel.

    Data movement, not graph evaluation: used where a value must become a
    real buffer (backward checkpoints, gradient rewrapping, detach). The
    backend is injectable like everywhere else (the tensor callers pass
    none and get the default); the interpreter's `storage.materialize`
    stays the oracle for execution.
    """
    return (backend or default_backend()).compile_copy(view).run(view.base)


class Executor:
    def __init__(self, stitch, backend=None):
        self.stitch = stitch
        self.backend = backend or default_backend()
        self.roots = tuple(stitch.roots)
        self._backend = "interp"
        self._capture_recorder = None
        self._reset_stats()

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
    }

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
        self._live_bases = {}
        # Realization seam: a non-contiguous reshape materializes a copy that
        # is not part of the slot plan, so capture must refuse it (see
        # `capture`). Counted here because `stats` is pinned exactly by tests.
        self._view_copies = 0
        self._input_bases = set()

    def run(self, keep=frozenset()):
        self._backend = "interp"
        self._reset_stats()
        self.retained = {}
        keep = frozenset(keep)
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

    def capture(self, candidates, keep=frozenset()):
        """Run once and return a replayable `Program`.

        Raises `UnsupportedKernel` when the graph is not fully compiled (an
        interpreter group ran) or produced no calls, so callers fall back.
        View materialization is captured as a `CopyCall`.
        """
        recorder: list = []
        self._capture_recorder = recorder
        try:
            self.run_candidates(candidates, backend="c", keep=keep)
        finally:
            self._capture_recorder = None
        if not recorder:
            raise UnsupportedKernel("graph produced no compiled calls")
        if self.stats["launches"] != self.stats["c_launches"]:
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
        return Program(calls, plan, self.stitch)

    def run_candidates(
        self, candidates, backend="interp", replay=None, keep=frozenset(), session=None
    ):
        """Execute scheduled groups, freeing dead values at last use.

        Nodes in `keep` are never freed; their final values are stashed on
        `self.retained` so a caller (e.g. checkpointing in `backward`) can
        reuse them after the run instead of recomputing.

        With `backend="c"` and no session, plans are bundled into one
        shared library for this call. A caller-owned `CompileSession`
        spans calls: it must already be compiled (see `plan_into`), and
        execution serves its artifacts, falling back to the legacy
        per-group path for anything unplanned.
        """
        self._backend = backend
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
        if backend == "c":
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
        pos = {n: i for i, n in enumerate(compute)}
        heavies = [n for n in compute if FAMILY.get(n.op) == "heavy"]
        matmul_group = (
            backend == "c"
            and len(heavies) == 1
            and all(FAMILY.get(n.op) in ("heavy", "elementwise") for n in compute)
        )
        if matmul_group:
            terminals = self._group_terminals(candidate, compute, consumers, keep)
            try:
                pro_a, pro_b, _ = split_matmul_group(compute, heavies[0])
                prologue = pro_a + pro_b
                pro_set = set(prologue)
                finals = [t for t in terminals if t not in pro_set]
                if len(finals) != 1:
                    raise UnsupportedKernel(
                        "matmul group needs one fused output terminal"
                    )
                final = finals[0]
                pos_pro = {n: i for i, n in enumerate(prologue)}
                keys_enabled = replay is not None or compiled
                fp_compute = fp_prologue = None
                compute_fp_done = prologue_fp_done = False
                group_compiled = []
                for t in terminals:
                    if t is final:
                        if keys_enabled and not compute_fp_done:
                            fp_compute = _fingerprint_group(compute, values, self)
                            compute_fp_done = True
                        key = fp_compute if keys_enabled else None
                    else:
                        if keys_enabled and not prologue_fp_done:
                            fp_prologue = _fingerprint_group(prologue, values, self)
                            prologue_fp_done = True
                        key = (
                            (fp_prologue, pos_pro[t])
                            if fp_prologue is not None
                            else None
                        )
                    if key is not None and replay is not None and key in replay.plans:
                        replay.hits += 1
                        cc = replay.plans[key]
                    elif key is not None and compiled is not None and key in compiled:
                        cc = compiled[key]
                        if replay is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    elif t is final:
                        cc = self.backend.compile_matmul_auto(
                            compute,
                            final,
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    else:
                        cc = self.backend.compile_group(
                            prologue,
                            t,
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    group_compiled.append((t, cc))
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                pass
            else:
                bound_prologue = (
                    self._bind_buffers(prologue, values)
                    if any(t in pro_set for t, _ in group_compiled)
                    else None
                )
                bound_compute = (
                    self._bind_buffers(compute, values)
                    if any(t not in pro_set for t, _ in group_compiled)
                    else None
                )
                for terminal, cc in group_compiled:
                    if terminal in pro_set:
                        # Keep terminals run a prologue-only kernel: bind
                        # and check exactly its inputs, not the whole group.
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled(
                                terminal, cc, bound_prologue, prologue, values
                            ),
                        )
                    else:
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled_matmul(
                                terminal, cc, bound_compute, compute, values
                            ),
                        )
                self._release_group(values, candidate, remaining, keep)
                return
            # Extra terminals come from `keep` (checkpoint owners) inside
            # the fused chain. Correct but slower: interpreter per node.
            for node in compute:
                self._track_store(values, node, self._execute_node(node, values))
            self._release_group(values, candidate, remaining, keep)
            return
        sums = [n for n in compute if FAMILY.get(n.op) == "reduction"]
        sum_group = (
            backend == "c"
            and len(sums) == 1
            and all(FAMILY.get(n.op) == "elementwise" or n is sums[0] for n in compute)
        )
        if sum_group:
            prologue, epilogue = split_reduction_group(compute, sums[0])
            pro_set = set(prologue)
            # The reduction terminal does not include epilogue nodes; bind
            # only its own subtree. `keep` can add a reduction terminal inside
            # a fused epilogue chain, and the whole-group binding would pass
            # the epilogue's inputs to a one-input reduction kernel.
            red_compute = prologue + [sums[0]]
            pos = {n: i for i, n in enumerate(compute)}
            pos_pro = {n: i for i, n in enumerate(prologue)}
            terminals = self._group_terminals(candidate, compute, consumers, keep)
            try:
                keys_enabled = replay is not None or compiled
                fp_red = fp_prologue = fp_compute = None
                red_fp_done = prologue_fp_done = compute_fp_done = False
                group_compiled = []
                for t in terminals:
                    compile_reduction = (
                        self.backend.compile_sum
                        if sums[0].op is Op.SUM
                        else self.backend.compile_max
                    )
                    if t is sums[0]:
                        if keys_enabled and not red_fp_done:
                            fp_red = _fingerprint_group(red_compute, values, self)
                            red_fp_done = True
                        key = fp_red if keys_enabled else None
                    elif t in pro_set:
                        if keys_enabled and not prologue_fp_done:
                            fp_prologue = _fingerprint_group(prologue, values, self)
                            prologue_fp_done = True
                        key = (
                            (fp_prologue, pos_pro[t])
                            if fp_prologue is not None
                            else None
                        )
                    else:
                        # Epilogue keys cover the whole group: the reduction
                        # output is internal to it, so the key resolves both
                        # at plan time (placeholders) and at execution.
                        if keys_enabled and not compute_fp_done:
                            fp_compute = _fingerprint_group(compute, values, self)
                            compute_fp_done = True
                        key = (fp_compute, pos[t]) if fp_compute is not None else None
                    if key is not None and replay is not None and key in replay.plans:
                        replay.hits += 1
                        cc = replay.plans[key]
                    elif key is not None and compiled is not None and key in compiled:
                        cc = compiled[key]
                        if replay is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    elif t is sums[0]:
                        cc = compile_reduction(
                            red_compute,
                            sums[0],
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    elif t in pro_set:
                        cc = self.backend.compile_group(
                            prologue,
                            t,
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    else:
                        cc = compile_reduction(
                            compute,
                            t,
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    group_compiled.append((t, cc))
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                pass
            else:
                has_prologue = any(t in pro_set for t, _ in group_compiled)
                has_red = any(t is sums[0] for t, _ in group_compiled)
                has_epilogue = any(
                    t not in pro_set and t is not sums[0] for t, _ in group_compiled
                )
                bound_prologue = (
                    self._bind_buffers(prologue, values) if has_prologue else None
                )
                bound_red = self._bind_buffers(red_compute, values) if has_red else None
                bound_compute = (
                    self._bind_buffers(compute, values) if has_epilogue else None
                )
                for terminal, cc in group_compiled:
                    if terminal in pro_set:
                        # Keep terminals run a prologue-only kernel: bind
                        # and check exactly its inputs, not the whole group.
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled(
                                terminal, cc, bound_prologue, prologue, values
                            ),
                        )
                    elif terminal is sums[0]:
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled_sum(
                                terminal, cc, bound_red, red_compute, values
                            ),
                        )
                    else:
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled_sum(
                                terminal, cc, bound_compute, compute, values
                            ),
                        )
                self._release_group(values, candidate, remaining, keep)
                return
        pad_group = backend == "c" and len(compute) == 1 and compute[0].op is Op.PAD
        if pad_group:
            terminals = self._group_terminals(candidate, compute, consumers, keep)
            try:
                keys_enabled = replay is not None or compiled
                fp = _fingerprint_group(compute, values, self) if keys_enabled else None
                group_compiled = []
                for t in terminals:
                    key = fp
                    if key is not None and replay is not None and key in replay.plans:
                        replay.hits += 1
                        cc = replay.plans[key]
                    elif key is not None and compiled is not None and key in compiled:
                        cc = compiled[key]
                        if replay is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    else:
                        cc = self.backend.compile_pad(
                            compute,
                            t,
                            lambda n: self._resolve_for_kernel(n, values),
                        )
                        if replay is not None and key is not None:
                            replay.plans[key] = cc
                            replay.misses += 1
                    group_compiled.append((t, cc))
            except (UnsupportedKernel, KeyError, TypeError, ValueError):
                pass
            else:
                bound_pad = (
                    self._bind_buffers(compute, values) if group_compiled else None
                )
                for terminal, cc in group_compiled:
                    self._track_store(
                        values,
                        terminal,
                        self._eval_compiled_pad(
                            terminal, cc, bound_pad, compute, values
                        ),
                    )
                self._release_group(values, candidate, remaining, keep)
                return
        if all(FAMILY.get(n.op) == "elementwise" for n in compute):
            in_group = set(compute)
            terminals = self._group_terminals(candidate, compute, consumers, keep)
            if backend == "c":
                try:
                    keys_enabled = replay is not None or compiled
                    fp_compute = None
                    compute_fp_done = False
                    group_compiled = []
                    for t in terminals:
                        if keys_enabled and not compute_fp_done:
                            fp_compute = _fingerprint_group(compute, values, self)
                            compute_fp_done = True
                        key = (fp_compute, pos[t]) if fp_compute is not None else None
                        if (
                            key is not None
                            and replay is not None
                            and key in replay.plans
                        ):
                            replay.hits += 1
                            cc = replay.plans[key]
                        elif (
                            key is not None and compiled is not None and key in compiled
                        ):
                            cc = compiled[key]
                            if replay is not None:
                                replay.plans[key] = cc
                                replay.misses += 1
                        else:
                            cc = self.backend.compile_group(
                                compute,
                                t,
                                lambda n: self._resolve_for_kernel(n, values),
                            )
                            if key is not None and replay is not None:
                                replay.plans[key] = cc
                                replay.misses += 1
                        group_compiled.append((t, cc))
                except (UnsupportedKernel, KeyError, TypeError, ValueError):
                    pass
                else:
                    bound_compute = (
                        self._bind_buffers(compute, values) if group_compiled else None
                    )
                    for terminal, cc in group_compiled:
                        self._track_store(
                            values,
                            terminal,
                            self._eval_compiled(
                                terminal, cc, bound_compute, compute, values
                            ),
                        )
                    self._release_group(values, candidate, remaining, keep)
                    return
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

    def _record_call(self, terminal, compiled, binding_nodes, buffers):
        if self._capture_recorder is None:
            return
        in_nodes = self.backend.bound_input_nodes(binding_nodes)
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

    def _eval_compiled(self, terminal, compiled, buffers, compute, values):
        self._assert_fresh_binding(compute, values, buffers)
        out = compiled.run(buffers)
        self._record_call(terminal, compiled, compute, buffers)
        self.stats["launches"] += 1
        self.stats["c_launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += out.nbytes
        self.stats["bytes_read"] += sum(out.numel * b.dtype.itemsize for b in buffers)
        return Handle(
            node=terminal, shape=terminal.shape, dtype=terminal.dtype, buffer=out
        )

    def _eval_compiled_matmul(self, terminal, compiled, buffers, compute, values):
        self._assert_fresh_binding(compute, values, buffers)
        kernel = compiled.kernel
        out = compiled.run(buffers)
        self._record_call(terminal, compiled, compute, buffers)
        self.stats["launches"] += 1
        self.stats["c_launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += out.nbytes
        self.stats["bytes_read"] += (
            kernel.out_numel * kernel.k * sum(b.dtype.itemsize for b in buffers)
        )
        return Handle(
            node=terminal, shape=terminal.shape, dtype=terminal.dtype, buffer=out
        )

    def _eval_compiled_sum(self, terminal, compiled, buffers, compute, values):
        self._assert_fresh_binding(compute, values, buffers)
        out = compiled.run(buffers)
        self._record_call(terminal, compiled, compute, buffers)
        self.stats["launches"] += 1
        self.stats["c_launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += out.nbytes
        if len(buffers) == 1:
            self.stats["bytes_read"] += buffers[0].nbytes
        else:
            self.stats["bytes_read"] += sum(b.numel * b.dtype.itemsize for b in buffers)
        return Handle(
            node=terminal, shape=terminal.shape, dtype=terminal.dtype, buffer=out
        )

    def _eval_compiled_pad(self, terminal, compiled, buffers, compute, values):
        self._assert_fresh_binding(compute, values, buffers)
        out = compiled.run(buffers)
        self._record_call(terminal, compiled, compute, buffers)
        self.stats["launches"] += 1
        self.stats["c_launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += out.nbytes
        # Reads touch only the input slice, not the full output.
        self.stats["bytes_read"] += sum(b.nbytes for b in buffers)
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
        if node.op == Op.SUM:
            return self._execute_sum(node, values)
        if node.op == Op.MAX:
            return self._execute_max(node, values)
        if node.op == Op.PAD:
            return self._execute_pad(node, values)
        if node.op == Op.MATMUL:
            return self._execute_matmul(node, values)
        raise NotImplementedError(f"executor cannot run {node.op}")

    def _execute_reduction(self, node, values, init, fold):
        """Reference interpreter for one reduction: fold `init` over each cell.

        Sum and max share the traversal (and the stats accounting); only the
        fold differs. `fold(acc, v)` runs left to right in reduction order.
        """
        (source,) = [values[i] for i in node.inputs]
        base, shape, strides, offset = self._unwrap_tensor(source)
        shape = concrete(shape)
        strides = concrete(strides)
        offset = concrete(offset)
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
        realized = Buffer.from_values(out)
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
        shape = concrete(shape)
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
        out_shape = concrete(node.shape)
        out_strides = concrete(strides_for_shape(out_shape))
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

    def _execute_matmul(self, node, values):
        left, right = (values[i] for i in node.inputs)
        b1, s1, st1, off1 = self._array_parts(left)
        b2, s2, st2, off2 = self._array_parts(right)
        if b1 is None or b2 is None:
            raise RuntimeError("matmul needs tensor inputs")
        s1 = concrete(s1)
        s2 = concrete(s2)
        st1 = concrete(st1)
        st2 = concrete(st2)
        off1 = concrete(off1)
        off2 = concrete(off2)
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
        realized = Buffer.from_values(out)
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

    def _execute_fused(self, candidate, values):
        pass

    def _execute_elementwise(self, input1, input2, node, operation):
        out = []
        out_shape = concrete(node.shape)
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

        realized = Buffer.from_values(out)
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
        out = []
        out_shape = concrete(node.shape)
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

        realized = Buffer.from_values(out)
        self.stats["launches"] += 1
        self.stats["allocs"] += 1
        self.stats["bytes_written"] += len(out) * realized.dtype.itemsize
        if b1 is not None:
            self.stats["bytes_read"] += len(out) * b1.dtype.itemsize
        return Handle(
            node=node, shape=node.shape, dtype=realized.dtype, buffer=realized
        )

    def _eval_fused_terminal(self, terminal, in_group, values):
        out_shape = concrete(terminal.shape)
        mats = self._collect_externals(terminal, in_group, values)
        out = [
            self._eval_node_at(terminal, index, in_group, mats)
            for index in itertools.product(*[range(d) for d in out_shape])
        ]
        realized = Buffer.from_values(out)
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
                        concrete(strides),
                        concrete(offset),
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
            s1 = () if n1.op == Op.CONST else concrete(n1.shape)
            out_shape = concrete(node.shape)
            bcd_i1_shape = self._align_shape(s1, out_shape)
            i1_mrule = self._get_mrule(bcd_i1_shape, out_shape)
            i1_index = self._get_input_index_from_output(
                i1_mrule, index, bcd_i1_shape, s1
            )
            operation = self._operations[node.op]
            return operation(self._eval_node_at(n1, i1_index, in_group, mats))
        n1, n2 = node.inputs
        s1 = () if n1.op == Op.CONST else concrete(n1.shape)
        s2 = () if n2.op == Op.CONST else concrete(n2.shape)
        out_shape = concrete(node.shape)
        bcd_i1_shape, bcd_i2_shape = self._broadcast(s1, s2, out_shape)
        i1_mrule, i2_mrule = self._get_mrules(bcd_i1_shape, bcd_i2_shape, out_shape)
        i1_index = self._get_input_index_from_output(i1_mrule, index, bcd_i1_shape, s1)
        i2_index = self._get_input_index_from_output(i2_mrule, index, bcd_i2_shape, s2)
        operation = self._operations[node.op]
        return operation(
            self._eval_node_at(n1, i1_index, in_group, mats),
            self._eval_node_at(n2, i2_index, in_group, mats),
        )

    def _external_load(self, node, index, mats):
        data, strides, offset, itemsize = mats[node]
        flat = offset + sum(i * s for i, s in zip(index, strides))
        self.stats["bytes_read"] += itemsize
        return data[flat]

    def _execute_view(self, node, values):
        (source,) = [values[i] for i in node.inputs]
        base, shape, strides, offset = self._unwrap_tensor(source)
        if node.op is Op.RESHAPE:
            if self._backend == "c" and not is_contiguous(
                concrete(shape), concrete(strides)
            ):
                cc = self.backend.compile_copy(
                    View(base, shape, strides, concrete(offset))
                )
                copied = cc.run(base)
                if self._capture_recorder is not None:
                    self._capture_recorder.append(
                        (CopyCall(cc), node, (source.node,), node.dtype, (base.dtype,))
                    )
                out = View(
                    copied, node.shape, strides_for_shape(concrete(node.shape)), 0
                )
            else:
                out = reshape_view(base, shape, strides, offset, node.shape)
        elif node.op is Op.PERMUTE:
            out = permute_view(base, shape, strides, offset, node.arg)
        elif node.op is Op.EXPAND:
            out = expand_view(base, shape, strides, offset, node.shape)
        elif node.op is Op.NARROW:
            out = narrow_view(base, shape, strides, offset, *node.arg)
        else:
            raise NotImplementedError(f"executor cannot run {node.op}")
        if out.base is not base:
            self._view_copies += 1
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
        return base, concrete(shape), concrete(strides), concrete(offset)

    def _resolve_for_kernel(self, node, values):
        value = values[node]
        if not isinstance(value, Handle):
            return ("lit", value, node.dtype.kind, node.dtype.bits)
        base, shape, strides, offset = self._unwrap_tensor(value)
        return ("buf", base, shape, strides, offset)

    def _group_terminals(self, candidate, compute, consumers, keep):
        return group_terminals(compute, consumers, self.roots, keep)

    def plan_into(self, candidates, keep, replay, session):
        """Register plannable C groups of this graph into a session.

        Delegates to `plan.Planner`, which composes this executor (it reads
        the backend, stitch, and roots). See that method for the planning
        contract.
        """
        return Planner(self).plan_into(candidates, keep, replay, session)

    def _bind_buffers(self, compute, values):
        """Base buffers in bind order (see `Backend.bound_input_nodes`)."""
        bases = []
        for node in self.backend.bound_input_nodes(compute):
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
