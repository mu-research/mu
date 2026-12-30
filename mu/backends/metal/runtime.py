"""Compiled Metal region runner over the Region IR (Step 1a synchronous)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from mu.dim import resolve_shape, validate_env
from mu.region_ir import For as RegionFor
from mu.region_ir import Matmul as RegionMatmul
from mu.region_ir import Reduce as RegionReduce
from mu.dtype import dtypes
from mu.region_ir import UnsupportedKernel
from mu.storage import Buffer

from .lower import MetalKernelSpec


def _region_stats_info(stmts: Any):
    matmul_k = None
    has_reduce = False
    for st in stmts:
        if isinstance(st, RegionMatmul) and matmul_k is None:
            matmul_k = st.k
        elif isinstance(st, RegionReduce):
            has_reduce = True
        elif isinstance(st, RegionFor):
            sub_k, sub_red = _region_stats_info(st.body)
            if matmul_k is None:
                matmul_k = sub_k
            has_reduce = has_reduce or sub_red
    return matmul_k, has_reduce


def _copy_bytes(dst: memoryview, src: memoryview) -> None:
    dst[:] = src.cast("B") if src.format != "B" else src


class CompiledMetalRegion:
    """One compiled Metal kernel for a single-output `Region`."""

    def __init__(
        self,
        region,
        spec: MetalKernelSpec,
        pipeline: Any,
        module: Any,
        backend: Any,
    ) -> None:
        self.region = region
        self.spec = spec
        self.pipeline = pipeline
        self.module = module
        self.backend = backend
        self.sym_params = region.sym_params
        self._outputs = region.buffers[: region.n_outputs]
        self._inputs = region.buffers[region.n_outputs :]
        self._out_shapes = [buf.shape for buf in self._outputs]
        first = self._outputs[0]
        self.out_shape = first.shape
        self.out_dtype = first.dtype
        self.qmatmul = region.name == "qmatmul"
        self.host_to_metal_copies = 0
        self.staging_copies = 0
        matmul_k, has_reduce = _region_stats_info(region.body)
        if region.name == "write":
            self.write: Any = True
            self.matmul: Any = None
            self.reduce: Any = None
        elif region.name == "reduction":
            self.write = None
            self.matmul = None
            self.reduce = True
        else:
            self.write = None
            self.matmul = SimpleNamespace(k=matmul_k) if matmul_k is not None else None
            self.reduce = True if has_reduce and self.matmul is None else None

    def _check_inputs(self, buffers) -> None:
        if len(buffers) != len(self._inputs):
            raise RuntimeError(
                f"region expects {len(self._inputs)} input buffers, got {len(buffers)}"
            )

    def _binding(self, buf: Buffer, promoted: list[Buffer]) -> tuple[Any, int]:
        if buf.nbytes == 0:
            return self.backend._dummy_owner(), 0
        if buf._metal_backed:
            if buf._metal_owner is None:
                return self.backend._dummy_owner(), 0
            return buf._metal_owner, buf.byte_offset
        metal_buf = self.backend.acquire_buffer(buf.nbytes, buf.dtype)
        _copy_bytes(memoryview(metal_buf.data), memoryview(buf.data))
        self.host_to_metal_copies += 1
        promoted.append(metal_buf)
        return metal_buf._metal_owner, metal_buf.byte_offset

    def _runtime_env(self, sym_env):
        if not self.sym_params:
            return {}, ()
        vals = validate_env(self.sym_params, sym_env)
        env = {var.name: val for var, val in zip(self.sym_params, vals)}
        return env, vals

    def _out_numels(self, env: dict[str, int]) -> list[int]:
        out = []
        for shape in self._out_shapes:
            resolved = resolve_shape(shape, env)
            numel = 1
            for dim in resolved:
                numel *= dim
            out.append(numel)
        return out

    def _launch(
        self, output_buffers: list[Buffer], input_buffers, sym_values=()
    ) -> None:
        if self.spec.empty:
            return
        promoted: list[Buffer] = []
        owners: list[Any] = []
        offsets: list[int] = []
        for out in output_buffers:
            owner, offset = self._binding(out, promoted)
            owners.append(owner)
            offsets.append(offset)
        for buf in input_buffers:
            owner, offset = self._binding(buf, promoted)
            owners.append(owner)
            offsets.append(offset)
        args: list[Any] = [
            self.pipeline,
            owners,
            offsets,
            self.spec.groups,
            self.spec.threads_per_threadgroup,
            self.spec.label,
        ]
        if self.spec.symbolic:
            args.append([int(v) for v in sym_values])
        self.module.run_pipeline(*args)
        self.backend.cmd_buffer_commits += 1
        for buf in promoted:
            self.backend.release_buffer(buf)

    def run(self, buffers, sym_env=None):
        self._check_inputs(buffers)
        env, vals = self._runtime_env(sym_env)
        outputs = [
            self.backend.alloc_buffer(numel * buf.dtype.itemsize, buf.dtype)
            for buf, numel in zip(self._outputs, self._out_numels(env))
        ]
        self._launch(outputs, buffers, vals)
        return outputs[0] if len(outputs) == 1 else outputs

    def run_into(self, out_buffer, buffers, sym_env=None):
        """Write a single-output region into one slot buffer."""
        if len(self._outputs) != 1:
            raise UnsupportedKernel("multi-output region cannot run_into one slot")
        self._check_inputs(buffers)
        env, vals = self._runtime_env(sym_env)
        numel = self._out_numels(env)[0]
        expected = numel * self._outputs[0].dtype.itemsize
        if out_buffer.nbytes < expected:
            raise RuntimeError(
                f"region output slot is {out_buffer.nbytes} bytes, needs {expected}"
            )
        if out_buffer.dtype is not self.out_dtype:
            raise RuntimeError(
                f"region output slot dtype {out_buffer.dtype} != {self.out_dtype}"
            )
        if out_buffer._metal_backed:
            self._launch([out_buffer], buffers, vals)
            return out_buffer
        temp = self.backend.alloc_buffer(expected, self.out_dtype)
        self._launch([temp], buffers, vals)
        out_buffer.data[:] = temp.data[:]
        self.staging_copies += 1
        return out_buffer


class MetalProgram:
    """Opaque Metal runner for generic `Program` slots (Step 1b replay)."""

    def __init__(self, backend, calls, slots, input_slots) -> None:
        self.backend = backend
        self.calls = tuple(calls)
        self.slots = slots
        self.input_slots = dict(input_slots)
        self.state_slots = frozenset(getattr(slots, "state_slots", ()))
        self._workspace: dict[int, Buffer] | None = None
        self._promoted: dict[int, tuple[Any, Buffer]] = {}
        self._last_bindings: dict[int, Buffer] = {}
        self.replay_allocs = 0
        self.staging_copies = 0

    @property
    def backend_name(self) -> str:
        return str(getattr(self.backend, "name", "metal"))

    @property
    def cmd_buffer_commits(self) -> int:
        return int(self.backend.cmd_buffer_commits)

    def _ensure_workspace(self) -> dict[int, Buffer]:
        if self._workspace is not None:
            return self._workspace
        dtypes_by_slot: dict[int, Any] = {}
        for call in self.calls:
            dtypes_by_slot[call.out_slot] = call.out_dtype
            for slot, dtype in zip(call.in_slots, call.in_dtypes):
                dtypes_by_slot.setdefault(slot, dtype)
        workspace = {}
        for index, spec in enumerate(self.slots.slots):
            if index in self.state_slots:
                continue
            dtype = dtypes_by_slot.get(index, dtypes.float32)
            workspace[index] = self.backend.alloc_buffer(spec.nbytes, dtype)
            self.replay_allocs += 1
        self._workspace = workspace
        return workspace

    def _promoted_binding(self, slot: int, buf: Buffer) -> Buffer:
        if buf._metal_backed:
            return buf
        cached = self._promoted.get(slot)
        if cached is not None and cached[0] is buf and cached[1].nbytes == buf.nbytes:
            return cached[1]
        promoted = self.backend.alloc_buffer(buf.nbytes, buf.dtype)
        self.replay_allocs += 1
        if buf.nbytes:
            promoted.data[:] = memoryview(buf.data).cast("B")
        self._promoted[slot] = (buf, promoted)
        return promoted

    def replay(self, bindings, sym_env=None) -> None:
        workspace = self._ensure_workspace()
        resolved: dict[int, Buffer] = {}
        for slot, buf in bindings.items():
            if slot in self.state_slots:
                if not buf._metal_backed:
                    raise ValueError(
                        f"state slot {slot} must be Metal-backed for Metal execution"
                    )
                resolved[slot] = buf
            else:
                resolved[slot] = self._promoted_binding(slot, buf)
        specs = []
        dirty: set[int] = set()
        read: set[int] = set()
        for call in self.calls:
            in_bufs = []
            for slot in call.in_slots:
                if slot in resolved:
                    in_bufs.append(resolved[slot])
                elif slot in workspace:
                    in_bufs.append(workspace[slot])
                else:
                    raise RuntimeError(f"unbound program input slot {slot}")
            if call.out_slot in self.state_slots:
                out_buf = resolved.get(call.out_slot)
                if out_buf is None:
                    raise RuntimeError(
                        f"state output slot {call.out_slot} has no binding"
                    )
            else:
                out_buf = workspace[call.out_slot]
            barrier = bool(
                (set(call.in_slots) & dirty)
                or (call.out_slot in dirty)
                or (call.out_slot in read)
            )
            artifact = call.artifact
            promoted: list[Any] = []
            owners: list[Any] = []
            offsets: list[int] = []
            owner, offset = artifact._binding(out_buf, promoted)
            owners.append(owner)
            offsets.append(offset)
            for buf in in_bufs:
                owner, offset = artifact._binding(buf, promoted)
                owners.append(owner)
                offsets.append(offset)
            _env, sym_values = artifact._runtime_env(sym_env)
            specs.append(
                (
                    artifact.pipeline,
                    owners,
                    offsets,
                    artifact.spec.groups,
                    artifact.spec.threads_per_threadgroup,
                    artifact.spec.label,
                    barrier,
                    [int(v) for v in sym_values],
                )
            )
            dirty.add(call.out_slot)
            read.update(call.in_slots)
        self.backend._ensure_runtime().run_sequence(specs)
        self.backend.cmd_buffer_commits += 1
        self._last_bindings = resolved

    def value(self, slot: int, dtype: Any) -> Buffer:
        if self._workspace is None:
            raise RuntimeError("program has not been replayed yet")
        if slot in self._last_bindings:
            buf = self._last_bindings[slot]
        elif slot in self._workspace:
            buf = self._workspace[slot]
        else:
            raise RuntimeError(f"program has no workspace slot {slot}")
        if buf.nbytes == 0:
            return Buffer._from_metal_owner(None, 0, dtype)
        if buf.nbytes % dtype.itemsize:
            raise RuntimeError("workspace slot size is not a multiple of dtype size")
        if buf._metal_backed:
            return Buffer._from_metal_owner(
                buf._metal_owner, buf.nbytes, dtype, buf.byte_offset
            )
        return Buffer.wrap(buf.data, dtype)
