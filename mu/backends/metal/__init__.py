"""Metal backend implementation of `mu.backends.protocol.Backend` (Step 1a)."""

from __future__ import annotations

import os
import sys
from typing import Any

from mu.dtype import dtypes
from mu.region_ir import Region, UnsupportedKernel
from mu.storage import Buffer

from .lower import lower_region
from .lower import supports_region as _lower_supports_region
from .lower import uses_bfloat16
from .runtime import CompiledMetalRegion, MetalProgram

__all__ = ["MetalBackend"]

_IS_DARWIN: bool = sys.platform == "darwin"

_BFLOAT_PROBE_SOURCE = (
    "#include <metal_stdlib>\n"
    "using namespace metal;\n"
    "kernel void mu_bfloat_probe(device bfloat *a [[buffer(0)]]) { "
    "a[0] = bfloat(0.0f); }\n"
)


class MetalBackend:
    name = "metal"
    supports_float64_accum = False

    def __init__(self, pool_cap: int | None = None) -> None:
        self.cmd_buffer_commits = 0
        self.compile_count = 0
        self.pool_bytes = 0
        self._pool: dict[tuple[int, Any], list[Buffer]] = {}
        self._configured_pool_cap = pool_cap
        self._module: Any = None
        self._limits: dict[str, Any] | None = None
        self._pipelines: dict[tuple[str, str], Any] = {}
        self._dummy: Any = None
        self._supports_bfloat16: bool | None = None

    def _ensure_runtime(self) -> Any:
        if self._module is not None:
            return self._module
        if not _IS_DARWIN:
            self._supports_bfloat16 = False
            raise UnsupportedKernel("Metal backend is only available on macOS")
        from mu.device.metal import metal_compiler

        try:
            module = metal_compiler().load()
        except Exception as exc:  # noqa: BLE001 - report as unavailable/uncompiled
            self._supports_bfloat16 = False
            raise UnsupportedKernel(f"Metal runtime unavailable: {exc}") from exc
        try:
            available = bool(module.available())
        except Exception as exc:  # noqa: BLE001
            self._supports_bfloat16 = False
            raise UnsupportedKernel(f"Metal device probe failed: {exc}") from exc
        if not available:
            self._supports_bfloat16 = False
            raise UnsupportedKernel("no Metal device available")
        self._module = module
        info = dict(module.device_info())
        width, height, depth = info.get("max_threads_per_threadgroup", (1, 1, 1))
        self._limits = {
            "device_name": info.get("name", ""),
            "recommended_max_working_set_size": int(
                info.get("recommended_max_working_set_size", 0)
            ),
            "max_threadgroup_memory_length": int(
                info.get("max_threadgroup_memory_length", 0)
            ),
            "max_threads_per_threadgroup": (int(width), int(height), int(depth)),
            "has_unified_memory": bool(info.get("has_unified_memory", False)),
        }
        if self._supports_bfloat16 is None:
            try:
                module.compile_pipeline(_BFLOAT_PROBE_SOURCE, "mu_bfloat_probe")
                self._supports_bfloat16 = True
            except Exception:  # noqa: BLE001 - probe reports capability
                self._supports_bfloat16 = False
        return module

    @property
    def supports_bfloat16(self) -> bool:
        if self._supports_bfloat16 is None:
            try:
                self._ensure_runtime()
            except UnsupportedKernel:
                self._supports_bfloat16 = False
        return bool(self._supports_bfloat16)

    def _device_limits(self) -> dict[str, Any]:
        self._ensure_runtime()
        assert self._limits is not None
        return self._limits

    def supports_region_desc(self, desc: Any) -> tuple[bool, str]:
        kind = type(desc).__name__
        if kind not in ("AttentionRegion", "LayerNormRegion"):
            return False, f"unsupported region descriptor {kind}"
        if getattr(desc, "dtype", None) != "float32":
            return False, f"Metal supports float32 only, got {desc.dtype}"
        if getattr(desc, "acc_dtype", None) != "float32":
            return (
                False,
                f"Metal supports float32 accumulation only, got {desc.acc_dtype}",
            )
        if kind == "AttentionRegion":
            if getattr(desc, "stat_dtype", None) != "float32":
                return (
                    False,
                    f"Metal Attention requires float32 stats, got {desc.stat_dtype}",
                )
            mask = getattr(desc, "mask", None)
            if getattr(mask, "kind", None) not in ("none", "additive", "causal"):
                return False, "unsupported Metal Attention mask"
        try:
            self._ensure_runtime()
        except UnsupportedKernel as exc:
            return False, str(exc)
        return True, ""

    def supports_backward_region_desc(self, desc: Any) -> tuple[bool, str]:
        if type(desc).__name__ != "AttentionRegion":
            return (
                False,
                f"unsupported backward region descriptor {type(desc).__name__}",
            )
        if getattr(desc, "dtype", None) != "float32":
            return False, f"Metal supports float32 only, got {desc.dtype}"
        if getattr(desc, "acc_dtype", None) != "float32":
            return (
                False,
                f"Metal supports float32 accumulation only, got {desc.acc_dtype}",
            )
        if getattr(desc, "stat_dtype", None) != "float32":
            return (
                False,
                f"Metal Attention requires float32 stats, got {desc.stat_dtype}",
            )
        try:
            self._ensure_runtime()
        except UnsupportedKernel as exc:
            return False, str(exc)
        return True, ""

    def supports_region(self, region: Region) -> tuple[bool, str]:
        if uses_bfloat16(region) and not self.supports_bfloat16:
            return False, "bfloat16_unsupported"
        try:
            limits = self._device_limits()
        except UnsupportedKernel as exc:
            return False, str(exc)
        return _lower_supports_region(region, limits)

    def _get_pipeline(self, spec) -> Any:
        key = (spec.source, spec.function)
        cached = self._pipelines.get(key)
        if cached is not None:
            return cached
        module = self._ensure_runtime()
        pipeline = module.compile_pipeline(spec.source, spec.function)
        self.compile_count += 1
        self._pipelines[key] = pipeline
        return pipeline

    def compile_region(self, region: Region, allocator=None) -> CompiledMetalRegion:
        ok, reason = self.supports_region(region)
        if not ok:
            raise UnsupportedKernel(reason)
        module = self._ensure_runtime()
        spec = lower_region(region, self._device_limits())
        pipeline = self._get_pipeline(spec)
        return CompiledMetalRegion(region, spec, pipeline, module, self)

    def plan_region(self, region: Region):
        ok, reason = self.supports_region(region)
        if not ok:
            raise UnsupportedKernel(reason)
        spec = lower_region(region, self._device_limits())
        return region, spec.source

    def compile_batch(self, items: list[tuple[Any, Region]]):
        return {key: self.compile_region(region) for key, region in items}

    def alloc_buffer(self, nbytes: int, dtype=None) -> Buffer:
        dtype = dtype or dtypes.float32
        if dtype is dtypes.bfloat16 and not self.supports_bfloat16:
            raise UnsupportedKernel("bfloat16_unsupported")
        if nbytes < 0:
            raise ValueError(f"cannot allocate {nbytes} bytes")
        if nbytes % dtype.itemsize:
            raise ValueError(
                f"{nbytes} bytes do not fill {dtype} items of {dtype.itemsize} bytes"
            )
        if nbytes == 0:
            return Buffer._from_metal_owner(None, 0, dtype)
        module = self._ensure_runtime()
        owner = module.allocate(nbytes)
        return Buffer._from_metal_owner(owner, nbytes, dtype)

    def acquire_buffer(self, nbytes: int, dtype=None) -> Buffer:
        dtype = dtype or dtypes.float32
        key = (nbytes, dtype)
        bucket = self._pool.get(key)
        if bucket:
            buf = bucket.pop()
            self.pool_bytes -= buf.nbytes
            return buf
        return self.alloc_buffer(nbytes, dtype)

    def release_buffer(self, buf: Buffer) -> None:
        if not getattr(buf, "_metal_backed", False) or buf._metal_owner is None:
            return
        if buf.nbytes == 0:
            return
        if self.pool_bytes + buf.nbytes > self.pool_limit_bytes:
            return
        key = (buf.nbytes, buf.dtype)
        self._pool.setdefault(key, []).append(buf)
        self.pool_bytes += buf.nbytes

    def _dummy_owner(self):
        if self._dummy is None:
            self._dummy = self._ensure_runtime().allocate(4)
        return self._dummy

    @property
    def pool_limit_bytes(self) -> int:
        limits = self._device_limits()
        configured = self._configured_pool_cap
        if configured is None:
            env = os.environ.get("MU_METAL_POOL_CAP")
            configured = int(env) if env else 256 * 1024 * 1024
        recommended = int(limits["recommended_max_working_set_size"])
        return int(min(configured, 0.5 * recommended))

    def clear_cache(self) -> None:
        self._pool.clear()
        self.pool_bytes = 0

    def create_program(self, calls, slots, input_slots):
        self._ensure_runtime()
        return MetalProgram(self, calls, slots, input_slots)

    def sync(self) -> None:
        # Step 1a waits synchronously after every Metal dispatch.
        return None
