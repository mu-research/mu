"""`Backend` protocol implementation: delegates to C backend modules.

Calls go through the module objects (not `from .runtime import f`) so that
diagnostic monkeypatching — e.g. `bench/cold_breakdown.py` timing
`runtime.compile_region` — still reaches the implementation.
"""

from mu.dtype import dtypes
from mu.storage import Buffer

from . import runtime


class CBackend:
    """`backends.protocol.Backend` implemented over the C backend modules."""

    name = "c"
    supports_float64_accum = True

    @property
    def compile_count(self) -> int:
        return runtime.compile_count()

    def alloc_buffer(self, nbytes: int, dtype=None) -> Buffer:
        dtype = dtype or dtypes.float32
        if nbytes < 0:
            raise ValueError(f"cannot allocate {nbytes} bytes")
        return Buffer.wrap(bytearray(nbytes), dtype)

    def supports_region_desc(self, desc) -> tuple[bool, str]:
        name = type(desc).__name__
        if name in ("AttentionRegion", "LayerNormRegion"):
            return True, ""
        return False, f"unsupported region descriptor {name}"

    def supports_backward_region_desc(self, desc) -> tuple[bool, str]:
        if type(desc).__name__ == "AttentionRegion":
            return True, ""
        return False, f"unsupported backward region descriptor {type(desc).__name__}"

    def supports_region(self, region) -> tuple[bool, str]:
        return True, ""

    def bundle_and_load(self, sources):
        return runtime.bundle_and_load(sources)

    def build_region(self, region, lib, func="kernel", allocator=None):
        return runtime.CompiledRegion(region, lib, func=func, allocator=allocator)

    def compile_region(self, region, allocator=None):
        return runtime.compile_region(region, allocator=allocator)

    def compile_batch(self, items: list[tuple[object, object]]):
        planned = []
        by_source: dict[str, int] = {}
        sources: list[str] = []
        for key, region in items:
            planned_region, source = self.plan_region(region)
            if source not in by_source:
                by_source[source] = len(sources)
                sources.append(source)
            planned.append((key, planned_region, source))
        if not planned:
            return {}
        lib, funcs = self.bundle_and_load(sources)
        out = {}
        for key, region, source in planned:
            func = funcs[by_source[source]]
            out[key] = self.build_region(region, lib, func=func)
        return out

    def create_program(self, calls, slots, input_slots):
        return runtime.CProgramRunner(calls, slots)

    def plan_region(self, region):
        return runtime.plan_region(region)

    def sync(self) -> None:
        return None
