"""`Backend` protocol implementation: delegates to the sibling modules.

Calls go through the module objects (not `from .runtime import f`) so that
diagnostic monkeypatching — e.g. `bench/cold_breakdown.py` timing
`runtime.compile_region` — still reaches the implementation.
"""

from . import runtime


class CBackend:
    """`backends.protocol.Backend` implemented over the C backend modules."""

    def bundle_and_load(self, sources):
        return runtime.bundle_and_load(sources)

    def build_region(self, region, lib, func="kernel", allocator=None):
        return runtime.CompiledRegion(region, lib, func=func, allocator=allocator)

    def compile_region(self, region, allocator=None):
        return runtime.compile_region(region, allocator=allocator)

    def plan_region(self, region):
        return runtime.plan_region(region)
