"""`Backend` protocol implementation: delegates to the sibling modules.

Calls go through the module objects (not `from .runtime import f`) so that
diagnostic monkeypatching — e.g. `bench/cold_breakdown.py` timing
`runtime.compile_group` — still reaches the implementation.
"""

from . import plan, runtime


class CBackend:
    """`backends.protocol.Backend` implemented over the C backend modules."""

    def bundle_and_load(self, sources):
        return runtime.bundle_and_load(sources)

    def build_fused(self, kernel, lib, func="kernel", allocator=None):
        return runtime.CompiledKernel(kernel, lib, func=func, allocator=allocator)

    def compile_copy(self, view):
        return runtime.compile_copy(view)

    def compile_group(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_group(
            nodes, terminal, resolve_input, allocator=allocator
        )

    def compile_region(self, region, allocator=None):
        return runtime.compile_region(region, allocator=allocator)

    def plan_region(self, region):
        return runtime.plan_region(region)

    def plan_group(self, nodes, terminal, resolve_input):
        return plan.plan_group(nodes, terminal, resolve_input)

    def bound_input_nodes(self, compute):
        return runtime.bound_input_nodes(compute)
