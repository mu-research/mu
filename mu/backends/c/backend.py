"""`Backend` protocol implementation: delegates to the sibling modules.

Calls go through the module objects (not `from .runtime import f`) so that
diagnostic monkeypatching — e.g. `bench/cold_breakdown.py` timing
`runtime.compile_group` — still reaches the implementation.
"""

from . import plan, runtime, tune


class CBackend:
    """`backends.protocol.Backend` implemented over the C backend modules."""

    def bundle_and_load(self, sources):
        return runtime.bundle_and_load(sources)

    def build_fused(self, kernel, lib, func="kernel", allocator=None):
        return runtime.CompiledKernel(kernel, lib, func=func, allocator=allocator)

    def build_matmul(
        self, kernel, lib, tiles, func="kernel", allocator=None, in_dtypes=None
    ):
        return runtime.CompiledMatmul(
            kernel, lib, tiles, func=func, allocator=allocator, in_dtypes=in_dtypes
        )

    def build_sum(self, kernel, lib, func="kernel", allocator=None):
        return runtime.CompiledSum(kernel, lib, func=func, allocator=allocator)

    def build_pad(self, kernel, lib, func="kernel", allocator=None):
        return runtime.CompiledPad(kernel, lib, func=func, allocator=allocator)

    def cache_matmul(self, key, compiled):
        tune.cache_matmul(key, compiled)

    def compile_copy(self, view):
        return runtime.compile_copy(view)

    def compile_group(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_group(
            nodes, terminal, resolve_input, allocator=allocator
        )

    def compile_reduction(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_reduction(
            nodes, terminal, resolve_input, allocator=allocator
        )

    def compile_matmul_auto(self, nodes, terminal, resolve_input, allocator=None):
        return tune.compile_matmul_auto(
            nodes, terminal, resolve_input, allocator=allocator
        )

    def compile_sum(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_sum(nodes, terminal, resolve_input, allocator=allocator)

    def compile_max(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_max(nodes, terminal, resolve_input, allocator=allocator)

    def compile_pad(self, nodes, terminal, resolve_input, allocator=None):
        return runtime.compile_pad(nodes, terminal, resolve_input, allocator=allocator)

    def plan_group(self, nodes, terminal, resolve_input):
        return plan.plan_group(nodes, terminal, resolve_input)

    def plan_reduction(self, nodes, terminal, resolve_input):
        return plan.plan_reduction(nodes, terminal, resolve_input)

    def plan_matmul(self, nodes, terminal, resolve_input):
        return tune.plan_matmul(nodes, terminal, resolve_input)

    def plan_sum(self, nodes, terminal, resolve_input):
        return plan.plan_sum(nodes, terminal, resolve_input)

    def plan_max(self, nodes, terminal, resolve_input):
        return plan.plan_max(nodes, terminal, resolve_input)

    def plan_pad(self, nodes, terminal, resolve_input):
        return plan.plan_pad(nodes, terminal, resolve_input)

    def bound_input_nodes(self, compute):
        return runtime.bound_input_nodes(compute)
