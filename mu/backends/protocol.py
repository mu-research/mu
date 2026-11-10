"""Backend protocol: the surface the executor and compile session need.

A backend lowers Kernel IR groups, plans them, and constructs compiled
runners. `backends/c/` is the only implementation today; a second
accelerator implements this protocol without touching the executor.
"""

from typing import Any, Protocol, runtime_checkable


class NeedsTuning(Exception):
    """A plan needs timed runs on real buffers (opt-in tuning only)."""


@runtime_checkable
class Backend(Protocol):
    def bundle_and_load(self, sources: list[str]) -> tuple[Any, list[str]]: ...

    def build_fused(self, kernel, lib, func="kernel", allocator=None) -> Any: ...

    def build_pad(self, kernel, lib, func="kernel", allocator=None) -> Any: ...

    def compile_copy(self, view): ...

    def compile_group(self, nodes, terminal, resolve_input, allocator=None): ...

    def compile_pad(self, nodes, terminal, resolve_input, allocator=None): ...

    def plan_group(self, nodes, terminal, resolve_input): ...

    def plan_pad(self, nodes, terminal, resolve_input): ...

    def bound_input_nodes(self, compute): ...
