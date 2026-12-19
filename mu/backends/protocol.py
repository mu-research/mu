"""Backend protocol: the surface the executor and compile session need.

A backend lowers and plans `Region` programs and constructs compiled region
runners. `backends/c/` is the only implementation today; a second accelerator
implements this protocol without touching the executor.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Backend(Protocol):
    def bundle_and_load(self, sources: list[str]) -> tuple[Any, list[str]]: ...

    def build_region(self, region, lib, func="kernel", allocator=None) -> Any: ...

    def compile_region(self, region, allocator=None): ...

    def plan_region(self, region): ...
