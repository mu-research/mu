"""Backend protocol: the surface the executor and compile session need.

A backend lowers and plans `Region` programs and constructs compiled region
runners. `backends/c/` and `backends/metal/` implement this protocol; the
executor talks only to it.
"""

from typing import Any, Protocol, runtime_checkable


@runtime_checkable
class Backend(Protocol):
    name: str
    supports_float64_accum: bool

    def alloc_buffer(self, nbytes: int, dtype: Any = None) -> Any: ...

    def supports_region_desc(self, desc: Any) -> tuple[bool, str]: ...

    def supports_backward_region_desc(self, desc: Any) -> tuple[bool, str]: ...

    def supports_region(self, region: Any) -> tuple[bool, str]: ...

    def compile_region(self, region: Any, allocator: Any = None) -> Any: ...

    def compile_batch(self, items: list[tuple[Any, Any]]) -> dict[Any, Any]: ...

    def create_program(self, calls: Any, slots: Any, input_slots: Any) -> Any: ...

    def sync(self) -> None: ...
