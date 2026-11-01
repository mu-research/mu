"""C backend: `CBackend`, the CPU implementation of the backend protocol.

Implementation modules: `render` (C rendering), `lower` (IR -> C), `runtime`
(compile/load/allocate/launch), `tune` (matmul tiles/threads), `plan` (lower
without compiling, for bundling), and `backend` (`CBackend`).
"""

from .backend import CBackend

__all__ = ["CBackend"]
