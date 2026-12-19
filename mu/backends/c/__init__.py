"""C backend: `CBackend`, the CPU implementation of the backend protocol.

Implementation modules: `render` (C type tables), `region` (Region IR -> C),
`runtime` (compile/load/allocate/launch/plan), and `backend` (`CBackend`).
"""

from .backend import CBackend

__all__ = ["CBackend"]
