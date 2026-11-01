"""Backend registry: one default backend, chosen lazily.

The executor talks to this protocol, never to a concrete backend module.
Adding an accelerator means adding an implementation, not editing the
executor (`docs/notes/CODE_ORGANIZATION.md`, Debt 1).
"""

from mu.backends.protocol import Backend, NeedsTuning

_default_backend: Backend | None = None


def default_backend() -> Backend:
    """The process-wide backend (the C backend today)."""
    global _default_backend
    if _default_backend is None:
        from mu.backends.c import CBackend

        _default_backend = CBackend()
    return _default_backend


__all__ = ["Backend", "NeedsTuning", "default_backend"]
