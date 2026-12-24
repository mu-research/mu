"""Backend registry: named backends selected through one resolver."""

from mu.backends.protocol import Backend

_BACKENDS: dict[str, Backend] = {}


def get_backend(name: str) -> Backend:
    """Resolve a backend name (`"c"` or `"metal"`) to its singleton."""
    if not isinstance(name, str):
        raise TypeError(f"backend name must be a string, got {type(name).__name__}")
    cached = _BACKENDS.get(name)
    if cached is not None:
        return cached
    if name == "c":
        from mu.backends.c import CBackend

        backend: Backend = CBackend()
    elif name == "metal":
        from mu.backends.metal import MetalBackend

        backend = MetalBackend()
    else:
        raise ValueError(f"unknown backend {name!r}")
    _BACKENDS[name] = backend
    return backend


def default_backend() -> Backend:
    """The default CPU C backend."""
    return get_backend("c")


__all__ = ["Backend", "default_backend", "get_backend"]
