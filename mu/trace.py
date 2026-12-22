"""Trace & interpretability primitives: taps, monitors, and interventions.

A `TraceContext` is active only inside `with trace(...):`. When no context is
active, `Tensor.tap(name)` performs one `ContextVar.get()` and returns the
tensor unchanged: no graph nodes, launches, or buffers are added.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from fnmatch import fnmatch
from typing import Any, Callable, Iterator

__all__ = ["TraceContext", "active_trace", "trace"]

_ACTIVE_TRACE: ContextVar[TraceContext | None] = ContextVar(
    "mu_active_trace", default=None
)

_Callable = Callable[[Any], Any]
_MonitorSpec = _Callable | tuple[str, _Callable]


def active_trace() -> TraceContext | None:
    """Return the active `TraceContext`, or None (the off fast path)."""
    return _ACTIVE_TRACE.get()


class TraceContext:
    """Collect buffered tap captures, derived monitors, and interventions.

    `capture` is a sequence of `fnmatch` patterns over tap names. `monitors`
    maps a monitor name to either a callable (pattern = monitor name) or a
    `(pattern, callable)` tuple; the derived metric is stored under
    `"<tap_name>.<monitor_name>"`. `interventions` maps patterns to callables
    applied to the tapped tensor before capture/monitoring.
    """

    def __init__(
        self,
        capture: str | list[str] | tuple[str, ...] = (),
        monitors: dict[str, _MonitorSpec] | None = None,
        interventions: dict[str, _Callable] | None = None,
    ):
        if isinstance(capture, str):
            capture = (capture,)
        capture_patterns = tuple(capture)
        for pattern in capture_patterns:
            if not isinstance(pattern, str) or not pattern:
                raise TypeError(
                    f"capture pattern must be a non-empty string, got {pattern!r}"
                )
        self.capture_patterns = capture_patterns

        normalized_monitors: dict[str, tuple[str, _Callable]] = {}
        for name, spec in (monitors or {}).items():
            if not isinstance(name, str) or not name:
                raise TypeError(
                    f"monitor name must be a non-empty string, got {name!r}"
                )
            if callable(spec):
                pattern, fn = name, spec
            elif (
                isinstance(spec, (tuple, list))
                and len(spec) == 2
                and isinstance(spec[0], str)
                and callable(spec[1])
            ):
                pattern, fn = spec[0], spec[1]
            else:
                raise TypeError(
                    f"monitor {name!r} must be a callable or (pattern, callable), got {spec!r}"
                )
            if not pattern:
                raise TypeError(f"monitor {name!r} needs a non-empty pattern")
            normalized_monitors[name] = (pattern, fn)
        self.monitors = normalized_monitors

        normalized_interventions: dict[str, _Callable] = {}
        for pattern, fn in (interventions or {}).items():
            if not isinstance(pattern, str) or not pattern:
                raise TypeError(
                    f"intervention pattern must be a non-empty string, got {pattern!r}"
                )
            if not callable(fn):
                raise TypeError(f"intervention for {pattern!r} must be callable")
            normalized_interventions[pattern] = fn
        self.interventions = normalized_interventions

        self.tapped_nodes: dict[str, Any] = {}
        self.monitor_nodes: dict[str, Any] = {}
        self.captured: dict[str, Any] = {}
        self.monitored: dict[str, Any] = {}
        self._seen_taps: set[str] = set()

    def _matches_capture(self, name: str) -> bool:
        return any(fnmatch(name, pattern) for pattern in self.capture_patterns)

    def on_tap(self, name: str, tensor: Any) -> Any:
        """Apply interventions, register capture/monitor nodes for `name`."""
        if name in self._seen_taps:
            raise ValueError(f"trace tap name {name!r} fired more than once")
        self._seen_taps.add(name)
        out = tensor
        for pattern, fn in self.interventions.items():
            if fnmatch(name, pattern):
                out = fn(out)
                if not hasattr(out, "node"):
                    raise TypeError(
                        f"intervention for {pattern!r} must return a Tensor, got {type(out).__name__}"
                    )
        if self._matches_capture(name):
            self.tapped_nodes[name] = out.node
        for monitor_name, (pattern, fn) in self.monitors.items():
            if fnmatch(name, pattern):
                metric = fn(out)
                if not hasattr(metric, "node"):
                    raise TypeError(
                        f"monitor {monitor_name!r} must return a Tensor, "
                        f"got {type(metric).__name__}"
                    )
                self.monitor_nodes[f"{name}.{monitor_name}"] = metric.node
        return out

    def keep_nodes(self) -> frozenset[Any]:
        """Nodes that must be retained in the plan for capture/monitor output."""
        return frozenset(self.tapped_nodes.values()) | frozenset(
            self.monitor_nodes.values()
        )

    def extra_roots(self) -> list[Any]:
        """Derived monitor roots that may not be ancestors of the main output."""
        return list(dict.fromkeys(self.monitor_nodes.values()))

    def record_values(self, values: dict[Any, Any], wrap: _Callable) -> None:
        """Record realized handles as fresh INPUT Tensors for caller inspection.

        `wrap` converts an executor `Handle` into a standalone `Tensor` (with
        the repository's View materialization rule); keeping that conversion
        outside this module preserves the leaf-layer dependency direction.
        """
        for name, node in self.tapped_nodes.items():
            handle = values.get(node)
            if handle is not None and getattr(handle, "buffer", None) is not None:
                self.captured[name] = wrap(handle)
        for name, node in self.monitor_nodes.items():
            handle = values.get(node)
            if handle is not None and getattr(handle, "buffer", None) is not None:
                self.monitored[name] = wrap(handle)


@contextmanager
def trace(
    capture: str | list[str] | tuple[str, ...] = (),
    monitors: dict[str, _MonitorSpec] | None = None,
    interventions: dict[str, _Callable] | None = None,
) -> Iterator[TraceContext]:
    """Activate a `TraceContext` for the enclosed graph build/realization."""
    ctx = TraceContext(capture=capture, monitors=monitors, interventions=interventions)
    token = _ACTIVE_TRACE.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_TRACE.reset(token)
