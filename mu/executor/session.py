"""Compile sessions: plan many groups, compile once into shared bundles."""

from mu.backends import default_backend, get_backend


class _PlannedBase:
    """Stand-in for a not-yet-computed buffer in session planning.

    Region lowering only reads a base's dtype plus the shape/strides/offset
    carried alongside, so planning can build sources identical to the
    execution path's without running anything. Never holds data; never reaches
    run().
    """

    __slots__ = ("dtype",)

    def __init__(self, dtype):
        self.dtype = dtype


class CompileSession:
    """Plans collected across graphs, compiled once into shared libraries.

    A session accumulates kernel plans from many `run_candidates` calls
    (e.g. all grad graphs in `backward`, all updates in a training step)
    and compiles them into as few shared libraries as possible — one
    clang invocation and one dlopen per `compile()` instead of one per
    kernel or one per graph. Lifecycle is caller-owned: plan (via
    `Executor.plan_into`), `compile()`, then execute (via
    `run_candidates` with this session). Compiled artifacts persist on
    the session, so reusing one across steps serves warm steps with no
    further compilation. Unplanned keys fall back to direct region compilation
    at execution, so a session can never break a run.
    """

    def __init__(self, backend=None):
        self.plans = {}
        self.compiled = {}
        if backend is None:
            self.backend = default_backend()
        elif isinstance(backend, str):
            self.backend = (
                default_backend() if backend == "interp" else get_backend(backend)
            )
        else:
            self.backend = backend

    def compile(self):
        """Compile all pending plans through the backend batch hook. Idempotent."""
        pending = [
            (key, kind, plan)
            for key, (kind, plan) in self.plans.items()
            if key not in self.compiled
        ]
        if not pending:
            return self
        items = []
        for key, kind, plan in pending:
            if kind != "region":
                raise ValueError(f"unknown plan kind {kind!r}")
            items.append((key, plan["region"]))
        self.compiled.update(self.backend.compile_batch(items))
        return self
