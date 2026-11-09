"""Compile sessions: plan many groups, compile once into shared bundles."""

from typing import Any

from mu.backends import default_backend


class _PlannedBase:
    """Stand-in for a not-yet-computed buffer in session planning.

    Kernel IR and lowering only read a base's dtype plus the
    shape/strides/offset carried alongside, so planning can build sources
    identical to the execution path's without running anything. Never holds
    data; never reaches run().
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
    further compilation. Unplanned keys always fall back to the legacy
    per-group path at execution, so a session can never break a run.
    """

    def __init__(self, backend=None):
        self.plans = {}
        self.compiled = {}
        self.backend = backend or default_backend()

    def compile(self):
        """Compile all pending plans into shared bundles. Idempotent."""
        pending = [
            (key, kind, plan)
            for key, (kind, plan) in self.plans.items()
            if key not in self.compiled
        ]
        if not pending:
            return self
        by_source: dict = {}
        sources: list = []
        for _, _, plan in pending:
            if plan["source"] not in by_source:
                by_source[plan["source"]] = len(sources)
                sources.append(plan["source"])
        lib, funcs = self.backend.bundle_and_load(sources)
        for key, kind, plan in pending:
            func = funcs[by_source[plan["source"]]]
            cc: Any
            if kind == "matmul":
                cc = self.backend.build_matmul(
                    plan["kernel"],
                    lib,
                    plan["tiles"],
                    func=func,
                    in_dtypes=plan.get("in_dtypes"),
                )
                self.backend.cache_matmul(plan["cache_key"], cc)
            elif kind == "sum":
                cc = self.backend.build_sum(plan["kernel"], lib, func=func)
            elif kind == "kernel":
                cc = self.backend.build_fused(plan["kernel"], lib, func=func)
            elif kind == "pad":
                cc = self.backend.build_pad(plan["kernel"], lib, func=func)
            else:
                cc = self.backend.build_fused(plan["kernel"], lib, func=func)
            self.compiled[key] = cc
        return self
