"""Captured execution program: ordered region calls over planned slots.

Built by `Executor.capture` from one compiled run. Replaying it re-binds the
external input slots, runs the same artifacts with `run_into` into a reusable
workspace, and leaves terminal values readable by slot. No planning, no
allocation after the first replay.

Scope: graphs whose every compute group compiles (no interpreter fallback).
View materialization is recorded as a copy region call. Multi-output regions
are still refused at capture time with `UnsupportedKernel`; callers use the
normal path.
"""

from dataclasses import dataclass

from mu.stitch import Op


@dataclass(frozen=True)
class Call:
    """One compiled region launch: artifact plus slot bindings."""

    artifact: object
    out_slot: int
    in_slots: tuple[int, ...]
    out_dtype: object
    in_dtypes: tuple


class Program:
    """A replayable sequence of compiled calls over a `SlotPlan`."""

    __slots__ = (
        "calls",
        "plan",
        "input_slots",
        "output_slots",
        "key",
        "runner",
    )

    def __init__(self, calls, plan, stitch, runner=None):
        self.calls = tuple(calls)
        self.plan = plan
        self.input_slots = {
            node: plan.slot_of(node) for node in plan.assignment if node.op is Op.INPUT
        }
        self.output_slots = {node: plan.slot_of(node) for node in stitch.roots}
        self.key = (
            plan.key,
            tuple(
                (call.out_slot, call.in_slots, call.out_dtype) for call in self.calls
            ),
        )
        self.runner = runner

    def replay(self, bindings):
        """Run the program; `bindings` maps external slot -> Buffer."""
        missing = set(self.input_slots.values()) - set(bindings)
        if missing:
            raise ValueError(
                f"program is missing input bindings for slots {sorted(missing)}"
            )
        if self.runner is None:
            raise RuntimeError("program has no backend runner")
        self.runner.replay(bindings)
        return self

    def value(self, node):
        """Buffer holding `node`'s value after a replay (views resolve)."""
        if self.runner is None:
            raise RuntimeError("program has no backend runner")
        slot = self.plan.slot_of(node)
        return self.runner.value(slot, node.dtype)


__all__ = ["Call", "Program"]
