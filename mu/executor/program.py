"""Captured execution program: ordered kernel calls over planned slots.

Built by `Executor.capture` from one compiled run. Replaying it re-binds the
external input slots, runs the same artifacts with `run_into` into a reusable
workspace, and leaves terminal values readable by slot. No planning, no
allocation after the first replay.

Scope: graphs whose every compute group compiles (no interpreter fallback).
Graphs that need view materialization are not captured yet; `Executor.capture`
raises `UnsupportedKernel` and callers use the normal path.
"""

from dataclasses import dataclass

from mu.stitch.stitch import Op
from mu.storage import Buffer


@dataclass(frozen=True)
class Call:
    """One compiled kernel launch: artifact plus slot bindings."""

    artifact: object
    out_slot: int
    in_slots: tuple[int, ...]
    out_dtype: object
    in_dtypes: tuple


class CopyCall:
    """Uniform call interface for a `CompiledCopy` (one input, `run_into`)."""

    __slots__ = ("compiled",)

    def __init__(self, compiled):
        self.compiled = compiled

    def run_into(self, out_buffer, ins):
        if len(ins) != 1:
            raise RuntimeError(f"copy expects 1 input buffer, got {len(ins)}")
        return self.compiled.run_into(out_buffer, ins[0])


class Program:
    """A replayable sequence of compiled calls over a `SlotPlan`."""

    __slots__ = ("calls", "plan", "input_slots", "output_slots", "key", "_workspace")

    def __init__(self, calls, plan, stitch):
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
        self._workspace = None

    def replay(self, bindings):
        """Run the program; `bindings` maps external slot -> Buffer."""
        missing = set(self.input_slots.values()) - set(bindings)
        if missing:
            raise ValueError(
                f"program is missing input bindings for slots {sorted(missing)}"
            )
        if self._workspace is None:
            self._workspace = {
                index: bytearray(spec.nbytes)
                for index, spec in enumerate(self.plan.slots)
            }
        workspace = self._workspace
        for call in self.calls:
            ins = []
            for slot, dtype in zip(call.in_slots, call.in_dtypes):
                bound = bindings.get(slot)
                ins.append(
                    bound if bound is not None else Buffer.wrap(workspace[slot], dtype)
                )
            out = Buffer.wrap(workspace[call.out_slot], call.out_dtype)
            call.artifact.run_into(out, ins)
        return self

    def value(self, node):
        """Buffer holding `node`'s value after a replay (views resolve)."""
        if self._workspace is None:
            raise RuntimeError("program has not been replayed yet")
        slot = self.plan.slot_of(node)
        return Buffer.wrap(self._workspace[slot], node.dtype)


__all__ = ["Call", "CopyCall", "Program"]
