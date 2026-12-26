"""Persistent-state slice writes and pinned slot planning."""

from __future__ import annotations

import pytest

from mu import Tensor
from mu.backends.metal import MetalBackend
from mu.device.metal import has_metal
from mu.dtype import dtypes
from mu.executor import Executor
from mu.scheduler import Scheduler
from mu.storage import Buffer
from mu.stitch import Stitch
from mu.tensor import inference_mode

METAL = has_metal()


def _flat_values(handle):
    buf = handle.buffer if hasattr(handle, "buffer") else handle
    if isinstance(buf, Buffer):
        return buf.to_list()
    return list(buf.data)


def _state_write_graph(backend):
    state = Tensor.zeros((1, 1, 8, 2), dtype=dtypes.float32, backend=backend)
    src = Tensor([[[[1.0, 2.0]]]], dtype=dtypes.float32)
    with inference_mode():
        written = state.slice_write(src, 2, 1)
        active = written.narrow(2, 0, 3)
        root = active.sum()
    return state, src, root


@pytest.mark.parametrize("backend", ["c", "metal"])
def test_slice_write_pinned_state_and_capture_rollback(backend):
    if backend == "metal" and not METAL:
        pytest.skip("Metal device/runtime unavailable")
    state, src, root = _state_write_graph(backend)
    original = list(state.buffer.to_list())
    stitch = Stitch(root.node)
    groups = Scheduler(stitch, backend=backend).schedule()
    if backend == "metal":
        be = MetalBackend()
        ex = Executor(stitch, backend=be, allow_f32_reduction_accum=True)
    else:
        ex = Executor(stitch, backend="c")
    program = ex.capture(groups)
    # Capture must not mutate persistent state.
    assert list(state.buffer.to_list()) == original
    assert len(program.plan.state_slots) == 1
    state_slot = next(iter(program.plan.state_slots))
    assert program.plan.assignment[state.node] == state_slot
    bindings = {
        slot: node.value
        for node, slot in program.input_slots.items()
        if isinstance(node.value, Buffer)
    }
    bindings[program.input_slots[src.node]] = src.buffer
    program.replay(bindings)
    got = program.value(root.node)
    assert got.to_list() == pytest.approx([3.0])
    # Only the src slice changed; other state bytes stayed zero.
    values = state.buffer.to_list()
    assert values[:2] == [0.0, 0.0]
    assert values[2:4] == [1.0, 2.0]
    assert values[4:6] == [0.0, 0.0]
    allocs = program.replay_allocs
    for _ in range(3):
        program.replay(bindings)
    assert program.replay_allocs == allocs
    if backend == "metal":
        assert program.runner.staging_copies == 0
        before = program.runner.cmd_buffer_commits
        program.replay(bindings)
        assert program.runner.cmd_buffer_commits - before == 1


def test_slice_write_updates_in_place_eager_and_interpreter():
    for mode in ("executor", "interp"):
        state, _src, root = _state_write_graph("c")
        stitch = Stitch(root.node)
        if mode == "interp":
            out = Executor(stitch).run()
            assert out.buffer.to_list() == pytest.approx([3.0])
        else:
            groups = Scheduler(stitch, backend="c").schedule()
            ex = Executor(stitch, backend="c")
            out = ex.run_candidates(groups, backend="c")
            assert _flat_values(out) == pytest.approx([3.0])
        values = state.buffer.to_list()
        assert values[2:4] == [1.0, 2.0]
        assert values[:2] == [0.0, 0.0]


def test_slice_write_validation_and_backend_mismatch():
    state = Tensor.zeros((1, 1, 4, 2), dtype=dtypes.float32, backend="c")
    src = Tensor([[[[1.0, 2.0]]]], requires_grad=True)
    with pytest.raises(RuntimeError, match="requires_grad"):
        state.slice_write(src, 2, 0)
    bad = Tensor.zeros((1, 1, 4, 2), dtype=dtypes.float32, backend="c")
    with pytest.raises(ValueError, match="exceeds|bounds"):
        bad.slice_write(Tensor.zeros((1, 1, 2, 2)), 2, 3)
    # State backend must match execution backend.
    if METAL:
        metal_state = Tensor.zeros((1, 1, 4, 2), dtype=dtypes.float32, backend="metal")
        src_cpu = Tensor([[[[1.0, 2.0]]]], dtype=dtypes.float32)
        with inference_mode():
            root = metal_state.slice_write(src_cpu, 2, 0).sum()
        stitch = Stitch(root.node)
        groups = Scheduler(stitch, backend="c").schedule()
        with pytest.raises(ValueError, match="backend"):
            Executor(stitch, backend="c").run_candidates(groups, backend="c")
