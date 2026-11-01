"""Captured program: replay compiled calls over planned slots."""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.kernel_ir import UnsupportedKernel
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor import Tensor


def _capture(root):
    stitch = Stitch(root.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    return ex.capture(groups), ex, groups


def _normal(root):
    stitch = Stitch(root.node)
    return (
        Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c").data
    )


def test_replay_fused_plus_sum_matches_normal():
    a, b = Tensor([1.0, 2.0]), Tensor([3.0, 4.0])
    loss = (a + b * 2.0).sum()
    program, _, _ = _capture(loss)
    program.replay(
        {
            program.input_slots[a.node]: a.buffer,
            program.input_slots[b.node]: b.buffer,
        }
    )
    assert program.value(loss.node).to_list() == pytest.approx([17.0])
    assert program.value(loss.node).to_list() == pytest.approx(_normal(loss))


def test_replay_rebinds_new_buffers():
    a = Tensor([1.0, 2.0])
    loss = (a * 3.0).sum()
    program, _, _ = _capture(loss)
    program.replay({program.input_slots[a.node]: a.buffer})
    assert program.value(loss.node).to_list() == pytest.approx([9.0])

    other = Tensor([10.0, 20.0])
    program.replay({program.input_slots[a.node]: other.buffer})
    assert program.value(loss.node).to_list() == pytest.approx([90.0])


def test_replay_matmul_plus_sum_matches_normal():
    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    b = Tensor([[5.0, 6.0], [7.0, 8.0]])
    loss = a.matmul(b).sum()
    program, _, _ = _capture(loss)
    program.replay(
        {
            program.input_slots[a.node]: a.buffer,
            program.input_slots[b.node]: b.buffer,
        }
    )
    want = float(
        (np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([[5.0, 6.0], [7.0, 8.0]])).sum()
    )
    assert program.value(loss.node).to_list() == pytest.approx([want])


def test_replay_requires_all_input_bindings():
    a = Tensor([1.0, 2.0])
    loss = a.sum()
    program, _, _ = _capture(loss)
    with pytest.raises(ValueError, match="missing input bindings"):
        program.replay({})


def test_capture_rejects_interpreter_only_graph():
    a, b = Tensor([4, 6]), Tensor([2, 3])
    loss = (a / b).sum()  # integer division has no C lowering
    stitch = Stitch(loss.node)
    ex = Executor(stitch)
    with pytest.raises(UnsupportedKernel):
        ex.capture(Scheduler(stitch).schedule())


def test_capture_replays_view_materialization():
    base = Tensor(np.arange(24, dtype=np.float64).reshape(2, 3, 4).tolist())
    x = base.permute(0, 2, 1).reshape(2, 12)  # non-contiguous -> copy
    loss = x.sum()
    program, _, _ = _capture(loss)
    assert program.plan.slot_of(x.node) != program.plan.slot_of(base.node)

    program.replay({program.input_slots[base.node]: base.buffer})
    assert program.value(loss.node).to_list() == pytest.approx([276.0])

    other = Tensor((np.arange(24, dtype=np.float64).reshape(2, 3, 4) + 1).tolist())
    program.replay({program.input_slots[base.node]: other.buffer})
    assert program.value(loss.node).to_list() == pytest.approx([300.0])
