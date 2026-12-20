"""Reduction capture/replay and symbolic rejection through the region path."""

import pytest

from mu.dim import Var
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
from mu.region_ir import UnsupportedKernel
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.core import Tensor


def test_capture_and_replay_a_reduction():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    t = (a * 2.0).sum(dim=1)
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    program = ex.capture(Scheduler(stitch).schedule())
    bindings = {slot: node.value for node, slot in program.input_slots.items()}
    program.replay(bindings)
    got = program.value(t.node)
    ref = Executor(Stitch(t.node)).run()
    assert got.to_list() == ref.data


def test_unified_reduction_rejects_symbolic_shape():
    b = Tensor([1.0]).expand(Var("B"))
    node = b.sum().node
    with pytest.raises(UnsupportedKernel, match="symbolic"):
        build_region([node], node, lambda n: ("buf", b.buffer, (Var("B"),), (1,), 0))
