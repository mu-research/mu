"""Reduction capture/replay and symbolic execution through the region path."""

import pytest

from mu.dim import Var
from mu.executor.interpreter import Executor
from mu.region_groups import build_region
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


def test_unified_reduction_accepts_symbolic_shape():
    from mu.backends import get_backend

    b = Tensor([1.0])
    bv = Var("B", lo=1, hi=8)
    node = b.expand(bv).sum().node
    region = build_region([node], node, lambda n: ("buf", b.buffer, (bv,), (0,), 0))
    assert region.sym_params == (bv,)
    cc = get_backend("c").compile_region(region)
    out = cc.run([b.buffer], sym_env={"B": 3})
    assert out.to_list() == pytest.approx([3.0])
