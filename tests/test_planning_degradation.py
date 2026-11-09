"""Planning degrades per group: an unmodelable node must not abandon the step.

`PAD` was the trigger that made `Planner._plan_values` raise, which dropped the
compiled session for the whole backward graph. These tests pin that compute
nodes are modeled by metadata and that a `PAD` group plans and compiles.
"""

from mu.executor.interpreter import CompileSession, Executor
from mu.executor.plan import Planner
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.autograd import _pad_grad
from mu.tensor.core import Tensor


def _pad_graph():
    src = Tensor([[[1.0, 2.0]]])
    pad = _pad_grad(src, 2, 0, (1, 1, 3))
    return pad, pad * 2.0


def test_planned_values_model_pad():
    pad, out = _pad_graph()
    stitch = Stitch(out.node)
    values = Planner(Executor(stitch))._plan_values(stitch.topo_sort())
    assert pad.node in values


def test_pad_and_fused_groups_plan_and_run_together():
    _pad, out = _pad_graph()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    assert len(groups) == 2
    ex = Executor(stitch)
    session = CompileSession()
    ex.plan_into(groups, frozenset(), None, session)
    assert len(session.plans) == 2
    session.compile()
    got = ex.run_candidates(groups, backend="c", session=session)
    ref = Executor(Stitch(out.node)).run()
    assert got.data == ref.data
    assert ex.stats["launches"] == ex.stats["c_launches"]
