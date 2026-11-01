from mu.tensor.tensor import Tensor
from mu.stitch.stitch import Stitch
from mu.scheduler.scheduler import Scheduler

import pytest


def test_multi_op_scheduler():
    a = 5
    b = Tensor([5, 6, 7, 8])
    c = Tensor([9, 10, 11, 12])
    d = Tensor([5, 10, 15, 20])
    e = 2

    f = a + b
    g = f * c
    h = g - d
    out = h / e

    stitch = Stitch(out.node)
    scheduler = Scheduler(stitch)
    candidates = scheduler.schedule()

    for candidate in candidates:
        print([node.op.value for node in candidate.nodes])


def test_views_never_form_groups():
    from mu.stitch.stitch import Op

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    out = (a.permute(1, 0) + 1.0).sum()
    groups = Scheduler(Stitch(out.node)).schedule()
    assert groups, "expected at least one group"
    for candidate in groups:
        assert all(
            n.op not in (Op.RESHAPE, Op.PERMUTE, Op.EXPAND, Op.NARROW)
            for n in candidate.nodes
        )


def test_view_of_computed_matches_interp():
    import numpy as np

    from mu.executor.executor import Executor

    rng = np.random.default_rng(0)
    xl = rng.standard_normal((4, 4)).tolist()
    out = (Tensor(xl).matmul(Tensor(xl)).permute(1, 0) + 1.0).sum()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    got_c = Executor(stitch).run_candidates(groups, backend="c")
    got_i = Executor(Stitch(out.node)).run()
    assert got_c.data == pytest.approx(got_i.data, rel=1e-4)


def test_multi_consumer_matmul_does_not_fuse():
    from mu.stitch.stitch import Op

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    w = Tensor([[1.0, 0.0], [0.0, 1.0]])
    mm = a.matmul(w)
    out = (mm + 1.0) + (mm * 3.0)
    groups = Scheduler(Stitch(out.node)).schedule()
    # The matmul output has two consumers, so it must not absorb either chain.
    assert any(all(n.op is Op.MATMUL for n in g.nodes) for g in groups), [
        n.op.name for g in groups for n in g.nodes
    ]


def test_matmul_epilogue_fuses_single_consumer_chain():
    from mu.stitch.stitch import Op

    a = Tensor([[1.0, 2.0], [3.0, 4.0]])
    w = Tensor([[1.0, 0.0], [0.0, 1.0]])
    b = Tensor([1.0, 2.0])
    out = (a.matmul(w) + b) * 2.0
    groups = Scheduler(Stitch(out.node)).schedule()
    assert len(groups) == 1
    ops = [n.op for n in groups[0].nodes]
    assert Op.MATMUL in ops and ops[-1] is Op.MUL


def test_keep_is_a_group_boundary():
    a = Tensor([1.0, 2.0])
    b = Tensor([3.0, 4.0])
    y = a + b
    z = y * 2.0
    out = z.sum()
    groups = Scheduler(Stitch(out.node)).schedule(keep={y.node})
    owner = {node: i for i, group in enumerate(groups) for node in group.nodes}
    assert y.node in owner and z.node in owner
    assert owner[y.node] != owner[z.node]
    assert y.node in groups[owner[y.node]].nodes
    assert z.node not in groups[owner[y.node]].nodes
