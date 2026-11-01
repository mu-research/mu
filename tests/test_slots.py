"""Deterministic slot planning: inputs, terminals, liveness reuse, views."""

from mu.executor.slots import assign_slots
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor import Tensor


def plan_of(root, keep=frozenset()):
    stitch = Stitch(root.node)
    return stitch, Scheduler(stitch).schedule(), keep


def test_inputs_and_terminals_get_slots():
    a, b = Tensor.randn(4, 4), Tensor.randn(4, 4)
    loss = a.matmul(b).sum()
    stitch, groups, keep = plan_of(loss)
    plan = assign_slots(stitch, groups, keep)
    assert plan.slot_of(a.node) != plan.slot_of(b.node)
    assert plan.slot_of(loss.node) == plan.assignment[loss.node]
    assert plan.nbytes == sum(s.nbytes for s in plan.slots)


def test_deterministic_for_same_graph():
    a, b = Tensor.randn(4, 4), Tensor.randn(4, 4)
    loss = (a.matmul(b) * 2.0).sum()
    stitch = Stitch(loss.node)
    groups = Scheduler(stitch).schedule()
    first = assign_slots(stitch, groups)
    second = assign_slots(stitch, groups)
    assert first.key == second.key
    assert first.assignment == second.assignment
    assert [s.nbytes for s in first.slots] == [s.nbytes for s in second.slots]


def test_liveness_reuses_a_freed_slot():
    a, b, c, d = (Tensor.randn(4, 4) for _ in range(4))
    h = a.matmul(b)
    h2 = h.matmul(c)
    out = h2.matmul(d)
    loss = out.sum()
    stitch, groups, keep = plan_of(loss)
    plan = assign_slots(stitch, groups, keep)
    # 4 inputs + two ping-pong intermediates; the scalar loss reuses one.
    assert len(plan.slots) == 6
    assert plan.assignment[h.node] == plan.assignment[out.node]
    assert plan.assignment[h.node] != plan.assignment[h2.node]


def test_keep_retains_a_slot():
    a, b, c, d = (Tensor.randn(4, 4) for _ in range(4))
    h = a.matmul(b)
    h2 = h.matmul(c)
    out = h2.matmul(d)
    loss = out.sum()
    stitch, groups, keep = plan_of(loss, frozenset({h.node}))
    plan = assign_slots(stitch, groups, keep)
    assert len(plan.slots) == 7
    assert plan.assignment[h.node] != plan.assignment[out.node]
    assert h.node in plan.retained


def test_view_aliases_base_slot():
    a, b = Tensor.randn(4, 4), Tensor.randn(4, 4)
    y = a.matmul(b)
    view = y.permute(1, 0)
    loss = view.sum()
    stitch, groups, keep = plan_of(loss)
    plan = assign_slots(stitch, groups, keep)
    assert plan.slot_of(view.node) == plan.slot_of(y.node)


def test_structure_change_changes_key():
    a, b = Tensor.randn(4, 4), Tensor.randn(4, 4)
    small = a.matmul(b).sum()
    stitch_a = Stitch(small.node)
    plan_a = assign_slots(stitch_a, Scheduler(stitch_a).schedule())

    x, y = Tensor.randn(8, 4), Tensor.randn(4, 4)
    large = x.matmul(y).sum()
    stitch_b = Stitch(large.node)
    plan_b = assign_slots(stitch_b, Scheduler(stitch_b).schedule())
    assert plan_a.key != plan_b.key


def test_slot_sizes_cover_the_largest_occupant():
    a, b = Tensor.randn(4, 4), Tensor.randn(4, 4)
    loss = a.matmul(b).sum()
    stitch, groups, keep = plan_of(loss)
    plan = assign_slots(stitch, groups, keep)
    for node in (a.node, b.node):
        assert plan.slots[plan.slot_of(node)].nbytes >= 4 * 4 * 4
