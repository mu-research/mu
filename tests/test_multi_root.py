"""Multi-root graphs: one scheduling scope over several outputs.

`backward()` builds the union of forward + every parameter gradient as a
single DAG with one root per parameter (`docs/notes/DESIGN_REALIZATION.md` §3).
"""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def _two_roots(a):
    return (a * 2.0).sum(), (a + 1.0).sum()


def test_stitch_multi_root_covers_all_roots():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    r1, r2 = _two_roots(a)
    stitch = Stitch([r1.node, r2.node])
    topo = stitch.topo_sort()
    assert r1.node in topo and r2.node in topo
    assert len(topo) == len(set(topo))
    with pytest.raises(ValueError, match="use .roots"):
        stitch.root


def test_executor_multi_root_returns_dict_interp():
    a = leaf([[1.0, 2.0], [3.0, 4.0]])
    r1, r2 = _two_roots(a)
    values = Executor(Stitch([r1.node, r2.node])).run()
    assert set(values) == {r1.node, r2.node}
    base = np.array([[1.0, 2.0], [3.0, 4.0]])
    assert np.allclose(np.asarray(values[r1.node].data), (base * 2.0).sum())
    assert np.allclose(np.asarray(values[r2.node].data), (base + 1.0).sum())


def test_executor_multi_root_returns_dict_compiled():
    rng = np.random.default_rng(0)
    base = rng.standard_normal((3, 4))
    a = leaf(base.tolist())
    r1, r2 = _two_roots(a)
    stitch = Stitch([r1.node, r2.node])
    ex = Executor(stitch)
    values = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    assert set(values) == {r1.node, r2.node}
    assert ex.stats["c_launches"] > 0
    assert np.allclose(np.asarray(values[r1.node].data), (base * 2.0).sum())
    assert np.allclose(np.asarray(values[r2.node].data), (base + 1.0).sum())


def test_backward_uses_one_scheduling_scope(monkeypatch):
    calls = []
    orig = Scheduler.schedule

    def counted(self):
        calls.append(1)
        return orig(self)

    monkeypatch.setattr(Scheduler, "schedule", counted)
    x = leaf([[1.0, 2.0], [3.0, 4.0]])
    w = leaf([[0.5, -0.5], [1.0, 2.0]])
    b = leaf([0.1, 0.2])
    ((x.matmul(w) + b).sum()).backward(backend="c")
    assert len(calls) == 1
    assert x.grad is not None and w.grad is not None and b.grad is not None


def test_single_root_still_returns_handle():
    a = leaf([[1.0, 2.0]])
    stitch = Stitch((a * 2.0).sum().node)
    out = Executor(stitch).run()
    assert np.allclose(np.asarray(out.data), 6.0)


def test_backward_realizes_the_loss_as_a_byproduct():
    """The loss is a root of the same graph, so backward caches its value."""
    x = leaf([[1.0, 2.0], [3.0, 4.0]])
    w = leaf([[0.5], [1.0]])
    loss = (x.matmul(w)).sum()
    assert loss.buffer is None
    loss.backward(backend="c")
    assert loss.buffer is not None
    want = float((np.array([[1.0, 2.0], [3.0, 4.0]]) @ np.array([[0.5], [1.0]])).sum())
    assert loss.item() == pytest.approx(want)
    # A second backward after zero_grad recomputes the same gradient (no
    # stale state). Accumulation across calls is tested in test_autograd.
    w.zero_grad()
    loss.backward(backend="c")
    assert loss.item() == pytest.approx(want)
    assert np.asarray(w.grad.data).reshape(w.shape).tolist() == [[4.0], [6.0]]
