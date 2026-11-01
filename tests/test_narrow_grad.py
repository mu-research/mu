"""NARROW backward via the PAD adjoint (per-head attention slicing)."""

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.autograd import _pad_grad
from mu.tensor.tensor import Tensor

from tests.gradcheck import gradcheck


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def realize_c(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out, ex


def grad_of(build):
    a = leaf([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    build(a).backward(backend="c")
    return np.asarray(a.grad.data, dtype=np.float64).reshape(a.grad.shape)


def test_narrow_grad_is_zero_outside_slice():
    got = grad_of(lambda a: a.narrow(1, 1, 2).sum())
    assert np.allclose(got, [[0.0, 1.0, 1.0], [0.0, 1.0, 1.0]])


def test_narrow_grad_dim0():
    got = grad_of(lambda a: a.narrow(0, 1, 1).sum())
    assert np.allclose(got, [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]])


def test_overlapping_narrows_accumulate():
    got = grad_of(lambda a: a.narrow(1, 0, 2).sum() + a.narrow(1, 1, 2).sum())
    assert np.allclose(got, [[1.0, 2.0, 1.0], [1.0, 2.0, 1.0]])


def test_narrow_gradcheck():
    gradcheck(lambda a: a.narrow(1, 1, 2).sum(), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])


def test_narrow_gradcheck_dim0():
    gradcheck(lambda a: a.narrow(0, 0, 1).sum(), [[1.0, 2.0], [3.0, 4.0]])


def test_pad_is_its_own_group_and_interp_only():
    """The adjoint is a write, not a view: isolated group, no C lowering."""
    from mu.stitch.stitch import Op

    src = leaf([[[1.0, 2.0]]]).narrow(2, 0, 1)
    pad = _pad_grad(src, 2, 0, src.shape)
    assert pad.node.op is Op.PAD
    groups = Scheduler(Stitch(pad.node)).schedule()
    assert len(groups) == 1
    assert [n.op for n in groups[0].nodes] == [Op.PAD]

    a = leaf([[1.0, 2.0, 3.0]])
    loss = a.narrow(1, 1, 2).sum()
    out, ex = realize_c(loss)
    loss.backward(backend="c")
    got = np.asarray(a.grad.data, dtype=np.float64)
    assert np.allclose(got, [[0.0, 1.0, 1.0]])
    assert ex.stats["c_launches"] == 1


def test_narrow_requires_valid_start():
    with pytest.raises(ValueError, match="exceeds"):
        leaf([[1.0, 2.0]]).narrow(1, 1, 2)
