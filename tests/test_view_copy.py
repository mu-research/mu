"""Compiled strided copy for non-contiguous view materialization.

The interpreter still uses `storage.materialize` (the oracle); the C path
uses `backends.c.compile_copy`. They must agree element for element.
"""

import numpy as np

from mu.dtype import dtypes
from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def realize(t, backend):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    if backend == "c":
        out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    else:
        out = ex.run()
    return out, ex


def check(t, expected):
    want = np.asarray(expected)
    for backend in ("interp", "c"):
        out, _ = realize(t, backend)
        got = np.asarray(out.data).reshape(out.shape)
        assert got.shape == want.shape, backend
        assert np.allclose(got, want), f"{backend}:\n{got}\n{want}"


def test_permute_then_reshape_2d():
    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    check(
        Tensor(a.tolist()).permute(0, 2, 1).reshape(2, 12),
        a.transpose(0, 2, 1).reshape(2, 12),
    )


def test_permute_then_reshape_3d_merge():
    a = np.arange(48, dtype=np.float64).reshape(2, 4, 6)
    t = Tensor(a.tolist()).permute(1, 0, 2).reshape(4, 12)
    check(t, a.transpose(1, 0, 2).reshape(4, 12))


def test_narrow_then_permute_then_reshape():
    a = np.arange(36, dtype=np.float64).reshape(3, 4, 3)
    t = Tensor(a.tolist()).narrow(0, 1, 2).permute(2, 1, 0).reshape(12, 2)
    check(t, a[1:3].transpose(2, 1, 0).reshape(12, 2))


def test_expand_then_reshape():
    a = np.arange(12, dtype=np.float64).reshape(1, 3, 4)
    t = Tensor(a.tolist()).expand(2, 3, 4).reshape(6, 4)
    check(t, np.broadcast_to(a, (2, 3, 4)).reshape(6, 4))


def test_copy_preserves_dtypes():
    a = np.arange(12, dtype=np.int32).reshape(1, 3, 4)
    t = Tensor(a.tolist(), dtype=dtypes.int32).expand(2, 3, 4).reshape(6, 4)
    check(t, np.broadcast_to(a, (2, 3, 4)).reshape(6, 4))

    b = np.arange(12, dtype=np.float64).reshape(1, 3, 4) + 0.5
    t2 = Tensor(b.tolist(), dtype=dtypes.float64).expand(2, 3, 4).reshape(6, 4)
    check(t2, np.broadcast_to(b, (2, 3, 4)).reshape(6, 4))


def test_c_path_does_not_call_python_materialize(monkeypatch):
    """Execution on the C path must not fall back to the Python gather.

    `Handle.data` (reading the result) still uses the interpreter oracle, so
    the check counts calls during execution only.
    """
    from mu import storage

    orig = storage.materialize
    calls = []

    def counting(view, bindings=None):
        calls.append(view.shape)
        return orig(view, bindings)

    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    t = Tensor(a.tolist()).permute(0, 2, 1).reshape(2, 12)
    monkeypatch.setattr(storage, "materialize", counting)
    out, _ = realize(t, "c")
    monkeypatch.setattr(storage, "materialize", orig)
    assert calls == [], calls
    got = np.asarray(out.data).reshape(out.shape)
    assert np.allclose(got, a.transpose(0, 2, 1).reshape(2, 12))


def test_copy_gradient_flows():
    a = Tensor(
        np.arange(12, dtype=np.float64).reshape(1, 3, 4).tolist(),
        requires_grad=True,
    )
    t = (a.expand(2, 3, 4).reshape(6, 4)).sum()
    t.backward(backend="c")
    got = np.asarray(a.grad.data).reshape(a.grad.shape)
    assert np.allclose(got, np.full((1, 3, 4), 2.0))


def test_contiguous_reshape_stays_a_view_no_copy(monkeypatch):
    from mu import storage

    orig = storage.materialize
    calls = []

    def counting(view, bindings=None):
        calls.append(view.shape)
        return orig(view, bindings)

    a = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    monkeypatch.setattr(storage, "materialize", counting)
    out, ex = realize(Tensor(a.tolist()).reshape(6, 4), "c")
    monkeypatch.setattr(storage, "materialize", orig)
    assert calls == [], calls
    assert np.allclose(np.asarray(out.data).reshape(out.shape), a.reshape(6, 4))
    assert ex.stats["allocs"] == 0
