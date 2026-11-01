"""Phase 8a: backward executed through the scheduler/C backend."""

import pytest

from mu.executor.executor import ReplayCache
from mu.tensor.tensor import Tensor


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def run_case(backend, replay=None):
    x = leaf([[1.0, 2.0], [3.0, 4.0]])
    w = leaf([[0.5, -0.5], [1.0, 2.0]])
    out = ((x.matmul(w)) * 2.0).sum()
    out.backward(backend=backend, replay=replay)
    return x.grad.data, w.grad.data


def test_compiled_backward_matches_interp():
    xi, wi = run_case("interp")
    xc, wc = run_case("c")
    assert xc == pytest.approx(xi)
    assert wc == pytest.approx(wi)


def test_compiled_backward_with_broadcast_and_views():
    def case(backend):
        a = leaf([[1.0], [2.0]])
        b = leaf([[1.0, 2.0, 3.0]])
        out = ((a + b) * 2.0).sum()
        out.backward(backend=backend)
        return a.grad.data, b.grad.data

    ai, bi = case("interp")
    ac, bc = case("c")
    assert ac == pytest.approx(ai)
    assert bc == pytest.approx(bi)


def test_compiled_backward_replay_hits():
    cache = ReplayCache()
    g1 = run_case("c", cache)
    first_hits = cache.hits
    g2 = run_case("c", cache)
    # The first backward is all misses: with a single scope there is no
    # checkpoint forward run to warm groups. Replay must pay off across runs.
    assert first_hits == 0
    assert cache.hits > first_hits
    assert g2[0] == pytest.approx(g1[0])
    assert g2[1] == pytest.approx(g1[1])


def test_backward_rejects_unknown_backend():
    x = leaf([1.0, 2.0])
    with pytest.raises(ValueError, match="backend"):
        (x * x).sum().backward(backend="gpu")


def test_training_with_compiled_backward():
    X = leaf([[1.0, 2.0], [2.0, 3.0], [3.0, 4.0], [4.0, 5.0]])
    t = leaf([[3.0], [5.0], [7.0], [9.0]])
    w = leaf([[0.0], [0.0]])
    b = leaf([0.0])
    lr = 0.02
    cache = ReplayCache()

    def loss():
        diff = (X.matmul(w) + b) - t
        return (diff * diff).sum() / 4.0

    from mu.executor.executor import Executor
    from mu.stitch.stitch import Stitch

    first_val = Executor(Stitch(loss().node)).run().data[0]
    for _ in range(200):
        w.zero_grad()
        b.zero_grad()
        loss_val = loss()
        loss_val.backward(replay=cache)
        w = (w - lr * w.grad).detach().requires_grad_(True)
        b = (b - lr * b.grad).detach().requires_grad_(True)
    final_val = Executor(Stitch(loss().node)).run().data[0]
    assert final_val < first_val / 100
    assert cache.hits > 0
    assert w.data[0] == pytest.approx(1.0, abs=0.15)
    assert w.data[1] == pytest.approx(1.0, abs=0.15)
