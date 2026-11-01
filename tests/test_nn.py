"""nn surface: forward parity vs NumPy, grad flow, SGD training."""

import random

import pytest

from mu.nn import GELU, MSELoss, LayerNorm, Linear, Module, SGD
from mu.executor.executor import Executor
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def _eval(t):
    """Realize a lazy Tensor through the compiled path and return values."""
    stitch = Stitch(t.node)
    return (
        Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c").data
    )


def _np():
    import numpy as np

    return np


def test_linear_forward_matches_numpy():
    np = _np()
    random.seed(0)
    layer = Linear(4, 3)
    x = [[float(i + j) for j in range(4)] for i in range(5)]
    got = _eval(layer(Tensor(x)))
    want = np.asarray(x) @ np.asarray(layer.weight.data).reshape(4, 3)
    want = want + np.asarray(layer.bias.data)
    assert np.allclose(np.asarray(got).reshape(5, 3), want, rtol=1e-4, atol=1e-5)


def test_linear_no_bias():
    import numpy as np

    random.seed(0)
    layer = Linear(4, 3, bias=False)
    assert layer.bias is None
    assert [n for n, _ in layer.named_parameters()] == ["weight"]
    x = [[float(i + j) for j in range(4)] for i in range(5)]
    got = _eval(layer(Tensor(x)))
    want = np.asarray(x) @ np.asarray(layer.weight.data).reshape(4, 3)
    assert np.allclose(np.asarray(got).reshape(5, 3), want, rtol=1e-4, atol=1e-5)

    class Net(Module):
        def __init__(self):
            super().__init__()
            self.a = Linear(2, 2)
            self.b = Linear(2, 1)

        def forward(self, x):
            return self.b(self.a(x))

    net = Net()
    assert len(net.parameters()) == 4
    assert all(isinstance(p, Tensor) for p in net.parameters())


def test_module_zero_grad_clears_all():
    net = Linear(2, 1)
    x = Tensor([[1.0, 2.0]])
    t = Tensor([[1.0]])
    MSELoss()(net(x), t).backward()
    assert all(p.grad is not None for p in net.parameters())
    net.zero_grad()
    assert all(p.grad is None for p in net.parameters())


def test_mse_matches_numpy():
    np = _np()
    y = Tensor([[1.0, 2.0], [3.0, 4.0]])
    t = Tensor([[1.5, 1.0], [3.0, 5.0]])
    got = _eval(MSELoss()(y, t))[0]
    want = (
        (np.array([[1.0, 2.0], [3.0, 4.0]]) - np.array([[1.5, 1.0], [3.0, 5.0]])) ** 2
    ).mean()
    assert got == pytest.approx(want, rel=1e-4)
    with pytest.raises(ValueError, match="matching shapes"):
        MSELoss()(y, Tensor([1.0]))


def test_sgd_step_updates_params_and_trains():
    np = _np()
    rng = np.random.default_rng(0)
    xt = (rng.standard_normal((8, 2)) * 2).tolist()
    truth = np.array([[2.0], [-1.0]])
    tt = (np.asarray(xt) @ truth).tolist()
    layer = Linear(2, 1)
    opt = SGD(layer.parameters(), lr=0.05)
    first = _eval(MSELoss()(layer(Tensor(xt)), Tensor(tt)))[0]
    for _ in range(30):
        opt.zero_grad()
        loss = MSELoss()(layer(Tensor(xt)), Tensor(tt))
        loss.backward()
        opt.step()
    last = _eval(MSELoss()(layer(Tensor(xt)), Tensor(tt)))[0]
    assert last < first / 10
    got = np.asarray(layer.weight.data).reshape(2, 1)
    assert np.allclose(got, truth, atol=0.2)


def test_sgd_requires_grad_first():
    opt = SGD(Linear(2, 1).parameters(), lr=0.01)
    with pytest.raises(RuntimeError, match="backward"):
        opt.step()


def test_sgd_rejects_nonpositive_lr():
    with pytest.raises(ValueError, match="positive lr"):
        SGD(Linear(2, 1).parameters(), lr=0.0)


def test_linear_rejects_nonpositive_features():
    with pytest.raises(ValueError, match="positive features"):
        Linear(0, 4)


def test_layernorm_forward_matches_numpy():
    np = _np()
    x = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]], dtype=np.float64)
    ln = LayerNorm(3)
    got = np.asarray(_eval(ln(Tensor(x.tolist())))).reshape(x.shape)
    mu = x.mean(-1, keepdims=True)
    var = ((x - mu) ** 2).mean(-1, keepdims=True)
    want = (x - mu) / np.sqrt(var + 1e-5)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_layernorm_affine_params_and_names():
    ln = LayerNorm(4)
    names = [name for name, _ in ln.named_parameters()]
    assert names == ["weight", "bias"]
    import numpy as np

    assert np.allclose(np.asarray(ln.weight.data), np.ones(4))
    assert np.allclose(np.asarray(ln.bias.data), np.zeros(4))


def test_layernorm_rejects_bad_shape():
    with pytest.raises(ValueError, match="LayerNorm"):
        LayerNorm(4)(Tensor([[1.0, 2.0, 3.0]]))


def test_layernorm_gradcheck():
    from tests.gradcheck import gradcheck

    gradcheck(lambda a: LayerNorm(3)(a).sum(), [[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])


def test_gelu_forward_matches_numpy():
    np = _np()
    x = np.array([[-1.5, -0.25, 0.0, 0.75, 2.0]], dtype=np.float64)
    got = np.asarray(_eval(GELU()(Tensor(x.tolist())))).reshape(x.shape)
    want = 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_gelu_gradcheck():
    from tests.gradcheck import gradcheck

    gradcheck(lambda a: GELU()(a).sum(), [[-1.0, 0.5, 1.5]])


def test_linear_three_d_input():
    np = _np()
    random.seed(2)
    layer = Linear(4, 3)
    x = np.arange(24, dtype=np.float64).reshape(2, 3, 4) / 7.0
    got = np.asarray(_eval(layer(Tensor(x.tolist())))).reshape(2, 3, 3)
    want = x @ np.asarray(layer.weight.data).reshape(4, 3)
    want = want + np.asarray(layer.bias.data)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_linear_rejects_wrong_last_dim():
    with pytest.raises(ValueError, match="Linear"):
        Linear(4, 3)(Tensor([[1.0, 2.0]]))


def test_sgd_preserves_grads_until_zero_grad():
    """Standard optimizer contract: grad survives step(), zero_grad clears it."""
    layer = Linear(2, 1)
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    y = Tensor([[1.0], [2.0]])
    out = layer(x)
    ((out - y) * (out - y)).sum().backward()
    before = layer.weight.grad
    assert before is not None
    SGD(layer.parameters(), lr=0.01).step()
    assert layer.weight.grad is before
    layer.zero_grad()
    assert layer.weight.grad is None


def test_grad_can_be_assigned_for_clipping():
    """Clip-style assignment: `p.grad = scaled` must work, and None clears."""
    layer = Linear(2, 1)
    x = Tensor([[1.0, 2.0], [3.0, 4.0]])
    y = Tensor([[1.0], [2.0]])
    out = layer(x)
    ((out - y) * (out - y)).sum().backward()
    scaled = layer.weight.grad * 0.5
    layer.weight.grad = scaled
    assert layer.weight.grad is scaled
    layer.weight.grad = None
    assert layer.weight.grad is None
    with pytest.raises(ValueError, match="does not match"):
        layer.weight.grad = Tensor([[1.0]])
