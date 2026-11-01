"""MultiHeadAttention: NumPy parity and gradient flow (t1's core)."""

import random

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.nn import MultiHeadAttention
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor
from tests.gradcheck import gradcheck


def _eval(t):
    stitch = Stitch(t.node)
    return (
        Executor(stitch).run_candidates(Scheduler(stitch).schedule(), backend="c").data
    )


def _np_attention(module, x):
    """Reference: explicit per-head softmax with NumPy."""
    wq = np.asarray(module.q_proj.weight.data).reshape(module.d_model, module.d_model)
    wk = np.asarray(module.k_proj.weight.data).reshape(module.d_model, module.d_model)
    wv = np.asarray(module.v_proj.weight.data).reshape(module.d_model, module.d_model)
    wo = np.asarray(module.out_proj.weight.data).reshape(module.d_model, module.d_model)
    bq = np.asarray(module.q_proj.bias.data)
    bk = np.asarray(module.k_proj.bias.data)
    bv = np.asarray(module.v_proj.bias.data)
    bo = np.asarray(module.out_proj.bias.data)

    b, s, d = x.shape
    h, dh = module.heads, module.d_head

    def heads(t):
        return t.reshape(b, s, h, dh).transpose(0, 2, 1, 3)

    q, k, v = heads(x @ wq + bq), heads(x @ wk + bk), heads(x @ wv + bv)
    scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(dh)
    m = scores.max(axis=-1, keepdims=True)
    e = np.exp(scores - m)
    p = e / e.sum(axis=-1, keepdims=True)
    out = p @ v
    joined = out.transpose(0, 2, 1, 3).reshape(b, s, d)
    return joined @ wo + bo


def test_attention_forward_matches_numpy():
    random.seed(7)
    module = MultiHeadAttention(d_model=8, heads=2)
    x = np.arange(48, dtype=np.float64).reshape(2, 3, 8) / 10.0
    got = np.asarray(_eval(module(Tensor(x.tolist())))).reshape(2, 3, 8)
    want = _np_attention(module, x)
    assert np.allclose(got, want, rtol=1e-4, atol=1e-5)


def test_attention_shapes_and_param_names():
    random.seed(1)
    module = MultiHeadAttention(d_model=8, heads=4)
    names = [n for n, _ in module.named_parameters()]
    assert names == [
        "q_proj.weight",
        "q_proj.bias",
        "k_proj.weight",
        "k_proj.bias",
        "v_proj.weight",
        "v_proj.bias",
        "out_proj.weight",
        "out_proj.bias",
    ]
    out = module(Tensor.randn(2, 3, 8))
    assert out.shape == (2, 3, 8)


def test_attention_requires_divisible_heads():
    with pytest.raises(ValueError, match="divisible"):
        MultiHeadAttention(d_model=10, heads=4)


def test_attention_rejects_bad_input():
    module = MultiHeadAttention(d_model=8, heads=2)
    with pytest.raises(ValueError, match="batch, seq"):
        module(Tensor([[1.0] * 8]))
    with pytest.raises(ValueError, match="d_model"):
        module(Tensor.randn(1, 2, 4))


def test_attention_gradcheck():
    random.seed(3)
    module = MultiHeadAttention(d_model=4, heads=2)
    gradcheck(lambda a: module(a).sum(), [[[0.1, -0.2, 0.3, 0.4]]])


def test_attention_grads_are_finite():
    random.seed(5)
    module = MultiHeadAttention(d_model=8, heads=2)
    x = Tensor.randn(2, 3, 8)
    module(x).sum().backward(backend="c")
    for name, param in module.named_parameters():
        assert param.grad is not None, name
        assert np.all(np.isfinite(np.asarray(param.grad.data))), name
