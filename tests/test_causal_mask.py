"""Causal masking: `MultiHeadAttention`/`TransformerBlock` accept an additive mask."""

import random

import numpy as np
import pytest

from mu.nn import MultiHeadAttention, TransformerBlock
from mu.tensor.core import Tensor
from tests.gradcheck import gradcheck


def _causal_mask(s):
    return [[0.0 if j <= i else float("-inf") for j in range(s)] for i in range(s)]


def _numpy_attention(module, x, mask):
    wq = np.asarray(module.q_proj.weight.tolist(), dtype=np.float64)
    bq = np.asarray(module.q_proj.bias.tolist(), dtype=np.float64)
    wk = np.asarray(module.k_proj.weight.tolist(), dtype=np.float64)
    bk = np.asarray(module.k_proj.bias.tolist(), dtype=np.float64)
    wv = np.asarray(module.v_proj.weight.tolist(), dtype=np.float64)
    bv = np.asarray(module.v_proj.bias.tolist(), dtype=np.float64)
    wo = np.asarray(module.out_proj.weight.tolist(), dtype=np.float64)
    bo = np.asarray(module.out_proj.bias.tolist(), dtype=np.float64)
    b, s, d = x.shape
    h, dh = module.heads, module.d_head
    scale = 1.0 / np.sqrt(dh)

    def heads(t):
        return t.reshape(b, s, h, dh).transpose(0, 2, 1, 3)

    q = heads(x @ wq + bq)
    k = heads(x @ wk + bk)
    v = heads(x @ wv + bv)
    scores = (q * scale) @ k.transpose(0, 1, 3, 2)
    if mask is not None:
        scores = scores + np.asarray(mask, dtype=np.float64)
    shifted = scores - scores.max(axis=-1, keepdims=True)
    e = np.exp(shifted)
    p = e / e.sum(axis=-1, keepdims=True)
    out = (p @ v).transpose(0, 2, 1, 3).reshape(b, s, d)
    return out @ wo + bo


def test_masked_attention_matches_numpy():
    random.seed(0)
    module = MultiHeadAttention(d_model=8, heads=2)
    x = np.asarray(Tensor.randn(1, 4, 8).tolist(), dtype=np.float64)
    mask = _causal_mask(4)
    got = np.asarray(module(Tensor(x.tolist()), Tensor(mask)).tolist())
    assert got.shape == (1, 4, 8)
    assert np.allclose(got, _numpy_attention(module, x, np.asarray(mask)), rtol=1e-4)


def test_zero_mask_matches_unmasked():
    random.seed(1)
    module = MultiHeadAttention(d_model=8, heads=2)
    x = Tensor.randn(2, 3, 8)
    zeros = Tensor([[[0.0] * 3] * 3])
    assert module(x).tolist() == module(x, zeros).tolist()
    block = TransformerBlock(d_model=8, heads=2, d_ff=16)
    assert block(x).tolist() == block(x, zeros).tolist()


def test_causal_mask_hides_future_tokens():
    random.seed(2)
    module = MultiHeadAttention(d_model=8, heads=2)
    mask = Tensor(_causal_mask(4))
    x = Tensor.randn(1, 4, 8)
    out = module(x, mask).tolist()[0]

    altered = [row[:] for row in x.tolist()[0]]
    altered[3] = [v + 1.0 for v in altered[3]]
    out_altered = module(Tensor([altered]), mask).tolist()[0]

    assert out[0] == out_altered[0]
    assert out[1] == out_altered[1]
    assert out[2] == out_altered[2]
    assert out[3] != out_altered[3]


def test_block_causal_invariance():
    random.seed(3)
    block = TransformerBlock(d_model=8, heads=2, d_ff=16)
    mask = Tensor(_causal_mask(3))
    x = Tensor.randn(1, 3, 8)
    out = block(x, mask).tolist()[0]

    altered = [row[:] for row in x.tolist()[0]]
    altered[2] = [v - 1.0 for v in altered[2]]
    out_altered = block(Tensor([altered]), mask).tolist()[0]

    assert out[0] == out_altered[0]
    assert out[1] == out_altered[1]


def test_masked_attention_gradcheck():
    random.seed(4)
    module = MultiHeadAttention(d_model=4, heads=2)
    mask = Tensor(_causal_mask(2))
    gradcheck(
        lambda a: module(a, mask).sum(),
        [[[0.1, -0.2, 0.3, 0.4], [0.5, 0.1, -0.3, 0.2]]],
    )


def test_mask_grads_are_finite():
    random.seed(5)
    module = MultiHeadAttention(d_model=8, heads=2)
    x = Tensor.randn(2, 3, 8)
    module(x, Tensor(_causal_mask(3))).sum().backward()
    for name, param in module.named_parameters():
        assert param.grad is not None, name
        assert np.all(np.isfinite(np.asarray(param.grad.tolist()))), name


def test_mask_rejects_bad_inputs():
    module = MultiHeadAttention(d_model=8, heads=2)
    x = Tensor.randn(1, 3, 8)
    with pytest.raises(TypeError, match="Tensor"):
        module(x, [[0.0] * 3] * 3)
    with pytest.raises(ValueError, match="broadcast"):
        module(x, Tensor([[[0.0] * 3] * 4]))
