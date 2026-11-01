"""`t1`: the transformer encoder block trains end to end.

Named workload from `docs/notes/TRANSFORMER_SLICE.md` (smaller shapes here so the
suite stays fast; `bench/compare.py` runs the full `t1-mu-train` spec).
"""

import random

import numpy as np
import pytest

from mu.executor.executor import Executor
from mu.nn import GELU, LayerNorm, MSELoss, SGD, TransformerBlock
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def realize(t):
    stitch = Stitch(t.node)
    ex = Executor(stitch)
    out = ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return out.data, ex


def tiny_block():
    random.seed(0)
    return TransformerBlock(d_model=16, heads=4, d_ff=32)


def test_block_forward_shape_and_compiled_path():
    block = tiny_block()
    x = Tensor.randn(2, 4, 16)
    value, ex = realize(block(x))
    assert np.asarray(value).reshape(2, 4, 16).shape == (2, 4, 16)
    assert np.all(np.isfinite(np.asarray(value)))
    assert ex.stats["c_launches"] > 0


def test_block_training_decreases_loss():
    block = tiny_block()
    x = Tensor.randn(2, 4, 16)
    target = Tensor.randn(2, 4, 16)
    loss_fn = MSELoss()
    opt = SGD(block.parameters(), lr=0.05)
    losses = []
    for _ in range(6):
        opt.zero_grad()
        loss = loss_fn(block(x), target)
        value, _ = realize(loss)
        losses.append(float(value[0]))
        loss.backward(backend="c")
        opt.step()
    assert losses[-1] < losses[0]
    assert all(np.isfinite(losses))


def test_block_grads_finite_and_present():
    block = tiny_block()
    x = Tensor.randn(2, 4, 16)
    block(x).sum().backward(backend="c")
    named = block.named_parameters()
    assert named
    for name, param in named:
        assert param.grad is not None, name
        assert np.all(np.isfinite(np.asarray(param.grad.data))), name


def test_block_rejects_bad_rank():
    with pytest.raises(ValueError, match="batch, seq"):
        tiny_block()(Tensor([[1.0] * 16]))


def test_layernorm_and_gelu_compose_in_block():
    """Both components keep their own grad paths inside the block."""
    block = tiny_block()
    x = Tensor.randn(1, 2, 16)
    assert isinstance(block.norm1, LayerNorm)
    assert isinstance(block.act, GELU)
    block(x).sum().backward(backend="c")
    assert block.norm1.weight.grad is not None


def test_stacked_blocks_train_and_share_grads():
    """t2 shape: several blocks stacked; every block receives gradients."""
    random.seed(0)
    blocks = [TransformerBlock(d_model=16, heads=4, d_ff=32) for _ in range(2)]
    params = [p for blk in blocks for p in blk.parameters()]
    x = Tensor.randn(2, 4, 16)
    target = Tensor.randn(2, 4, 16)
    loss_fn = MSELoss()
    opt = SGD(params, lr=0.05)
    losses = []
    for step in range(4):
        opt.zero_grad()
        out = x
        for blk in blocks:
            out = blk(out)
        loss = loss_fn(out, target)
        loss.backward(backend="c")
        losses.append(loss.item())
        if step == 3:
            # `grad` lives on the node, and `SGD.step()` swaps the node, so
            # gradients exist after backward and before the update.
            for idx, blk in enumerate(blocks):
                for name, param in blk.named_parameters():
                    assert param.grad is not None, (idx, name)
        opt.step()
    assert losses[-1] < losses[0]
