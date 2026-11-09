"""Named workloads keep every scheduled group on the compiled path.

Coverage is the gap between total launches and compiled launches: an
interpreter group increments only the former. Zero gap means the compiled path
handled the whole graph.
"""

import random

from mu.executor.interpreter import Executor
from mu.nn import CrossEntropyLoss, MSELoss, TransformerBlock, TransformerLM
from mu.scheduler import Scheduler
from mu.stitch import Stitch
from mu.tensor.autograd import grad_expressions
from mu.tensor.core import Tensor


def _coverage(roots):
    stitch = Stitch(tuple(roots))
    ex = Executor(stitch)
    ex.run_candidates(Scheduler(stitch).schedule(), backend="c")
    return ex.stats["launches"], ex.stats["c_launches"]


def _grad_roots(loss):
    grads = grad_expressions(loss)
    return [loss.node] + [g.node for g in grads.values()]


def test_tiny_lm_backward_is_fully_compiled():
    random.seed(0)
    model = TransformerLM(8, 8, 2, 16, 1, 8)
    x = Tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    target = Tensor([[1, 2, 3, 4], [2, 3, 4, 5]])
    loss = CrossEntropyLoss()(model(x), target)
    launches, compiled = _coverage(_grad_roots(loss))
    assert launches == compiled


def test_transformer_block_backward_is_fully_compiled():
    # t1 shapes: batch 32, seq 16, d_model 64, 4 heads, d_ff 128.
    random.seed(0)
    block = TransformerBlock(64, 4, 128)
    x = Tensor.randn(32, 16, 64)
    target = Tensor.randn(32, 16, 64)
    loss = MSELoss()(block(x), target)
    launches, compiled = _coverage(_grad_roots(loss))
    assert launches == compiled
