"""Phase 8c: reference workload contract at small scale.

The full reference workload (batch 32, width 512, 6 hidden layers) is too
big for the unit suite, so this tests the same math (scaled square
activation + residual adds, same init, same update rule) at toy scale:
it must train (loss decreases) on the compiled backend with replay, and
the compiled forward must match the interpreter.
"""

import numpy as np
import pytest

from mu.dtype import dtypes
from mu.executor.executor import Executor, ReplayCache
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor

ALPHA = 0.1
LR = 0.05


def _ft(arr, requires_grad=False):
    arr = np.ascontiguousarray(arr)
    return Tensor.from_bytes(
        arr.tobytes(),
        tuple(int(d) for d in arr.shape),
        getattr(dtypes, np.dtype(arr.dtype).name),
        requires_grad=requires_grad,
    )


def _params(rng, widths):
    ws, bs = [], []
    for fan_in, fan_out in zip(widths[:-1], widths[1:]):
        ws.append(
            _ft(
                (
                    rng.standard_normal((fan_in, fan_out), dtype=np.float32)
                    / np.sqrt(fan_in)
                    * 0.5
                ).astype(np.float32),
                requires_grad=True,
            )
        )
        bs.append(_ft(np.zeros((fan_out,), dtype=np.float32), requires_grad=True))
    return ws, bs


def _forward(x, ws, bs):
    n_hidden = len(ws) - 1
    h = x.matmul(ws[0]) + bs[0]
    h = h * h
    for i in range(1, n_hidden):
        h_in = h
        z = h.matmul(ws[i]) + bs[i]
        h = h_in + ALPHA * (z * z)
    return h.matmul(ws[n_hidden]) + bs[n_hidden]


def _train_step(x, t, ws, bs, cache):
    for p in (*ws, *bs):
        p.zero_grad()
    y = _forward(x, ws, bs)
    n = x.shape[0] * t.shape[1]
    loss = ((y - t) * (y - t)).sum() / float(n)
    loss.backward(replay=cache)
    # `backward` realizes the loss as a by-product of the single scope.
    value = loss.item()
    updated = [(p - LR * p.grad).detach().requires_grad_(True) for p in (*ws, *bs)]
    return value, (updated[: len(ws)], updated[len(ws) :])


def test_reference_workload_trains():
    rng = np.random.default_rng(0)
    widths = [8, 16, 16, 4]
    x = _ft(rng.standard_normal((4, 8), dtype=np.float32))
    t = _ft(rng.standard_normal((4, 4), dtype=np.float32))
    ws, bs = _params(rng, widths)
    cache = ReplayCache()
    losses = []
    for _ in range(3):
        value, (ws, bs) = _train_step(x, t, ws, bs, cache)
        losses.append(value)
    assert losses[-1] < losses[0], losses
    assert cache.hits > 0


def test_reference_workload_matches_interpreter():
    rng = np.random.default_rng(1)
    widths = [8, 16, 16, 4]
    x = _ft(rng.standard_normal((4, 8), dtype=np.float32))
    t = _ft(rng.standard_normal((4, 4), dtype=np.float32))
    ws, bs = _params(rng, widths)
    y = _forward(x, ws, bs)
    loss = ((y - t) * (y - t)).sum() / float(4 * 4)
    stitch = Stitch(loss.node)
    ref = Executor(stitch).run().data[0]
    got = (
        Executor(stitch)
        .run_candidates(Scheduler(stitch).schedule(), backend="c")
        .data[0]
    )
    assert got == pytest.approx(ref, rel=1e-4)


def test_union_backward_cuts_launches(monkeypatch):
    from mu.executor.executor import Executor

    launches = []
    orig = Executor.run_candidates

    def wrapped(self, candidates, backend="interp", replay=None, **kw):
        out = orig(self, candidates, backend=backend, replay=replay, **kw)
        launches.append(self.stats["launches"])
        return out

    monkeypatch.setattr(Executor, "run_candidates", wrapped)
    rng = np.random.default_rng(0)
    widths = [8, 16, 16, 4]
    x = _ft(rng.standard_normal((4, 8), dtype=np.float32))
    t = _ft(rng.standard_normal((4, 4), dtype=np.float32))
    ws, bs = _params(rng, widths)
    cache = ReplayCache()
    value, _ = _train_step(x, t, ws, bs, cache)
    # Values identical with or without sharing (recompute fallback is never
    # wrong); the launch count proves sharing engaged — a silent fallback to
    # recompute-everything would roughly double it.
    assert value == pytest.approx(0.51482254, rel=1e-6)
    # Op segregation (steps 2-4), one scheduling scope over all parameter
    # gradients, and the loss riding that scope as a root: 95 unfused -> 79
    # fused -> 39 single scope -> 35 with the loss included -> 34 with the
    # reduce epilogue. Now 30: with opt-in `requires_grad`, the data leaves
    # (x, t) are pruned from the backward graph. The loss pin above proves the
    # math is unchanged; a silent per-parameter fallback would roughly double
    # this.
    assert sum(launches) == 30
