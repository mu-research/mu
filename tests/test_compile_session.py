"""Phase 10b, cross-graph sessions: one bundle per backward, one per update batch.

`backward` plans its checkpoint run plus every grad graph before compiling
once; `Tensor.detach_all` plans a whole update batch before compiling once.
These tests pin the bundle counts and numeric parity with the legacy paths.
"""

import pytest

from mu.backends import c as c_backend
from mu.executor.executor import CompileSession, Executor, ReplayCache
from mu.scheduler.scheduler import Scheduler
from mu.stitch.stitch import Stitch
from mu.tensor.tensor import Tensor


def leaf(data, **kwargs):
    kwargs.setdefault("requires_grad", True)
    return Tensor(data, **kwargs)


def _bundle_counter(monkeypatch):
    calls = []
    orig = c_backend.runtime.bundle_and_load

    def wrapped(sources):
        calls.append(len(sources))
        return orig(sources)

    monkeypatch.setattr(c_backend.runtime, "bundle_and_load", wrapped)
    return calls


def _tiny_step(batch=3, in_dim=5, hid=7, out=3):
    import numpy as np

    rng = np.random.default_rng(0)
    x = leaf(rng.standard_normal((batch, in_dim)).tolist())
    t = leaf(rng.standard_normal((batch, out)).tolist())
    w = leaf((rng.standard_normal((in_dim, hid)) * 0.5).tolist())
    b = leaf([0.0] * hid)
    v = leaf((rng.standard_normal((hid, out)) * 0.5).tolist())
    c = leaf([0.0] * out)
    h = x.matmul(w) + b
    y = (h * h).matmul(v) + c
    n = batch * out
    loss = ((y - t) * (y - t)).sum() / float(n)
    return loss, (w, b, v, c)


def test_backward_compiles_once(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    calls = _bundle_counter(monkeypatch)
    loss, _ = _tiny_step()
    loss.backward()
    assert len(calls) == 1
    assert sum(calls) > 1


def test_backward_grads_match_interp():
    loss_c, params_c = _tiny_step()
    loss_c.backward()
    grads_c = [p.grad.data for p in params_c]
    loss_i, params_i = _tiny_step()
    loss_i.backward(backend="interp")
    # Compiled matmul accumulates in float32 (R3); the interpreter uses
    # Python float64. Observed worst relative difference on this graph is
    # 6.8e-06, so 1e-5 states the real contract without hiding structural
    # lowering bugs (which differ by far more).
    for gc, gi in zip(grads_c, [p.grad.data for p in params_i]):
        assert gc == pytest.approx(gi, rel=1e-5)


def test_detach_all_single_bundle_matches_detach(tmp_path, monkeypatch):
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    calls = _bundle_counter(monkeypatch)
    loss, params = _tiny_step()
    loss.backward()
    n_before = len(calls)
    updates = [(p - 0.01 * p.grad) for p in params]
    session = CompileSession()
    got = Tensor.detach_all(updates, session)
    assert len(calls) == n_before + 1
    # Reusing the session serves warm updates with no new compilation.
    n_after_first = len(calls)
    Tensor.detach_all(updates, session)
    assert len(calls) == n_after_first
    want = [u.detach() for u in updates]
    for g, w in zip(got, want):
        assert g.data == pytest.approx(w.data)


def test_detach_all_without_session_matches_detach():
    loss, params = _tiny_step()
    loss.backward()
    updates = [(p - 0.01 * p.grad) for p in params]
    got = Tensor.detach_all(updates)
    want = [u.detach() for u in updates]
    for g, w in zip(got, want):
        assert g.data == pytest.approx(w.data)


def test_training_step_bundles_three_files(tmp_path, monkeypatch):
    """One bundle per phase now that backward is a single graph.

    The loss realization after `backward()` no longer rides on checkpoint
    forward groups (there are none), so it compiles its own bundle:
    backward + loss + update. Before the single-scope change the checkpoint
    run warmed the loss groups, giving 2.
    """
    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    calls = _bundle_counter(monkeypatch)
    legacy = []
    orig_cs = c_backend.compile_source
    monkeypatch.setattr(
        c_backend,
        "compile_source",
        lambda source: (legacy.append(source), orig_cs(source))[1],
    )
    cache = ReplayCache()
    updates_session = CompileSession()
    loss, params = _tiny_step()
    for p in params:
        p.zero_grad()
    loss.backward(replay=cache)
    stitch = Stitch(loss.node)
    Executor(stitch).run_candidates(
        Scheduler(stitch).schedule(), backend="c", replay=cache
    )
    stepped = Tensor.detach_all([(p - 0.01 * p.grad) for p in params], updates_session)
    assert len(stepped) == len(params)
    assert len(calls) == 3
    assert legacy == []
