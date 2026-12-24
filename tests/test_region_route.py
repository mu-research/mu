"""Region route end to end: scheduler grouping, compile, execution, fallback."""

import math

import numpy as np
import pytest

from mu import regions
from mu.executor.interpreter import Executor
from mu.nn import MultiHeadAttention
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor

S = 256
D = 4


@pytest.fixture(autouse=True)
def _small_route_policy(monkeypatch):
    # Route tests use S=256 and small LayerNorm shapes to stay fast; the
    # default thresholds themselves are pinned in test_regions.py.
    monkeypatch.setattr(regions, "ATTENTION_MIN_SEQ", S)
    monkeypatch.setattr(regions, "LAYERNORM_MIN_ELEMS", 0)
    monkeypatch.setattr(regions, "LAYERNORM_MIN_COLS", 1)


def _ref(q, k, v, mask=None):
    scores = (
        q.astype(np.float64) @ k.astype(np.float64).transpose(0, 1, 3, 2)
    ) / math.sqrt(q.shape[-1])
    if mask is not None:
        scores = scores + mask.astype(np.float64)
    scores = scores - scores.max(axis=-1, keepdims=True)
    p = np.exp(scores)
    p = p / p.sum(axis=-1, keepdims=True)
    return p @ v.astype(np.float64)


def _core(s=S, d=D, b=1, h=1, mask=None, seed=0, scale=True):
    rng = np.random.default_rng(seed)
    q_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    k_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    v_np = rng.standard_normal((b, h, s, d)).astype(np.float32)
    q, k, v = Tensor(q_np.tolist()), Tensor(k_np.tolist()), Tensor(v_np.tolist())
    scores = (
        (q * (1.0 / math.sqrt(d))).matmul(k.permute(0, 1, 3, 2))
        if scale
        else q.matmul(k.permute(0, 1, 3, 2))
    )
    if mask is not None:
        scores = scores + mask
    out = scores.softmax(dim=3).matmul(v)
    return out, (q_np, k_np, v_np)


def _run(out):
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    res = ex.run_candidates(groups, backend="c")
    return np.asarray(res.data, dtype=np.float64).reshape(res.shape), ex, groups


def test_region_route_runs_one_kernel_and_matches_reference():
    out, (q, k, v) = _core()
    got, ex, groups = _run(out)
    assert any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] == 1
    assert ex.stats["c_launches"] == 1
    assert np.allclose(got, _ref(q, k, v), rtol=1e-4, atol=1e-5)


def test_small_seq_falls_back_to_composed():
    out, (q, k, v) = _core(s=8)
    got, ex, groups = _run(out)
    assert not any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] > 1
    assert np.allclose(got, _ref(q, k, v), rtol=1e-4, atol=1e-5)


def test_causal_mask_runs_as_region():
    mask_np = np.triu(np.full((S, S), -np.inf, dtype=np.float32), 1)
    mask = Tensor(mask_np.tolist())
    out, (q, k, v) = _core(mask=mask, seed=1)
    got, ex, groups = _run(out)
    assert any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] == 1
    assert np.allclose(got, _ref(q, k, v, mask_np), rtol=1e-4, atol=1e-5)


def test_broadcast_mask_shape_falls_back():
    mask_np = np.zeros((1, 1, S, S), dtype=np.float32)
    mask = Tensor(mask_np.tolist())
    out, (q, k, v) = _core(mask=mask)
    got, ex, groups = _run(out)
    assert not any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] > 1
    assert np.allclose(got, _ref(q, k, v), rtol=1e-4, atol=1e-5)


def test_multihead_attention_region_matches_composed(monkeypatch):
    mha = MultiHeadAttention(4, 1)
    rng = np.random.default_rng(2)
    x = Tensor(rng.standard_normal((1, S, 4)).astype(np.float32).tolist())
    out = mha(x)
    got, ex, groups = _run(out)
    assert any(getattr(g, "region", None) is not None for g in groups)

    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    out2 = mha(x)
    ref, ex2, groups2 = _run(out2)
    assert not any(getattr(g, "region", None) is not None for g in groups2)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5)
    assert ex.stats["launches"] < ex2.stats["launches"]


def test_keep_boundary_inside_chain_disables_region():
    out, _ = _core()
    stitch = Stitch(out.node)
    max_node = next(n for n in stitch.topo_sort() if n.op is Op.MAX)
    groups = Scheduler(stitch).schedule(keep=frozenset({max_node}))
    assert not any(getattr(g, "region", None) is not None for g in groups)


def test_region_capture_and_replay_matches_normal():
    out, (q, k, v) = _core()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    program = ex.capture(groups)
    bindings = {
        program.input_slots[node]: node.value
        for node in program.input_slots
        if node.op is Op.INPUT
    }
    program.replay(bindings)
    got = np.asarray(program.value(out.node).to_list(), dtype=np.float64).reshape(
        out.shape
    )
    assert np.allclose(got, _ref(q, k, v), rtol=1e-4, atol=1e-5)
    normal, _, _ = _run(out)
    assert np.allclose(got, normal, rtol=1e-6, atol=1e-6)


def test_region_capture_rebinds_new_inputs():
    out, (q, k, v) = _core()
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    program = Executor(stitch).capture(groups)
    input_nodes = [n for n in stitch.topo_sort() if n.op is Op.INPUT]
    assert len(input_nodes) == 3

    def bind(q_np, k_np, v_np):
        fresh = [Tensor(x.tolist()) for x in (q_np, k_np, v_np)]
        return {
            program.input_slots[old]: new.buffer for old, new in zip(input_nodes, fresh)
        }

    program.replay(bind(q, k, v))
    first = np.asarray(program.value(out.node).to_list(), dtype=np.float64)
    assert np.allclose(first.reshape(out.shape), _ref(q, k, v), rtol=1e-4, atol=1e-5)

    out2, (q2, k2, v2) = _core(seed=9)
    program.replay(bind(q2, k2, v2))
    second = np.asarray(program.value(out.node).to_list(), dtype=np.float64)
    assert not np.allclose(first, second)
    assert np.allclose(
        second.reshape(out.shape), _ref(q2, k2, v2), rtol=1e-4, atol=1e-5
    )


def test_layernorm_region_route_matches_composed(monkeypatch):
    from mu.nn import LayerNorm

    rows, cols = 512, 32
    rng = np.random.default_rng(3)
    x_np = rng.standard_normal((rows, cols)).astype(np.float32)
    x = Tensor(x_np.tolist())
    ln = LayerNorm(cols)
    out = ln(x)
    got, ex, groups = _run(out)
    assert any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] == 1

    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    out2 = ln(x)
    ref, ex2, groups2 = _run(out2)
    assert not any(getattr(g, "region", None) is not None for g in groups2)
    assert np.allclose(got, ref, rtol=1e-4, atol=1e-5)
    assert ex.stats["launches"] < ex2.stats["launches"]


def test_layernorm_region_3d_no_affine():
    from mu.nn import LayerNorm

    rng = np.random.default_rng(4)
    x_np = rng.standard_normal((8, 64, 32)).astype(np.float32)
    out = LayerNorm(32, elementwise_affine=False)(Tensor(x_np.tolist()))
    got, ex, groups = _run(out)
    assert any(getattr(g, "region", None) is not None for g in groups)
    assert ex.stats["launches"] == 1
    x64 = x_np.astype(np.float64)
    mu = x64.mean(-1, keepdims=True)
    var = ((x64 - mu) ** 2).mean(-1, keepdims=True)
    want = ((x64 - mu) / np.sqrt(var + 1e-5)).reshape(-1)
    assert np.allclose(got.reshape(-1), want, rtol=1e-4, atol=1e-5)


# --- Stage 3B: fused attention backward route ---


def _backward_core(
    s=S, d=D, b=1, h=1, mask_np=None, seed=0, fuse=True, dtype=None, targets=None
):
    """Run the attention core loss backward and return grads, executor, groups."""
    from mu.executor.interpreter import materialize_view
    from mu.storage import View
    from mu.tensor.autograd import grad_expressions

    rng = np.random.default_rng(seed)
    arrays = [rng.standard_normal((b, h, s, d)).astype(np.float32) for _ in range(3)]
    kwargs = {"dtype": dtype} if dtype is not None else {}
    q, k, v = [Tensor(a.tolist(), requires_grad=True, **kwargs) for a in arrays]
    scores = (q * (1.0 / math.sqrt(d))).matmul(k.permute(0, 1, 3, 2))
    if mask_np is not None:
        scores = scores + Tensor(mask_np.tolist(), **kwargs)
    out = scores.softmax(dim=3).matmul(v)
    loss = out.sum()
    grads = grad_expressions(loss, targets=targets, backend="c" if fuse else None)
    roots = [loss.node] + [g.node for g in grads.values()]
    stitch = Stitch(roots)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    values = ex.run_candidates(groups, backend="c")
    if len(roots) == 1:
        values = {roots[0]: values}
    result = {}
    for node, g in grads.items():
        buf = values[g.node].buffer
        if isinstance(buf, View):
            buf = materialize_view(buf)
        result[node] = np.asarray(buf.to_list(), dtype=np.float64).reshape(node.shape)
    return result, ex, groups, q, k, v


def _has_backward_region(groups):
    from mu.region_match import BackwardMatch

    return any(isinstance(g.region, BackwardMatch) for g in groups)


@pytest.mark.parametrize("causal", [False, True])
def test_fused_backward_route_matches_composed(causal, monkeypatch):
    mask_np = np.triu(np.full((S, S), -np.inf, dtype=np.float32), 1) if causal else None
    fused, exf, groups_f, *_ = _backward_core(mask_np=mask_np, fuse=True)
    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    composed, exc, groups_c, *_ = _backward_core(mask_np=mask_np, fuse=False)
    assert _has_backward_region(groups_f)
    assert not _has_backward_region(groups_c)
    assert exf.stats["launches"] < exc.stats["launches"]
    assert exf.peak_live_bytes < exc.peak_live_bytes
    assert len(fused) == len(composed) == 3
    for a, b in zip(fused.values(), composed.values()):
        assert np.allclose(a, b, rtol=1e-4, atol=1e-5)


def test_fused_backward_route_partial_targets():
    from mu.tensor.autograd import grad_expressions

    rng = np.random.default_rng(0)
    q_np, k_np, v_np = [
        rng.standard_normal((1, 1, S, D)).astype(np.float32) for _ in range(3)
    ]
    q = Tensor(q_np.tolist(), requires_grad=True)
    k = Tensor(k_np.tolist(), requires_grad=True)
    v = Tensor(v_np.tolist(), requires_grad=True)
    out = ((q * 0.5).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3)).matmul(v)
    loss = out.sum()
    grads = grad_expressions(loss, targets=[q], backend="c")
    roots = [loss.node, grads[q.node].node]
    stitch = Stitch(roots)
    groups = Scheduler(stitch).schedule()
    back = [g for g in groups if _has_backward_region([g])]
    assert len(back) == 1 and len(back[0].nodes) == 1
    ex = Executor(stitch)
    values = ex.run_candidates(groups, backend="c")
    got = np.asarray(values[grads[q.node].node].buffer.to_list(), dtype=np.float64)
    want, _, _, q_ref, _, _ = _backward_core(fuse=False)
    assert np.allclose(
        got.reshape(-1), want[q_ref.node].reshape(-1), rtol=1e-4, atol=1e-5
    )


def test_multihead_attention_fused_backward_matches_composed(monkeypatch):
    import random

    import mu.executor.interpreter as interp

    calls = []
    orig = interp.Executor._execute_backward_region

    def counted(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(interp.Executor, "_execute_backward_region", counted)
    random.seed(11)
    mha = MultiHeadAttention(4, 2)
    rng = np.random.default_rng(12)
    x = Tensor(rng.standard_normal((1, S, 4)).astype(np.float32).tolist())

    def grads():
        for p in mha.parameters():
            p.grad = None
        mha(x).sum().backward(backend="c")
        return [
            np.asarray(p.grad.data, dtype=np.float64).reshape(p.shape)
            for p in mha.parameters()
        ]

    fused = grads()
    assert calls
    before = len(calls)
    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    composed = grads()
    assert len(calls) == before
    for got, want in zip(fused, composed):
        assert np.allclose(got, want, rtol=1e-4, atol=1e-4)


def test_backward_region_fallbacks_stay_composed(monkeypatch):
    from mu.dtype import dtypes
    from mu.tensor.autograd import grad_expressions

    def groups_for(q, k, v, mask=None, fuse=True):
        scores = (q * 0.5).matmul(k.permute(0, 1, 3, 2))
        if mask is not None:
            scores = scores + mask
        loss = scores.softmax(dim=3).matmul(v).sum()
        grads = grad_expressions(loss, backend="c" if fuse else None)
        stitch = Stitch([loss.node] + [g.node for g in grads.values()])
        return Scheduler(stitch).schedule(), grads

    def inputs(s=S, dtype=None):
        rng = np.random.default_rng(13)
        kwargs = {"dtype": dtype} if dtype is not None else {}
        return [
            Tensor(
                rng.standard_normal((1, 1, s, 4)).astype(np.float32).tolist(), **kwargs
            )
            for _ in range(3)
        ]

    # Small seq, non-tile-divisible seq, and unsupported dtype.
    for s, dtype in ((8, None), (300, None), (S, dtypes.float64)):
        q, k, v = inputs(s, dtype)
        for t in (q, k, v):
            t.requires_grad_(True)
        groups, _ = groups_for(q, k, v)
        assert not _has_backward_region(groups)

    # Mask requires grad: ordinary VJPs must stay available for the mask.
    q, k, v = inputs(dtype=dtypes.float64)
    mask = Tensor(np.zeros((S, S), dtype=np.float64).tolist(), requires_grad=True)
    for t in (q, k, v):
        t.requires_grad_(True)
    groups, _ = groups_for(q, k, v, mask)
    assert not _has_backward_region(groups)

    # Policy disabled.
    q, k, v = inputs()
    for t in (q, k, v):
        t.requires_grad_(True)
    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    groups, _ = groups_for(q, k, v)
    assert not _has_backward_region(groups)


def test_fused_backward_gradcheck(monkeypatch):
    from tests.gradcheck import gradcheck

    import mu.executor.interpreter as interp

    calls = []
    orig = interp.Executor._execute_backward_region

    def counted(self, *a, **k):
        calls.append(1)
        return orig(self, *a, **k)

    monkeypatch.setattr(interp.Executor, "_execute_backward_region", counted)
    monkeypatch.setattr(regions, "ATTENTION_MIN_SEQ", 8)
    monkeypatch.setattr(regions, "ATTENTION_TILE", 4)
    rng = np.random.default_rng(14)
    q, k, v = [
        rng.standard_normal((1, 1, 8, 2)).astype(np.float32).tolist() for _ in range(3)
    ]
    scale = 1.0 / math.sqrt(2.0)

    def f(a, b, c):
        out = (a * scale).matmul(b.permute(0, 1, 3, 2)).softmax(dim=3).matmul(c)
        return out.sum()

    gradcheck(f, q, k, v, eps=1e-3, tol=1e-2)
    assert calls


def test_fused_backward_capture_refused():
    from mu.region_ir import UnsupportedKernel
    from mu.tensor.autograd import grad_expressions

    rng = np.random.default_rng(15)
    q, k, v = [
        Tensor(
            rng.standard_normal((1, 1, S, D)).astype(np.float32).tolist(),
            requires_grad=True,
        )
        for _ in range(3)
    ]
    out = ((q * 0.5).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3)).matmul(v)
    loss = out.sum()
    grads = grad_expressions(loss, backend="c")
    stitch = Stitch([loss.node] + [g.node for g in grads.values()])
    with pytest.raises(UnsupportedKernel, match="multi-output"):
        Executor(stitch).capture(Scheduler(stitch).schedule())


def test_structural_matcher_is_policy_free(monkeypatch):
    from mu.region_match import AttentionMatch, match_attention

    out, _ = _core()
    topo = Stitch(out.node).topo_sort()
    monkeypatch.setattr(regions, "should_fuse_region", lambda *a, **k: False)
    matches = match_attention(topo)
    assert matches and isinstance(matches[0], AttentionMatch)
    assert isinstance(matches[0].desc, regions.AttentionRegion)
    groups = Scheduler(Stitch(out.node)).schedule()
    assert not any(getattr(g, "region", None) is not None for g in groups)


def test_scheduler_selects_region_by_backend():
    out, _ = _core()
    stitch = Stitch(out.node)
    assert any(
        getattr(g, "region", None) is not None
        for g in Scheduler(stitch, backend="c").schedule()
    )
    from mu.device.metal import has_metal

    assert (
        any(
            getattr(g, "region", None) is not None
            for g in Scheduler(stitch, backend="metal").schedule()
        )
        is has_metal()
    )


def test_backward_region_selection_uses_backend_policy():
    from mu.tensor.autograd import grad_expressions

    def run(backend):
        rng = np.random.default_rng(16)
        q, k, v = [
            Tensor(
                rng.standard_normal((1, 1, S, D)).astype(np.float32).tolist(),
                requires_grad=True,
            )
            for _ in range(3)
        ]
        out = ((q * 0.5).matmul(k.permute(0, 1, 3, 2)).softmax(dim=3)).matmul(v)
        loss = out.sum()
        grads = grad_expressions(loss, backend=backend)
        stitch = Stitch([loss.node] + [g.node for g in grads.values()])
        return _has_backward_region(Scheduler(stitch, backend=backend).schedule())

    from mu.device.metal import has_metal

    assert run("c") is True
    assert run("metal") is has_metal()


def test_fused_region_replay_cache_hits(monkeypatch):
    from mu.executor.interpreter import ReplayCache

    monkeypatch.setattr(regions, "ATTENTION_MIN_SEQ", 64)
    out, (q, k, v) = _core(s=64)
    cache = ReplayCache()
    out1, ex1 = cache.run(Stitch(out.node), backend="c")
    assert cache.misses == 1 and cache.hits == 0
    out2, ex2 = cache.run(Stitch(out.node), backend="c")
    assert cache.misses == 1 and cache.hits == 1
    assert out1.data == pytest.approx(out2.data)
    assert ex2.stats["c_launches"] == 1
    assert np.allclose(
        np.asarray(out2.data, dtype=np.float64).reshape(out.shape),
        _ref(q, k, v),
        rtol=1e-4,
        atol=1e-5,
    )


def test_fused_region_session_plans_and_runs(tmp_path, monkeypatch):
    from mu.executor.interpreter import CompileSession

    monkeypatch.setenv("MU_KERNEL_CACHE", str(tmp_path))
    monkeypatch.setattr(regions, "ATTENTION_MIN_SEQ", 64)
    out, (q, k, v) = _core(s=64)
    stitch = Stitch(out.node)
    groups = Scheduler(stitch).schedule()
    ex = Executor(stitch)
    session = CompileSession()
    ex.plan_into(groups, frozenset(), None, session)
    assert session.plans
    assert all(kind == "region" for kind, _plan in session.plans.values())
    session.compile()
    res = ex.run_candidates(groups, backend="c", session=session)
    assert ex.stats["c_launches"] == 1
    assert np.allclose(
        np.asarray(res.data, dtype=np.float64).reshape(out.shape),
        _ref(q, k, v),
        rtol=1e-4,
        atol=1e-5,
    )
