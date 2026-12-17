"""Region route end to end: scheduler grouping, compile, execution, fallback."""

import math

import numpy as np

from mu import regions
from mu.executor.interpreter import Executor
from mu.nn import MultiHeadAttention
from mu.scheduler import Scheduler
from mu.stitch import Op, Stitch
from mu.tensor.core import Tensor

S = 256
D = 4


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
